"""Frozen two-layer MD22 potential with fixed active rotations on sender-local fields."""

import torch
from torch.nn.functional import pad

from atom_field import cutoff_weight
from large_field_energy import _contract


def prepare_rotated_topology(model, z, edge_index):
    """Keep separate sender terms: identical global centers may rotate apart."""
    if len(model.widths) != 1 or model.channels != 4:
        raise ValueError("The MD22 rotation control uses a shared initial width and four channels")
    plan = model.prepare_topology(z, edge_index)
    counts = torch.bincount(plan["owner"], minlength=len(z))
    offsets = torch.cat((counts.new_zeros(1), counts.cumsum(0)))
    plan["rotated_pairs"] = dict(offset_tensor=offsets, offsets=offsets.tolist(),
                                 max_count=int(counts.max()))
    return plan


def rotated_atomic_channels(model, z, pos, plan, rotations):
    """Rotate each sender's complete layer-one field about its own atom before layer two.

    rotations has shape [atoms,3,3] and acts on column vectors. All dependencies
    on positions remain in the graph, including first-layer centers and amplitudes.
    Rotating a sender preserves every Gaussian variance and channel amplitude.
    """
    if rotations.shape != (len(z), 3, 3) or rotations.device != pos.device or rotations.dtype != pos.dtype:
        raise ValueError("Expected one rotation per atom on the coordinate device and dtype")
    first, second = model.base.field.layers
    t1, t2 = (2 * first.log_tau).exp(), (2 * second.log_tau).exp()
    v0 = pos.new_tensor(model.widths[0]).square()
    envelope = cutoff_weight(pos[:, None] - pos[None, :], model.base.field.cutoff)
    embedding = model.base.field.embedding(z)

    source, receiver = plan["source"], plan["msg_owner"]
    msg = torch.where((source == receiver)[:, None], first.self_mix(embedding)[source],
                      first.neighbor_mix(embedding)[source] * envelope[receiver, source, None])
    p, q = plan["p"], plan["q"]
    delta = pos[source[q]] - pos[source[p]]
    pair_center = pos[source[p]] + .5 * delta
    overlap = torch.exp(-delta.square().sum(-1) / (4 * v0)) * (1 + (p != q).to(pos))
    own, lin, sq = plan["own_idx"], plan["linear_idx"], plan["square_idx"]
    first_owner = plan["first_owner"]
    count = len(first_owner)
    center = pos.new_empty(count, 3).index_copy(0, own, pos).index_copy(0, lin, pos[source])
    center = center.index_copy(0, sq, pair_center)
    v = torch.empty_like(center[:, 0]).index_copy(0, own, v0.expand(len(own)))
    v = v.index_copy(0, lin, (v0 + t1).expand(len(lin))).index_copy(0, sq, (.5 * v0 + t1).expand(len(sq)))
    amps = pos.new_empty(count, model.channels).index_copy(0, own, embedding)
    amps = amps.index_copy(0, lin, msg * (v0 / (v0 + t1)).pow(1.5))
    square_scale = (.5 * v0 / (.5 * v0 + t1)).pow(1.5) * overlap
    amps = amps.index_copy(0, sq, first.gamma * msg[p] * msg[q] * square_scale[:, None])

    local = center - pos[first_owner]
    residual_terms = amps * (-local.square().sum(-1) / (2 * v)).exp()[:, None]
    residual = amps.new_zeros(len(z), model.channels).index_add(0, first_owner, residual_terms)
    rotated_local = torch.bmm(rotations[first_owner], local.unsqueeze(-1)).squeeze(-1)
    term, sender, owner = plan["ref"], plan["sender"], plan["owner"]
    x = rotated_local[term] + (pos[sender] - pos[owner])
    variance = v[term]
    a = torch.where((sender == owner)[:, None], second.self_mix(amps)[term],
                    second.neighbor_mix(amps)[term] * envelope[owner, sender, None])
    linear_scale = (variance / (variance + t2)).pow(1.5) * (-x.square().sum(-1) / (2 * (variance + t2))).exp()
    linear = torch.zeros_like(residual).index_add(0, owner, a * linear_scale[:, None])
    backend = model.backend if pos.is_cuda and pos.dtype == torch.float32 else "reference"
    squared = _contract(x, variance, a, t2, plan["rotated_pairs"], len(z), backend)
    return residual + linear + second.gamma * squared


def rotated_energy(model, z, pos, plan, rotations):
    """Evaluate the same elemental head on the rotated-bridge center channels."""
    h = rotated_atomic_channels(model, z, pos, plan, rotations)
    weights = model.base.readout.weight + pad(model.offset, (0, 0, 0, 1))[z]
    h = h.to(weights.dtype)
    atomic = (h * weights).sum(-1) + model.base.element_bias(z).squeeze(-1)
    if model.quadratic_weights is not None:
        p, q = model.quadratic_pairs
        w = model.quadratic_weights
        atomic = atomic + ((w[0] if w.shape[0] == 1 else w[z]) * h[:, p] * h[:, q]).sum(-1)
    return atomic.sum()
