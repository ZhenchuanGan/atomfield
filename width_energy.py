"""Exact batched energy readout for small, padded two-layer nonperiodic molecules.

In global coordinates, all recipients of a translated source share its Gaussian
center and variance. Their amplitudes differ. Collect equal basis functions
before the last square, so identical functions from distinct first-layer graphs
do not generate redundant terms. No tolerance or truncation is used.
"""

import torch

from atom_field import cutoff_weight


def pair_readout(centers, variances, amplitudes, positions, t):
    """K_t * message² at the atomic origins, summing all ordered basis pairs."""
    # Coordinate differences preserve translation invariance and second derivatives.
    distance = (positions[:, :, None] - centers[:, None]).square().sum(-1)
    separation = (centers[:, :, None] - centers[:, None]).square().sum(-1)
    product = variances[:, None] * variances[None, :]
    denom = product + t * (variances[:, None] + variances[None, :])
    numerator = (distance.unsqueeze(-1) * variances
                 + distance.unsqueeze(-2) * variances[:, None]
                 + (t * separation).unsqueeze(1))
    weights = (product / denom).pow(1.5) * (-numerator / (2 * denom)).exp()
    return (amplitudes * (weights @ amplitudes)).sum(-2)


def first_layer_basis(layer1, source, variances, pos, self_edge, weights):
    """First-layer fields on a shared global basis and their values at atomic centers.

    source[B,N,U,C] has U input-width basis functions per atom. self_edge
    and weights retain the chosen graph and, when applicable, padding masks.
    Both layer-1 transforms act on amplitudes and preserve the source widths.
    """
    own = (self_edge[..., None, None] * source[:, None]).flatten(2, 3)
    message = (self_edge[..., None, None] * layer1.self_mix(source)[:, None]
               + weights[..., None, None] * layer1.neighbor_mix(source)[:, None]).flatten(2, 3)
    centers = pos.repeat_interleave(len(variances), dim=1)
    variance = variances.repeat(pos.shape[1])
    p, q = torch.triu_indices(len(variance), len(variance), device=pos.device)
    separation = centers[:, q] - centers[:, p]
    total = variance[p] + variance[q]
    pair_centers = centers[:, p] + (variance[p] / total)[None, :, None] * separation
    pair_variance = variance[p] * variance[q] / total
    overlap = (1 + (p != q).to(pos.dtype)) * (-separation.square().sum(dim=-1) / (2 * total)).exp()

    t = (2 * layer1.log_tau).exp()
    linear = message * (variance / (variance + t)).pow(1.5)[:, None]
    multiplier = overlap * (pair_variance / (pair_variance + t)).pow(1.5)
    square = layer1.gamma * message[:, :, p] * message[:, :, q] * multiplier[:, None, :, None]
    amplitudes = torch.cat((own, linear, square), dim=2)
    centers = torch.cat((centers, centers, pair_centers), dim=1)
    variance = torch.cat((variance, variance + t, pair_variance + t))
    distance = (pos[:, :, None] - centers[:, None]).square().sum(dim=-1)
    residual = ((-distance / (2 * variance)).exp()[..., None] * amplitudes).sum(dim=2)
    return amplitudes, centers, variance, distance, residual


def width_energy(model, z, pos, mask, *, pair_fn=None):
    """Return one energy per molecule. z and mask are [B,N], pos is [B,N,3].

    Species IDs (including padding) must be valid embedding indices. The
    optional pair_fn implements the same contraction as pair_readout.
    """
    field = model.field
    if len(field.layers) != 2 or field.interlayer != "full":
        raise ValueError("global basis readout requires two full-field layers")
    layer1, layer2 = field.layers
    b, n = z.shape
    eye = torch.eye(n, dtype=torch.bool, device=pos.device)
    valid = mask[:, :, None] & mask[:, None, :]
    neighbor = cutoff_weight(pos[:, None] - pos[:, :, None], field.cutoff) * (valid & ~eye)
    self_edge = (valid & eye).to(pos.dtype)
    # Axis P enumerates (source atom, source width). A dense channel map mixes
    # amplitudes without changing the width of each source function.
    embedding = field.embedding(z)
    if field.width_mode == "per_channel":
        variances = (2 * field.log_sigma).exp()
        source = embedding.diag_embed()
    else:
        variances = (pos.new_tensor([field.sigma**2]) if field.width_mode == "fixed"
                     else (2 * field.log_sigma).exp())
        source = embedding.unsqueeze(-2)
    a1, centers, v1, d2, residual = first_layer_basis(layer1, source, variances, pos, self_edge, neighbor)

    # Algebraically the second neighborhood sum can take place before W_nbr.
    neighbor_sum = (neighbor @ a1.flatten(2)).reshape_as(a1)
    message = layer2.self_mix(a1) + layer2.neighbor_mix(neighbor_sum)
    t2 = (2 * layer2.log_tau).exp()
    v2 = v1 + t2
    basis = (v1 / v2).pow(1.5) * (-d2 / (2*v2)).exp()
    linear = (basis[..., None] * message).sum(-2)
    contraction = pair_readout if pair_fn is None else pair_fn
    square = contraction(centers, v1, message, pos, t2)
    output = residual + linear + layer2.gamma * square
    atomic = model.readout(output).squeeze(-1) + model.element_bias(z).squeeze(-1)
    return (atomic * mask).sum(-1)
