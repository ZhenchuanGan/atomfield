"""Evaluate a frozen two-layer potential after rotating first-layer fields locally."""

from dataclasses import dataclass

import torch
from torch import Tensor

from atom_field import radius_neighbors


@dataclass
class _Recipient:
    # One row per Gaussian term, in the public layer's aggregation order.
    source: Tensor
    local_centers: Tensor
    shifts: Tensor
    linear: Tensor
    linear_inverse: Tensor
    pair: Tensor
    norm_coef: Tensor
    dot_coef: Tensor

    def energy(self, rotations, geometry_rotation):
        n = len(self.source)
        result = []
        # Bound the largest temporary (draws × n × n). All draws and pairs survive.
        chunk = max(1, 1_500_000 // n**2)
        for start in range(0, len(rotations), chunk):
            batch = slice(start, start + chunk)
            q = rotations[batch][:, self.source]
            x = (q @ self.local_centers[..., None]).squeeze(-1)
            if geometry_rotation is None:
                x = x + self.shifts
            else:
                x = x + self.shifts @ geometry_rotation[batch].transpose(-1, -2)
            norm = x.square().sum(-1)
            linear = (-norm * self.linear_inverse).exp() @ self.linear
            # E_pq = -[|x_p|²(v_q+t) + |x_q|²(v_p+t) - 2 t x_p·x_q] / (2D)
            dots = x @ x.transpose(-1, -2)
            row = norm[:, :, None] * self.norm_coef
            exponent = self.dot_coef * dots - row - row.transpose(-1, -2)
            square = (self.pair * exponent.exp()).sum(dim=(1, 2))
            result.append(linear + square)
        return torch.cat(result)


class FrozenOrientation:
    """Cache a molecule's first-layer fields and rotation-invariant readout factors.

    .energy(Q) takes proper rotation matrices [draws, atoms, 3, 3], with active
    rotations x' = Q x in each source's local frame, and returns one predicted
    energy per draw (same units and reference convention as AtomFieldPotential).
    """

    @torch.no_grad()
    def __init__(self, model, z, pos):
        field = model.field
        if len(field.layers) != 2 or field.interlayer != "full":
            raise ValueError("a two-layer full-field checkpoint is required")
        self.num_atoms = len(z)
        neighbors = radius_neighbors(pos, field.cutoff)
        self.fields = field.layers[0](field.initialize(pos, z), pos, neighbors, field.cutoff)
        layer = field.layers[1]
        w = model.readout.weight.flatten()
        t = (2 * layer.log_tau).exp()
        self.constant = model.element_bias(z).sum()
        self.recipients = []
        for i, adjacent in enumerate(neighbors):
            own = self.fields[i]
            # An isotropic Gaussian queried at the origin depends only on ||mu||.
            self.constant = self.constant + own.evaluate(pos.new_zeros(3)) @ w
            message = layer.aggregate(i, adjacent, self.fields, pos, field.cutoff)
            group = [i, *adjacent]
            centers = [self.fields[j].centers for j in group]
            source = torch.cat([z.new_full((len(c),), j) for j, c in zip(group, centers)])
            shifts = pos[source] - pos[i]
            a = message.amplitudes
            v = message.variances
            D = v[:, None] * v[None, :] + t * (v[:, None] + v[None, :])
            scale = ((v[:, None] * v[None, :]) / D).pow(1.5)
            pair = ((a * (w * layer.gamma)) @ a.T) * scale
            self.recipients.append(_Recipient(
                source, torch.cat(centers), shifts, (a @ w) * (v / (v+t)).pow(1.5),
                0.5 / (v+t), pair, 0.5 * (v[None, :] + t) / D, t / D))

    @torch.no_grad()
    def energy(self, Q, geometry_rotation=None):
        """Optionally rotate all second-layer displacement vectors by a common G per draw."""
        if Q.ndim != 4 or Q.shape[1:] != (self.num_atoms, 3, 3) or len(Q) == 0:
            raise ValueError("provide Q with shape [draws, atoms, 3, 3]")
        if geometry_rotation is not None and geometry_rotation.shape != (len(Q), 3, 3):
            raise ValueError("provide common geometry rotations [draws, 3, 3]")
        value = self.constant.expand(len(Q))
        for recipient in self.recipients:
            value = value + recipient.energy(Q, geometry_rotation)
        return value
