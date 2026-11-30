"""An exact continuous-field reference for small, nonperiodic molecules."""

from __future__ import annotations

from dataclasses import dataclass
import math

import torch
from torch import Tensor, nn
from torch.utils.checkpoint import checkpoint


@dataclass(frozen=True)
class GaussianField:
    """Sum of peak-amplitude isotropic Gaussians in one atom's frame."""

    centers: Tensor       # [terms, 3]
    variances: Tensor     # [terms], one spatial variance per term
    amplitudes: Tensor    # [terms, channels]

    def evaluate(self, x: Tensor) -> Tensor:
        """Evaluate at relative positions with shape [..., 3]."""
        distance_sq = (x[..., None, :] - self.centers).square().sum(dim=-1)
        basis = torch.exp(-distance_sq / (2 * self.variances))
        return basis @ self.amplitudes

    def smooth(self, kernel_variance: Tensor) -> "GaussianField":
        """Convolve each term with a unit-integral isotropic Gaussian."""
        variance = self.variances + kernel_variance
        amplitude_scale = (self.variances / variance).pow(1.5)
        return GaussianField(self.centers, variance, self.amplitudes * amplitude_scale[:, None])

    def square(self) -> "GaussianField":
        """Multiply channelwise, retaining each diagonal and unordered pair."""
        count = self.centers.shape[0]
        p, q = torch.triu_indices(count, count, device=self.centers.device)
        vp, vq = self.variances[p], self.variances[q]
        cp, cq = self.centers[p], self.centers[q]
        total = vp + vq
        midpoint = cp + (vp / total)[:, None] * (cq - cp)
        separation_sq = (cp - cq).square().sum(dim=-1)
        overlap = torch.exp(-separation_sq / (2 * total))
        multiplicity = 1 + (p != q).to(overlap.dtype)
        amplitude = self.amplitudes[p] * self.amplitudes[q] * (multiplicity * overlap)[:, None]
        return GaussianField(midpoint, vp * vq / total, amplitude)

    @classmethod
    def concatenate(cls, parts: list["GaussianField"]) -> "GaussianField":
        return cls(torch.cat([part.centers for part in parts]),
                   torch.cat([part.variances for part in parts]),
                   torch.cat([part.amplitudes for part in parts]))


def cutoff_weight(displacement: Tensor, radius: float) -> Tensor:
    """Cosine envelope on [0, radius), including a regular origin."""
    q = displacement.square().sum(dim=-1) * (math.pi / radius)**2
    # cos(sqrt(q)) has finite derivatives at zero. Avoid sqrt(0) in autograd.
    small = q < 1e-6
    near_origin = 1 - q / 4 + q.square() / 48 - q.pow(3) / 1440
    interior = 0.5 * (1 + q.clamp(min=1e-6).sqrt().cos())
    return torch.where(q < math.pi**2, torch.where(small, near_origin, interior), 0.0)


def radius_neighbors(positions: Tensor, radius: float, batch: Tensor | None = None) -> list[list[int]]:
    """Build a directed radius graph with no self edges."""
    points = positions.detach()
    distance_sq = (points[:, None, :] - points[None, :, :]).square().sum(dim=-1)
    included = distance_sq < radius**2
    if batch is not None:
        included &= batch[:, None] == batch[None, :]
    included.fill_diagonal_(False)
    neighbors: list[list[int]] = [[] for _ in range(len(points))]
    for i, j in included.nonzero().tolist():
        neighbors[i].append(j)
    return neighbors


def _pair_block_at_origin(xp, vp, ap, rp, xq, vq, aq, rq, t):
    """Integral of K_t times the ordered pairs in one row block."""
    # Combining the product overlap and its smoothed value at zero gives one
    # exponent. D is vp*vq + t*(vp+vq), with t the kernel variance.
    # Use direct differences to avoid cancellation for nearby centers.
    sep_sq = (xp[:, None, :] - xq[None, :, :]).square().sum(dim=-1)
    vp, vq = vp[:, None], vq[None, :]
    product = vp * vq
    denom = product + t * (vp + vq)
    exponent = -(rp[:, None] * vq + rq[None, :] * vp + t * sep_sq) / (2 * denom)
    weights = (product / denom).pow(1.5) * exponent.exp()
    return (ap * (weights @ aq)).sum(dim=0)


class AtomFieldLayer(nn.Module):
    def __init__(self, channels: int, *, tau: float, gamma: float, max_terms: int):
        super().__init__()
        if tau <= 0 or max_terms < 1:
            raise ValueError("tau and max_terms must be positive")
        self.self_mix = nn.Linear(channels, channels, bias=False)
        self.neighbor_mix = nn.Linear(channels, channels, bias=False)
        nn.init.xavier_uniform_(self.self_mix.weight)
        nn.init.xavier_uniform_(self.neighbor_mix.weight)
        self.gamma = nn.Parameter(torch.full((channels,), float(gamma)))
        self.log_tau = nn.Parameter(torch.tensor(math.log(tau)))
        self.max_terms = max_terms

    def aggregate(self, i, adjacent, fields, positions, cutoff) -> GaussianField:
        own = fields[i]
        parts = [GaussianField(own.centers, own.variances, self.self_mix(own.amplitudes))]
        displacements = positions[adjacent] - positions[i]
        envelope = cutoff_weight(displacements, cutoff)
        for j, displacement, weight in zip(adjacent, displacements, envelope):
            source = fields[j]
            # Evaluate h_j(x - displacement) by translating its Gaussian centers.
            parts.append(GaussianField(source.centers + displacement, source.variances,
                                       self.neighbor_mix(source.amplitudes) * weight))
        return GaussianField.concatenate(parts)

    def center_value(self, own: GaussianField, message: GaussianField, block_size: int) -> Tensor:
        """Evaluate the last layer at zero without constructing its output mixture."""
        t = (2 * self.log_tau).exp()
        x = message.centers
        norm_sq = x.square().sum(dim=1)
        v, a = message.variances, message.amplitudes
        width = v + t
        linear = ((v / width).pow(1.5) * (-norm_sq / (2 * width)).exp()) @ a
        quadratic = a.new_zeros(a.shape[1])
        for start in range(0, len(v), block_size):
            rows = slice(start, start + block_size)
            args = (x[rows], v[rows], a[rows], norm_sq[rows], x, v, a, norm_sq, t)
            if torch.is_grad_enabled() and len(v) > block_size:
                # Recompute pair weights during backward instead of saving every tile.
                contribution = checkpoint(_pair_block_at_origin, *args, use_reentrant=False)
            else:
                contribution = _pair_block_at_origin(*args)
            quadratic = quadratic + contribution
        return own.evaluate(x.new_zeros(3)) + linear + self.gamma * quadratic

    def forward(self, fields: list[GaussianField], positions: Tensor,
                neighbors: list[list[int]], cutoff: float) -> list[GaussianField]:
        """Align, multiply channelwise, diffuse, and keep the residual field."""
        kernel_variance = (2 * self.log_tau).exp()
        outputs = []
        for i, adjacent in enumerate(neighbors):
            own = fields[i]
            own_count = own.centers.shape[0]
            message_count = own_count + sum(fields[j].centers.shape[0] for j in adjacent)
            output_count = own_count + message_count + message_count * (message_count + 1) // 2
            if output_count > self.max_terms:
                raise RuntimeError(f"Atom {i} needs {output_count:,} exact terms. "
                                   f"The configured limit is {self.max_terms:,} per atom.")

            message = self.aggregate(i, adjacent, fields, positions, cutoff)
            squared = message.square()
            interaction = GaussianField(squared.centers, squared.variances, self.gamma * squared.amplitudes)
            outputs.append(GaussianField.concatenate([own, message.smooth(kernel_variance),
                                                      interaction.smooth(kernel_variance)]))
        return outputs


class AtomFieldGNN(nn.Module):
    """An element embedding followed by continuous atom-centered field layers."""

    def __init__(self, num_elements: int, channels: int = 4, *, depth: int = 2,
                 cutoff: float = 3.0, sigma: float = 0.6, tau: float = 0.5,
                 gamma: float = 0.1, max_terms: int = 20_000, interlayer: str = "full",
                 width_mode: str = "fixed"):
        super().__init__()
        if min(num_elements, channels) < 1 or depth < 0 or min(cutoff, sigma) <= 0:
            raise ValueError("element count, channels, cutoff and sigma must be positive, and depth nonnegative")
        if interlayer not in ("full", "center_gaussian"):
            raise ValueError("interlayer must be 'full' or 'center_gaussian'")
        if width_mode not in ("fixed", "shared", "per_channel"):
            raise ValueError("width_mode must be fixed, shared or per_channel")
        self.width_mode = width_mode
        self.interlayer = interlayer
        self.embedding = nn.Embedding(num_elements, channels)
        nn.init.normal_(self.embedding.weight, std=channels**-0.5)
        self.cutoff = cutoff
        self.sigma = sigma
        if width_mode != "fixed":
            count = channels if width_mode == "per_channel" else 1
            self.log_sigma = nn.Parameter(torch.full((count,), math.log(sigma)))
        self.layers = nn.ModuleList(AtomFieldLayer(channels, tau=tau, gamma=gamma, max_terms=max_terms)
                                    for _ in range(depth))

    def initial_widths(self):
        """Initial Gaussian standard deviations in Å, one entry per field channel."""
        channels = self.embedding.embedding_dim
        if self.width_mode == "fixed":
            return self.embedding.weight.new_full((channels,), self.sigma)
        return self.log_sigma.exp().expand(channels)

    def _at_origin(self, positions, values):
        origin = positions.new_zeros((1, 3))
        if self.width_mode == "fixed":
            variance = positions.new_full((1,), self.sigma**2)
        else:
            variance = (2 * self.log_sigma).exp()
        if self.width_mode == "per_channel":
            # A dense W mixes whole functions. Each source width must survive
            # that mixing, so keep a basis term for each input channel.
            centers = origin.expand(len(variance), 3)
            return [GaussianField(centers, variance, row.diag()) for row in values]
        return [GaussianField(origin, variance, row[None, :]) for row in values]

    def initialize(self, positions: Tensor, element_ids: Tensor) -> list[GaussianField]:
        return self._at_origin(positions, self.embedding(element_ids))

    def _prepare(self, positions, element_ids, batch=None):
        if positions.ndim != 2 or positions.shape[1] != 3 or element_ids.shape != positions.shape[:1]:
            raise ValueError("provide positions [atoms, 3] and element ids [atoms]")
        if batch is not None and (batch.shape != element_ids.shape or batch.dtype != torch.long):
            raise ValueError("provide batch [atoms] of integer molecule indices (torch.long)")
        return self.initialize(positions, element_ids), radius_neighbors(positions, self.cutoff, batch)

    def _last_layer_input(self, positions, element_ids, batch=None):
        fields, neighbors = self._prepare(positions, element_ids, batch)
        for index, layer in enumerate(self.layers[:-1]):
            fields = layer(fields, positions, neighbors, self.cutoff)
            if index == 0 and self.interlayer == "center_gaussian":
                # Only the first-to-second transfer changes, including its residual.
                origin = positions.new_zeros((1, 3))
                fields = self._at_origin(positions, [field.evaluate(origin)[0] for field in fields])
        return fields, neighbors

    def forward(self, positions: Tensor, element_ids: Tensor) -> list[GaussianField]:
        fields, neighbors = self._last_layer_input(positions, element_ids)
        if self.layers:
            fields = self.layers[-1](fields, positions, neighbors, self.cutoff)
        return fields

    def center_values(self, positions: Tensor, element_ids: Tensor, batch: Tensor | None = None,
                      *, block_size: int = 128) -> Tensor:
        """Return [atoms, channels] with an exact blocked evaluation of the final layer."""
        if block_size < 1:
            raise ValueError("block_size must be positive")
        fields, neighbors = self._last_layer_input(positions, element_ids, batch)
        if not self.layers:
            return self.embedding(element_ids)
        layer = self.layers[-1]
        values = []
        for i, adjacent in enumerate(neighbors):
            message = layer.aggregate(i, adjacent, fields, positions, self.cutoff)
            values.append(layer.center_value(fields[i], message, block_size))
        return torch.stack(values)


class AtomFieldPotential(nn.Module):
    """Extensive scalar energy from the field value at each atomic origin."""

    def __init__(self, num_elements: int, channels: int = 4, *, block_size: int = 128,
                 **field_options):
        super().__init__()
        self.field = AtomFieldGNN(num_elements, channels, **field_options)
        self.readout = nn.Linear(channels, 1, bias=False)
        self.element_bias = nn.Embedding(num_elements, 1)
        self.block_size = block_size
        nn.init.xavier_uniform_(self.readout.weight)
        nn.init.zeros_(self.element_bias.weight)

    def forward(self, element_ids: Tensor, positions: Tensor, batch: Tensor | None = None) -> Tensor:
        """One energy per molecule. Batch IDs are zero-based consecutive molecule indices."""
        if len(element_ids) == 0:
            raise ValueError("provide at least one atom")
        centers = self.field.center_values(positions, element_ids, batch, block_size=self.block_size)
        atomic = (self.readout(centers) + self.element_bias(element_ids)).squeeze(-1)
        # Preserve the zero coordinate derivative for batches of isolated atoms.
        atomic = atomic + positions[:, 0] * 0
        if batch is None:
            return atomic.sum().reshape(1)
        return atomic.new_zeros(int(batch.max()) + 1).index_add(0, batch, atomic)
