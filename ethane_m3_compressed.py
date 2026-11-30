"""Ethane ABB with a two-real-component m=3 message on the central bond."""
import math

import torch
from torch import nn

from atom_field import AtomFieldLayer, cutoff_weight
from torsion_depth_field import overlaps


SIGMA = 0.6


def _unit(v):
    return v / torch.linalg.vector_norm(v, dim=-1, keepdim=True)


def _spin_three(centers, variances, amplitudes, carbons):
    """Gaussian-windowed third transverse moments, [batch, side, real/imag, channel].

    A single shared transverse frame is needed only to store the two numbers.
    An axial rotation mixes them orthogonally, and reflection conjugates them.
    The receiver uses only their real Euclidean inner product.
    """
    axis = _unit(carbons[:, 1] - carbons[:, 0])
    reference = (axis.abs().argmin(dim=-1, keepdim=True)
                 == torch.arange(3, device=axis.device)).to(axis)
    e1 = _unit(torch.linalg.cross(axis, reference))
    e2 = torch.linalg.cross(axis, e1)
    rel = centers - carbons[:, :, None]
    # For z = x+iy in the transverse plane, the integral of z^3 against an
    # isotropic Gaussian is its mass times the cube of its complex center.
    # Multiplying a basis Gaussian by the radial probe shifts that center.
    width = 2 * SIGMA
    u = width**2
    total = variances + u
    x = (rel * e1[:, None, None]).sum(-1) / width
    y = (rel * e2[:, None, None]).sum(-1) / width
    moments = torch.stack((x * (x.square() - 3*y.square()),
                           y * (3*x.square() - y.square())), dim=-1)
    attenuation = torch.exp(-rel.square().sum(-1) / (2*total))
    weight = (variances/total).pow(1.5) * (u/total).pow(3) * attenuation
    # Unit response for one peak-one input Gaussian one probe width off axis.
    s0 = SIGMA**2
    norm = (s0/(s0+u))**1.5 * (u/(s0+u))**3 * math.exp(-u/(2*(s0+u)))
    return (moments * (weight/norm)[..., None]).transpose(-1,-2) @ amplitudes


def _update(layer, own, nearby, probes, probe_var):
    """Exact Gaussian overlaps against the next basis, or the terminal probes."""
    centers, var, amp = own
    other_centers, other_var, other_amp = nearby
    src = torch.cat((centers, other_centers), dim=-2)
    vs = torch.cat((var, other_var))
    msg = torch.cat((layer.self_mix(amp), layer.neighbor_mix(other_amp)), dim=-2)
    p, q = torch.triu_indices(len(vs), len(vs), device=vs.device)
    total = vs[p] + vs[q]
    delta = src[..., q, :] - src[..., p, :]
    product_var = vs[p] * vs[q] / total
    product_center = src[..., p, :] + (vs[p]/total)[:, None] * delta
    factor = (1 + (p != q).to(vs)) * torch.exp(-delta.square().sum(-1)/(2*total))
    square = layer.gamma * msg[..., p, :] * msg[..., q, :] * factor[..., None]
    tau2 = (2*layer.log_tau).exp()

    def diffuse(x, v, a):
        smoothed = a * (v/(v+tau2)).pow(1.5)[:, None]
        return overlaps(x, v+tau2, probes, probe_var).transpose(-1,-2) @ smoothed

    residual = overlaps(centers, var, probes, probe_var).transpose(-1,-2) @ amp
    return residual + diffuse(src, vs, msg) + diffuse(product_center, product_var, square)


def _basis(pos, adjacent):
    own = pos.unsqueeze(-2)
    locations = torch.cat((own, adjacent, (own + adjacent)/2), dim=-2)
    widths = pos.new_tensor([.4, .72, 1.24])
    return locations.repeat_interleave(3, dim=-2), widths.square().repeat(locations.shape[-2])


def _gram(basis, var, multiplicity):
    gram = overlaps(basis, var, basis, var).transpose(-1,-2)
    return gram + torch.diag(1.e-5 / multiplicity)


class CompressedM3(nn.Module):
    """Replace only B-layer C–C messages; `compress=False` is efficient full ABB.

    A receives the ordinary single-Gaussian input from across C–C. In both
    subsequent B steps, C–H edges send full fields. A C–C sender exports two
    real m=3 components per channel. The receiver contracts with the same
    moment of its own field and places one isotropic packet at its origin.
    """

    def __init__(self, neighbors, *, compress=True):
        super().__init__()
        neighbors = torch.as_tensor(neighbors)
        rows = [[int(j) for j in row.tolist() if j != i] for i, row in enumerate(neighbors)]
        carbon = [i for i, row in enumerate(rows) if len(row) == 4]
        if len(rows) != 8 or len(carbon) != 2 or carbon[1] not in rows[carbon[0]]:
            raise ValueError("Expected an eight-atom ethane covalent graph with self padding")
        groups = [[i for i in rows[c] if i not in carbon] for c in carbon]
        hydrogens = [j for group in groups for j in group]
        if (len(set(hydrogens)) != 6 or any(len(group) != 3 for group in groups)
                or any(rows[h] != [c] for c, group in zip(carbon, groups) for h in group)):
            raise ValueError("Expected three singly bonded hydrogens on each carbon")
        self.register_buffer("carbons", torch.tensor(carbon))
        self.register_buffer("hydrogens", torch.tensor(hydrogens))
        self.register_buffer("restore_order", torch.argsort(torch.tensor(carbon + hydrogens)))
        self.compress = compress
        self.embedding = nn.Embedding(2,4)
        nn.init.normal_(self.embedding.weight, std=.5)
        self.layers = nn.ModuleList(AtomFieldLayer(4, tau=.5, gamma=.1, max_terms=20_000)
                                    for _ in range(2))

    def probe_channels(self, pos, z, probe_variance):
        batch = len(pos)
        cp, hp = pos[:, self.carbons], pos[:, self.hydrogens]
        hc = cp.repeat_interleave(3, dim=1)
        group_pos = hp.reshape(batch, 2, 3, 3)
        cb, cv = _basis(cp, torch.cat((cp.flip(1).unsqueeze(-2), group_pos), dim=-2))
        hb, hv = _basis(hp, hc.unsqueeze(-2))
        # The original [8,5] neighbor table pads H rows with three copies of
        # self. Its 27 Galerkin functions collapse to nine distinct ones.
        # Seven copies of the owner basis have an effective ridge of 1e-5/7.
        gram_c = _gram(cb, cv, torch.ones_like(cv))
        h_multiplicity = hv.new_tensor((7, 1, 1)).repeat_interleave(3)
        gram_h = _gram(hb, hv, h_multiplicity)
        cc_weight = cutoff_weight(cp - cp.flip(1), 3.)
        ch_weight = cutoff_weight(hp - hc, 3.)
        cx, hx = cp.unsqueeze(-2), hp.unsqueeze(-2)
        ca = self.embedding(z[self.carbons])[None, :, None].expand(batch, -1, -1, -1)
        ha = self.embedding(z[self.hydrogens])[None, :, None].expand(batch, -1, -1, -1)
        vc = vh = pos.new_tensor([SIGMA**2])
        for step, layer in enumerate((self.layers[0], self.layers[1], self.layers[1])):
            if self.compress and step:
                m3 = _spin_three(cx, vc, ca, cp)
                cc_amp = (m3 * m3.flip(1)).sum(dim=-2, keepdim=True)
                cc_center, cc_var = cp.unsqueeze(-2), pos.new_tensor([SIGMA**2])
            else:
                cc_center, cc_var, cc_amp = cx.flip(1), vc, ca.flip(1)
            ch_center = hx.reshape(batch, 2, -1, 3)
            ch_amp = (ha * ch_weight[...,None,None]).reshape(batch, 2, -1, 4)
            c_neighbors = (torch.cat((cc_center, ch_center), dim=-2),
                           torch.cat((cc_var, vh.repeat(3))),
                           torch.cat((cc_amp * cc_weight[...,None,None], ch_amp), dim=-2))
            h_neighbors = (cx.repeat_interleave(3, dim=1), vc,
                           ca.repeat_interleave(3, dim=1) * ch_weight[...,None,None])
            last = step == 2
            c_probe = cp.unsqueeze(-2).expand(-1,-1,len(probe_variance),-1) if last else cb
            h_probe = hp.unsqueeze(-2).expand(-1,-1,len(probe_variance),-1) if last else hb
            c_new = _update(layer, (cx, vc, ca), c_neighbors, c_probe, probe_variance if last else cv)
            h_new = _update(layer, (hx, vh, ha), h_neighbors, h_probe, probe_variance if last else hv)
            if last:
                return torch.cat((c_new, h_new), dim=1)[:, self.restore_order]
            ca = torch.linalg.solve(gram_c, c_new)
            ha = torch.linalg.solve(gram_h, h_new)
            cx, vc, hx, vh = cb, cv, hb, hv
