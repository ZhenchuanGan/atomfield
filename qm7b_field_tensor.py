"""Exact centers and local traceless second moments of two-layer AtomField."""
import math

import torch
from torch import nn

from atom_field import AtomFieldGNN, cutoff_weight
from width_energy import first_layer_basis, pair_readout


def traceless(matrix):
    trace = matrix.diagonal(dim1=-2, dim2=-1).sum(-1)
    eye = torch.eye(3, dtype=matrix.dtype, device=matrix.device)
    return matrix - (trace / 3)[..., None, None] * eye


def square_moment(centers, var, amp, pos):
    """Integrate the second-layer message squared about each receiving atom.

    Pair masses, first moments and second moments in the molecular frame are
    shared by all receivers. Translation to the local origin precedes trace
    removal. The isotropic part of each Gaussian covariance drops out.
    """
    b, n, k, channels = amp.shape
    total = var[:, None] + var[None, :]
    prod_var = var[:, None] * var[None, :] / total
    delta = centers[:, None, :, :] - centers[:, :, None, :]
    center = centers[:, :, None, :] + (var[:, None] / total)[..., None] * delta
    mass = (2 * math.pi * prod_var).pow(1.5) * (-delta.square().sum(-1) / (2 * total)).exp()
    x, y, z = center.unbind(-1)
    factors = torch.stack((torch.ones_like(x), x, y, z, x*x, x*y, x*z, y*y, y*z, z*z), dim=1)
    # One matrix multiply contracts the partner basis for every moment,
    # receiving atom and channel. Summation uses all ordered pairs.
    kernel = (mass[:, None] * factors).reshape(b, 10*k, k)
    right = amp.transpose(1, 2).reshape(b, k, n*channels)
    moments = ((kernel @ right).view(b, 10, k, n, channels)
               * amp.permute(0, 2, 1, 3)[:, None]).sum(2).permute(0, 2, 3, 1)
    m0 = moments[..., 0]
    m1 = moments[..., 1:4]
    xx, xy, xz, yy, yz, zz = moments[..., 4:].unbind(-1)
    m2 = torch.stack((xx,xy,xz,xy,yy,yz,xz,yz,zz), dim=-1).reshape(b,n,channels,3,3)
    rel = pos[:, :, None, :]
    shift = m1[..., :, None] * rel[..., None, :]
    return traceless(m2 - shift - shift.transpose(-1,-2) + m0[...,None,None]*rel[..., :,None]*rel[...,None,:])


class FieldTensorFeatures(nn.Module):
    """Return per-atom h(0) and ∫h(x)(xxᵀ − |x|² I/3)dx, in the atom frame."""
    def __init__(self, n_elements, channels=4):
        super().__init__()
        self.field = AtomFieldGNN(n_elements, channels=channels)

    @staticmethod
    def prepare(z, edge_index, batch=None):
        if batch is None:
            batch = torch.zeros_like(z)
        counts = torch.bincount(batch)
        b, n = len(counts), int(counts.max())
        order = torch.argsort(batch, stable=True)
        local = torch.empty_like(z)
        local[order] = torch.arange(len(z), device=z.device) - (counts.cumsum(0)-counts)[batch[order]]
        i, j = edge_index
        if (batch[i] != batch[j]).any() or (i == j).any():
            raise ValueError("Expected loop-free edges within each molecule")
        edges = torch.zeros((b,n,n), dtype=torch.bool, device=z.device)
        edges[batch[i], local[i], local[j]] = True
        mask = torch.arange(n, device=z.device)[None,:] < counts[:,None]
        return dict(batch=batch, local=local, counts=counts, mask=mask, edges=edges)

    def forward(self, z, pos, edge_index, batch=None):
        plan = edge_index if isinstance(edge_index, dict) else self.prepare(z, edge_index, batch)
        b, n = plan["mask"].shape
        ids, local = plan["batch"], plan["local"]
        kinds = z.new_zeros((b,n))
        kinds[ids,local] = z
        coords = pos.new_zeros((b,n,3))
        coords[ids,local] = pos
        coords = coords - coords.sum(1,keepdim=True) / plan["counts"].clamp_min(1)[:,None,None]
        coords = coords * plan["mask"][..., None]
        own = torch.diag_embed(plan["mask"]).to(pos.dtype)
        nbr = cutoff_weight(coords[:, :, None] - coords[:, None], self.field.cutoff) * plan["edges"]
        l1, l2 = self.field.layers
        amp, centers, var, dist, residual = first_layer_basis(
            l1, self.field.embedding(kinds).unsqueeze(-2), pos.new_tensor([self.field.sigma**2]), coords, own, nbr)
        msg = l2.self_mix(amp) + l2.neighbor_mix((nbr @ amp.flatten(2)).reshape_as(amp))
        t = (2*l2.log_tau).exp()
        scale = (var/(var + t)).pow(1.5) * (-dist/(2*(var+t))).exp()
        h = residual + (msg * scale[...,None]).sum(-2) + l2.gamma * pair_readout(centers,var,msg,coords,t)
        # Unit-integral isotropic convolution preserves the traceless second
        # moment exactly. The residual and linear terms reuse the same basis.
        rel = centers[:,None] - coords[:,:,None]
        dyad = traceless(rel[..., :, None] * rel[..., None, :])
        mass = (2*math.pi*var).pow(1.5)
        tensor = torch.einsum("bnkc,bnkij->bncij", (amp+msg)*mass[:,None], dyad)
        tensor = tensor + l2.gamma[:,None,None] * square_moment(centers,var,msg,coords)
        return h[ids,local], tensor[ids,local]
