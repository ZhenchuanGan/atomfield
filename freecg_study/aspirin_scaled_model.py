"""Batched, differentiable two-layer AtomField for a fixed-composition trajectory."""
import torch
from torch import nn

from atom_field import AtomFieldGNN
from torsion_energy import _initial_layer


def _group_square(centers, distance, amplitudes, variances, propagation, atoms):
    """Evaluate the convolved square at all atoms for every propagation width.

    The first-layer residual, smoothed linear terms and smoothed products each
    have one shared variance. For fixed group variances vp, vq, the pair
    exponent separates into two distances to the query and a third distance
    between Gaussian centers. The last kernel is identical at all query atoms.
    """
    groups = (slice(0, atoms), slice(atoms, 2*atoms), slice(2*atoms, centers.shape[1]))
    result = None
    for i, p in enumerate(groups):
        vp = variances[p.start]
        for j in range(i, len(groups)):
            q = groups[j]
            vq = variances[q.start]
            denom = vp*vq + propagation*(vp+vq)
            inv = -.5/denom
            separation = (centers[:, p, None] - centers[:, None, q]).square().sum(-1)
            kernel = (separation[:,None] * (propagation*inv)[None,:,None,None]).exp()
            wp = (distance[:,None,:,p] * (vq*inv)[None,:,None,None]).exp()
            left = wp[...,None]*amplitudes[:,None,:,p]
            if i == j:
                right = left
            else:
                wq = (distance[:,None,:,q] * (vp*inv)[None,:,None,None]).exp()
                right = wq[...,None]*amplitudes[:,None,:,q]
            contracted = torch.einsum("bspq,bsnqc->bsnpc", kernel, right)
            scale = (vp*vq/denom).pow(1.5)
            if i != j:
                scale = 2*scale
            contribution = (left*contracted).sum(-2)*scale[None,:,None,None]
            result = contribution if result is None else result+contribution
    return result


class ScaledAtomField(nn.Module):
    """Molecular energies for coordinates [B,N,3] and local element IDs [N] or [B,N]."""
    def __init__(self, types, channels, cutoff):
        super().__init__()
        self.field = AtomFieldGNN(types, channels, cutoff=cutoff)
        self.register_buffer("pairs", torch.triu_indices(channels,channels), persistent=False)
        self.register_buffer("feature_mean", torch.zeros(types,4,channels))
        self.register_buffer("feature_std", torch.ones(types,4,channels))
        nfeatures = 4*channels + self.pairs.shape[1] + channels**2
        self.coeff = nn.Parameter(torch.empty(types,nfeatures))
        nn.init.normal_(self.coeff, std=.2/nfeatures**.5)
        self.intercept = nn.Parameter(torch.zeros(()))

    def atomic_fields(self, z, pos):
        if z.ndim == 1:
            z = z.expand(len(pos),-1)
        a, centers, v, d2, _, weight = _initial_layer(self,z,pos,None)
        layer = self.field.layers[1]
        nbr = (weight @ a.flatten(2)).reshape_as(a)
        msg = layer.self_mix(a) + layer.neighbor_mix(nbr)
        probes = pos.new_tensor((0., .25**2, .50**2, .85**2))
        prop = (2*layer.log_tau).exp() + probes
        # Four evaluations, in order: center, then the three Gaussian probes.
        def evaluate_linear(amp, increment):
            expanded = v[None,:] + increment[:,None]
            kernel = ((v/expanded).pow(1.5)[None,:,None,:]
                      * (-.5*d2[:,None]/expanded[None,:,None,:]).exp())
            return torch.einsum("bsnk,bnkc->bsnc",kernel,amp)
        smooth = evaluate_linear(a, probes) + evaluate_linear(msg, prop)
        square = _group_square(centers, d2, msg, v, prop, pos.shape[1])
        return smooth + square*layer.gamma

    def _readout_inputs(self,z,pos):
        values = self.atomic_fields(z,pos)
        h = values[:,0]
        return torch.cat((h[:,None],values[:,1:]-h[:,None]),dim=1).transpose(1,2)

    @torch.no_grad()
    def calibrate(self, z, positions, batch_size=4):
        """Use only training positions to fix per-element readout means and scales."""
        if z.ndim != 1 or not len(positions) or batch_size < 1:
            raise ValueError("Expected fixed-composition element IDs, training coordinates and positive batch size")
        device = self.coeff.device
        z = z.to(device)
        total = torch.zeros_like(self.feature_mean, dtype=torch.float64)
        squares = torch.zeros_like(total)
        for batch in positions.split(batch_size):
            raw = self._readout_inputs(z,batch.to(self.coeff)).double()
            total.index_add_(0,z,raw.sum(0))
            squares.index_add_(0,z,raw.square().sum(0))
        count = torch.bincount(z,minlength=len(total))[:,None,None]*len(positions)
        if (count == 0).any():
            raise ValueError("Calibration requires an example of every element")
        mean = total/count
        std = (squares/count-mean.square()).clamp_min(0).sqrt()
        floor = .02*std.square().mean(-1,keepdim=True).sqrt()
        self.feature_mean.copy_(mean)
        self.feature_std.copy_(torch.maximum(std, floor).clamp_min(1e-7))

    def atomic_features(self,z,pos):
        raw = self._readout_inputs(z,pos)
        h, fine, middle, coarse = ((raw-self.feature_mean[z])/self.feature_std[z]).unbind(-2)
        p,q = self.pairs
        mixed = (h.unsqueeze(-1)*middle.unsqueeze(-2)).flatten(-2)
        return torch.cat((h, h[...,p]*h[...,q], fine, middle, coarse, mixed),-1)

    def forward(self,z,pos):
        features = self.atomic_features(z,pos)
        return (features*self.coeff[z]).sum((-1,-2))+self.intercept
