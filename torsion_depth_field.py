"""Bounded Gaussian expansions for a depth study on a fixed bond graph."""
import torch
from torch import nn

from atom_field import AtomFieldLayer, cutoff_weight


def overlaps(centers, variance, probes, probe_variance):
    """Each row is the average of a peak-one Gaussian under a normal probe."""
    total = variance[:,None] + probe_variance[None,:]
    separation = centers.unsqueeze(-2)-probes.unsqueeze(-3)
    return (variance[:,None]/total).pow(1.5)*(-separation.square().sum(-1)/(2*total)).exp()


def overlaps_matmul(centers, variance, probes, probe_variance):
    """Gaussian overlaps without materializing three coordinates per pair."""
    total = variance[:,None] + probe_variance[None,:]
    origin = probes[...,:1,:]
    x,y = centers-origin,probes-origin
    d2 = x.square().sum(-1,keepdim=True) + y.square().sum(-1).unsqueeze(-2) - 2*(x @ y.transpose(-1,-2))
    return (variance[:,None]/total).pow(1.5)*(-d2/(2*total)).exp()


class ProjectedField(nn.Module):
    def __init__(self, depth, spherical, neighbors, *, share_layers=False, share_after_first=False,
                 basis_neighbors=None):
        super().__init__()
        self.spherical = spherical
        self.embedding = nn.Embedding(2,4)
        nn.init.normal_(self.embedding.weight, std=.5)
        self.depth = depth
        if share_layers and share_after_first:
            raise ValueError("Choose one form of layer sharing")
        n_layers = 1 if share_layers else min(depth, 2) if share_after_first else depth
        self.layers = nn.ModuleList(AtomFieldLayer(4,tau=.5,gamma=.1,max_terms=20_000)
                                    for _ in range(n_layers))
        self.head = nn.Parameter(torch.empty(2,4))
        nn.init.xavier_uniform_(self.head)
        self.register_buffer("neighbors", torch.as_tensor(neighbors))
        self.register_buffer("basis_neighbors",None if basis_neighbors is None else torch.as_tensor(basis_neighbors),
                             persistent=False)

    def basis(self, pos):
        if self.spherical:
            widths = pos.new_tensor([.28,.43,.65,.95,1.35,1.9,2.7])
            return pos[:,:,None].expand(-1,-1,len(widths),-1), widths.square()
        # Supports use the owner, bonded neighbors and owner-neighbor midpoints.
        neighbors = self.neighbors if self.basis_neighbors is None else self.basis_neighbors
        near = pos[:,neighbors[:,1:]]
        own = pos[:,:,None]
        locations = torch.cat((own,near,(own+near)/2),dim=2)
        widths = pos.new_tensor([.4,.72,1.24])
        centers = locations.repeat_interleave(len(widths),dim=2)
        return centers, widths.square().repeat(locations.shape[2])

    def forward(self, pos, z, edges):
        features = self.probe_channels(pos, z, pos.new_zeros(1))
        return (features.squeeze(-2)*self.head[z]).sum((1,2))

    def probe_channels(self, pos, z, probe_variance):
        """Return [batch, atom, probe, channel] averages of the final spatial field."""
        centers = pos[:,:,None]
        variance = pos.new_tensor([.36])
        amp = self.embedding(z)[None,:,None].expand(len(pos),-1,-1,-1)
        nbr = self.neighbors
        displacement = pos[:,nbr[:,1:]]-pos[:,:,None]
        weight = cutoff_weight(displacement,3.)*(nbr[:,1:]!=nbr[:,:1])
        basis,var = self.basis(pos)
        overlap = overlaps if self.basis_neighbors is None else overlaps_matmul
        # Diagonal regularization stabilizes the deliberately repeated padding bases.
        gram = overlaps(basis,var,basis,var).transpose(-1,-2)
        gram = gram + 1.e-5*torch.eye(len(var),dtype=pos.dtype,device=pos.device)
        for i in range(self.depth):
            layer = self.layers[min(i, len(self.layers)-1)]
            last = i == self.depth-1
            n = centers.shape[-2]
            src = centers[:,nbr].flatten(2,3)
            vs = variance.repeat(nbr.shape[1])
            msg = torch.cat((layer.self_mix(amp)[:,:,None],
                             layer.neighbor_mix(amp[:,nbr[:,1:]])*weight[:,:,:,None,None]),dim=2).flatten(2,3)
            p,q = torch.triu_indices(len(vs),len(vs),device=pos.device)
            total = vs[p]+vs[q]
            variance_product = vs[p]*vs[q]/total
            delta = src[:,:,q]-src[:,:,p]
            center_product = src[:,:,p]+(vs[p]/total)[None,None,:,None]*delta
            factor = (1+(p!=q).to(pos))*(-delta.square().sum(-1)/(2*total)).exp()
            square = layer.gamma*msg[:,:,p]*msg[:,:,q]*factor[...,None]
            tau2 = (2*layer.log_tau).exp()
            probe = pos[:,:,None].expand(-1,-1,len(probe_variance),-1) if last else basis
            probe_var = probe_variance if last else var
            result = overlaps(centers,variance,probe,probe_var).transpose(-1,-2) @ amp
            for x,v,a in ((src,vs,msg),(center_product,variance_product,square)):
                smoothed = a*(v/(v+tau2)).pow(1.5)[...,None]
                result = result + overlap(x,v+tau2,probe,probe_var).transpose(-1,-2) @ smoothed
            if last:
                return result
            # Isotropic probes extract the orthogonal spherical projection up
            # to the finite radial basis and ridge. A center evaluation is exact
            # on the unprojected field produced by the last interaction.
            amp = torch.linalg.solve(gram,result)
            centers,variance = basis,var
