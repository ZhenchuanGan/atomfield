"""A direct two-real-component torsion message on the ethane covalent graph.

Atom order is C,H,H,H,C,H,H,H. All three scalar updates use atom-centered
Gaussian inputs and the second and third updates share their weights. Only the two
third-harmonic components on each side carry azimuth around the central bond.
"""
import torch
from torch import nn

from atom_field import AtomFieldLayer, cutoff_weight


def methyl_m3(pos):
    """Return [batch, 2 methyls, 2 real components] in one transverse gauge.

    For transverse C–H coordinates x,y (in angstrom), the two entries are
    mean_j c_j Re[(x_j+i*y_j)^3] and mean_j c_j Im[(x_j+i*y_j)^3].
    These are the plane-traceless part of the third displacement moment.
    An isotropic Gaussian at a displaced center has exactly this harmonic
    moment, up to its constant integral. No C–H azimuth is used as a frame.
    """
    methyl = pos.reshape(-1, 2, 4, 3)
    ch = methyl[:, :, 1:] - methyl[:, :, :1]
    axis = nn.functional.normalize(methyl[:, 1, 0] - methyl[:, 0, 0], dim=-1)
    # Pick a numerically independent auxiliary axis. Changing this choice
    # rotates/reflects both component pairs in the same way, leaving the
    # contracted energy and its derivatives invariant even at chart changes.
    chart = axis.detach().abs().argmin(dim=-1)
    auxiliary = torch.eye(3, device=pos.device, dtype=pos.dtype)[chart]
    first = nn.functional.normalize(torch.linalg.cross(axis, auxiliary), dim=-1)
    second = torch.linalg.cross(axis, first)
    x = (ch * first[:, None, None]).sum(-1)
    y = (ch * second[:, None, None]).sum(-1)
    xx, yy = x.square(), y.square()
    real = x * (xx - 3 * yy)
    imag = y * (3 * xx - yy)
    envelope = cutoff_weight(ch, 3.)
    return (torch.stack((real, imag), dim=-1) * envelope[..., None]).mean(dim=2)


class DirectM3(nn.Module):
    """Three A/B/B radial scalar-field updates plus one central m=3 exchange.

    The scalar bridge reconstructs one atom-centered variance-0.36 Gaussian
    after each interaction. This retains local bond geometry in the center
    values while removing the azimuthal orientation of each upstream field.
    The constructor initializes the embedding and A/B blocks in exactly the
    same order as ProjectedField. There are 82 shared-shape scalar parameters
    and four additional coefficients for the third-moment contraction.
    """
    def __init__(self, *, use_m3=True):
        super().__init__()
        self.embedding = nn.Embedding(2, 4)
        nn.init.normal_(self.embedding.weight, std=.5)
        self.layers = nn.ModuleList(AtomFieldLayer(4, tau=.5, gamma=.1, max_terms=20_000)
                                    for _ in range(2))
        self.use_m3 = use_m3
        self.m3_weight = nn.Parameter(torch.tensor([.5, -.5, .5, -.5]), requires_grad=use_m3)
        neighbors = [[0,1,2,3,4], [1,0,1,1,1], [2,0,2,2,2], [3,0,3,3,3],
                     [4,0,5,6,7], [5,4,5,5,5], [6,4,6,6,6], [7,4,7,7,7]]
        self.register_buffer("neighbors", torch.tensor(neighbors))
        self.register_buffer("carbon_mask", torch.tensor([1.,0.,0.,0.,1.,0.,0.,0.]))

    def scalar_update(self, layer, h, weight, geometry):
        norm2, sep2, midpoint2 = geometry
        neighbor = layer.neighbor_mix(h[:, self.neighbors[:, 1:]]) * weight[..., None]
        amplitude = torch.cat((layer.self_mix(h).unsqueeze(2), neighbor), dim=2)
        # For equal input variance s the product variance is s/2 and the
        # product center is the arithmetic midpoint. Integrate both terms
        # against the unit-mass smoothing Gaussian, evaluated at the receiver.
        s = .6**2
        t = (2 * layer.log_tau).exp()
        linear = (s / (s+t)).pow(1.5) * (-norm2 / (2*(s+t))).exp()
        quadratic = ((s / (s+2*t)).pow(1.5)
                     * (-sep2 / (4*s) - midpoint2 / (s+2*t)).exp())
        return h + (linear[..., None]*amplitude).sum(2) + layer.gamma * (
            amplitude * (quadratic @ amplitude)).sum(2)

    def probe_channels(self, pos, z, probe_variance):
        """Four invariant center values per atom, shaped [batch, atom, 1, 4].

        The scalar model defines center values only. The shared quadratic-head
        extraction passes a singleton zero variance; off-center field probes
        are outside the model's representation.
        """
        if probe_variance.shape != (1,):
            raise ValueError("DirectM3 only supplies one center probe")
        torch._assert_async(probe_variance[0] == 0, "DirectM3 requires a zero-variance center probe")
        if pos.shape[1:] != (8,3):
            raise ValueError("Expected batched ethane coordinates [batch,8,3]")
        d = pos[:, self.neighbors] - pos[:, :, None]
        weight = cutoff_weight(d[:, :, 1:], 3.) * (self.neighbors[:, 1:] != self.neighbors[:, :1])
        displacement_sum = d.unsqueeze(-2) + d.unsqueeze(-3)
        displacement_diff = d.unsqueeze(-2) - d.unsqueeze(-3)
        geometry = (d.square().sum(-1), displacement_diff.square().sum(-1),
                    displacement_sum.square().sum(-1) * .25)
        h = self.embedding(z).unsqueeze(0).expand(pos.shape[0], -1, -1)
        a,b = self.layers
        h = self.scalar_update(a, h, weight, geometry)
        h = self.scalar_update(b, h, weight, geometry)
        if self.use_m3:
            moments = methyl_m3(pos)
            overlap = (moments[:,0] * moments[:,1]).sum(-1) * cutoff_weight(pos[:,4]-pos[:,0], 3.)
            h = h + overlap[:,None,None] * self.carbon_mask[None,:,None] * self.m3_weight
        return self.scalar_update(b, h, weight, geometry).unsqueeze(2)
