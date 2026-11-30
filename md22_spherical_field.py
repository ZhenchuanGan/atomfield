"""Interlayer spherical projection of shared-width MD22 AtomField.

A displaced Gaussian, averaged over the sphere at each radius, has radial
profile exp(-(r²+R²)/2v) sinhc(rR/v). We sum those analytic profiles before
the ordinary second-layer operations. At the final normal convolution radius,
zonal profiles around each neighbor axis are expanded in Legendre polynomials.
The addition theorem averages the channelwise square over solid angle, and
generalized Gauss-Laguerre nodes integrate the Maxwell radial measure. These
finite-order quadratures and local degree-five radial interpolation only use
distances/dot products, so each numerical approximation remains isotropic.
"""
from functools import lru_cache
import math

import numpy as np
from scipy.special import roots_genlaguerre
import torch

from atom_field import cutoff_weight
from large_field_energy import LargeAtomField
from torsion_energy import _log_sinhc


@lru_cache(maxsize=64)
def quadrature(nr, na, device, dtype):
    lag_nodes, lag_weights = roots_genlaguerre(nr, .5)
    x, w = np.polynomial.legendre.leggauss(na)
    # a_l = integral of f(cos theta) P_l(cos theta) d(cos theta)/2.
    pl = np.polynomial.legendre.legvander(x, na-1)
    return tuple(torch.as_tensor(a, dtype=dtype, device=device) for a in
                 (np.sqrt(2*lag_nodes), lag_weights/math.gamma(1.5), x, pl*w[:,None]/2))


def _shell_kernel(r2, variance, grid):
    q = grid.square()
    r2 = r2[..., None]
    variance = variance[None, :, None]
    return (-(r2+q)/(2*variance) + _log_sinhc(r2*q/variance.square())).exp()


class _Profile(torch.autograd.Function):
    """Cache the kernel and its radial derivative for frozen-field force Jacobians."""
    @staticmethod
    def forward(ctx, amps, r2, variance, grid):
        with torch.enable_grad():
            expanded = r2[...,None].expand(-1,-1,len(grid)).detach().requires_grad_()
            v = variance[None,:,None]
            q = grid.square()
            kernel = (-(expanded+q)/(2*v) + _log_sinhc(expanded*q/v.square())).exp()
            dk = torch.autograd.grad(kernel.sum(),expanded)[0]
        ctx.save_for_backward(kernel.detach(),dk.detach(),amps)
        return kernel.detach().transpose(1,2) @ amps

    @staticmethod
    def backward(ctx, grad):
        kernel, dk, amps = ctx.saved_tensors
        return kernel @ grad, ((dk @ grad)*amps).sum(-1), None, None


def _interpolate(edge_profiles, values, step):
    """Fifth-degree interpolation on the uniform grid, including one-sided endpoints."""
    size = edge_profiles.shape[-2]
    q = values / step
    start = (q.floor().long()-2).clamp(0,size-6)
    u = q-start
    flat = edge_profiles.reshape(-1,size,edge_profiles.shape[-1])
    # Fused indexing can use one gather per interpolation node.
    groups = torch.arange(len(flat),device=q.device)[:,None,None]
    start = start.flatten(0,1)
    u = u.flatten(0,1)
    # Regular Lagrange basis on nodes 0..5.
    left = [torch.ones_like(u)]
    for k in range(5):
        left.append(left[-1]*(u-k))
    right = torch.ones_like(u)
    output = 0.
    for k in range(5,-1,-1):
        weight = left[k]*right*((-1)**(5-k)/(math.factorial(k)*math.factorial(5-k)))
        output = output + flat[groups,start+k] * weight[...,None]
        right = right*(u-k)
    return output.reshape(*values.shape,edge_profiles.shape[-1])


class _LocalReadout(torch.autograd.Function):
    """Rows are independent on detached edge displacements and gathered profiles."""
    @staticmethod
    def forward(ctx, d, profiles, mask, layer, op):
        with torch.enable_grad():
            dp = d.detach().requires_grad_()
            pp = profiles.detach().requires_grad_()
            h = op(dp,pp,mask,layer)
            gradients = [torch.autograd.grad(h[:,c].sum(),(dp,pp),retain_graph=c<h.shape[1]-1)
                         for c in range(h.shape[1])]
            gd, gp = zip(*gradients)
        ctx.save_for_backward(torch.stack(gd,dim=1),torch.stack(gp,dim=1))
        return h.detach()

    @staticmethod
    def backward(ctx, grad):
        gd,gp=ctx.saved_tensors
        return (grad[:,:,None,None]*gd).sum(1), (grad[:,:,None,None,None]*gp).sum(1), None,None,None


class SphericalAtomField(LargeAtomField):
    def __init__(self,n_elements,*,radial_order=12,angular_order=16,grid_step=.08):
        super().__init__(n_elements,"shared",readout="element")
        if radial_order < 1 or angular_order < 1 or grid_step <= 0:
            raise ValueError("Integration orders and radial grid spacing must be positive")
        self.nr,self.na,self.step=radial_order,angular_order,grid_step
        self.backend="spherical"
        self.cache_force_derivatives=True

    def prepare_topology(self,z,edge_index):
        n=len(z)
        rows=[[] for _ in range(n)]
        for i,j in edge_index.detach().cpu().numpy().T:
            if i!=j:
                rows[i].append(j)
        direct=[np.r_[i,np.unique(row)].astype(np.int64) for i,row in enumerate(rows)]
        width=max(map(len,direct))
        mask=np.arange(width)[None,:]<np.array([len(row) for row in direct])[:,None]
        source=np.broadcast_to(np.arange(n)[:,None],mask.shape).copy()
        for i,row in enumerate(direct):
            source[i,:len(row)]=row
        device=self.plan_device or z.device
        return dict(neighbors=torch.as_tensor(source,device=device),mask=torch.as_tensor(mask,device=device))

    def _profiles(self,z,d,nbr,mask,grid,cache):
        first=self.base.field.layers[0]
        v=self.base.field.sigma**2
        t1=(2*first.log_tau).exp().to(d)
        embed=self.base.field.embedding(z)
        dist2=d.square().sum(-1)
        weight=cutoff_weight(d,self.base.field.cutoff)*mask
        own=first.self_mix(embed).to(d)[:,None]
        others=weight[:,1:,None]*first.neighbor_mix(embed).to(d)[nbr[:,1:]]
        msg=torch.cat((own,others),dim=1)
        p,q=torch.triu_indices(nbr.shape[1],nbr.shape[1],device=d.device)
        overlap=(-((d[:,p]-d[:,q]).square().sum(-1))/(4*v)).exp()*(1+(p!=q).to(d))
        amp2=(v/(v+2*t1)).pow(1.5)*first.gamma.to(d)*msg[:,p]*msg[:,q]*overlap[...,None]
        amps=torch.cat((embed.to(d)[:,None],(v/(v+t1)).pow(1.5)*msg,amp2),dim=1)
        r2=torch.cat((torch.zeros_like(dist2[:,:1]),dist2,.25*(d[:,p]+d[:,q]).square().sum(-1)),dim=1)
        variance=torch.cat((d.new_tensor([v]),(v+t1).expand(nbr.shape[1]),(v/2+t1).expand(len(p))))
        if cache:
            return _Profile.apply(amps,r2,variance,grid)
        return _shell_kernel(r2,variance,grid).transpose(1,2) @ amps

    def _readout(self,d,prof,mask,layer):
        r,w,x,transform=quadrature(self.nr,self.na,d.device,d.dtype)
        radius=layer.log_tau.exp().to(d)*r
        d2=d.square().sum(-1)
        norm=d2.clamp_min(1e-20).sqrt()
        unit=d/norm[...,None]
        norm=torch.where(d2==0,torch.zeros_like(norm),norm)
        cos=unit @ unit.transpose(1,2)
        sample_r=(radius[:,None].square()+d2[...,None,None]-2*(norm[...,None,None]*radius[:,None])*x).clamp_min(1e-20).sqrt()
        vals=_interpolate(prof,sample_r,self.step)
        weights=(cutoff_weight(d,self.base.field.cutoff)*mask)[...,None,None,None]
        self_val=vals[:,:1] @ layer.self_mix.weight.to(d).T
        nbr_val=(vals[:,1:] @ layer.neighbor_mix.weight.to(d).T)*weights[:,1:]
        coeff=torch.einsum('ndrac,al->ndrcl',torch.cat((self_val,nbr_val),dim=1),transform)
        # Addition theorem: <P_l(a·u) P_k(b·u)> = delta_lk P_l(a·b)/(2l+1).
        pol=[torch.ones_like(cos)]
        if self.na>1:
            pol.append(cos)
        for l in range(2,self.na):
            pol.append(((2*l-1)*cos*pol[-1]-(l-1)*pol[-2])/l)
        gram=torch.stack([a*(2*l+1) for l,a in enumerate(pol)],dim=1)
        a=coeff.permute(0,4,1,2,3)
        sq=((gram @ a.flatten(3)).reshape_as(a)*a).sum((1,2))
        linear=coeff[...,0].sum(1)
        return prof[:,0,0]+(w[None,:,None]*(linear+layer.gamma.to(d)*sq)).sum(1)

    def atomic_channels(self,z,pos,plan):
        if isinstance(plan,torch.Tensor):
            plan=self.prepare_topology(z,plan)
        nbr,mask=plan["neighbors"].to(pos.device),plan["mask"].to(pos.device)
        d=(pos[nbr]-pos[:,None]).double()
        layer=self.base.field.layers[1]
        r=quadrature(self.nr,self.na,d.device,d.dtype)[0]
        end=self.base.field.cutoff+float(layer.log_tau.detach().exp())*float(r[-1])+2*self.step
        grid=torch.arange(0,end+self.step,self.step,device=d.device,dtype=d.dtype)
        cache=(self.cache_force_derivatives and torch.is_grad_enabled() and pos.requires_grad
               and not any(p.requires_grad for p in self.base.field.parameters()))
        profiles=self._profiles(z,d,nbr,mask,grid,cache)
        if cache:
            return _LocalReadout.apply(d,profiles[nbr],mask,layer,self._readout)
        return self._readout(d,profiles[nbr],mask,layer)
