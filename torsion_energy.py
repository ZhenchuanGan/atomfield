"""Two-layer energies with optional exact spherical projection of the layer-1 field.

For shell_average the layer-2 square contraction reduces to a smooth 1-D
Gauss-Legendre integral over direction cosine. No laboratory axes are used.
"""
from functools import lru_cache

import numpy as np
import torch

from atom_field import cutoff_weight
from width_energy import pair_readout


@lru_cache(maxsize=64)
def _nodes(order, dtype, device):
    x,w = np.polynomial.legendre.leggauss(order)
    return (torch.tensor(x, dtype=dtype, device=device),
            torch.tensor(w/2, dtype=dtype, device=device))


def _log_sinhc(x2):
    """log(sinh(x)/x) from x², including the even expansion at zero."""
    floor = 1e-4
    x = x2.clamp_min(floor).sqrt()
    large = x + torch.log(-torch.expm1(-2*x)) - torch.log(2*x)
    small = x2.clamp_max(floor)
    return torch.where(x2 < floor, small*(1/6-small/180), large)


def _log_i0(x2):
    floor=1e-4
    x=x2.clamp_min(floor).sqrt()
    small=x2.clamp_max(floor)
    return torch.where(x2<floor,small*(.25-small/64), x+torch.special.i0e(x).log())


def _initial_layer(model,z,pos,edge_mask):
    f=model.field
    if len(f.layers)!=2 or f.width_mode!="fixed" or f.interlayer!="full":
        raise ValueError("expected two full layers with shared fixed initial width")
    l=f.layers[0]
    b,n=z.shape
    eye=torch.eye(n,device=z.device,dtype=pos.dtype)
    e=f.embedding(z)
    weight=cutoff_weight(pos[:,:,None]-pos[:,None,:],f.cutoff)*(1-eye)
    if edge_mask is not None:
        weight=weight*edge_mask
    msg=eye[...,None]*l.self_mix(e)[:,None]+weight[...,None]*l.neighbor_mix(e)[:,None]
    t=(2*l.log_tau).exp()
    v=e.new_tensor(f.sigma**2)
    p,q=torch.triu_indices(n,n,device=z.device)
    x=(pos[:,p]+pos[:,q])/2
    mult=1+(p!=q).to(pos.dtype)
    ov=(-((pos[:,p]-pos[:,q]).square().sum(-1))/(4*v)).exp()*mult
    square=msg[:,:,p]*msg[:,:,q]*(l.gamma*(v/(v+2*t)).pow(1.5))*ov[:,None,:,None]
    # Represent own residual on same global source basis as smoothed messages.
    a=torch.cat((eye[...,None]*e[:,None],msg*(v/(v+t)).pow(1.5),square),dim=2)
    centers=torch.cat((pos,pos,x),dim=1)
    vs=torch.cat((v.expand(n),(v+t).expand(n),(v/2+t).expand(len(p))))
    d2=(pos[:,:,None]-centers[:,None]).square().sum(-1)
    at0=((-d2/(2*vs)).exp()[...,None]*a).sum(2)
    return a,centers,vs,d2,at0,weight


def _analytic_layer2(layer, a, x, v, pos, weight):
    t=(2*layer.log_tau).exp()
    msg=layer.self_mix(a)+layer.neighbor_mix((weight@a.flatten(2)).reshape_as(a))
    d2=(pos[:,:,None]-x[:,None]).square().sum(-1)
    linear=(((v/(v+t)).pow(1.5)*(-d2/(2*(v+t))).exp())[...,None]*msg).sum(2)
    return linear+layer.gamma*pair_readout(x,v,msg,pos,t)


def _shell_layer2(layer,a,v,r2,pos,weight,order):
    # Collapse the residual group to its sole nonzero entry per source atom.
    b,n,k,c=a.shape
    ids=torch.arange(n,device=pos.device)
    a=torch.cat((a[:,ids,ids][:,:,None],a[:,:,n:]),dim=2)
    r2=torch.cat((torch.zeros_like(r2[:,:,:1]),r2[:,:,n:]),dim=2)
    v=torch.cat((v[:1],v[n:]))
    k=len(v)
    t=(2*layer.log_tau).exp()
    eye=torch.eye(n,device=pos.device,dtype=pos.dtype)
    msg=(eye[...,None,None]*layer.self_mix(a)[:,None]+
         weight[...,None,None]*layer.neighbor_mix(a)[:,None]).flatten(2,3)
    v=v.repeat(n)
    rad2=r2.flatten(1)
    displacement=pos[:,None]-pos[:,:,None] # source minus query
    d2=displacement.square().sum(-1).repeat_interleave(k,dim=2)
    var=v+t
    linfac=(v/var).pow(1.5)*(-(d2+rad2[:,None])/(2*var)+
                              _log_sinhc(d2*rad2[:,None]/var.square())).exp()
    lin=(linfac[...,None]*msg).sum(2)

    # Average exp(b·u+c·w+h u·w) for independent uniform unit vectors u,w.
    # Integrate u analytically (sinhc). Choose polar axis parallel to b and
    # integrate the azimuth of w analytically (I0). The remaining variable is
    # x = cos(theta) in [-1,1], with uniform probability density 1/2.
    p,q=torch.triu_indices(n*k,n*k,device=pos.device)
    j,m=p//k,q//k
    vp,vq=v[p],v[q]
    l2=rad2[:,None,p]; m2=rad2[:,None,q]
    D=vp*vq+t*(vp+vq)
    # Only n² source-displacement dot-products are needed.
    dot=(displacement@displacement.transpose(-1,-2))[:,:,j,m]
    pp,qq=d2[:,:,p],d2[:,:,q]
    base=-((pp+l2)*(vq+t)+(qq+m2)*(vp+t)-2*t*dot)/(2*D)
    j2=((vq+t).square()*pp+t.square()*qq-2*t*(vq+t)*dot)/D.square()
    m_norm2=(t.square()*pp+(vp+t).square()*qq-2*t*(vp+t)*dot)/D.square()
    jm=(-(vq+t)*t*pp-t*(vp+t)*qq+((vq+t)*(vp+t)+t.square())*dot)/D.square()
    # sqrt is regularized only for zero-radius bases and zero-length polar
    # axes. All such terms have exact analytic marginal limits below.
    eps=1e-24
    B=(l2*j2).clamp_min(eps).sqrt()
    C2=(m2*m_norm2).clamp_min(0)
    H=t*(l2*m2).clamp_min(eps).sqrt()/D
    Cpar=(l2*m2).clamp_min(eps).sqrt()*jm/B
    Cperp2=(C2-Cpar.square()).clamp_min(0)
    x,w=_nodes(order,pos.dtype,pos.device)
    y=(B.square()+H.square())[...,None]+2*(B*H)[...,None]*x
    logval=base[...,None]+Cpar[...,None]*x+_log_sinhc(y)+_log_i0(Cperp2[...,None]*(1-x.square()))
    wavg=(logval.exp()*w).sum(-1)
    # B=0: integral factors since w determines a common orientation for the
    # u-average; holds for either zero shell radius or both displacements zero.
    zeroB=(l2*j2<=eps)
    alt=(base+_log_sinhc(C2)+_log_sinhc(t.square()*l2*m2/D.square())).exp()
    wavg=torch.where(zeroB,alt,wavg)
    pair=(1+(p!=q).to(pos.dtype))*(vp*vq/D).pow(1.5)*wavg
    sq=(pair[...,None]*msg[:,:,p]*msg[:,:,q]).sum(2)
    return lin+layer.gamma*sq


def torsion_center_channels(model,z,pos,mode,*,order=12,edge_mask=None):
    """Return the final per-atom field values at the atom centers, [B,N,C]."""
    if z.ndim==1:
        z=z.expand(len(pos),-1)
    a,x,v,r2,at0,w=_initial_layer(model,z,pos,edge_mask)
    layer=model.field.layers[1]
    if mode=="shell_average":
        m=_shell_layer2(layer,a,v,r2,pos,w,order)
    elif mode=="full":
        m=_analytic_layer2(layer,a,x,v,pos,w)
    elif mode=="center":
        n=z.shape[1]
        eye=torch.eye(n,dtype=pos.dtype,device=pos.device)
        centered=eye[...,None]*at0[:,None]
        m=_analytic_layer2(layer,centered,pos,pos.new_full((n,),model.field.sigma**2),pos,w)
    else:
        raise ValueError(mode)
    return at0+m


def torsion_energy(model,z,pos,mode,*,order=12,edge_mask=None):
    """Total energies [B] from z[N] or z[B,N], pos[B,N,3] in Å."""
    centers=torsion_center_channels(model,z,pos,mode,order=order,edge_mask=edge_mask)
    return (model.readout(centers)+model.element_bias(z)).sum((1,2))
