"""Exact ordered Gaussian pair integral at atomic centers, with a fused FP32 gradient.

The kernel uses a block of rows of the ordered pair matrix and reduces all
columns inside a single block. This avoids saving quadratic weight matrices.
For forces and higher derivatives, width_energy uses the PyTorch reference.
"""
import torch
import triton
import triton.language as tl
from torch.autograd.function import once_differentiable


@triton.jit
def _pair_rows(X, V, A, R, T, G, OUT, DX, DV, DR, DT, N: tl.constexpr, M: tl.constexpr,
               P: tl.constexpr, Q: tl.constexpr, BACKWARD: tl.constexpr):
    ai = tl.program_id(1)
    b = ai // N
    p = tl.program_id(0) * P + tl.arange(0, P)
    q = tl.arange(0, Q)
    pp = b * M + p
    qq = b * M + q
    row = ai * M + p
    col = ai * M + q
    vp = tl.load(V + p, p < M, other=1.)
    vq = tl.load(V + q, q < M, other=1.)
    t = tl.load(T)
    # Center both Gaussian locations at the atomic query.
    px = tl.load(X + pp*3, p < M, other=0.) - tl.load(R + ai*3)
    py = tl.load(X + pp*3+1, p < M, other=0.) - tl.load(R + ai*3+1)
    pz = tl.load(X + pp*3+2, p < M, other=0.) - tl.load(R + ai*3+2)
    qx = tl.load(X + qq*3, q < M, other=0.) - tl.load(R + ai*3)
    qy = tl.load(X + qq*3+1, q < M, other=0.) - tl.load(R + ai*3+1)
    qz = tl.load(X + qq*3+2, q < M, other=0.) - tl.load(R + ai*3+2)
    rp = px*px+py*py+pz*pz
    rq = qx*qx+qy*qy+qz*qz
    dx = px[:,None] - qx[None,:]
    dy = py[:,None] - qy[None,:]
    dz = pz[:,None] - qz[None,:]
    sep = dx*dx+dy*dy+dz*dz
    prod = vp[:,None]*vq[None,:]
    D = prod + t*(vp[:,None]+vq[None,:])
    inv = 1./D
    ratio = prod*inv
    E = -.5*(rp[:,None]*vq[None,:] + rq[None,:]*vp[:,None] + t*sep)*inv
    W = ratio*tl.sqrt(ratio)*tl.exp(E)
    W = tl.where(q[None,:] < M, W, 0.)
    omega = tl.full((P,Q), 0., tl.float32)
    for c in tl.static_range(4):
        ap = tl.load(A + row*4+c, p<M, other=0.)
        aq = tl.load(A + col*4+c, q<M, other=0.)
        wa = tl.sum(W*aq[None,:],axis=1)
        if BACKWARD:
            g = tl.load(G+ai*4+c)
            tl.store(OUT+row*4+c, 2.*g*wa,p<M)
            omega += (g*ap)[:,None]*aq[None,:]
        else:
            tl.store(OUT+row*4+c, ap*wa,p<M)
    if BACKWARD:
        # Symmetry supplies the identical contribution from the q side.
        z = omega*W
        h = z*inv
        tl.store(DX+row*3, -2.*tl.sum(h*(vq[None,:]*px[:,None]+t*dx),axis=1),p<M)
        tl.store(DX+row*3+1,-2.*tl.sum(h*(vq[None,:]*py[:,None]+t*dy),axis=1),p<M)
        tl.store(DX+row*3+2,-2.*tl.sum(h*(vq[None,:]*pz[:,None]+t*dz),axis=1),p<M)
        f = 2.*tl.sum(h*vq[None,:],axis=1)
        tl.store(DR+row*3, f*px,p<M)
        tl.store(DR+row*3+1,f*py,p<M)
        tl.store(DR+row*3+2,f*pz,p<M)
        l = -1.5-E
        vgrad = 1.5/vp[:,None]+(l*(vq[None,:]+t)-.5*rq[None,:])*inv
        tl.store(DV+row,2.*tl.sum(z*vgrad,axis=1),p<M)
        tl.store(DT+row,tl.sum(h*(l*(vp[:,None]+vq[None,:])-.5*sep),axis=1),p<M)


class _WidthPairs(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, v, a, pos, t):
        b,n,m,c = a.shape
        assert c==4 and m<=1024
        out = torch.empty_like(a)
        grid = (triton.cdiv(m, 4), b*n)
        _pair_rows[grid](x,v,a,pos,t,t,out,t,t,t,t,n,m,4,triton.next_power_of_2(m),False)
        ctx.save_for_backward(x,v,a,pos,t)
        return out.sum(dim=2)

    @staticmethod
    @once_differentiable
    def backward(ctx, grad):
        x,v,a,pos,t = ctx.saved_tensors
        b,n,m,c = a.shape
        xa = a.new_empty((b,n,m,3))
        pa = torch.empty_like(xa)
        va = a.new_empty((b,n,m))
        ta = torch.empty_like(va)
        aa = torch.empty_like(a)
        _pair_rows[(triton.cdiv(m,4), b*n)](x,v,a,pos,t,grad.contiguous(),aa,xa,va,pa,ta,
                                             n,m,4,triton.next_power_of_2(m),True)
        return xa.sum(1),va.sum((0,1)),aa,pa.sum(2),ta.sum()


def width_pairs_cuda(centers, variances, amplitudes, positions, t):
    return _WidthPairs.apply(*(x.contiguous() for x in (centers,variances,amplitudes,positions,t)))
