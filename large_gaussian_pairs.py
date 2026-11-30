"""Stream the exact Gaussian-pair sum and its first and second derivatives on CUDA.

Multiplying each Gaussian by the square root of the smoothing kernel reduces
the integral to an overlap kernel on centers y and variances b. This change
of variables is differentiated by PyTorch. Triton operates on each atom's
packed list, reducing over partner terms without storing a pair matrix.
"""
import torch
from torch.autograd.function import once_differentiable
import triton
import triton.language as tl


@triton.jit
def _rows(Y, B, A, OFF, G, TY, TB, TA, OY, OB, OA, JVP,
          MODE: tl.constexpr, BP: tl.constexpr, BQ: tl.constexpr):
    # MODE 0 evaluates the row contribution to sum_pq A_p A_q k_pq.
    # MODE 1 differentiates its contraction with the four readout adjoints G.
    # MODE 2 differentiates that gradient along the (TY, TB, TA) direction.
    # Both positions in each ordered pair contribute equally to the row
    # gradients by symmetry. This gives the factor of two in modes 1 and 2.
    group = tl.program_id(1)
    start = tl.load(OFF + group)
    count = tl.load(OFF + group + 1) - start
    p = tl.program_id(0) * BP + tl.arange(0, BP)
    if tl.program_id(0) * BP >= count:
        return
    ip = start + p
    xp = tl.load(Y + 3*ip, p < count, 0.)
    yp = tl.load(Y + 3*ip+1, p < count, 0.)
    zp = tl.load(Y + 3*ip+2, p < count, 0.)
    bp = tl.load(B+ip, p < count, 1.)
    if MODE == 2:
        txp = tl.load(TY + 3*ip, p < count, 0.)
        typ = tl.load(TY + 3*ip+1, p < count, 0.)
        tzp = tl.load(TY + 3*ip+2, p < count, 0.)
        tbp = tl.load(TB+ip, p < count, 0.)
    # Each program owns its rows; partial sums need no atomic writes.
    sx = tl.full((BP,), 0, tl.float32)
    sy = tl.full((BP,), 0, tl.float32)
    sz = tl.full((BP,), 0, tl.float32)
    sb = tl.full((BP,), 0, tl.float32)
    channels = tl.arange(0, 4)
    sa = tl.full((BP,4), 0, tl.float32)
    sj = tl.full((BP,4), 0, tl.float32)
    for qstart in range(0, count, BQ):
        q = qstart + tl.arange(0, BQ)
        iq = start+q
        rx = xp[:,None] - tl.load(Y + 3*iq, q < count, 0.)[None,:]
        ry = yp[:,None] - tl.load(Y + 3*iq+1, q < count, 0.)[None,:]
        rz = zp[:,None] - tl.load(Y + 3*iq+2, q < count, 0.)[None,:]
        inv = 1. / (bp[:,None] + tl.load(B+iq, q < count, 1.)[None,:])
        r2 = rx*rx + ry*ry + rz*rz
        kernel = tl.where(q[None,:] < count, inv * tl.sqrt(inv) * tl.exp(-.5*r2*inv), 0.)
        omega = tl.full((BP,BQ), 0, tl.float32)
        if MODE != 0:
            v_slope = (-1.5 + .5*r2*inv)*inv
        if MODE == 2:
            trx = txp[:,None] - tl.load(TY+3*iq, q < count, 0.)[None,:]
            try_ = typ[:,None] - tl.load(TY+3*iq+1, q < count, 0.)[None,:]
            trz = tzp[:,None] - tl.load(TY+3*iq+2, q < count, 0.)[None,:]
            dot = rx*trx + ry*try_ + rz*trz
            dv = tbp[:,None] + tl.load(TB+iq, q < count, 0.)[None,:]
            log_dot = -dot*inv + v_slope*dv
            dv_slope = (dot+(1.5-r2*inv)*dv)*inv*inv
            omega_dot = tl.full((BP,BQ), 0, tl.float32)
        for c in tl.static_range(4):
            ap = tl.load(A+4*ip+c, p < count, 0.)
            aq = tl.load(A+4*iq+c, q < count, 0.)
            if MODE == 0:
                channel_row = ap*tl.sum(kernel*aq[None,:],1)
            else:
                g = tl.load(G+4*group+c)
                omega += g*ap[:,None]*aq[None,:]
                if MODE == 1:
                    channel_row = 2*g*tl.sum(kernel*aq[None,:],1)
                else:
                    tap = tl.load(TA+4*ip+c, p < count, 0.)
                    taq = tl.load(TA+4*iq+c, q < count, 0.)
                    amp_dot = tap[:,None]*aq[None,:] + ap[:,None]*taq[None,:]
                    omega_dot += g*amp_dot
                    channel_row = 2*g*tl.sum(kernel*(taq[None,:]+log_dot*aq[None,:]),1)
                    dy = tl.sum(kernel*(amp_dot + ap[:,None]*aq[None,:]*log_dot),1)
                    sj += tl.where(channels[None,:] == c, dy[:,None], 0.)
            sa += tl.where(channels[None,:] == c, channel_row[:,None], 0.)
        if MODE == 1:
            w = 2.*kernel*omega
            sx -= tl.sum(w*inv*rx,1)
            sy -= tl.sum(w*inv*ry,1)
            sz -= tl.sum(w*inv*rz,1)
            sb += tl.sum(w*v_slope,1)
        if MODE == 2:
            w = 2.*kernel*omega
            dw = 2.*kernel*(omega_dot + omega*log_dot)
            scale = (w*dv*inv-dw)*inv
            sx += tl.sum(scale*rx-w*inv*trx,1)
            sy += tl.sum(scale*ry-w*inv*try_,1)
            sz += tl.sum(scale*rz-w*inv*trz,1)
            sb += tl.sum(dw*v_slope+w*dv_slope,1)
    tl.store(OA+ip[:,None]*4+channels[None,:], sa, p[:,None]<count)
    if MODE != 0:
        tl.store(OY+3*ip, sx, p<count)
        tl.store(OY+3*ip+1, sy, p<count)
        tl.store(OY+3*ip+2, sz, p<count)
        tl.store(OB+ip, sb, p<count)
    if MODE == 2:
        tl.store(JVP+ip[:,None]*4+channels[None,:], sj, p[:,None]<count)


def _reduce_rows(rows, offsets):
    return torch.segment_reduce(rows, "sum", offsets=offsets)


class _PairGrad(torch.autograd.Function):
    @staticmethod
    def forward(ctx, g, y, b, a, offsets, max_count):
        gy, gb, ga = torch.empty_like(y), torch.empty_like(b), torch.empty_like(a)
        grid = (triton.cdiv(max_count, 16), offsets.numel()-1)
        _rows[grid](y,b,a,offsets,g, y,b,a, gy,gb,ga,ga, 1,16,64)
        ctx.save_for_backward(g,y,b,a,offsets)
        ctx.grid = grid
        return gy,gb,ga

    @staticmethod
    @once_differentiable
    def backward(ctx, ty, tb, ta):
        g,y,b,a,offsets = ctx.saved_tensors
        hy,hb,ha = torch.empty_like(y),torch.empty_like(b),torch.empty_like(a)
        jvp = torch.empty_like(a)
        _rows[ctx.grid](y,b,a,offsets,g,ty.contiguous(),tb.contiguous(),ta.contiguous(),
                        hy,hb,ha,jvp, 2,16,64)
        return _reduce_rows(jvp,offsets),hy,hb,ha,None,None


class _PairSum(torch.autograd.Function):
    @staticmethod
    def forward(ctx, y, b, a, offsets, max_count):
        rows = torch.empty_like(a)
        grid = (triton.cdiv(max_count,16),offsets.numel()-1)
        _rows[grid](y,b,a,offsets,a, y,b,a, y,b,rows,rows, 0,16,64)
        ctx.save_for_backward(y,b,a,offsets)
        ctx.max_count = max_count
        return _reduce_rows(rows,offsets)

    @staticmethod
    def backward(ctx, grad):
        y,b,a,offsets = ctx.saved_tensors
        return (*_PairGrad.apply(grad.contiguous(),y,b,a,offsets,ctx.max_count),None,None)


def stream_pairs(x_local, variance, amplitudes, t, offsets, max_count):
    """Convolved square at each query; x_local is relative to its center.

    Absorb sqrt(K_t) into each Gaussian. The new variance is b=2tv/(2t+v)
    and the center is y=2t*x/(2t+v). With amplitudes rescaled as below, the
    integral is a sum of pair kernels D^(-3/2)*exp(-||y_p-y_q||²/(2D)),
    where D=b_p+b_q. Supports first derivatives and Hessian-vector products.
    """
    if not x_local.is_cuda or x_local.dtype != torch.float32 or amplitudes.shape[-1] % 4 != 0:
        raise ValueError("The streamed pair backend requires groups of four FP32 channels on CUDA.")
    den = 2*t + variance
    b = 2*t*variance/den
    y = (2*t/den)[:,None]*x_local
    scale = b.pow(1.5) * t.pow(-.75) * torch.exp(-.5*x_local.square().sum(-1)/den)
    a = amplitudes * scale[:,None]
    y, b, offsets = y.contiguous(), b.contiguous(), offsets.contiguous()
    if a.shape[-1] == 4:
        return _PairSum.apply(y, b, a.contiguous(), offsets, int(max_count))
    # The dense channel mixing is complete before this channelwise square.
    parts = [_PairSum.apply(y, b, part.contiguous(), offsets, int(max_count))
             for part in a.split(4, dim=-1)]
    return torch.cat(parts, dim=-1)
