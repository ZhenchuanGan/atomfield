"""Dense FP64 Gaussian-pair values and cached frozen-field coordinate pullbacks."""
import torch


class _FrozenPair(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, v, a, t, owners, offsets):
        if v.requires_grad or t.requires_grad or x.dtype != torch.float64:
            raise ValueError("The cached FP64 pair requires frozen propagation widths")
        values, dx, da = [], [], []
        need_grads = ctx.needs_input_grad[0] or ctx.needs_input_grad[2]
        for lo, hi in zip(offsets, offsets[1:]):
            xp, vp, amp = x[lo:hi], v[lo:hi], a[lo:hi]
            r2 = xp.square().sum(1)
            vv = vp[:, None] * vp
            denom = vv + t * (vp[:, None] + vp)
            separation = (xp[:, None, :] - xp).square().sum(2)
            numerator = r2[:, None] * vp + vp[:, None] * r2 + t * separation
            kernel = (vv / denom).pow(1.5) * (-0.5 * numerator / denom).exp()
            ka = kernel @ amp
            values.append((amp * ka).sum(0))
            if need_grads:
                da.append(2 * ka)
                kd = kernel / denom
                weighted = kd @ ((vp+t)[:, None] * amp)
                xa = (xp[:, None, :] * amp[:, :, None]).flatten(1)
                neighbor = (kd @ xa).reshape(-1, amp.shape[1], 3)
                dx.append(-2 * amp[:, :, None] * (xp[:, None, :] * weighted[:, :, None] - t * neighbor))
        if need_grads:
            ctx.save_for_backward(owners, torch.cat(dx), torch.cat(da))
        return torch.stack(values)

    @staticmethod
    def backward(ctx, grad):
        owners, dx, da = ctx.saved_tensors
        g = grad.index_select(0, owners)
        return (g[:, :, None] * dx).sum(1), None, g * da, None, None, None


def frozen_coordinate_pairs(x, v, a, t, plan, n):
    """Differentiate frozen energy features once in coordinates and wrt readout coefficients."""
    return _FrozenPair.apply(x, v, a, t, plan["second_owner"], plan["offsets"])
