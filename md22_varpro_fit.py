"""Exact, train-only per-element quadratic readout solve for one MD22 field iterate."""
from contextlib import contextmanager
from time import perf_counter

import numpy as np
from scipy.linalg import lstsq
import torch

from export_large_quadratic import set_head
from fit_large_quadratic import raw_parameters, train_matrix


class _CoordinatePair(torch.autograd.Function):
    """Reuse the four channel pullbacks of the streamed local pair sum for a coordinate Jacobian.

    A basis row in x and a belongs to one recipient atom. Channel c depends
    only on a[:, c]. The channel derivatives of the sum over recipients thus
    retain all local derivatives for an arbitrary set of readout weights.
    Widths have already been frozen for this coordinate-only calculation.
    """

    @staticmethod
    def forward(ctx, x, v, a, t, owners, offsets, max_count):
        from large_gaussian_pairs import stream_pairs

        if v.requires_grad or t.requires_grad:
            raise ValueError("Cache coordinate derivatives only with field widths frozen")
        with torch.enable_grad():
            xp = x.detach().requires_grad_()
            ap = a.detach().requires_grad_()
            value = stream_pairs(xp, v, ap, t, offsets, max_count)
            gx, ga = [], []
            for c in range(value.shape[1]):
                dx, da = torch.autograd.grad(value[:, c].sum(), (xp, ap), retain_graph=c+1<value.shape[1])
                gx.append(dx)
                ga.append(da[:, c])
        ctx.save_for_backward(owners, torch.stack(gx, dim=1), torch.stack(ga, dim=1))
        return value.detach()

    @staticmethod
    def backward(ctx, grad):
        owners, dx, da = ctx.saved_tensors
        g = grad.index_select(0, owners)
        return (g.unsqueeze(-1)*dx).sum(1), None, g*da, None, None, None, None


def _coordinate_pair(x, v, a, t, plan, n):
    return _CoordinatePair.apply(x, v, a, t, plan["second_owner"],
                                 plan["offset_tensor"], plan["max_count"])


@contextmanager
def _fixed_field(model, cache_pair_vjp):
    flags = [p.requires_grad for p in model.parameters()]
    previous = getattr(model, "backend", None)
    try:
        model.requires_grad_(False)
        if cache_pair_vjp and previous == "stream":
            model.backend = _coordinate_pair
        yield
    finally:
        if previous is not None:
            model.backend = previous
        for p, flag in zip(model.parameters(), flags):
            p.requires_grad_(flag)


def feature_columns(model, z, p, plan, center, chunk_size):
    """Molecular basis and its negative coordinate Jacobian with one FP64 feature pooling step."""
    h = model.atomic_channels(z, p, plan).double()-center[z]
    row = pool_quadratic_channels(h, z, model.quadratic_pairs, len(center))
    return row.detach(), coordinate_columns(row, p, chunk_size)


def pool_quadratic_channels(h, z, pairs, n):
    left, right = pairs
    linear = h.new_zeros((n,h.shape[1])).index_add(0,z,h)
    quad = h.new_zeros((n,len(left))).index_add(0,z,h[:,left]*h[:,right])
    return torch.cat((linear.flatten(),quad.flatten()))


def coordinate_columns(row, p, chunk_size):
    result = []
    if chunk_size == 1:
        for i, column in enumerate(row.unbind()):
            grad, = torch.autograd.grad(column,p,retain_graph=i+1<len(row))
            result.append(grad.unsqueeze(-1))
    else:
        eye = torch.eye(len(row),device=row.device,dtype=row.dtype)
        for start in range(0,len(row),chunk_size):
            stop = min(start+chunk_size,len(row))
            grad, = torch.autograd.grad(row, p, grad_outputs=eye[start:stop],
                                        is_grads_batched=True, retain_graph=stop<len(row))
            result.append(grad.movedim(0,-1))
    return -torch.cat(result,dim=-1)



def force_columns_by_coordinate(row, pos, chunk_size=7, *, retain_graph=False):
    """Compute -d(row)/d(pos) by differentiating a force with respect to readout coefficients.

    Each pullback spans coordinate components, which are few for small molecules with wide
    readouts. Use only with frozen field parameters. The resulting columns describe forces
    for the same linear feature row as coordinate_columns, up to floating point reductions.
    """
    coef = torch.zeros_like(row, requires_grad=True)
    grad_pos, = torch.autograd.grad(row, pos, coef, create_graph=True)
    eye = torch.eye(pos.numel(), dtype=pos.dtype, device=pos.device).reshape(-1, *pos.shape)
    columns = []
    for start in range(0, len(eye), chunk_size):
        stop = min(start + chunk_size, len(eye))
        block, = torch.autograd.grad(grad_pos, coef, grad_outputs=eye[start:stop], is_grads_batched=True,
                                    retain_graph=retain_graph or stop < len(eye))
        columns.append(block)
    return -torch.cat(columns).reshape(*pos.shape, len(row)).to(pos.dtype)

def solve_readout(model, z, positions, plans, train_ids, target_e, target_f,
                  energy_scale, force_scale, *, cache_pair_vjp=True, chunk_size=7):
    """Install the least-squares-optimal raw quadratic head at the current field.

    Inputs include the original molecular training energy mean already removed
    from target_e. Only rows designated by train_ids are used in this function.
    Target arrays are NumPy arrays, geometry tensors reside on the model device.
    Any trainable parameter flags and ordinary pair derivative backend are
    restored before returning; outer force-loss gradients use the full model.
    """
    ids = np.asarray(train_ids, dtype=np.int64)
    if not len(ids) or len(np.unique(ids)) != len(ids) or chunk_size < 1:
        raise ValueError("Expected nonempty unique training frames and a positive Jacobian chunk size")
    device = z.device
    counts_t = torch.bincount(z)
    channels = model.base.readout.in_features
    if not counts_t.numel() or (counts_t==0).any() or model.quadratic_weights.shape != (len(counts_t), channels*(channels+1)//2):
        raise ValueError("Expected fixed composition with an active quadratic head for every element")
    counts = counts_t.cpu().numpy()
    start = perf_counter()
    center = torch.zeros(len(counts),channels,device=device,dtype=torch.float64)
    with torch.no_grad():
        for i in ids:
            center.index_add_(0,z,model.atomic_channels(z,positions[i],plans[i]).double())
        center /= (len(ids)*counts_t[:,None])
    values, jac = [], []
    with _fixed_field(model, cache_pair_vjp):
        for i in ids:
            p = positions[i].detach().requires_grad_()
            row, force = feature_columns(model,z,p,plans[i],center,chunk_size)
            values.append(row.cpu().numpy())
            jac.append(force.cpu().numpy())
    x, d = np.stack(values), np.stack(jac)
    start_solve = perf_counter()
    e, f = np.asarray(target_e)[ids], np.asarray(target_f)[ids]
    matrix, y = train_matrix(x,d,e,f,energy_scale,force_scale)
    scale = np.linalg.norm(matrix,axis=0)
    active = scale>0
    w = np.zeros(x.shape[1],dtype=np.float64)
    rank = 0
    scaled = matrix[:,active]/scale[active]
    if active.any():
        coeff, _, rank, _ = lstsq(scaled,y,lapack_driver="gelsy")
        w[active] = coeff / scale[active]
    intercept = (e - x @ w).mean()
    pairs = np.column_stack(np.triu_indices(channels))
    raw_w, raw_b = raw_parameters(w,intercept,center.cpu().numpy(),counts,pairs,"element")
    set_head(model,dict(weights=raw_w,relative_intercept_eV=raw_b),counts)
    residual = matrix@w - y
    g = scaled.T @ residual
    stationarity = float(np.max(np.abs(g),initial=0)/max(np.linalg.norm(residual),1.e-30))
    if not np.isfinite(residual).all() or not np.isfinite(raw_w).all():
        raise FloatingPointError("Nonfinite optimum of the fixed-field least-squares problem")
    return dict(objective=float((residual@residual)/len(ids)), rank=int(rank), n_weights=len(w),
                n_train=len(ids), stationarity=stationarity, column_seconds=start_solve-start,
                solve_seconds=perf_counter()-start_solve, elapsed_seconds=perf_counter()-start)
