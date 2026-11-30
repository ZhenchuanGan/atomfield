"""Evaluate Gaussian probe contrasts before contracting the frozen continuous field.

For one unnormalized Gaussian of variance v and center c, smoothing with
variance t gives a scalar kernel K(t) at a query atom. Each nonzero probe
returns K(t+s) - K(t) directly, where s is its additional variance. The
pointwise products in the second interaction are reduced to single Gaussians.
"""
import torch
from torch.nn.functional import linear
from torsion_energy import _initial_layer


VARIANCES = (0., .25**2, .50**2, .85**2)


def _value(r2, variance, smooth):
    return (-1.5 * torch.log1p(smooth / variance) - .5 * r2 / (variance + smooth)).exp()


def _difference(r2, variance, smooth, s):
    """K(smooth+s)-K(smooth), evaluated without subtracting the two kernels."""
    base = variance + smooth
    expanded = base + s
    change = -1.5 * torch.log1p(s / base) + .5 * r2 * (s / base / expanded)
    # expm1 only at nonpositive arguments keeps both far tails representable.
    return torch.where(change > 0,
                       _value(r2, variance, smooth+s) * -torch.expm1(-change.clamp_min(0)),
                       _value(r2, variance, smooth) * torch.expm1(change.clamp_max(0)))


def _kernels(r2, variance, smooth, termwise, basis):
    yield _value(r2, variance, smooth)
    if basis == "newton":
        # Distinct adjacent intervals start at progressively broader kernels.
        # Subtract slopes at each pair BEFORE summing field amplitudes.
        slopes = [_difference(r2, variance, smooth+t, u-t) / (u-t)
                  for t,u in zip(VARIANCES, VARIANCES[1:])]
        curvatures = [(slopes[j+1]-slopes[j])/(VARIANCES[j+2]-VARIANCES[j]) for j in range(2)]
        yield slopes[0]
        yield curvatures[0]
        yield (curvatures[1]-curvatures[0]) / (VARIANCES[3]-VARIANCES[0])
    else:
        for s in VARIANCES[1:]:
            yield (_difference(r2, variance, smooth, s) if termwise else _value(r2, variance, smooth+s))


def raw_probes(model, z, pos, ids, *, termwise=True, basis="deltas"):
    """Return the [B,N,4,K] unnormalized local field responses on selected channels.

    The default outputs are the center and the three differences. With
    basis="newton" they are the center and divided differences of orders
    one, two and three on variances 0, .25², .50² and .85² Å².
    All arithmetic follows pos.dtype, and coordinates support ordinary
    autograd. termwise=False is a late-subtraction control for "deltas".
    """
    if basis not in ("deltas","newton") or (basis == "newton" and not termwise):
        raise ValueError("Expected deltas or termwise Newton probes")
    if z.ndim == 1:
        z = z.expand(pos.shape[0], -1)
    ids = torch.as_tensor(ids, device=pos.device, dtype=torch.long)
    a, centers, v, d2, _, weight = _initial_layer(model, z, pos, None)
    layer = model.field.layers[1]
    smooth = (2 * layer.log_tau).exp()
    zero = smooth.new_zeros(())
    neighbor = (weight @ a.flatten(2)).reshape_as(a)
    message = linear(a, layer.self_mix.weight.index_select(0, ids)) + linear(
        neighbor, layer.neighbor_mix.weight.index_select(0, ids))
    receiver = a.index_select(-1, ids)
    gamma = layer.gamma.index_select(0, ids)

    response = []
    for rf, lm in zip(_kernels(d2, v, zero, termwise, basis), _kernels(d2, v, smooth, termwise, basis)):
        response.append(torch.einsum("bnk,bnkc->bnc",rf,receiver) +
                        torch.einsum("bnk,bnkc->bnc",lm,message))

    # Messages outside the strict cutoff vanish with their coordinate
    # derivatives. Omit globally empty columns before forming pair kernels.
    atoms = pos.shape[1]
    source = pos.detach()
    neighbors = (source[:, :, None] - source[:, None]).square().sum(-1) < model.field.cutoff**2
    row, col = torch.triu_indices(atoms, atoms, device=pos.device)
    pair_present = (neighbors[:, :, row] & neighbors[:, :, col]).any(dim=(0,1))
    present = torch.cat((torch.ones(2*atoms, dtype=torch.bool, device=pos.device), pair_present))
    idx = torch.arange(len(v), device=pos.device)
    groups = [idx[present & (idx>=lo) & (idx<hi)]
              for lo,hi in ((0,atoms),(atoms,2*atoms),(2*atoms,len(v)))]
    for i,p in enumerate(groups):
        if not len(p):
            continue
        vp = v[p[0]]
        cp = centers.index_select(1,p)
        ap = message.index_select(2,p)
        for j,q in enumerate(groups[i:], start=i):
            if not len(q):
                continue
            vq = v[q[0]]
            cq = centers.index_select(1,q)
            aq = message.index_select(2,q)
            total = vp + vq
            diff = cp[:,:,None] - cq[:,None,:]
            product_center = cq[:,None,:] + (vq/total)*diff
            product_overlap = (-.5/total*diff.square().sum(-1)).exp()
            r2 = (product_center[:,None] - pos[:,:,None,None,:]).square().sum(-1)
            product_variance = vp*vq/total
            for s,k in enumerate(_kernels(r2, product_variance, smooth, termwise, basis)):
                # Use B,N,source-p,source-q -> B,N,p,C then contract p;
                # each off-diagonal variance-group pair enters the square twice.
                contracted = (k*product_overlap[:,None]) @ aq
                response[s] = response[s] + (1 if i==j else 2)*gamma*(ap*contracted).sum(2)
    if not termwise:
        response = [response[0], *(v-response[0] for v in response[1:])]
    return torch.stack(response,dim=2)
