"""Rotational invariants from first moments of the final AtomField channels."""
import torch


def first_moments(model, z, pos, plan, width=0.50):
    """Return [atom, channel, xyz] integrals of x K_width(x) h_i(x) in local coordinates."""
    if width <= 0:
        raise ValueError("Probe width must be positive")
    variance = width**2
    with torch.enable_grad():
        offset = torch.zeros_like(pos, requires_grad=True)
        _, smoothed = model.atomic_channels(
            z, pos.detach(), plan, probe_variance=variance, evaluation_offset=offset
        )
        # Each field depends only on its own observation point when geometry is fixed.
        # Differentiating its normalized Gaussian window gives x K_width(x) / variance.
        gradients = [
            torch.autograd.grad(
                smoothed[:, channel].sum(), offset, retain_graph=channel+1 < smoothed.shape[1]
            )[0]
            for channel in range(smoothed.shape[1])
        ]
    return variance * torch.stack(gradients, dim=1)


def directional_gram(model, z, pos, plan, width=0.50):
    """Return one upper-triangular channel Gram matrix per atom as ten scalars."""
    moments = first_moments(model, z, pos, plan, width)
    channels = moments.shape[1]
    left, right = torch.triu_indices(channels, channels, device=pos.device)
    return (moments[:, left] * moments[:, right]).sum(-1)
