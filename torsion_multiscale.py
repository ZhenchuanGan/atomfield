"""Exact two-layer atom fields with specified fixed widths on each input channel."""
import math

import torch

from atom_field import cutoff_weight
from torsion_energy import _analytic_layer2
from width_energy import first_layer_basis


def multiscale_channels(model, z, pos, widths, edge_mask):
    """Return [batch, atoms, channels] final values at the atom centers.

    z is [atoms] or [batch, atoms]. Each width is the standard deviation
    in Å of an input channel. edge_mask is the [atoms, atoms] message graph.
    """
    field = model.field
    if len(field.layers) != 2 or field.width_mode != "fixed" or field.interlayer != "full":
        raise ValueError("requires a full, two-layer model with fixed initial widths")
    if z.ndim == 1:
        z = z.expand(len(pos), -1)
    embedding = field.embedding(z)
    _, n_atoms, n_channels = embedding.shape
    sigma = torch.as_tensor(widths, device=pos.device, dtype=pos.dtype)
    if sigma.shape != (n_channels,):
        raise ValueError("specify one standard deviation per input channel")
    if sigma.requires_grad:
        raise ValueError("this experiment uses fixed input widths")
    if torch.is_tensor(widths):
        valid = bool((torch.isfinite(widths) & (widths > 0)).all())
    else:
        valid = all(math.isfinite(width) and width > 0 for width in widths)
    if not valid:
        raise ValueError("standard deviations must be finite and positive")
    if edge_mask.shape != (n_atoms, n_atoms):
        raise ValueError("expected a single fixed graph for the batch")
    eye = torch.eye(n_atoms, dtype=pos.dtype, device=pos.device)
    weights = cutoff_weight(pos[:, :, None] - pos[:, None, :], field.cutoff)
    weights = weights * edge_mask * (1 - eye)
    # A separate basis function per input channel remains at its own width
    # even after the two dense amplitude transformations mix the channels.
    source = embedding.diag_embed()
    layer1, layer2 = field.layers
    amplitudes, centers, variance, _, residual = first_layer_basis(
        layer1, source, sigma.square(), pos, eye, weights)
    return residual + _analytic_layer2(layer2, amplitudes, centers, variance, pos, weights)


def multiscale_energy(model, z, pos, widths, edge_mask):
    """Total energy for each geometry in the batch."""
    values = multiscale_channels(model, z, pos, widths, edge_mask)
    return (model.readout(values) + model.element_bias(z)).sum(dim=(1, 2))
