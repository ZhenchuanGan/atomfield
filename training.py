"""Energy and conservative force supervision for batches of independent molecules."""

import torch


def predict_energy_forces(model, z, pos, batch, *, create_graph=False):
    with torch.enable_grad():
        coords = pos.detach().requires_grad_(True)
        energy = model(z, coords, batch)
        gradient, = torch.autograd.grad(energy.sum() + 0 * coords.sum(), coords,
                                        create_graph=create_graph, retain_graph=create_graph)
        return energy, -gradient


def energy_force_loss(energy, target_energy, atom_counts, energy_scale, *,
                      forces=None, target_forces=None, batch=None, force_scale=None):
    """Each molecule contributes equally, even when atom counts differ."""
    if energy_scale <= 0:
        raise ValueError("energy_scale must be positive")
    per_molecule = ((energy - target_energy) / (atom_counts * energy_scale)).square()
    if forces is not None or target_forces is not None:
        if any(v is None for v in (forces, target_forces, batch, force_scale)) or force_scale <= 0:
            raise ValueError("force supervision requires both force tensors, batch, and a positive scale")
        atom_errors = ((forces - target_forces) / force_scale).square().mean(-1)
        per_molecule = per_molecule + torch.zeros_like(energy).index_add(0, batch, atom_errors) / atom_counts
    return per_molecule.mean()
