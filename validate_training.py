"""Exercise joint supervision using independent analytic energy and force labels."""

import torch

from atom_field import AtomFieldPotential
from training import energy_force_loss, predict_energy_forces


def harmonic_labels(points):
    # E = sum over unordered pairs of (|r_i - r_j| - 1)^2 / 2.
    i, j = torch.triu_indices(len(points), len(points), offset=1)
    delta = points[i] - points[j]
    distance = delta.norm(dim=1)
    extension = distance - 1
    pair_force = -(extension / distance)[:, None] * delta
    force = torch.zeros_like(points).index_add(0, i, pair_force).index_add(0, j, -pair_force)
    return extension.square().sum() / 2, force


def main():
    torch.manual_seed(43)
    torch.set_num_threads(2)
    model = AtomFieldPotential(2).double()
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
    coords = [torch.tensor([[0., 0., 0.], [1., 0., 0.], [x, y, 0.]], dtype=torch.float64)
              for x, y in [(0., 1.), (-0.6, 0.8)]]
    energies, forces = zip(*(harmonic_labels(x) for x in coords))
    target, force_target = torch.stack(energies), torch.cat(forces)
    z = torch.tensor([0, 1, 1] * 2)
    counts = torch.tensor([3, 3])
    batch = torch.arange(2).repeat_interleave(counts)
    pos = torch.cat(coords)
    energy_scale = (target / counts).std(unbiased=False)
    force_scale = force_target.square().mean().sqrt()

    def objective(training):
        energy, force = predict_energy_forces(model, z, pos, batch, create_graph=training)
        return energy_force_loss(energy, target, counts, energy_scale, forces=force,
                                 target_forces=force_target, batch=batch, force_scale=force_scale)

    before = objective(True)
    optimizer.zero_grad()
    before.backward()
    for name, p in model.named_parameters():
        assert p.grad is not None and torch.isfinite(p.grad).all() and p.grad.norm() > 0, name
    optimizer.step()
    after = objective(False)
    assert after.item() < before.item()
    print(f"{sum(p.numel() for p in model.parameters())} parameters; "
          f"one Adam step: joint loss {before.item():.6f} -> {after.item():.6f}")


if __name__ == "__main__":
    main()
