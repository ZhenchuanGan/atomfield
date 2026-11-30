"""Compare blocked center readout and all its training derivatives to full mixtures."""

import torch

from atom_field import AtomFieldPotential


def check_readout():
    torch.manual_seed(72)
    torch.set_num_threads(1)
    model = AtomFieldPotential(2, block_size=3).double()
    assert sum(p.numel() for p in model.parameters()) == 88
    elements = torch.tensor([0, 1, 1])
    pos = torch.tensor([[0.0, 0.0, 0.0], [0.80, 0.0, 0.0], [0.10, 1.02, 0.30]],
                       dtype=torch.float64, requires_grad=True)

    values = model.field.center_values(pos, elements, block_size=3)
    full_values = torch.stack([field.evaluate(pos.new_zeros(3)) for field in model.field(pos, elements)])
    torch.testing.assert_close(values, full_values, rtol=1e-12, atol=1e-13)
    full_energy = (model.readout(full_values) + model.element_bias(elements)).sum()
    energy = model(elements, pos).sum()
    torch.testing.assert_close(energy, full_energy, rtol=1e-12, atol=1e-13)
    full_force = -torch.autograd.grad(full_energy, pos, create_graph=True)[0]
    force = -torch.autograd.grad(energy, pos, create_graph=True)[0]
    torch.testing.assert_close(force, full_force, rtol=1e-12, atol=1e-13)
    # The coordinate projection activates mixed coordinate/parameter derivatives.
    force_probe = torch.randn_like(force)
    parameters = tuple(model.parameters())
    gradients = torch.autograd.grad(energy + (force * force_probe).sum(), parameters)
    full_gradients = torch.autograd.grad(full_energy + (full_force * force_probe).sum(), parameters)
    for grad, full_grad in zip(gradients, full_gradients):
        torch.testing.assert_close(grad, full_grad, rtol=1e-12, atol=1e-13)
    print(f"blocked vs. explicit: centers {(values-full_values).abs().max().item():.3e}, "
          f"force {(force-full_force).abs().max().item():.3e}, "
          f"energy+force parameter gradients {max((a-b).abs().max().item() for a,b in zip(gradients,full_gradients)):.3e}")

    eps = 1e-5
    with torch.no_grad():
        plus = model(elements, pos + eps * force_probe)
        minus = model(elements, pos - eps * force_probe)
        dpos = ((plus-minus)/(2*eps)).sum()
        torch.testing.assert_close(dpos, -(force * force_probe).sum(), rtol=1e-7, atol=1e-9)

    direction = [torch.randn_like(p) / p.numel()**0.5 for p in parameters]
    snapshots = [p.detach().clone() for p in parameters]

    def objective_at(delta):
        with torch.no_grad():
            for p, snapshot, d in zip(parameters, snapshots, direction):
                p.copy_(snapshot + delta * d)
        e = model(elements, pos).sum()
        f = -torch.autograd.grad(e, pos)[0]
        return (e + (f * force_probe).sum()).detach()

    derivative = (objective_at(eps) - objective_at(-eps)) / (2*eps)
    expected = sum((g*d).sum() for g, d in zip(gradients, direction))
    torch.testing.assert_close(derivative, expected, rtol=1e-7, atol=1e-9)
    print(f"finite differences: coordinates {(dpos + (force*force_probe).sum()).abs().item():.3e}, "
          f"joint objective parameter derivative {(derivative-expected).abs().item():.3e}")

    with torch.no_grad():
        for p, snapshot in zip(parameters, snapshots):
            p.copy_(snapshot)
        batch = torch.tensor([0, 0, 0, 1, 1, 1])
        repeated = model(elements.repeat(2), pos.repeat(2, 1), batch)
        torch.testing.assert_close(repeated, energy.expand(2), rtol=1e-12, atol=1e-13)
    isolated = pos[:1].detach().requires_grad_()
    isolated_energy = model(elements[:1], isolated)
    isolated_force = -torch.autograd.grad(isolated_energy.sum(), isolated)[0]
    torch.testing.assert_close(isolated_force, torch.zeros_like(isolated_force))
    print("overlapping batch isolation and single-atom force passed")


if __name__ == "__main__":
    check_readout()
