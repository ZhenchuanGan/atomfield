"""Cross-check the small-molecule global basis evaluator and width derivatives."""

import torch

from atom_field import AtomFieldPotential
from width_energy import width_energy


def check():
    torch.manual_seed(97)
    torch.set_num_threads(1)
    dtype = torch.float64
    # The third molecule is an isolated atom. Include nonzero padding coordinates.
    pos = torch.tensor([[[.1, .2, .3], [1.1, .1, .2], [-.5, 1., -.3]],
                        [[0., -.2, .1], [1.3, .4, 0.], [-3., 2., 1.]],
                        [[.7, -.3, .4], [1., 5., 0.], [-2., .1, 0.]]],
                       dtype=dtype, requires_grad=True)
    mask = torch.tensor([[1, 1, 1], [1, 1, 0], [1, 0, 0]], dtype=torch.bool)
    z = torch.tensor([[0, 1, 2], [1, 0, 1], [2, 0, 0]])
    params = {}
    for mode in ("fixed", "shared", "per_channel"):
        torch.manual_seed(43)
        model = AtomFieldPotential(3, width_mode=mode).double()
        if mode != "fixed":
            with torch.no_grad():
                model.field.log_sigma.fill_(torch.log(pos.new_tensor(0.6)))
        energy = width_energy(model, z, pos, mask)
        gradients = torch.autograd.grad(energy.sum(), dict(model.named_parameters()).values())
        grads = dict(zip(dict(model.named_parameters()), gradients))
        if mode == "fixed":
            expected, params = energy.detach(), grads
        else:
            torch.testing.assert_close(energy, expected, rtol=1e-12, atol=1e-12)
            for name, value in params.items():
                torch.testing.assert_close(grads[name], value, rtol=1e-12, atol=1e-12)
            if mode == "shared":
                tied_grad = grads["field.log_sigma"].sum()
            else:
                torch.testing.assert_close(grads["field.log_sigma"].sum(), tied_grad)
                assert grads["field.log_sigma"].std() > 1e-7
                with torch.no_grad():
                    model.field.log_sigma.copy_(pos.new_tensor([.36, .49, .66, .86]).log())

        local = model(z[mask], pos[mask], mask.nonzero()[:, 0])
        global_basis = width_energy(model, z, pos, mask)
        torch.testing.assert_close(global_basis, local, rtol=1e-12, atol=1e-12)
        inputs = (pos, *model.parameters())
        g = torch.autograd.grad(global_basis.sum(), inputs, create_graph=True)
        g_ref = torch.autograd.grad(local.sum(), inputs, create_graph=True)
        for x, y in zip(g, g_ref):
            torch.testing.assert_close(x, y, rtol=1e-11, atol=1e-12)
        # An atom that does not interact has zero force. Padding must not contribute.
        assert g[0][2].abs().max() == 0 and g[0][~mask].abs().max() == 0

        if mode == "per_channel":
            width = model.field.log_sigma
            mixed, = torch.autograd.grad(g[0].square().sum(), width)
            mixed_ref, = torch.autograd.grad(g_ref[0].square().sum(), width)
            torch.testing.assert_close(mixed, mixed_ref, rtol=1e-11, atol=1e-12)
        print(f"{mode}: global vs local energy {(global_basis-local).abs().max().item():.2e}, "
              f"gradient {max((x-y).abs().max().item() for x,y in zip(g,g_ref)):.2e}")


if __name__ == "__main__":
    check()
