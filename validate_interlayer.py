"""Check the exact first-to-second field transfer used by both QM9 candidates."""

import torch

from atom_field import AtomFieldPotential


def check_interlayer():
    torch.set_num_threads(1)
    models = []
    for mode in ("full", "center_gaussian"):
        torch.manual_seed(43)
        models.append(AtomFieldPotential(5, interlayer=mode, sigma=0.71, block_size=2).double())
    full, center = models
    assert list(full.state_dict()) == list(center.state_dict())
    for name, value in full.state_dict().items():
        assert torch.equal(value, center.state_dict()[name]), name
    assert sum(p.numel() for p in center.parameters()) == 103

    z = torch.tensor([1, 3, 0])
    pos = torch.tensor([[0., 0., 0.], [.4, .9, .2], [1.1, -.2, .3]],
                       dtype=torch.float64, requires_grad=True)
    origin = pos.new_zeros((1, 3))
    query = pos.new_tensor([[.4, .3, -.1], [-.4, -.3, .1]])
    inputs = []
    # Observe what each explicit forward actually supplies to layer 2.
    outputs = []
    for model in models:
        handle = model.field.layers[1].register_forward_pre_hook(lambda layer, args: inputs.append(args[0]))
        try:
            outputs.append(model.field(pos, z))
        finally:
            handle.remove()

    max_center_error, max_offcenter_change = 0., 0.
    for original, rebuilt in zip(*inputs):
        assert original.centers.shape == (10, 3)
        assert torch.equal(rebuilt.centers, origin)
        torch.testing.assert_close(rebuilt.variances, pos.new_tensor([center.field.sigma**2]), atol=0, rtol=0)
        original_center = original.evaluate(origin)
        center_error = (original_center - rebuilt.evaluate(origin)).detach().abs().max().item()
        max_center_error = max(max_center_error, center_error)
        radial = torch.exp(-query.square().sum(dim=1, keepdim=True) / (2 * center.field.sigma**2))
        torch.testing.assert_close(rebuilt.evaluate(query), original_center * radial, rtol=1e-14, atol=1e-14)
        max_offcenter_change = max(max_offcenter_change, (rebuilt.evaluate(query) - original.evaluate(query)).detach().abs().max().item())
    assert max_center_error == 0.0
    assert max_offcenter_change > 1e-6

    energy = center(z, pos).sum()
    explicit_values = torch.cat([field.evaluate(origin) for field in outputs[1]])
    explicit = (center.readout(explicit_values) + center.element_bias(z)).sum()
    torch.testing.assert_close(energy, explicit, rtol=1e-12, atol=1e-12)
    inputs_to_diff = (pos, *center.parameters())
    grad = torch.autograd.grad(energy, inputs_to_diff)
    reference = torch.autograd.grad(explicit, inputs_to_diff)
    for got, expected in zip(grad, reference):
        torch.testing.assert_close(got, expected, rtol=1e-12, atol=1e-12)
        assert torch.isfinite(got).all() and got.norm() > 0
    max_grad_error = max((a - b).abs().max().item() for a, b in zip(grad, reference))
    print(f"103 identically initialized parameters; center error {max_center_error:g}; "
          f"off-center change {max_offcenter_change:.5f}; coordinate/parameter gradient error {max_grad_error:.2e}")


if __name__ == "__main__":
    check_interlayer()
