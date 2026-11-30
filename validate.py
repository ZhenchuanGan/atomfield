"""Check the continuous layer on small systems before fitting any parameters."""

import argparse
from pathlib import Path

import torch

from atom_field import AtomFieldGNN, cutoff_weight, radius_neighbors


def maximum_error(actual, expected, *, atol=2e-10, rtol=2e-9):
    torch.testing.assert_close(actual, expected, atol=atol, rtol=rtol)
    return float((actual - expected).abs().max().detach())


def gaussian_quadrature(like, order=32):
    # Jacobi matrix for the orthonormal Hermite polynomials of a standard normal.
    off_diagonal = torch.arange(1, order, device=like.device, dtype=like.dtype).sqrt()
    nodes, vectors = torch.linalg.eigh(off_diagonal.diag(1) + off_diagonal.diag(-1))
    weights = vectors[0].square()
    return torch.cartesian_prod(nodes, nodes, nodes), torch.cartesian_prod(weights, weights, weights).prod(1)


def quadrature_layer(layer, fields, positions, cutoff, queries):
    """Evaluate K * (m + gamma*m²) by integrating directly sampled messages."""
    grid, weights = gaussian_quadrature(positions)
    samples = queries[:, None, :] + layer.log_tau.exp() * grid
    output = []
    for i, own in enumerate(fields):
        message = layer.self_mix(own.evaluate(samples))
        for j, source in enumerate(fields):
            if i == j:
                continue
            shift = positions[j] - positions[i]
            q = shift.norm() / cutoff
            taper = torch.where(q < 1, (1 + (torch.pi * q).cos()) / 2, 0)
            message = message + taper * layer.neighbor_mix(source.evaluate(samples - shift))
        convolution = torch.einsum("g,qgc->qc", weights, message + layer.gamma * message.square())
        output.append(own.evaluate(queries) + convolution)
    return torch.stack(output)


def at_queries(fields, queries):
    return torch.stack([field.evaluate(queries) for field in fields])


def check_two_layers(device):
    torch.manual_seed(43)
    dtype = torch.float64
    model = AtomFieldGNN(5, 3).to(device=device, dtype=dtype)
    pos = torch.tensor([[0, 0, 0], [0.95, 0.22, -0.15], [-0.34, 1.0, 0.25]], device=device, dtype=dtype)
    elements = torch.tensor([3, 1, 4], device=device)
    queries = pos.new_tensor([[0, 0, 0], [0.3, 0.15, -0.2], [-0.65, 0.4, 0.2], [0.8, 0.95, 0.2]])
    axis = torch.linalg.qr(pos.new_tensor([[1, 2, 3], [2, -1, 4], [3, 1, -2]])).Q
    rotation = axis * axis.det()
    translation = pos.new_tensor([4.0, -1.5, 2.3])
    rigid_pos = pos @ rotation.T + translation
    neighbors = radius_neighbors(pos, model.cutoff)

    with torch.no_grad():
        fields = model.initialize(pos, elements)
        rotated = model.initialize(rigid_pos, elements)
        for step, layer in enumerate(model.layers, start=1):
            reference = quadrature_layer(layer, fields, pos, model.cutoff, queries)
            fields = layer(fields, pos, neighbors, model.cutoff)
            rotated = layer(rotated, rigid_pos, neighbors, model.cutoff)
            actual = at_queries(fields, queries)
            integration_error = maximum_error(actual, reference)
            equivariance_error = maximum_error(actual, at_queries(rotated, queries @ rotation.T))
            sizes = [field.centers.shape[0] for field in fields]
            print(f"layer {step}: {sizes} terms; quadrature max error {integration_error:.3e}; "
                  f"rotation + translation max error {equivariance_error:.3e}")

        # Rebuild the graph through the public entry point under both transformations.
        maximum_error(at_queries(model(rigid_pos, elements), queries @ rotation.T), actual)
        permutation = [2, 0, 1]
        maximum_error(at_queries(model(pos[permutation], elements[permutation]), queries), actual[permutation])
        reflection = pos.new_tensor([-1, 1, 1])
        maximum_error(at_queries(model(pos * reflection, elements), queries * reflection), actual)

    def readout(points):
        # The center value is a scalar per channel, so this sum is invariant.
        return at_queries(model(points, elements), points.new_zeros(3)).square().sum()

    direction = pos.new_tensor([[0.2, -0.3, 0.01], [0.68, 0.12, 0.2], [-0.15, 0.2, 0.36]])
    eps = 1e-5
    variable = pos.requires_grad_()
    energy = readout(variable)
    targets = (variable, *model.parameters())
    gradient, *parameter_gradients = torch.autograd.grad(energy, targets)
    assert all(torch.isfinite(g).all() and g.norm() > 0 for g in parameter_gradients)
    transformed = rigid_pos.requires_grad_()
    rigid_energy = readout(transformed)
    rigid_gradient = torch.autograd.grad(rigid_energy, transformed)[0]
    with torch.no_grad():
        finite_difference = (readout(pos + eps*direction) - readout(pos - eps*direction)) / (2*eps)
        derivative_error = maximum_error((gradient*direction).sum(), finite_difference, atol=2e-8)
    maximum_error(energy, rigid_energy)
    force_error = maximum_error(gradient @ rotation.T, rigid_gradient)
    print(f"coordinate derivative error {derivative_error:.3e}; force covariance error {force_error:.3e}")


def check_spatial_interaction(device):
    model = AtomFieldGNN(1, 1, cutoff=2.5, depth=2, gamma=0.7).to(device=device, dtype=torch.float64)
    with torch.no_grad():
        model.embedding.weight.fill_(1)
        for layer in model.layers:
            layer.self_mix.weight.fill_(0.5)
            layer.neighbor_mix.weight.fill_(1)
    first = model.layers[0]
    prototype = model.embedding.weight

    def fields_with(points):
        elements = torch.zeros(len(points), device=device, dtype=torch.long)
        return model.initialize(points, elements), elements

    def one_layer(points):
        initial, _ = fields_with(points)
        return first(initial, points, radius_neighbors(points, model.cutoff), model.cutoff)[0]

    def inclusion_exclusion(points, queries):
        full = one_layer(points).evaluate(queries)
        return (full - one_layer(points[[0, 1]]).evaluate(queries)
                - one_layer(points[[0, 2]]).evaluate(queries) + one_layer(points[:1]).evaluate(queries))

    cases = [prototype.new_tensor([[0, 0, 0], [a, 0, 0], [b, 0, 0]]) for a, b in ((0.9, 1.5), (0.5, 1.9))]
    with torch.no_grad():
        difference = []
        for points in cases:
            midpoint = points[1:].mean(0)
            separation = (points[1] - points[2]).norm()
            variance = model.sigma**2 / 2
            broadened = variance + (2 * first.log_tau).exp()
            weight = cutoff_weight(points[1:], model.cutoff).prod()
            overlap = torch.exp(-separation.square() / (4 * model.sigma**2))
            reference = 2 * first.gamma * weight * overlap * (variance / broadened).pow(1.5)
            actual = inclusion_exclusion(points, midpoint).squeeze()
            maximum_error(actual, reference.squeeze())
            first.gamma.zero_()
            maximum_error(inclusion_exclusion(points, midpoint).squeeze(), torch.zeros_like(actual))
            first.gamma.fill_(0.7)
            difference.append(float(actual))
            print(f"collinear neighbors, separation {separation.item():.1f}: cross term {actual.item():.6f} "
                  f"({(actual / weight).item():.6f} after removing cutoff weights)")
        assert difference[0] > difference[1] > 0

        chain = prototype.new_tensor([[0, 0, 0], [1.4, 0, 0], [2.8, 0, 0]])
        _, ids = fields_with(chain)
        origin = prototype.new_zeros(3)
        maximum_error(one_layer(chain).evaluate(origin), one_layer(chain[:2]).evaluate(origin))
        remote_effect = (model(chain, ids)[0].evaluate(origin) - model(chain[:2], ids[:2])[0].evaluate(origin)).abs().item()
        assert remote_effect > 1e-4
        print(f"out-of-cutoff atom: no one-layer signal; two-layer signal {remote_effect:.6f}")

    radius = prototype.new_tensor(model.cutoff, requires_grad=True)
    displacement = torch.stack((radius, radius * 0, radius * 0))
    at_cutoff = cutoff_weight(displacement, model.cutoff)
    slope = torch.autograd.grad(at_cutoff, radius, create_graph=True)[0]
    maximum_error(torch.stack((at_cutoff, slope)), prototype.new_zeros(2))
    print("cosine cutoff value and slope vanish at the boundary")

    return model, cases[0], inclusion_exclusion


@torch.no_grad()
def plot_fields(model, points, inclusion_exclusion, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import PowerNorm

    x = torch.linspace(-1.2, 3.0, 240, device=points.device, dtype=points.dtype)
    y = torch.linspace(-1.5, 1.5, 172, device=points.device, dtype=points.dtype)
    yy, xx = torch.meshgrid(y, x, indexing="ij")
    queries = torch.stack((xx, yy, torch.zeros_like(xx)), dim=-1).reshape(-1, 3)
    ids = torch.zeros(len(points), dtype=torch.long, device=points.device)
    fields = model.initialize(points, ids)
    snapshots = [fields[0]]
    neighbors = radius_neighbors(points, model.cutoff)
    for layer in model.layers:
        fields = layer(fields, points, neighbors, model.cutoff)
        snapshots.append(fields[0])
    images = [torch.cat([field.evaluate(chunk) for chunk in queries.split(1024)]).reshape(yy.shape).cpu()
              for field in snapshots]
    images.append(inclusion_exclusion(points, queries).reshape(yy.shape).cpu())
    extent = [float(x[0]), float(x[-1]), float(y[0]), float(y[-1])]
    fig, axes = plt.subplots(1, 4, figsize=(13.5, 3.2), layout="constrained")
    positions = points.cpu()
    field_norm = PowerNorm(gamma=0.55, vmin=0, vmax=max(float(v.max()) for v in images[:3]))
    cross_norm = PowerNorm(gamma=1, vmin=0, vmax=float(images[-1].max()))
    titles = ("Initial field", "After one layer", "After two layers", "Neighbor cross term")
    for index, (axis, image, title) in enumerate(zip(axes, images, titles)):
        norm = field_norm if index < 3 else cross_norm
        values = axis.imshow(image, origin="lower", extent=extent, cmap="magma", norm=norm)
        axis.scatter(positions[:, 0], positions[:, 1], marker="+", color="white", linewidths=1.2)
        axis.set(title=title, xlabel="Relative x")
        if index == 0:
            axis.set_ylabel("Relative y")
        if index in (2, 3):
            fig.colorbar(values, ax=axes[:3] if index == 2 else axis, shrink=0.73, label="Amplitude")
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=170)
    plt.close(fig)
    print(f"wrote {path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="cpu", choices=("cpu", "cuda"))
    parser.add_argument("--plot", type=Path)
    args = parser.parse_args()
    torch.set_num_threads(2)
    check_two_layers(args.device)
    demo = check_spatial_interaction(args.device)
    if args.plot:
        plot_fields(*demo, args.plot)
