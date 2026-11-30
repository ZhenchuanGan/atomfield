"""Compare frozen orientation interventions with explicit second-layer field expansions."""
import torch

from atom_field import AtomFieldPotential, GaussianField, radius_neighbors
from orientation_energy import FrozenOrientation


def check(device):
    torch.manual_seed(134)
    model = AtomFieldPotential(3).to(dtype=torch.float64, device=device)
    z = torch.tensor([1, 2, 0, 1], device=device)
    pos = torch.tensor([[.1, -.2, .4], [.45, 1.18, .23], [-.75, .57, -.35], [5., 1., -2.]],
                       dtype=torch.float64, device=device)
    rotations = torch.linalg.qr(torch.randn(5, 4, 3, 3, dtype=pos.dtype, device=device)).Q
    rotations = rotations * torch.linalg.det(rotations)[..., None, None]
    eye = torch.eye(3, device=device, dtype=pos.dtype).expand(1, len(z), 3, 3)
    G = rotations[:, 0].contiguous()
    with torch.no_grad():
        frozen = FrozenOrientation(model, z, pos)
        reference = model(z, pos)
        err = (frozen.energy(eye) - reference).abs().max().item()
        explicit = []
        neighbors = radius_neighbors(pos, model.field.cutoff)
        for q in rotations:
            rotated = [GaussianField(f.centers @ qi.T, f.variances, f.amplitudes)
                       for f, qi in zip(frozen.fields, q)]
            fields = model.field.layers[1](rotated, pos, neighbors, model.field.cutoff)
            origin = pos.new_zeros(3)
            values = torch.stack([f.evaluate(origin) for f in fields])
            explicit.append((model.readout(values) + model.element_bias(z)).sum())
        rotated_error = (torch.stack(explicit) - frozen.energy(rotations)).abs().max().item()
        cov_error = (frozen.energy(G[:, None].expand(-1, len(z), -1, -1), G) - reference).abs().max().item()
        print(f"{device}: identity {err:.3g}; independently rotated vs explicit {rotated_error:.3g}; "
              f"simultaneous rotations {cov_error:.3g}")
        assert max(err, rotated_error, cov_error) < 1e-12


if __name__ == '__main__':
    torch.set_num_threads(1)
    check("cpu")
    if torch.cuda.is_available():
        check("cuda")
