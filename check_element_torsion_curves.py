"""Label-free torsion curves of locked H/O readouts at different O–O lengths."""
import hashlib
import json
from pathlib import Path

import numpy as np
import torch

from atom_field import AtomFieldPotential
from torsion_multiscale import multiscale_channels


RESULTS = Path("results/torsion_element_baseline")


def direct_curves(model, widths, z, graph, positions, tangents, coefficients):
    # Rows correspond to independent actual atomwise readouts. Applying a row before
    # differentiating allows cancellation errors in the perturbed weights to show.
    atom_weights = torch.from_numpy(coefficients[:, :4].copy())[:, None, :].repeat(1, len(z), 1)
    atom_weights[:, z == 0] += torch.from_numpy(coefficients[:, 4:].copy())[:, None, :]
    energy_blocks, torque_blocks = [], []
    for coords, tangent in zip(torch.from_numpy(positions).split(4), torch.from_numpy(tangents).split(4)):
        coords.requires_grad_()
        fields = multiscale_channels(model, z, coords, widths, graph)
        energies = torch.einsum("bac,rac->br", fields, atom_weights)
        torques = []
        for i, energy in enumerate(energies.T):
            force = -torch.autograd.grad(energy.sum(), coords, retain_graph=i+1 < len(coefficients))[0]
            torques.append((force * tangent).sum((1, 2)))
        energy_blocks.append(energies.detach().numpy())
        torque_blocks.append(torch.stack(torques, dim=-1).numpy())
    return np.concatenate(energy_blocks), np.concatenate(torque_blocks)


def check_length(model, widths, z, graph, pos, tangent, angles, weights, null, scale, calibrated):
    coeff = np.stack((weights, weights-scale*null, weights+scale*null, calibrated, null))
    energy, torque = direct_curves(model, widths, z, graph, pos, tangent, coeff)
    relative = energy - energy[angles == 0]
    minimum = angles[np.argmin(relative, axis=0)]
    barrier = 1000*(relative[-1] - relative.min(axis=0))
    fixed = 1000*(relative[-1] - relative[angles == 128][0])
    drift = np.abs(relative[:, 1:3] - relative[:, :1]).max()
    torque_drift = np.abs(torque[:, 1:3] - torque[:, :1]).max()
    np.testing.assert_array_equal(minimum[1:4], np.repeat(minimum[0], 3))
    np.testing.assert_allclose(relative[:, 1:4], np.repeat(relative[:, :1],3,axis=1), rtol=0, atol=2e-7)
    np.testing.assert_allclose(torque[:, 1:4], np.repeat(torque[:, :1],3,axis=1), rtol=0, atol=2e-7)
    return dict(
        minimum_deg=minimum[:4].tolist(), barrier_meV=barrier[:4].tolist(), fixed_180_minus_128_meV=fixed[:4].tolist(),
        torque_136_eV_rad=torque[angles == 136][0, :4].tolist(),
        max_delta_relative_energy_eV=float(drift), max_delta_torque_eV_rad=float(torque_drift),
        calibrated_max_delta_relative_energy_eV=float(np.abs(relative[:, 3]-relative[:, 0]).max()),
        calibrated_max_delta_torque_eV_rad=float(np.abs(torque[:, 3]-torque[:, 0]).max()),
        unit_null_relative_energy_max_abs=float(np.abs(relative[:, 4]).max()),
        unit_null_torque_max_abs=float(np.abs(torque[:, 4]).max()),
    )


def main():
    torch.set_num_threads(1)
    lock_path = RESULTS / "locked.json"
    locked = json.loads(lock_path.read_text())["models"]["distinct"]
    calibration_path = RESULTS / "one_point.json"
    calibration = json.loads(calibration_path.read_text())
    lock_hash = hashlib.sha256(lock_path.read_bytes()).hexdigest()
    if calibration["locked_sha256"] != lock_hash:
        raise ValueError("One-point fit used a different locked readout")
    selection = json.loads(Path("results/torsion_multiscale/selection.json").read_text())
    with np.load("data/torsion_scan.npz") as scan:
        angles, pos, tangent, numbers = (scan[k] for k in ("angle_deg","pos","tangent","z"))
    np.testing.assert_array_equal(angles, np.arange(0,181,2))
    np.testing.assert_array_equal(numbers, [1,8,8,1])
    z = torch.from_numpy(np.unique(numbers, return_inverse=True)[1])
    atoms = torch.arange(len(z))
    graph = (atoms[:,None] - atoms[None,:]).abs() == 1
    original_length = float(pos[0,2,0] - pos[0,1,0])
    grids = {original_length:pos}
    for subset in ("reference", "training", "blind"):
        with np.load(f"results/torsion_changes/stretch_{subset}.npz") as stretch:
            for length in np.unique(stretch["length_A"]):
                other = pos.copy()
                other[:,2:,0] += length - original_length
                mask = stretch["length_A"] == length
                ids = np.searchsorted(angles, stretch["angle_deg"][mask])
                np.testing.assert_allclose(other[ids], stretch["pos"][mask], rtol=0, atol=1e-14)
                np.testing.assert_allclose(tangent[ids], stretch["tangent"][mask], rtol=0, atol=1e-14)
                grids[float(length)] = other
    result = dict(
        locked_sha256=lock_hash, calibration_sha256=hashlib.sha256(calibration_path.read_bytes()).hexdigest(),
        angles_deg=angles.tolist(), curve_order=["locked", "locked - scale*null", "locked + scale*null", "calibrated"],
        note="Frozen distinct-width models. Energies referenced to the 0° structure at each length. "
             "Hydrogen and oxygen biases cancel. Model barriers use the model's own 2°-grid minimum; "
             "this test uses only coordinates and model forces.",
        models={},
    )
    for seed, head in locked.items():
        weights, null = np.array(head["weights"]), np.array(head["null"])
        fitted = calibration["models"]["distinct"][seed]
        calibrated = np.array(fitted["updated_weights"])
        np.testing.assert_allclose(calibrated, weights + fitted["scalar"]*null, rtol=1e-15, atol=1e-12)
        np.testing.assert_allclose(np.linalg.norm(null), 1., rtol=0, atol=1e-12)
        scale = float(max(1, np.linalg.norm(weights)))
        ck_path = Path(selection[seed]["path"])
        if hashlib.sha256(ck_path.read_bytes()).hexdigest() != selection[seed]["sha256"]:
            raise ValueError(f"Unexpected frozen checkpoint: {ck_path}")
        ck = torch.load(ck_path, weights_only=True, map_location="cpu")
        model = AtomFieldPotential(2).double().eval().requires_grad_(False)
        model.load_state_dict(ck["state_dict"])
        widths = ck["model_settings"]["input_widths_A"]
        rows = {f"{length:.3f}":check_length(model,widths,z,graph,geometry,tangent,angles,weights,null,scale,calibrated)
                for length,geometry in sorted(grids.items())}
        result["models"][seed] = dict(scale=scale, calibrated_lambda=fitted["scalar"],
                                      checkpoint_sha256=selection[seed]["sha256"], lengths_A=rows)
    (RESULTS / "curve_invariance.json").write_text(json.dumps(result, indent=2, allow_nan=False)+"\n")


if __name__ == "__main__":
    main()
