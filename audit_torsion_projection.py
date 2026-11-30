"""Replay the seed-45 local torque oracle and the original train-only four-weight objective."""
import csv
import hashlib
import json
from pathlib import Path

import numpy as np
from scipy.linalg import lstsq
import torch

from atom_field import AtomFieldPotential
from refit_bond_readout import design
from torsion_energy import torsion_center_channels
from torsion_multiscale import multiscale_channels
from torsion_train import Scan, score


OUT = Path("results/torsion_projection")
RUNS = {
    "shared": ("torsion_bond", "readout_bond"),
    "distinct": ("torsion_multiscale", "torsion_multiscale"),
}


def center_values(model, scan, pos, widths):
    if widths is None:
        return torsion_center_channels(model, scan.z, pos, "full", edge_mask=scan.edge_mask)
    return multiscale_channels(model, scan.z, pos, widths, scan.edge_mask)


def features(model, scan, widths):
    pooled, forces = [], []
    for positions in scan.pos.split(4):
        pos = positions.detach().requires_grad_()
        values = center_values(model, scan, pos, widths).sum(1)
        gradients = [
            -torch.autograd.grad(values[:, c].sum(), pos, retain_graph=c+1 < values.shape[-1])[0]
            for c in range(values.shape[-1])
        ]
        pooled.append(values.detach().numpy())
        forces.append(torch.stack(gradients, dim=-1).numpy())
    z, force_basis = np.concatenate(pooled), np.concatenate(forces)
    torque_basis = np.einsum("naic,nai->nc", force_basis, scan.tangent.numpy())
    return z-z[scan.anchor], force_basis, torque_basis


def direct_replay(model, scan, widths, weights):
    model.readout.weight.copy_(torch.as_tensor(weights).reshape_as(model.readout.weight))
    energies, forces = [], []
    for positions in scan.pos.split(4):
        pos = positions.detach().requires_grad_()
        fields = center_values(model, scan, pos, widths)
        energy = (model.readout(fields) + model.element_bias(scan.z)).sum((1, 2))
        force = -torch.autograd.grad(energy.sum(), pos)[0]
        energies.append(energy.detach().numpy())
        forces.append(force.numpy())
    energy, force = np.concatenate(energies), np.concatenate(forces)
    return energy-energy[scan.anchor], force, (force*scan.tangent.numpy()).sum((1, 2))


def audit(scan, name, dirname, saved):
    folder = Path("results")/dirname
    selected = json.loads((folder/"selection.json").read_text())["45"]
    ck = Path(selected["path"])
    assert hashlib.sha256(ck.read_bytes()).hexdigest() == selected["sha256"]
    checkpoint = torch.load(ck, weights_only=True, map_location="cpu")
    widths = checkpoint["model_settings"]["input_widths_A"] if name == "distinct" else None
    model = AtomFieldPotential(2).double().eval().requires_grad_(False)
    model.load_state_dict(checkpoint["state_dict"])
    original_weights = model.readout.weight.flatten().numpy().copy()
    basis = features(model, scan, widths)
    with (Path("results")/saved/"predictions.csv").open() as f:
        records = sorted((r for r in csv.DictReader(f) if r["seed"]=="45"), key=lambda r: float(r["angle_deg"]))
    np.testing.assert_array_equal(scan.degrees, [float(r["angle_deg"]) for r in records])
    published_d = -np.array([[float(r[f"dZ{c}_dphi_rad"]) for c in range(1,5)] for r in records])
    np.testing.assert_allclose(published_d, basis[2], atol=1e-12, rtol=0)
    well = (scan.degrees >= 112) & (scan.degrees <= 136)
    train, test = scan.indices("train"), scan.indices("test")
    targets = (scan.energy.numpy(), scan.force.numpy(), scan.torque.numpy())
    scales = np.array((scan.E_scale, scan.F_scale, scan.T_scale))
    # Use pivoted QR with the published feature matrix so both numerical replays apply
    # the same nearly cancelling coefficients as diagnostics made from that matrix.
    oracle_weights = lstsq(published_d[well], targets[2][well], lapack_driver="gelsy")[0]
    x, y = design(scan, basis)
    train_joint_weights = lstsq(x, y, lapack_driver="gelsy")[0]
    result = {"checkpoint_sha256": selected["sha256"], "selected_epoch": checkpoint["epoch"]}
    for label, weights in (("original", original_weights), ("local_oracle", oracle_weights),
                           ("train_only_joint_ols", train_joint_weights)):
        values = direct_replay(model, scan, widths, weights)
        diff = [float(np.max(np.abs(f @ weights - a))) for f, a in zip(basis, values)]
        if max(diff) > 5e-8:
            raise ArithmeticError(f"{name} {label} replay mismatch: {diff}")
        energy, force, torque = values
        norm_mse = [float(np.mean(((a[train]-b[train])/scale)**2))
                    for a,b,scale in zip(values,targets,scales)]
        tangent = scan.tangent.numpy()[train].reshape(len(train), -1)
        tangent /= np.linalg.norm(tangent, axis=1, keepdims=True)
        force_error = (force[train] - targets[1][train]).reshape(len(train), -1)
        parallel = np.einsum("ij,ij->i", force_error, tangent)[:, None] * tangent
        perpendicular = force_error - parallel
        result[label] = {
            "train_force_error_perpendicular_rms_component_eV_A": float(np.mean(perpendicular**2)**0.5),
            "train_force_error_parallel_rms_component_eV_A": float(np.mean(parallel**2)**0.5),
            "weights": weights.tolist(), "weights_l2": float(np.linalg.norm(weights)),
            "max_abs_delta_vs_feature_contraction_energy_force_torque": diff,
            "train_normalized_mse_energy_force_torque": norm_mse, "train_objective": sum(norm_mse),
            "train": score(scan, train, tuple(v[train] for v in values)),
            "test": score(scan, test, tuple(v[test] for v in values)),
            "scan_minimum_deg": float(scan.degrees[energy.argmin()]),
            "signed_E180_minus_128_meV": float(1000*(energy[-1]-energy[scan.degrees==128].item())),
            "torque136_eV_rad": torque[scan.degrees==136].item(),
            "well_torque_rmse_eV_rad": float(np.sqrt(np.mean((torque[well]-targets[2][well])**2))),
        }
    # The original joint design is full rank. Its feasible set at the current
    # checkpoint's training loss is an ellipsoid centered on the train-only OLS fit.
    _, singular, right = np.linalg.svd(x, full_matrices=False)
    if singular[-1] <= len(x) * np.finfo(x.dtype).eps * singular[0]:
        raise ArithmeticError("The training-ellipsoid diagnostic requires full column rank.")
    allowed = np.linalg.norm(x @ original_weights - y)**2
    best = np.linalg.norm(x @ train_joint_weights - y)**2
    budget = np.sqrt(allowed-best)
    bounds = {"train_objective_limit": float(allowed), "train_ols_minimum_objective": float(best),
              "joint_design_singular_values": singular.tolist()}
    for key, a in (
        ("torque136_eV_rad", basis[2][scan.degrees==136][0]),
        ("signed_E180_minus_128_meV", 1000*(basis[0][-1]-basis[0][scan.degrees==128][0])),
    ):
        direction = (right @ a) / singular
        dnorm = np.linalg.norm(direction)
        radius = budget * dnorm
        step = budget * right.T @ (direction / (singular * dnorm))
        center = float(a @ train_joint_weights)
        points = {}
        for side, sign in (("min", -1), ("max", 1)):
            w = train_joint_weights + sign * step
            values = direct_replay(model, scan, widths, w)
            actual_observable = (values[2][scan.degrees==136].item() if key=="torque136_eV_rad"
                                 else 1000*(values[0][-1]-values[0][scan.degrees==128].item()))
            loss = sum(np.mean(((v[train]-target[train])/scale)**2)
                       for v,target,scale in zip(values, targets, scales))
            np.testing.assert_allclose(actual_observable, center + sign * radius, rtol=1e-9, atol=1e-10)
            np.testing.assert_allclose(allowed, loss, rtol=1e-9, atol=1e-10)
            points[side] = dict(analytic=float(center+sign*radius), model_replay=float(actual_observable),
                                replay_train_objective=float(loss), weights=w.tolist())
        # Invert the ellipsoid support function: cost of reaching the sign
        # boundary of just this observable, without using any held-out label.
        min_zero_loss = best + (center / dnorm)**2
        w_zero = train_joint_weights - center * (right.T @ (direction/singular)) / dnorm**2
        np.testing.assert_allclose(a @ w_zero, 0, atol=1e-9)
        np.testing.assert_allclose(np.linalg.norm(x @ w_zero-y)**2, min_zero_loss, rtol=1e-10)
        points["minimum_joint_train_loss_to_reach_zero"] = float(min_zero_loss)
        points["zero_loss_divided_by_original_loss"] = float(min_zero_loss/allowed)
        bounds[key] = points
    result["frozen_readout_bounds_at_original_train_objective"] = bounds
    return result


if __name__ == "__main__":
    torch.set_num_threads(1)
    scan = Scan(Path("data/torsion_scan.npz"), "cpu", bond_only=True)
    data = {"seed": 45, "fit_notes": "local_oracle QR uses 13 well torque labels. Joint OLS uses 43 training geometries and original E, Cartesian F, T scales; original checkpoint frozen.", "models": {}}
    for name, (directory, saved) in RUNS.items():
        data["models"][name] = audit(scan, name, directory, saved)
    OUT.mkdir(exist_ok=True, parents=True)
    (OUT/"replay.json").write_text(json.dumps(data, indent=2)+"\n")
    for name, group in data["models"].items():
        for mode in ("original", "local_oracle", "train_only_joint_ols"):
            g = group[mode]
            print(name,mode,"F train",g["train"]["cartesian_force_mae_eV_A"],"train MSE",g["train_normalized_mse_energy_force_torque"],"test",g["test"],"min",g["scan_minimum_deg"],"t136",g["torque136_eV_rad"],"Δ",g["signed_E180_minus_128_meV"])
