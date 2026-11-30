"""Lock the rigid H/O element-linear baseline before testing an O–O stretch."""
import argparse
import csv
import hashlib
import json
from copy import copy
from pathlib import Path

import numpy as np
import torch

from atom_field import AtomFieldPotential
from compare_bond_models import diagnostics
from diagnose_element_readout import direct_readout, element_features
from fit_torsion_quadratic import SOURCES
from refit_bond_readout import design
from torsion_train import Scan, SEEDS, score


OUT = Path("results/torsion_element_baseline")
STRETCH = Path("results/torsion_changes")
DATA = Path("data/torsion_scan.npz")


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def save(name, obj):
    (OUT / name).write_text(json.dumps(obj, indent=2, allow_nan=False) + "\n")


def checkpoint(scan, width, seed):
    table = json.loads((SOURCES[width] / "selection.json").read_text())
    selected = table[str(seed)]
    path = Path(selected["path"])
    if digest(path) != selected["sha256"]:
        raise ValueError(f"Checkpoint hash mismatch: {path}")
    ck = torch.load(path, weights_only=True, map_location="cpu")
    if ck["epoch"] != selected["best_epoch"] or ck["seed"] != seed:
        raise ValueError(f"Checkpoint selection mismatch: {path}")
    model = AtomFieldPotential(len(scan.species)).double().eval().requires_grad_(False)
    model.load_state_dict(ck["state_dict"])
    return model, ck.get("model_settings", {}).get("input_widths_A"), selected


def check_replay(scan, model, widths, basis, coeff):
    hydrogen = scan.z == scan.species.index(1)
    direct = direct_readout(model, scan, widths, hydrogen, coeff)
    errors = [float(np.max(np.abs(block @ coeff - value))) for block, value in zip(basis, direct)]
    if max(errors) > 1e-7:
        raise ArithmeticError(f"Direct and basis E/F/T disagree: {errors}")
    return direct


def rigid_fit(scan, width, seed):
    model, widths, selected = checkpoint(scan, width, seed)
    basis = element_features(model, scan, widths, scan.z == scan.species.index(1))
    matrix, target = design(scan, basis)
    coeff, _, rank, singular = np.linalg.lstsq(matrix, target, rcond=None)
    h_null = np.linalg.svd(matrix[:, 4:], full_matrices=False)[2][-1]
    if h_null[np.abs(h_null).argmax()] < 0:
        h_null *= -1
    null = np.r_[np.zeros(4), h_null]
    full_null = np.linalg.svd(matrix, full_matrices=False)[2][-1]
    overlap = abs(float(full_null @ null))
    response = [float(np.max(np.abs(block @ null))) for block in basis]
    if rank != 7 or overlap < 1 - 1e-9 or max(response) > 1e-10:
        raise ArithmeticError("The null direction is not purely hydrogen on the rigid scan")
    values = check_replay(scan, model, widths, basis, coeff)
    energy, force, torque = values
    result = diagnostics(scan.degrees, np.column_stack((energy,torque)),
                         np.column_stack((scan.energy,scan.torque)), scan.split == "test")
    result.update(weights=coeff.tolist(), null=null.tolist(), sha256=selected["sha256"],
                  path=selected["path"], epoch=selected["best_epoch"], rank=int(rank),
                  singular_values=singular.tolist(), abs_overlap_full_null_with_H_null=overlap,
                  max_abs_rigid_null_E_F_T=response, joint_loss=float(np.linalg.norm(matrix@coeff-target)**2))
    for split in ("train", "test"):
        idx = scan.indices(split)
        result[split] = score(scan, idx, tuple(v[idx] for v in values))
    return result


def lock():
    scan = Scan(DATA, "cpu", bond_only=True)
    ref = np.column_stack((scan.energy, scan.torque))
    result = dict(data_sha256=scan.fingerprint, convention="4 total weights then 4 H offsets, minimum norm",
                  train_angles=scan.degrees[scan.indices("train")].tolist(),
                  reference=diagnostics(scan.degrees, ref, ref, scan.split == "test"),
                  models={width: {seed:rigid_fit(scan,width,seed) for seed in SEEDS} for width in SOURCES})
    save("locked.json", result)


def stretch_data(scan):
    blocks = []
    for name in ("training","blind","reference"):
        path = STRETCH / f"stretch_{name}.npz"
        meta = json.loads(path.with_suffix(".json").read_text())
        if digest(path) != meta["holdout_sha256"] or meta["scan_sha256"] != scan.fingerprint:
            raise ValueError(f"Stretch data hash mismatch: {path}")
        with np.load(path) as data:
            blocks.append({key:data[key].copy() for key in
                           ("pos","tangent","angle_deg","length_A","stretch_energy_eV","force_eV_A")})
    return {key:np.concatenate([b[key] for b in blocks]) for key in blocks[0]}


def stretch_features(scan, model, widths, data):
    # Each stretch and its rigid counterpart share one anchor, so any per-scan constants cancel.
    extended = copy(scan)
    extended.pos = torch.cat((scan.pos,torch.from_numpy(data["pos"])))
    extended.tangent = torch.cat((scan.tangent,torch.from_numpy(data["tangent"])))
    basis = element_features(model, extended, widths, scan.z == scan.species.index(1))
    n = len(scan.pos)
    ids = np.searchsorted(scan.degrees, data["angle_deg"])
    np.testing.assert_array_equal(scan.degrees[ids], data["angle_deg"])
    return extended, basis, (basis[0][n:]-basis[0][ids],basis[1][n:],basis[2][n:])


def error_summary(data, idx, coeff, stretch, force_response):
    stretch_energy, force, torque = (block[idx] @ coeff for block in stretch)
    energy_error = stretch_energy - data["stretch_energy_eV"][idx]
    delta_f = (force - data["force_eV_A"][idx]).reshape(len(idx), -1)
    torque_error = torque - (data["force_eV_A"][idx] * data["tangent"][idx]).sum((1,2))
    response = force_response[idx].reshape(len(idx), -1)
    # One scalar for the entire set: the force-error component perpendicular to
    # the stacked null response is an invariant lower bound, for diagnosis only.
    unit = response.ravel() / np.linalg.norm(response)
    orth = delta_f.ravel() - (delta_f.ravel() @ unit) * unit
    return dict(n=len(idx), stretch_energy_mae_meV=float(1000*np.abs(energy_error).mean()),
                force_mae_eV_A=float(np.abs(delta_f).mean()), force_rmse_eV_A=float(np.mean(delta_f**2)**.5),
                single_scalar_force_rmse_floor_eV_A=float(np.mean(orth**2)**.5),
                torque_mae_eV_rad=float(np.abs(torque_error).mean()))


def stretches():
    scan = Scan(DATA, "cpu", bond_only=True)
    locked = json.loads((OUT/"locked.json").read_text())
    if locked["data_sha256"] != scan.fingerprint:
        raise ValueError("Rigid scan hash mismatch")
    data = stretch_data(scan)
    lengths, angles = data["length_A"], data["angle_deg"]
    calibration, = np.flatnonzero((lengths == 1.490) & (angles == 100))
    units = np.arange(len(lengths))
    splits = {f"{r:.3f}":units[(lengths == r) & (units != calibration)] for r in np.unique(lengths)}
    splits.update(primary8=units[np.isin(lengths, [1.455,1.495])],
                  other_lengths=units[lengths != 1.490], remaining29=units[units != calibration])
    if (len(splits["primary8"]),len(splits["other_lengths"]),len(splits["remaining29"])) != (8,25,29):
        raise ValueError("Unexpected evaluation grid")
    raw, calibrated, rows = {}, {}, []
    for width, group in locked["models"].items():
        raw[width], calibrated[width] = {}, {}
        for seed, fit in group.items():
            model, widths, selected = checkpoint(scan,width,int(seed))
            if fit["sha256"] != selected["sha256"]:
                raise ValueError("Frozen weights refer to a different checkpoint")
            ext, basis, stretch = stretch_features(scan, model, widths, data)
            w, null = np.array(fit["weights"]), np.array(fit["null"])
            response = stretch[1] @ null
            direction = response[calibration].ravel()
            rigid_floor = fit["max_abs_rigid_null_E_F_T"][1]
            if np.linalg.norm(direction) <= 1e4 * max(rigid_floor, np.finfo(float).eps):
                raise ArithmeticError("Force response too small to calibrate the null")
            # Evaluate the unaltered locked weights before using the single calibration label.
            raw[width][seed] = {s:error_summary(data,idx,w,stretch,response) for s,idx in splits.items()}
            residual = data["force_eV_A"][calibration] - stretch[1][calibration] @ w
            lam = float(direction @ residual.ravel() / (direction @ direction))
            updated = w + lam*null
            np.testing.assert_allclose(direction @ (stretch[1][calibration]@updated-data["force_eV_A"][calibration]).ravel(),
                                       0, atol=1e-8)
            after = {s:error_summary(data,idx,updated,stretch,response) for s,idx in splits.items()}
            for weights in (w,updated):
                check_replay(ext, model, widths, basis, weights)
            calibrated[width][seed] = dict(scalar=lam, updated_weights=updated.tolist(), splits=after,
                calibration_force_response_l2=float(np.linalg.norm(direction)),
                max_rigid_E_F_T_change=(abs(lam)*np.array(fit["max_abs_rigid_null_E_F_T"])).tolist(),
                max_abs_null_torque_on_stretch=float(np.abs(stretch[2] @ null).max()))
            for i in units:
                bf = response[i].ravel()
                row = dict(width=width,seed=seed,length_A=lengths[i],angle_deg=angles[i],
                           calibration=bool(i == calibration),null_force_l2=float(np.linalg.norm(bf)),
                           null_stretch_energy=float(stretch[0][i]@null),
                           ref_stretch_eV=data["stretch_energy_eV"][i],
                           ref_torque_eV_rad=float((data["force_eV_A"][i]*data["tangent"][i]).sum()))
                for label, weights in (("rigid_fit",w),("one_point",updated)):
                    row[label+"_stretch_eV"]=float(stretch[0][i]@weights)
                    row[label+"_torque_eV_rad"]=float(stretch[2][i]@weights)
                    row[label+"_force_mae_eV_A"]=float(np.abs(stretch[1][i]@weights-data["force_eV_A"][i]).mean())
                rows.append(row)
    save("uncalibrated.json",dict(locked_sha256=digest(OUT/"locked.json"), models=raw))
    save("one_point.json",dict(locked_sha256=digest(OUT/"locked.json"),calibration_angle=100,
                               calibration_length_A=1.490,fit_target="12 Cartesian force components",models=calibrated))
    with (OUT/"stretch_predictions.csv").open("w",newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("lock","stretch"))
    args = parser.parse_args()
    torch.set_num_threads(1)
    OUT.mkdir(exist_ok=True,parents=True)
    if args.stage == "lock":
        lock()
    else:
        stretches()
