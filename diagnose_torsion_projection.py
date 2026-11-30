"""Decompose the shallow-well torque residual of the two frozen seed-45 models."""
import csv
import hashlib
import json
from pathlib import Path

import numpy as np
import torch

from compare_bond_models import ROOT, RESULTS, read_model_predictions
from score_torsion_multiscale import MODELS, columns, read_features
from torsion_train import split_at

OUTPUT = RESULTS / "torsion_projection"
SEED = 45


def local_projection(design, target, original_weights):
    """Use the raw derivatives, a Euclidean metric and the full numerical column space."""
    u, singular, vt = np.linalg.svd(design, full_matrices=False)
    tolerance = max(design.shape) * np.finfo(design.dtype).eps * singular[0]
    rank = int((singular > tolerance).sum())
    basis = u[:, :rank]
    coefficients = basis.T @ target
    projected = basis @ coefficients
    optimal_weights = vt[:rank].T @ (coefficients / singular[:rank])
    np.testing.assert_allclose(design @ optimal_weights, projected, rtol=0, atol=1e-10)

    original = design @ original_weights
    residual = target - projected
    gap = projected - original
    current_residual = target - original
    total = float(current_residual @ current_residual)
    floor, readout_gap = float(residual @ residual), float(gap @ gap)
    np.testing.assert_allclose(total, floor + readout_gap, rtol=1e-12, atol=1e-15)

    normalized = design / np.linalg.norm(design, axis=0)
    normalized_s = np.linalg.svd(normalized, compute_uv=False)
    details = dict(
        samples=len(target), rank=rank, svd_tolerance=tolerance,
        singular_values=singular.tolist(), condition_number=singular[0]/singular[rank - 1],
        normalized_columns_s2_over_s1=normalized_s[1]/normalized_s[0],
        current_weights=original_weights.tolist(), current_weight_norm=np.linalg.norm(original_weights),
        projected_weights=optimal_weights.tolist(), projected_weight_norm=np.linalg.norm(optimal_weights),
        local_sse_total=total, local_sse_outside_span=floor, local_sse_readout_gap=readout_gap,
        local_sse_fraction_outside_span=floor/total, local_cross_term_twice=2*float(residual @ gap),
        local_current_rmse=np.sqrt(total/len(target)), local_projection_rmse=np.sqrt(floor/len(target)),
        local_readout_gap_rms=np.sqrt(readout_gap/len(target)), local_reference_rms=np.linalg.norm(target)/np.sqrt(len(target)),
        truncated_svd=[])
    for keep in range(1, rank + 1):
        fitted = u[:, :keep] @ coefficients[:keep]
        weights = vt[:keep].T @ (coefficients[:keep] / singular[:keep])
        details["truncated_svd"].append(dict(kept=keep, rmse=np.linalg.norm(target-fitted)/np.sqrt(len(target)),
                                             weight_norm=np.linalg.norm(weights)))
    return optimal_weights, details


def curve_metrics(pred, reference, angles, regions):
    minimum = pred[:, 0].argmin()
    metrics = dict(
        scan_min_angle_deg=float(angles[minimum]),
        e180_minus_own_min_meV=1000*(pred[-1, 0] - pred[minimum, 0]),
        e180_minus_128_meV=1000*(pred[-1, 0] - pred[angles == 128, 0].item()),
        torque_136_eV_rad=pred[angles == 136, 1].item(), regions={})
    for name, mask in regions.items():
        e_mae, t_mae = np.mean(np.abs(pred[mask] - reference[mask]), axis=0)
        metrics["regions"][name] = dict(n=int(mask.sum()), energy_mae_meV=1000*e_mae,
                                        torque_mae_eV_rad=t_mae)
    return metrics


def main():
    with np.load(ROOT / "data" / "torsion_scan.npz") as scan:
        angles = scan["angle_deg"]
        reference = np.column_stack((scan["energy"] - scan["energy"][0],
                                     (scan["force"] * scan["tangent"]).sum(axis=(1, 2))))
    np.testing.assert_array_equal(angles, np.arange(0, 181, 2))
    splits = np.array([split_at(a) for a in angles])
    local = (angles >= 112) & (angles <= 136)
    assert local.sum() == 13 and np.all(splits[local] == "test")
    regions = dict(well_112_136=local, low_0_110=angles <= 110,
                   other_test_38_60=(angles >= 38) & (angles <= 60), full_grid=np.ones_like(local),
                   outside_window=~local, train=splits == "train", val=splits == "val")

    output = dict(seed=SEED, energy_anchor_deg=0, local_angles_deg=angles[local].tolist(), models={})
    records = []
    for name, (checkpoint_folder, feature_folder) in MODELS.items():
        chosen = json.loads((RESULTS / checkpoint_folder / "selection.json").read_text())[str(SEED)]
        checkpoint = ROOT / chosen["path"]
        assert hashlib.sha256(checkpoint.read_bytes()).hexdigest() == chosen["sha256"]
        saved = torch.load(checkpoint, map_location="cpu", weights_only=True)
        original_weights = saved["state_dict"]["readout.weight"].numpy().ravel()

        rows = read_features(feature_folder)[SEED]
        np.testing.assert_array_equal(columns(rows, ["angle_deg"]).ravel(), angles)
        np.testing.assert_array_equal([r["split"] for r in rows], splits)
        np.testing.assert_allclose(columns(rows, ["ref_energy_eV", "ref_torque_eV_rad"]),
                                   reference, rtol=0, atol=1e-12)
        z = columns(rows, [f"Z{c}" for c in range(1, 5)])
        relative_z = z - z[0]
        design = -columns(rows, [f"dZ{c}_dphi_rad" for c in range(1, 5)])
        optimal, details = local_projection(design[local], reference[local, 1], original_weights)
        original = np.column_stack((relative_z @ original_weights, design @ original_weights))
        exported = read_model_predictions(checkpoint_folder, angles, reference, splits)[SEED]
        np.testing.assert_allclose(original, exported, rtol=0, atol=1e-10)
        projected = np.column_stack((relative_z @ optimal, design @ optimal))
        details.update(checkpoint_sha256=chosen["sha256"], checkpoint_epoch=saved["epoch"],
                       current=curve_metrics(original, reference, angles, regions),
                       local_oracle=curve_metrics(projected, reference, angles, regions))
        output["models"][name] = details
        for i, angle in enumerate(angles):
            records.append(dict(model=name, seed=SEED, angle_deg=angle, split=splits[i],
                                in_projection_window=int(local[i]), reference_energy_eV=reference[i, 0],
                                current_energy_eV=original[i, 0], projected_energy_eV=projected[i, 0],
                                reference_torque_eV_rad=reference[i, 1], current_torque_eV_rad=original[i, 1],
                                projected_torque_eV_rad=projected[i, 1]))
    OUTPUT.mkdir(exist_ok=True)
    (OUTPUT / "metrics.json").write_text(json.dumps(output, indent=2, allow_nan=False) + "\n")
    with (OUTPUT / "predictions.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=records[0])
        writer.writeheader()
        writer.writerows(records)


if __name__ == "__main__":
    main()
