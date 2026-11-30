"""Audit matched MD22 projections of frozen, identically initialized AtomField models."""
import csv
import json

import numpy as np
import torch

from benchmark_large_training import file_sha
from benchmark_md22_spherical import INITIAL, OUT, PANELS, SEEDS
from init_field_provenance import state_fingerprint
from summarize_field_training_ablation import labels, predict_errors


def read(path):
    return json.loads(path.read_text())


def paired_interval(error_by_seed):
    """Resample contiguous test-frame positions jointly for all three seeds."""
    n = len(error_by_seed[0])
    rng = np.random.default_rng(20261128)
    start = rng.integers(n, size=(4096, n // 4))
    blocks = (start[:, :, None] + np.arange(4)) % n
    mean_by_frame = np.mean(error_by_seed, axis=0)
    samples = mean_by_frame[blocks].mean((1, 2))
    return np.percentile(samples, [2.5, 97.5]).tolist()


def field_fingerprint(checkpoint):
    field_state = {key.removeprefix("base.field."): value
                   for key, value in checkpoint["state_dict"].items() if key.startswith("base.field.")}
    return state_fingerprint(field_state)


def audit(panel, seed, data):
    radial_dir = OUT / panel / f"seed{seed}"
    full_dir = INITIAL / panel / f"seed{seed}" / "quadratic"
    ref = read(full_dir / "metrics.json")
    radial = read(radial_dir / "metrics.json")
    assert radial["data_sha256"] == ref["data_sha256"] == data["sha"]
    assert radial["split_frame_sha256"] == ref["split_frame_sha256"] == data["split_hashes"]
    assert radial["initial_state_sha256"] == ref["initial_state_sha256"]
    assert radial["checkpoint_sha256"] == file_sha(radial_dir / "refit.pt")
    assert radial["full_fitted_checkpoint_sha256"] == file_sha(full_dir / "refit.pt")
    fullck = torch.load(full_dir / "refit.pt", map_location="cpu", weights_only=True)
    radck = torch.load(radial_dir / "refit.pt", map_location="cpu", weights_only=True)
    assert field_fingerprint(fullck) == field_fingerprint(radck) == radial["field_sha256"]
    assert radial["inner"]["n_train"] == 256
    assert radial["inner"]["stationarity"] < 1e-7
    assert radial["reloaded_objective_discrepancy"] < .001

    settings = radial["spherical_settings"]
    check = radial["validation_quadrature_check"]
    assert check["config"]["radial_order"] > settings["radial_order"]
    assert check["config"]["angular_order"] > settings["angular_order"]
    assert check["config"]["grid_step"] < settings["grid_step"]
    row = dict(
        panel=panel, seed=seed, rank=radial["inner"]["rank"],
        shell_wall_s=read(radial_dir / "timing.json")["wall_seconds"],
        shell_train_objective=radial["splits"]["train"]["joint_loss"],
        high_order_max_val_mean_delta_force_eV_A=max(check["mean_abs_delta_force_eV_A"]),
        high_order_max_val_abs_delta_eV=max(check["abs_delta_energy_eV"]),
        high_order_max_val_fixed_head_mean_delta_force_eV_A=max(
            v["mean_abs_delta_force_eV_A"] for v in check["unchanged_head_validation"]),
    )
    methods = {
        "full_optimal": (full_dir, "test_predictions.npz", ref["splits"]["test"]),
        "spherical_full_head": (radial_dir, "same_head_test_predictions.npz", radial["unchanged_head_test"]),
        "spherical_optimal": (radial_dir, "test_predictions.npz", radial["splits"]["test"]),
    }
    errors, predictions = {}, {}
    for name, (directory, filename, reported) in methods.items():
        metrics, errors[name] = predict_errors(directory, data, reported, filename)
        row[name + "_F"] = metrics["force_mae_eV_A"]
        row[name + "_E"] = metrics["energy_mae_eV"]
        with np.load(directory / filename) as a:
            predictions[name] = (a["energy_eV"].astype(float), a["force_eV_A"].astype(float))
    base_e, base_f = predictions["full_optimal"]
    for name in ("spherical_full_head", "spherical_optimal"):
        e, f = predictions[name]
        row[name + "_delta_F_vs_full"] = row[name + "_F"] - row["full_optimal_F"]
        row[name + "_delta_E_vs_full"] = row[name + "_E"] - row["full_optimal_E"]
        row[name + "_changed_prediction_F"] = float(np.abs(f - base_f).mean())
        row[name + "_changed_prediction_E"] = float(np.abs(e - base_e).mean())
        delta_e = e - base_e
        row[name + "_centered_prediction_change_E"] = float(np.abs(delta_e - delta_e.mean()).mean())
    return row, errors


def main():
    rows, panels = [], {}
    for panel in PANELS:
        data = labels(panel)
        group, frame_deltas = [], []
        for seed in SEEDS:
            row, errors = audit(panel, seed, data)
            group.append(row)
            frame_deltas.append(errors["spherical_optimal"] - errors["full_optimal"])
        rows.extend(group)
        deltas = [r["spherical_optimal_delta_F_vs_full"] for r in group]
        means = {key: float(np.mean([r[key] for r in group]))
                 for key in group[0] if key not in ("panel", "seed")}
        panels[panel] = dict(
            means=means,
            shell_minus_full_own_head_delta_F=deltas,
            full_own_head_wins_force=int(np.count_nonzero(np.array(deltas) > 0)),
            shell_minus_full_own_head_delta_F_ci95=paired_interval(frame_deltas),
        )
    with (OUT / "paired.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    output = dict(
        seeds=SEEDS, panels=panels,
        comparison="Independent train-only optima under identical frozen initialization; "
                   "separate unchanged-full-head shell intervention.",
        uncertainty="95% paired 4-frame circular block bootstrap conditional on these three seeds and test frames.",
        units="F in eV/angstrom per Cartesian component; energy in eV/molecule; "
              "shell time is GPU1 and includes high-order checks.",
    )
    (OUT / "summary.json").write_text(json.dumps(output, indent=2) + "\n")
    print("Verified nine full/spherical/fixed-head pairs.")


if __name__ == "__main__":
    main()
