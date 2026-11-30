"""Score the matched HOOH bond-graph predictions against the quantum scan."""
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from torsion_train import SEEDS, TEST_BANDS, split_at


ROOT = Path(__file__).resolve().parent
RESULTS = ROOT / "results"
SOURCES = {
    "atomfield": "torsion_bond",
    "atomfield_refit": "readout_bond",
    "painn": "painn_bond",
}
LABELS = {
    "atomfield": "AtomField",
    "atomfield_refit": "AtomField, refitted readout",
    "painn": "PaiNN",
}
OUTPUT = RESULTS / "torsion_compare"


def read_model_predictions(folder, angles, reference, splits):
    with (RESULTS / folder / "predictions.csv").open() as handle:
        records = list(csv.DictReader(handle))
    if {int(r["seed"]) for r in records} != set(SEEDS):
        raise ValueError(f"{folder}: unexpected set of seeds")
    by_seed = {}
    for seed in SEEDS:
        rows = sorted((r for r in records if int(r["seed"]) == seed),
                      key=lambda r: float(r["angle_deg"]))
        observed_angles = [float(r["angle_deg"]) for r in rows]
        np.testing.assert_array_equal(observed_angles, angles)
        np.testing.assert_array_equal([r["split"] for r in rows], splits)
        ref = np.array([[r["ref_energy_eV"], r["ref_torque_eV_rad"]]
                        for r in rows], dtype=np.float64)
        np.testing.assert_allclose(ref, reference, rtol=0, atol=1e-10)
        pred = np.array([[r["pred_energy_eV"], r["pred_torque_eV_rad"]]
                         for r in rows], dtype=np.float64)
        if not np.isfinite(pred).all() or abs(pred[0, 0]) > 1e-8:
            raise ValueError(f"{folder}, seed {seed}: invalid or unanchored predictions")
        by_seed[seed] = pred
    return by_seed


def diagnostics(angles, values, target, test):
    energy, torque = values.T
    minimum = int(np.argmin(energy))
    i128 = angles.tolist().index(128)
    i136 = angles.tolist().index(136)
    i180 = angles.tolist().index(180)
    energy_mae, torque_mae = np.abs(values[test] - target[test]).mean(axis=0)
    return {
        "scan_min_deg": float(angles[minimum]),
        "delta_180_128_meV": float(1000 * (energy[i180] - energy[i128])),
        "end_minus_own_min_meV": float(1000 * (energy[i180] - energy[minimum])),
        "torque_136_eV_rad": float(torque[i136]),
        "torque_136_sign": int(np.sign(torque[i136])),
        "test_energy_mae_meV": float(1000 * energy_mae),
        "test_torque_mae_eV_rad": float(torque_mae),
    }


def plot_curves(angles, target, predictions):
    zoom = angles >= 104
    selected = angles[zoom]
    i128 = angles.tolist().index(128)
    colors = ["#b44735", "#305da8", "#58772e"]
    fig, axes = plt.subplots(2, 3, figsize=(12, 5.7), sharex=True,
                             sharey="row", layout="constrained")
    for col, (model, by_seed) in enumerate(predictions.items()):
        for row, ax in enumerate(axes[:, col]):
            for lo, hi in TEST_BANDS:
                if hi >= selected[0]:
                    ax.axvspan(max(selected[0], lo), hi, color="#8fb1ce",
                               alpha=0.24, lw=0, zorder=0)
            ax.axhline(0, color="#777777", lw=0.8, zorder=1)
            for seed, color in zip(SEEDS, colors):
                pred = by_seed[seed]
                curve = 1000 * (pred[:, 0] - pred[i128, 0]) if row == 0 else pred[:, 1]
                ax.plot(selected, curve[zoom], color=color, lw=1.7, label=f"Seed {seed}")
            ref = 1000 * (target[:, 0] - target[i128, 0]) if row == 0 else target[:, 1]
            ax.plot(selected, ref[zoom], color="#222222", lw=2, ls="--", label="PBE0")
            ax.spines[["top", "right"]].set_visible(False)
            ax.grid(axis="y", alpha=0.15)
            ax.set_xlim(104, 181)
            ax.set_xticks([112, 128, 136, 156, 180])
            if row == 0:
                ax.set_title(LABELS[model])
            else:
                ax.set_xlabel("Dihedral angle (degrees)")
                ax.axvline(136, ls=":", lw=1, color="#666666", zorder=1)
    axes[0, 0].set_ylabel("E(φ) − E(128°)  (meV)")
    axes[1, 0].set_ylabel("Torque  (eV/rad)")
    fig.legend(*axes[0, 0].get_legend_handles_labels(), loc="outside lower center",
               ncol=4, frameon=False)
    fig.suptitle("HOOH bond graph, trans side   ·   shaded interval held out",
                 fontsize=13)
    fig.savefig(OUTPUT / "curves.png", dpi=180)
    plt.close(fig)


def main():
    with np.load(ROOT / "data" / "torsion_scan.npz") as scan:
        angles = scan["angle_deg"]
        reference = np.column_stack((scan["energy"] - scan["energy"][0],
                                     (scan["force"] * scan["tangent"]).sum(axis=(1, 2))))
    np.testing.assert_array_equal(angles, np.arange(0, 181, 2))
    splits = np.array([split_at(angle) for angle in angles])
    test = splits == "test"
    predictions = {name: read_model_predictions(folder, angles, reference, splits)
                   for name, folder in SOURCES.items()}
    result = {"reference": diagnostics(angles, reference, reference, test),
              "test_angles_deg": angles[test].tolist(), "models": {}}
    rows = []
    for name, by_seed in predictions.items():
        records = [dict(model=name, seed=seed,
                        **diagnostics(angles, values, reference, test))
                   for seed, values in by_seed.items()]
        rows.extend(records)
        result["models"][name] = {
            "mean_test_energy_mae_meV": float(np.mean([r["test_energy_mae_meV"] for r in records])),
            "mean_test_torque_mae_eV_rad": float(np.mean([r["test_torque_mae_eV_rad"] for r in records])),
            "by_seed": {r["seed"]: {k: v for k, v in r.items() if k not in ("model", "seed")}
                        for r in records},
        }
    OUTPUT.mkdir(exist_ok=True)
    (OUTPUT / "metrics.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    with (OUTPUT / "metrics.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    plot_curves(angles, reference, predictions)


if __name__ == "__main__":
    main()
