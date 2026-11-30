"""Score the preregistered width comparison on the original rigid HOOH scan."""
import csv
import hashlib
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

from compare_bond_models import ROOT, RESULTS, diagnostics, read_model_predictions
from refit_bond_readout import normed_slope_spectrum
from torsion_train import SEEDS, split_at


OUTPUT = RESULTS / "torsion_multiscale"
MODELS = {
    "shared": ("torsion_bond", "readout_bond"),
    "distinct": ("torsion_multiscale", "torsion_multiscale"),
}


def read_features(directory):
    with (RESULTS / directory / "predictions.csv").open() as handle:
        rows = list(csv.DictReader(handle))
    if {int(row["seed"]) for row in rows} != set(SEEDS):
        raise ValueError(f"Unexpected seeds in {directory}")
    return {seed: sorted((row for row in rows if int(row["seed"]) == seed),
                         key=lambda row: float(row["angle_deg"])) for seed in SEEDS}


def columns(records, names):
    values = np.array([[float(r[n]) for n in names] for r in records])
    if not np.isfinite(values).all():
        raise ValueError(f"Nonfinite values in {names}")
    return values


def five_point(values, step):
    return (values[:-4] - 8 * values[1:-3] + 8 * values[3:-1] - values[4:]) / (12 * step)


def score_model(name, angles, splits, reference):
    folder, features_folder = MODELS[name]
    directory = RESULTS / folder
    predictions = read_model_predictions(folder, angles, reference, splits)
    features = read_features(features_folder)
    selections = json.loads((directory / "selection.json").read_text())
    baseline = json.loads((RESULTS / "readout_bond" / "metrics.json").read_text())["models"]
    test, train = splits == "test", splits == "train"
    well = (angles >= 112) & (angles <= 136)
    results, curves = {}, {}
    for seed in SEEDS:
        records = features[seed]
        np.testing.assert_array_equal(columns(records, ["angle_deg"])[:, 0], angles)
        np.testing.assert_array_equal([r["split"] for r in records], splits)
        np.testing.assert_allclose(columns(records, ["ref_energy_eV", "ref_torque_eV_rad"]),
                                   reference, rtol=0, atol=1e-10)
        state = selections[str(seed)]
        checkpoint = Path(state["path"])
        if not checkpoint.is_absolute():
            checkpoint = ROOT / checkpoint
        if hashlib.sha256(checkpoint.read_bytes()).hexdigest() != state["sha256"]:
            raise ValueError(f"Checkpoint hash mismatch: {checkpoint}")
        weights = torch.load(checkpoint, map_location="cpu",
                             weights_only=True)["state_dict"]["readout.weight"].numpy().ravel()
        z = columns(records, [f"Z{j}" for j in range(1, 5)])
        slopes = columns(records, [f"dZ{j}_dphi_rad" for j in range(1, 5)])
        predicted = predictions[seed]
        projected = np.column_stack(((z - z[0]) @ weights, -slopes @ weights))
        np.testing.assert_allclose(projected, predicted, rtol=0, atol=1e-9)
        reconstruction = np.max(np.abs(projected - predicted), axis=0)
        step = np.deg2rad(angles[1] - angles[0])
        torque_fd_error = np.max(np.abs(five_point(predicted[:, 0], step) + predicted[2:-2, 1]))
        spectrum_train = normed_slope_spectrum(slopes[train])
        spectrum_well = normed_slope_spectrum(slopes[well])
        if name == "shared":
            previous = baseline[str(seed)]
            np.testing.assert_allclose(spectrum_train, previous["normalized_train_slope_spectrum"])
            np.testing.assert_allclose(spectrum_well, previous["normalized_well_slope_spectrum"])
            force_mae = previous["original"]["test"]["cartesian_force_mae_eV_A"]
        else:
            force_mae = columns(records, ["cartesian_force_mae_eV_A"])[test].mean()
        i128, i136, i180 = (angles.tolist().index(i) for i in (128, 136, 180))
        abs_torque = np.abs(slopes[well] * weights).sum(axis=0)
        result = dict(
            channel_well_abs_torque_fraction=(abs_torque / abs_torque.sum()).tolist(),
            channel_torque_136_eV_rad=(-slopes[i136] * weights).tolist(),
            channel_delta_180_128_meV=(1000 * (z[i180] - z[i128]) * weights).tolist(),
            **diagnostics(angles, predicted, reference, test),
            test_force_mae_eV_A=float(force_mae),
            train_slope_spectrum=spectrum_train.tolist(),
            well_slope_spectrum=spectrum_well.tolist(),
            max_energy_reconstruction_diff_eV=float(reconstruction[0]),
            max_torque_reconstruction_diff_eV_rad=float(reconstruction[1]),
            interior_five_point_torque_max_error_eV_rad=float(torque_fd_error),
        )
        for band, low, high in (("38_60", 38, 60), ("112_136", 112, 136)):
            mask = (angles >= low) & (angles <= high)
            e_mae, t_mae = np.abs(predicted[mask] - reference[mask]).mean(axis=0)
            result[f"energy_mae_{band}_meV"] = float(1000 * e_mae)
            result[f"torque_mae_{band}_eV_rad"] = float(t_mae)
        results[seed] = result
        curves[seed] = (predicted, slopes)
    return results, curves


def plot(angles, reference, curves, scores):
    zoom = angles >= 104
    well = (angles >= 112) & (angles <= 136)
    i128 = angles.tolist().index(128)
    fig, axes = plt.subplots(4, 3, figsize=(10.4, 8.2), sharey="row", layout="constrained")
    colors = {"shared": "#22759b", "distinct": "#b5401e"}
    labels = {"shared": "Shared width", "distinct": "Distinct widths"}
    channels = ["#2c65a4", "#d28919", "#17856a", "#8d54a0"]
    for col, seed in enumerate(SEEDS):
        for row, ax in enumerate(axes[:, col]):
            ax.spines[["top", "right"]].set_visible(False)
            ax.grid(axis="y", alpha=.17)
            if row < 2:
                ax.axvspan(112, 136, color="#a9c5d5", alpha=.23)
                ax.axhline(0, color="0.4", linewidth=.6)
                ax.axvline(136 if row else 128, color="0.5", lw=.7, ls=":")
                ax.set_xticks([112, 128, 136, 156, 180])
                ax.set_xlim(104, 181)
            else:
                ax.set_xticks([112, 120, 128, 136])
                ax.set_xlim(112, 136)
        axes[0, col].set_title(f"Seed {seed}")
        for name in MODELS:
            predicted, slopes = curves[name][seed]
            for values, row in ((1000 * (predicted[:, 0] - predicted[i128, 0]), 0),
                                (predicted[:, 1], 1)):
                axes[row, col].plot(angles[zoom], values[zoom], color=colors[name], lw=1.7,
                                    label=labels[name])
            row = 2 if name == "shared" else 3
            for j, slope in enumerate(slopes[well].T):
                # Orient and normalize each column for display only; SVD uses its original sign.
                normed = slope / np.linalg.norm(slope)
                sign = np.sign(normed[np.argmax(abs(normed))])
                axes[row, col].plot(angles[well], normed * sign, color=channels[j], lw=1.7,
                                    label=f"ch. {j + 1}")
            ratio = scores[name][seed]["well_slope_spectrum"][1]
            axes[row, col].set_title(f"$s_2/s_1$ = {100 * ratio:.2f}%", fontsize=9, pad=2)
        for values, row in ((1000 * (reference[:, 0] - reference[i128, 0]), 0),
                            (reference[:, 1], 1)):
            axes[row, col].plot(angles[zoom], values[zoom], color="0.12", lw=1.7, ls="--",
                                label="PBE0")
        axes[3, col].set_xlabel("Dihedral angle (degrees)")
    axes[0, 0].set_ylabel("E(φ) − E(128°)\n(meV)")
    axes[1, 0].set_ylabel("Torque\n(eV/rad)")
    axes[2, 0].set_ylabel("Shared width\nscaled dZ/dφ")
    axes[3, 0].set_ylabel("Distinct widths\nscaled dZ/dφ")
    labels1, text1 = axes[0, 0].get_legend_handles_labels()
    labels2, text2 = axes[3, 0].get_legend_handles_labels()
    fig.legend(labels1 + labels2, text1 + text2, ncol=7, loc="outside lower center",
               fontsize=8, frameon=False)
    fig.savefig(OUTPUT / "comparison.png", dpi=185)
    plt.close(fig)


def main():
    with np.load(ROOT / "data" / "torsion_scan.npz") as scan:
        angles = scan["angle_deg"]
        reference = np.column_stack((scan["energy"] - scan["energy"][0],
                                     (scan["force"] * scan["tangent"]).sum(axis=(1, 2))))
    np.testing.assert_array_equal(angles, np.arange(0, 181, 2))
    splits = np.array([split_at(angle) for angle in angles])
    scores, curves = {}, {}
    rows = []
    for name in MODELS:
        scores[name], curves[name] = score_model(name, angles, splits, reference)
        for seed, result in scores[name].items():
            row = {"model": name, "seed": seed}
            for key, value in result.items():
                if key in ("train_slope_spectrum", "well_slope_spectrum"):
                    row.update({f"{key}_s{i+1}_over_s1": x for i, x in enumerate(value)})
                elif key.startswith("channel_"):
                    row.update({f"{key}_ch{i+1}": x for i, x in enumerate(value)})
                else:
                    row[key] = value
            rows.append(row)
    summary = {
        "reference": diagnostics(angles, reference, reference, splits == "test"),
        "test_angles_deg": angles[splits == "test"].tolist(),
        "models": {},
    }
    for name, by_seed in scores.items():
        means = {k: float(np.mean([r[k] for r in by_seed.values()]))
                 for k in ("test_energy_mae_meV", "test_torque_mae_eV_rad", "test_force_mae_eV_A")}
        summary["models"][name] = {"three_seed_means": means, "by_seed": by_seed}
    OUTPUT.mkdir(parents=True, exist_ok=True)
    (OUTPUT / "comparison.json").write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n")
    with (OUTPUT / "comparison.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    plot(angles, reference, curves, scores)


if __name__ == "__main__":
    main()
