"""Show the seed-45 well profiles alongside Cartesian force errors for every matched seed."""
import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "results" / "torsion_changes"
SEEDS = (43, 44, 45)
MODELS = ("original", "long", "linear", "quadratic")
COLORS = {"original": "#627683", "long": "#087e72", "linear": "#8462a0", "quadratic": "#c2571b"}
LABELS = {"original": "Joint, ≤200 ep.", "long": "Joint, ≤1,000 ep.",
          "linear": "Frozen, linear", "quadratic": "Frozen, quadratic"}


def get_series(rows, angles, force_ref, split_ref):
    rows = sorted(rows, key=lambda r: float(r["angle_deg"]))
    np.testing.assert_array_equal([float(r["angle_deg"]) for r in rows], angles)
    np.testing.assert_array_equal([r["split"] for r in rows], split_ref)
    ref = np.array([[float(r["ref_energy_eV"]), float(r["ref_torque_eV_rad"])] for r in rows])
    np.testing.assert_allclose(ref, force_ref, atol=1e-10, rtol=0)
    pred = np.array([[float(r["pred_energy_eV"]), float(r["pred_torque_eV_rad"]),
                      float(r["cartesian_force_mae_eV_A"])] for r in rows])
    if not np.isfinite(pred).all() or np.any(pred[:, 2] < 0):
        raise ValueError("Non-finite predictions or negative force MAE")
    return pred


def load_curves():
    with (OUT / "head" / "predictions.csv").open() as f:
        heads = list(csv.DictReader(f))
    with (OUT / "long" / "predictions.csv").open() as f:
        long = list(csv.DictReader(f))
    with np.load(ROOT / "data" / "torsion_scan.npz") as data:
        angles = data["angle_deg"]
        reference = np.column_stack((data["energy"] - data["energy"][0],
                                     (data["force"] * data["tangent"]).sum(axis=(1, 2))))
    with (ROOT / "results" / "torsion_bond" / "predictions.csv").open() as f:
        old = sorted((r for r in csv.DictReader(f) if int(r["seed"]) == 45),
                     key=lambda r: float(r["angle_deg"]))
    split_ref = np.array([r["split"] for r in old])
    assert (split_ref == "test").sum() == 25
    curves = {}
    for width in ("shared", "distinct"):
        for seed in SEEDS:
            for method in MODELS:
                if method == "long":
                    rows = [r for r in long if int(r["seed"]) == seed and r["width_mode"] == width]
                else:
                    rows = [r for r in heads if int(r["seed"]) == seed and r["width"] == width
                            and r["head"] == method]
                curves[width, seed, method] = get_series(rows, angles, reference, split_ref)
    return angles, reference, split_ref == "test", curves


def plot():
    angles, reference, test, curves = load_curves()
    fig, panels = plt.subplots(3, 2, figsize=(9.0, 7.25), sharey="row",
                               gridspec_kw={"height_ratios": [1.1, 1.05, .95]})
    fig.subplots_adjust(left=.13, right=.98, top=.87, bottom=.12, wspace=.11, hspace=.48)
    zoom_e, zoom_t = angles >= 104, (angles >= 104) & (angles <= 146)
    ref_angle = angles.tolist().index(128)
    for col, width in enumerate(("shared", "distinct")):
        energy, torque, force = panels[:, col]
        energy.set_title(("Shared widths" if width == "shared" else "Distinct widths") + "   ·   seed 45",
                         fontsize=11, fontweight="bold")
        for ax in (energy, torque):
            ax.axvspan(112, 136, color="#e7f0f5", zorder=0)
            ax.axhline(0, color="#8c9399", linewidth=.7)
        for method in MODELS:
            pred = curves[width, 45, method]
            style = {"original": ":", "long": "-", "linear": "-.", "quadratic": "-"}[method]
            energy.plot(angles[zoom_e], 1000 * (pred[zoom_e, 0] - pred[ref_angle, 0]),
                        style, color=COLORS[method], lw=1.7, label=LABELS[method])
            torque.plot(angles[zoom_t], 1000 * pred[zoom_t, 1], style, color=COLORS[method], lw=1.7)
        energy.plot(angles[zoom_e], 1000 * (reference[zoom_e,0] - reference[ref_angle,0]),
                    "--", color="#1b2428", lw=1.7, label="PBE0")
        torque.plot(angles[zoom_t], 1000 * reference[zoom_t,1], "--", color="#1b2428", lw=1.7)
        torque.axvline(136, color="#8c9399", ls=":", lw=.8, zorder=0)
        energy.set(xlim=(104,181), xticks=[104,112,128,136,156,180])
        torque.set(xlim=(104,146), xticks=[104,112,120,128,136,144], xlabel="Dihedral angle (°)")
        force.set_title("Test force components   ·   three seeds", fontsize=10)
        for j, (seed, marker) in enumerate(zip(SEEDS, ("o","s","^"))):
            x = np.arange(len(MODELS)) + (j - 1) * .13
            values = [np.mean(curves[width, seed, method][test,2]) for method in MODELS]
            force.scatter(x, values, label=f"Seed {seed}", s=37, marker=marker,
                          facecolor=[COLORS[m] for m in MODELS], edgecolor="#293235", linewidth=.55)
        force.set(xlim=(-.42, 3.42), xticks=range(4),
                  xticklabels=["200 ep.\njoint", "1,000 ep.\njoint", "Linear\nfrozen", "Quadratic\nfrozen"])
        for ax in panels[:,col]:
            ax.spines[["right","top"]].set_visible(False)
            ax.grid(axis="y", alpha=.18)
            ax.tick_params(axis="both", labelsize=8.5)
    panels[0,0].set_ylabel("E(φ) − E(128°)\n(meV)")
    panels[1,0].set_ylabel("Torque\n(meV/rad)")
    panels[2,0].set_ylabel("Force MAE\n(eV/Å)")
    panels[2,0].set_ylim(bottom=0)
    handles, labels = panels[0,0].get_legend_handles_labels()
    fig.legend(handles[-1:] + handles[:-1], labels[-1:] + labels[:-1],
               loc="upper center", bbox_to_anchor=(.545,.985), ncol=5, fontsize=8.5,
               columnspacing=1.3, frameon=False)
    # Color identifies the fit; marker shapes identify the seed in the lower panels.
    markers = [plt.Line2D([], [], marker=m, ls="", mfc="white", mec="#293235",
                          label=f"Seed {s}") for s,m in zip(SEEDS, ("o","s","^"))]
    fig.legend(handles=markers, loc="lower center", bbox_to_anchor=(.55,.005), ncol=3,
               fontsize=8.5, frameon=False)
    fig.savefig(OUT / "comparison.png", dpi=200, bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    plot()
