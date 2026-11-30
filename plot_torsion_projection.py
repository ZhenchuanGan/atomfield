"""Plot the seed-45 torque projection and its full-scan energy consequences."""
import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parent / "results" / "torsion_projection"
COLORS = {"reference": "#252a34", "current": "#236b91", "projected": "#cf682c"}
LABELS = {"reference": "PBE0 reference", "current": "Trained readout", "projected": "Local projection"}


def main():
    with (ROOT / "predictions.csv").open() as handle:
        rows = list(csv.DictReader(handle))
    fig, axes = plt.subplots(3, 2, figsize=(8, 6.9), sharey="row",
                             gridspec_kw={"height_ratios": [1.1, 0.80, 1.2]})
    fig.subplots_adjust(top=.88, bottom=.09, left=.13, right=.98, wspace=.10, hspace=.42)
    widths = (("shared", "Shared widths"), ("distinct", "Fixed distinct widths"))
    for column, (model, title) in enumerate(widths):
        records = sorted((row for row in rows if row["model"] == model and int(row["seed"]) == 45),
                         key=lambda row: float(row["angle_deg"]))
        def values(name):
            return np.array([float(row[name]) for row in records])
        angles = values("angle_deg")
        np.testing.assert_array_equal(angles, np.arange(0, 181, 2))
        window = (angles >= 112) & (angles <= 136)
        local_angles = angles[window]
        torque, residual, energy = axes[:, column]
        for kind in ("current", "projected", "reference"):
            style = "--" if kind == "reference" else "-"
            torque.plot(local_angles, 1000 * values(f"{kind}_torque_eV_rad")[window],
                        style, color=COLORS[kind], lw=1.8, label=LABELS[kind])
            energy.plot(angles, values(f"{kind}_energy_eV"), style, color=COLORS[kind], lw=1.8)
        difference = values("projected_torque_eV_rad") - values("reference_torque_eV_rad")
        residual.plot(local_angles, 1.0e6 * difference[window], "o-",
                      color=COLORS["projected"], ms=3.2, lw=1.4)
        for ax in (torque, residual):
            ax.axhline(0, lw=.8, color="#999999", zorder=0)
            ax.axvline(128, lw=.75, ls=":", color="#8b8b8b", zorder=0)
            ax.set_xlim(111.5, 136.5)
            ax.set_xticks([112, 118, 124, 128, 132, 136])
        residual.set_xlabel("Dihedral angle (°)")
        energy.set_xlabel("Dihedral angle (°)")
        energy.set_xlim(-1, 181)
        energy.set_xticks([0, 30, 60, 90, 120, 150, 180])
        energy.axvspan(112, 136, color="#f8dcb9", alpha=.7, linewidth=0, zorder=0)
        torque.set_title(title, fontweight="bold")
        for ax in axes[:,column]:
            ax.grid(axis="y", alpha=.2)
            ax.spines[["top", "right"]].set_visible(False)
            ax.tick_params(labelsize=9)
    axes[0,0].set_ylabel("Torque\n(meV/rad)")
    axes[1,0].set_ylabel("Projected − PBE0\n(µeV/rad)")
    axes[2,0].set_ylabel("E(φ) − E(0°)\n(eV)")
    handles, labels = axes[0,0].get_legend_handles_labels()
    fig.legend([handles[i] for i in (2,0,1)], [labels[i] for i in (2,0,1)],
               loc="upper center", bbox_to_anchor=(.55, .995), ncol=3, frameon=False)
    fig.savefig(ROOT / "diagnostic.png", dpi=200, bbox_inches="tight", pad_inches=.12)
    plt.close(fig)


if __name__ == "__main__":
    main()
