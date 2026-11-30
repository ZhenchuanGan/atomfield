"""Plot reference and three full-field fits on the covalent bond graph."""
import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from torsion_train import SEEDS, TEST_BANDS


def main():
    root = Path("results/torsion_bond")
    with (root / "predictions.csv").open() as handle:
        records = list(csv.DictReader(handle))
    fig, axes = plt.subplots(1, 2, figsize=(9.2, 3.3), sharex=True)
    colors = ["#157c83", "#b85f17", "#7259a6"]
    quantities = [("energy_eV", "Relative energy (eV)"),
                  ("torque_eV_rad", "Torsional torque (eV/rad)")]
    for ax, (field, ylabel) in zip(axes, quantities):
        for lo, hi in TEST_BANDS:
            ax.axvspan(lo, hi, color="#c5dafa", alpha=0.52, lw=0)
        for seed, color in zip(SEEDS, colors):
            subset = [r for r in records if int(r["seed"]) == seed]
            angles = [float(r["angle_deg"]) for r in subset]
            model = [float(r["pred_" + field]) for r in subset]
            ax.plot(angles, model, color=color, lw=1.7, label=f"Full {seed}")
        target = [float(r["ref_" + field]) for r in subset]
        ax.plot(angles, target, color="#242629", lw=2,
                linestyle=(0, (4, 2)), label="PBE0")
        ax.axhline(0, color="#716c62", lw=1.7, linestyle=":",
                   label="Radial controls")
        ax.set_xlim(0, 180)
        ax.set_xticks([0, 45, 90, 135, 180])
        ax.set_xlabel("Dihedral angle (degrees)")
        ax.set_ylabel(ylabel)
        ax.spines[["right", "top"]].set_visible(False)
        ax.grid(axis="y", alpha=0.18)
    legend = axes[0].get_legend_handles_labels()
    fig.legend(*legend, loc="lower center", ncol=5, frameon=False)
    fig.suptitle("HOOH on the bond graph   ·   shaded bands are held-out angles")
    fig.tight_layout(rect=(0, 0.09, 1, 0.99))
    fig.savefig(root / "curves.png", dpi=200)
    plt.close(fig)


if __name__ == "__main__":
    main()
