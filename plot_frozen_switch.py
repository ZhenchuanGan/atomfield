"""Plot the effect of a frozen second-layer input switch, one row per molecule."""

import argparse
import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import Normalize
from matplotlib.ticker import MaxNLocator
import numpy as np


def plot_changes(csv_path, output):
    with csv_path.open(newline="") as stream:
        rows = list(csv.DictReader(stream))
    records = {(int(row["qm9_id"]), int(row["seed"])): row for row in rows}
    ids = sorted({key[0] for key in records})
    seeds = sorted({key[1] for key in records})
    if not ids or len(records) != len(rows) or len(rows) != len(ids) * len(seeds):
        raise ValueError("Each molecule must appear exactly once for each seed")

    metrics = [("delta_energy_eV", "Energy shift"), ("delta_abs_error_eV", "Change in absolute error")]
    matrices = [np.array([[float(records[m, s][key]) for s in seeds] for m in ids]) for key, _ in metrics]
    limit = max(float(np.abs(matrix).max()) for matrix in matrices) or 1.0
    norm = Normalize(-limit, limit)
    cmap = plt.get_cmap("RdBu_r")
    fig, axes = plt.subplots(1, 2, sharey=True, figsize=(8.7, 0.36 * len(ids) + 2.45))
    fig.subplots_adjust(left=0.24, bottom=0.14, right=0.96, top=0.86, wspace=0.14)
    fig.suptitle("Switching the second-layer input at fixed weights", x=0.50, y=0.98, fontsize=15)
    fig.text(0.50, 0.93, "Center reconstruction minus full field  ·  validation molecules",
             ha="center", fontsize=10)
    fmt_labels = [f"{m}   {records[m,seeds[0]]['formula']}" for m in ids]
    for ax, arr, (_, title) in zip(axes, matrices, metrics):
        im = ax.imshow(arr, cmap=cmap, norm=norm, aspect="auto")
        ax.set_title(title, fontsize=11, pad=8)
        ax.set_xticks(range(len(seeds)), [f"Seed {s}" for s in seeds])
        ax.set_yticks(range(len(ids)), fmt_labels)
        ax.tick_params(length=0, labelsize=9)
        for i, j in np.ndindex(arr.shape):
            val = arr[i, j]
            color = "white" if abs(val) / limit > 0.68 else "#202020"
            ax.text(j, i, f"{val:+.2f}", ha="center", va="center", color=color, fontsize=8.5)
        ax.set_xticks(np.arange(len(seeds) + 1) - 0.5, minor=True)
        ax.set_yticks(np.arange(len(ids) + 1) - 0.5, minor=True)
        ax.grid(which="minor", color="white", linewidth=1)
        ax.tick_params(which="minor", bottom=False, left=False)
        for spine in ax.spines.values():
            spine.set_visible(False)
    axes[0].set_ylabel("QM9 ID  /  formula", fontsize=10)
    cax = fig.add_axes([0.28, 0.062, 0.64, 0.016])
    bar = fig.colorbar(im, cax=cax, orientation="horizontal")
    bar.locator = MaxNLocator(nbins=7, symmetric=True)
    bar.update_ticks()
    bar.set_label("Difference (eV per molecule)", fontsize=9, labelpad=2)
    bar.ax.tick_params(labelsize=8, length=2)
    fig.savefig(output, dpi=180, bbox_inches="tight", pad_inches=0.15)
    plt.close(fig)


if __name__ == "__main__":
    default = Path("results/bridge/frozen_switch")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=default / "molecules.csv")
    parser.add_argument("--output", type=Path, default=default / "changes.png")
    args = parser.parse_args()
    plot_changes(args.input, args.output)
