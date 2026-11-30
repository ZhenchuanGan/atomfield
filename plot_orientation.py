"""Plot per-molecule absolute energy shifts and agreement between rotation banks."""

import argparse
import csv
from collections import defaultdict
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def plot(draw_path, output):
    banks = defaultdict(list)
    with draw_path.open(newline="") as stream:
        for row in csv.DictReader(stream):
            key = (int(row["seed"]), int(row["qm9_id"]), row["bank"])
            banks[key].append(abs(float(row["delta_eV"])))
    seeds = sorted({s for s, _, _ in banks})
    molecules = sorted({m for _, m, _ in banks})
    bank_ids = sorted({b for _, _, b in banks})
    sizes = {len(v) for v in banks.values()}
    if (len(bank_ids) != 2 or len(sizes) != 1 or
            len(banks) != len(seeds) * len(molecules) * len(bank_ids)):
        raise ValueError("Expected two complete, equally sized banks per molecule and seed")
    means = np.array([[[np.mean(banks[s, m, b]) for b in bank_ids]
                       for m in molecules] for s in seeds])
    # Keep molecule order and energy scale identical across model panels.
    order = np.argsort(-means.mean(axis=(0, 2)), kind="stable")
    means = means[:, order]
    labels = [str(molecules[i]) for i in order]
    n = len(labels)
    fig, axes = plt.subplots(1, len(seeds), figsize=(9.1, 6), sharex=True, sharey=True,
                             squeeze=False)
    colors = ["#25657b", "#9f512d", "#546a39"]
    positive = means[means > 0]
    use_log = len(positive) == means.size and np.max(positive) / np.min(positive) > 30
    for ax, values, seed, color in zip(axes.flat, means, seeds, colors):
        y = np.arange(n)
        for i in range(0, n, 2):
            ax.axhspan(i - 0.5, i + 0.5, color="#f4f6f6", lw=0, zorder=0)
        ax.hlines(y, values.min(axis=1), values.max(axis=1), color=color, lw=2.4)
        ax.scatter(values[:, 0], y - 0.07, marker="|", color=color, s=50)
        ax.scatter(values[:, 1], y + 0.07, marker="|", color=color, s=50)
        ax.scatter(values.mean(axis=1), y, s=27, color=color, zorder=3,
                   edgecolors="white", linewidths=0.4)
        ax.set_title(f"Seed {seed}    ·    {values.mean():.3f} eV mean",
                     color=color, fontsize=10.5, pad=9)
        if use_log:
            ax.set_xscale("log")
        else:
            ax.set_xlim(left=0)
        ax.grid(axis="x", color="#a8b2b5", alpha=0.4, linewidth=0.6)
        ax.tick_params(axis="both", labelsize=9, length=0, pad=4)
        for spine in ax.spines.values():
            spine.set_visible(False)
    axes[0, 0].set_yticks(np.arange(n), labels)
    axes[0, 0].set_ylim(n - 0.45, -0.55)
    axes[0, 0].set_ylabel("Validation molecule (QM9 ID)", fontsize=10)
    fig.suptitle("Energy sensitivity to independent rotations of first-layer fields",
                 fontsize=15, y=0.965)
    fig.text(0.5, 0.904,
             f"Dots average {2 * next(iter(sizes))} rotations; bars span the means of two independent banks.",
             ha="center", fontsize=10, color="#455154")
    fig.supxlabel("Mean absolute energy change (eV per molecule)"
                  + ("   ·   logarithmic scale" if use_log else ""), y=0.035, fontsize=10)
    fig.subplots_adjust(left=0.106, right=0.977, top=0.805, bottom=0.13, wspace=0.09)
    fig.savefig(output, dpi=190, facecolor="white", bbox_inches="tight", pad_inches=0.18)
    plt.close(fig)


if __name__ == "__main__":
    base = Path("results/orientation")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--draws", type=Path, default=base / "draws.csv")
    parser.add_argument("--output", type=Path, default=base / "orientation.png")
    args = parser.parse_args()
    plot(args.draws, args.output)
