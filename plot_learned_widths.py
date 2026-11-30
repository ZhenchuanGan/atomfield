"""Plot same-width neighbor-pair peak kernels at r=1 Å using fitted initial widths."""

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def best_widths(root, mode, seed):
    path = root / f"{mode}_seed{seed}" / "history.json"
    record = json.loads(path.read_text())
    if not record["complete"]:
        raise ValueError(f"Training is incomplete in {path}")
    sigmas = np.asarray(record["best_widths_A"], dtype=float).reshape(-1)
    if np.any(sigmas <= 0) or not np.isfinite(sigmas).all():
        raise ValueError(f"Invalid widths in {path}")
    if mode == "per_channel" and sigmas.size != 4:
        raise ValueError(f"Expected four channel widths in {path}")
    if mode == "shared" and (sigmas.size not in (1, 4) or not np.allclose(sigmas, sigmas[0])):
        raise ValueError(f"Expected one shared width in {path}")
    return sigmas


def plot(root, seeds):
    angles = np.linspace(0., 180., 361)
    squared_displacement = 1 - np.cos(np.deg2rad(angles))
    colors = ("#7A208B", "#B94026", "#187F62", "#155991")
    fig, axes = plt.subplots(1, len(seeds), sharex=True, sharey=True,
                             figsize=(4.05 * len(seeds), 4.0), squeeze=False, layout="constrained")
    for ax, seed in zip(axes[0], seeds):
        widths = best_widths(root, "per_channel", seed)
        shared = best_widths(root, "shared", seed)[0]
        for channel, (width, color) in enumerate(zip(widths, colors), start=1):
            ax.plot(angles, np.exp(-squared_displacement/(2*width**2)),
                    lw=1.8, color=color, label=f"Ch {channel}   {width:.3f} Å")
        ax.plot(angles, np.exp(-squared_displacement/(2*shared**2)),
                color="#222222", ls=(0, (4, 2)), lw=2.0, label=f"Shared   {shared:.3f} Å")
        ax.legend(frameon=False, fontsize=8.5, loc="upper right", handlelength=2)
        ax.set(title=f"Seed {seed}", xlim=(0, 180), ylim=(0, 1.05), xticks=[0, 45, 90, 135, 180],
               xlabel="Bond angle θ (degrees)")
        ax.spines[["top", "right"]].set_visible(False)
        ax.grid(alpha=.15)
    axes[0][0].set_ylabel("Gaussian-product peak / peak at θ = 0")
    fig.suptitle("Initial Gaussian pair at r = 1 Å   ·   validation-selected widths", fontsize=14)
    path = root / "learned_angles.png"
    fig.savefig(path, dpi=180)
    plt.close(fig)
    print(path)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("results/widths"))
    parser.add_argument("--seeds", nargs="+", type=int, default=[43, 44, 45])
    args = parser.parse_args()
    plot(args.root, args.seeds)
