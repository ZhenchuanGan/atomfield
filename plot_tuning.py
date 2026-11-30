"""Plot end-of-epoch QM9 training and validation energy MAEs from the tuning runs."""

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D


SWEEPS = [
    (f"{model}_lr{lr}", f"{label}  ·  lr {lr}")
    for model, label in [("field", "AtomField"), ("nequip", "NequIP")]
    for lr in ["0.0003", "0.001", "0.003"]
]
ABLATIONS = [
    ("field_lr0.001", "Two layers, Xavier readout"),
    ("field_zero", "Two layers, zero readout"),
    ("field_no_square", "Two layers, γ fixed at zero"),
    ("field_depth1", "One layer, Xavier readout"),
]
TRAIN = "#00738a"
VAL = "#c24d24"


def plot(directory, runs, title, output, ncols):
    nrows = (len(runs) + ncols - 1) // ncols
    fig, axes = plt.subplots(nrows, ncols, figsize=(3.8*ncols + 0.8, 3.0*nrows + 0.8),
                             sharex=True, sharey=True, squeeze=False)
    for ax, (run, label) in zip(axes.flat, runs):
        record = json.loads((directory / run / "history.json").read_text())
        history = record["history"]
        epochs = [0] + [row["epoch"] for row in history]
        for split, color in (("train", TRAIN), ("val", VAL)):
            errors = [record["initial"][split]["mae_eV"]] + [row[split]["mae_eV"] for row in history]
            ax.plot(epochs, errors, color=color, lw=1.55)
            ax.axhline(record["baseline"][split]["mae_eV"],
                       color=color, ls=":", lw=1, alpha=0.85)
        epoch = record["best_epoch"]
        val = next(row["val"]["mae_eV"] for row in history if row["epoch"] == epoch)
        ax.scatter(epoch, val, s=30, marker="o", edgecolors="white",
                   linewidths=0.8, facecolors=VAL, zorder=4)
        ax.text(0.03, 0.035, f"Best validation: {val:.3f} eV at epoch {epoch}",
                transform=ax.transAxes, fontsize=8.5,
                bbox=dict(facecolor="white", edgecolor="none", alpha=0.83, pad=2))
        ax.set_title(label, loc="left", fontsize=11, fontweight="semibold")
        ax.grid(axis="y", alpha=0.18)
        ax.spines[["top", "right"]].set_visible(False)
    axes[0, 0].set_ylim(bottom=0)
    axes[0, 0].set_xlim(left=0)
    fig.supylabel("Energy MAE (eV / molecule)", x=0.025, fontsize=11)
    fig.supxlabel("Epoch", y=0.045, fontsize=11)
    fig.suptitle(title, fontsize=15, fontweight="semibold", y=0.984)
    handles = [Line2D([], [], color=TRAIN, label="Training"),
               Line2D([], [], color=VAL, label="Validation"),
               Line2D([], [], color="#555555", ls=":", label="Element-count baseline (each split)")]
    fig.legend(handles=handles, ncol=3, loc="upper center", bbox_to_anchor=(0.5, 0.94),
               frameon=False, fontsize=9)
    fig.subplots_adjust(left=0.12, right=0.98, top=0.82, bottom=0.13, hspace=0.33, wspace=0.10)
    fig.savefig(output, dpi=170)
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--directory", type=Path, default=Path("results/tuning"))
    parser.add_argument("--plot", choices=["sweep", "ablations", "both"], default="both")
    args = parser.parse_args()
    if args.plot in ("both", "sweep"):
        plot(args.directory, SWEEPS, "QM9 learning-rate sweep", args.directory / "learning_rates.png", 3)
    if args.plot in ("both", "ablations"):
        plot(args.directory, ABLATIONS, "AtomField architecture and readout  ·  lr 0.001",
             args.directory / "ablations.png", 2)
