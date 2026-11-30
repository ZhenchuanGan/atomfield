"""Compare readouts on the final blind geometries with perturbed O–O distances."""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

OUTPUT = Path(__file__).resolve().parent / "results" / "torsion_changes"
MODELS = ("original", "long", "quadratic", "augmented_linear", "augmented_quadratic")
LABELS = ("Linear · ≤200 ep.", "Linear · ≤1,000 ep.", "Frozen quadratic",
          "Frozen linear + 10", "Frozen quadratic + 10")
SEEDS = (43, 44, 45)


def plot(metrics):
    fig, panels = plt.subplots(2, 2, figsize=(8.8, 5.7), sharex="row", sharey=True)
    fig.subplots_adjust(left=.21, right=.98, bottom=.14, top=.88, hspace=.51, wspace=.13)
    y = np.arange(len(MODELS))[::-1]
    for col, (width, title) in enumerate((("shared", "Shared widths"), ("distinct", "Distinct widths"))):
        for row, (key, unit) in enumerate((("stretch_energy_mae_meV", "Stretch energy MAE (meV)"),
                                           ("force_mae_eV_A", "Cartesian force MAE (eV/Å)"))):
            ax = panels[row, col]
            ax.axhspan(-.48, 1.47, color="#ecf2ef", zorder=0)
            for j, (seed, marker, color) in enumerate(zip(SEEDS, ("o", "s", "^"),
                                                          ("#106f67", "#a74d26", "#625297"))):
                points = [metrics[width][m][str(seed)][key] for m in MODELS]
                if np.any(np.asarray(points) <= 0):
                    raise ValueError("Positive errors required on logarithmic axes")
                ax.scatter(points, y + (.12 - .12 * j), color=color, marker=marker, s=34,
                           label=f"Seed {seed}", linewidth=.5, edgecolor="white", zorder=3)
            ax.set(xscale="log", yticks=y, yticklabels=LABELS, ylim=(-.51, 4.5), xlabel=unit)
            ax.set_axisbelow(True)
            ax.grid(axis="x", which="major", lw=.7, color="#cbced0")
            ax.grid(axis="y", lw=.5, color="#d9dddb")
            ax.spines[["top", "right", "left"]].set_visible(False)
            ax.tick_params(axis="y", length=0, labelsize=9)
            ax.tick_params(axis="x", labelsize=9)
            if row == 0:
                ax.set_title(title, fontsize=11, fontweight="bold")
    fig.suptitle("Blind O–O stretch test · eight geometries", x=.58, y=.991, fontsize=12)
    handles, labels = panels[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", bbox_to_anchor=(.58,.002),
               frameon=False, ncol=3, fontsize=9)
    return fig


if __name__ == "__main__":
    scores = json.loads((OUTPUT / "blind_metrics.json").read_text())
    fig = plot(scores)
    fig.savefig(OUTPUT / "stretch.png", dpi=210, bbox_inches="tight", pad_inches=.08)
    plt.close(fig)
