"""Plot verified full-run timing and test results from the large-system sweep."""
import csv

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LogNorm, TwoSlopeNorm

from summarize_large_benchmark import RESULTS


def main():
    with (RESULTS / "summary.csv").open() as src:
        rows = {(row["panel"], row["model"]): row for row in csv.DictReader(src)}
    panels = ["aspirin", "ala3", "stachyose", "nanotube", "ala3_256"]
    models = ["field_shared", "field_distinct", "painn", "nequip_l1", "nequip_l2", "nequip_l3"]
    methods = ["AtomField 1σ", "AtomField 4σ", "PaiNN", "NequIP ℓ1", "NequIP ℓ2", "NequIP ℓ3"]
    panel_labels = ["Aspirin · 21", "Peptide · 42", "Stachyose · 87", "Nanotube · 370", "Peptide · 42"]
    specs = [
        ("Full training job (seconds)", "wall_s", None, "Blues"),
        ("Energy MAE / mean-energy baseline", "energy_MAE_eV", "baseline_energy_MAE_eV", "RdBu_r"),
        ("Force MAE / zero-force baseline", "force_MAE_eV_A", "baseline_force_MAE_eV_A", "RdBu_r"),
    ]
    fig, axes = plt.subplots(1, 3, figsize=(14, 4.8))
    fig.subplots_adjust(left=.11, right=.99, top=.77, bottom=.27, wspace=.12)
    fig.suptitle("Molecular energy and force learning on a single RTX 4090", x=.03, y=.99,
                 ha="left", fontsize=18, fontweight="semibold")
    for ax, (title, key, baseline, palette) in zip(axes, specs):
        values = np.full((len(panels), len(models)), np.nan)
        for i, panel in enumerate(panels):
            for j, model in enumerate(models):
                row = rows.get((panel, model))
                if row:
                    values[i, j] = float(row[key]) / (float(row[baseline]) if baseline else 1.)
        if baseline:
            delta = max(.1, np.nanmax(np.abs(values - 1.)))
            norm = TwoSlopeNorm(vcenter=1., vmin=1.-delta, vmax=1.+delta)
        else:
            norm = LogNorm(vmin=np.nanmin(values)*.7, vmax=np.nanmax(values)*1.3)
        cmap = plt.get_cmap(palette).copy()
        cmap.set_bad("#f1f1f1")
        ax.imshow(values, cmap=cmap, norm=norm, aspect="auto")
        for i in range(len(panels)):
            for j in range(len(models)):
                v = values[i, j]
                label = "—" if np.isnan(v) else (f"{v:.2f}" if baseline else f"{v:.1f}")
                rgb = cmap(norm(v))[:3] if np.isfinite(v) else (.95,)*3
                luminance = np.dot(rgb, [.21, .72, .07])
                ax.text(j, i, label, ha="center", va="center", fontsize=9,
                        color="white" if luminance < .49 else "#111827")
        ax.axhline(3.5, color="white", lw=4)
        ax.set_title(title, fontsize=11, pad=10, loc="left", fontweight="semibold")
        ax.set_xticks(range(len(models)), methods, rotation=40, ha="right", rotation_mode="anchor")
        ax.set_yticks(range(len(panels)), panel_labels if ax is axes[0] else [])
        ax.tick_params(length=0, labelsize=9)
        for spine in ax.spines.values():
            spine.set_visible(False)
    fig.text(.03, .05, "Rows 1–4: 32 training frames each.  Last row: 256 training frames, separate holdout.  "
             "16 epochs, energy + forces, seed 43.  Error ratios below 1 beat the constant baseline.",
             fontsize=9, color="#374151")
    fig.savefig(RESULTS / "comparison.png", dpi=170, facecolor="white")
    plt.close(fig)


if __name__ == "__main__":
    main()
