"""Plot four-cell force errors, paired training gains, and full measured time."""
import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import TwoSlopeNorm
import numpy as np


OUT = Path(__file__).resolve().parent / "results/field_training_ablation"
PANELS = ("ala3_256", "stachyose_256", "nanotube_256")
LABELS = ("短肽 · 42 原子", "水苏糖 · 87 原子", "碳管 · 370 原子")
SEEDS = (43, 44, 45)


def main():
    with (OUT / "summary.csv").open() as src:
        rows = {(r["panel"], int(r["seed"]), r["backbone"], r["head"]): r for r in csv.DictReader(src)}
    with (OUT / "paired.csv").open() as src:
        paired = {(r["panel"], int(r["seed"])): r for r in csv.DictReader(src)}
    layouts = [("initial","linear"), ("trained","linear"), ("initial","quadratic"), ("trained","quadratic")]
    errors = np.array([[np.mean([float(rows[p, s, f, h]["test_force_mae_eV_A"]) for s in SEEDS])
                        for f,h in layouts] for p in PANELS])
    delta = np.array([[float(paired[p,s]["delta_train_quadratic_force_mae_eV_A"]) for s in SEEDS] for p in PANELS])
    plt.rcParams.update({"font.family":["Noto Sans CJK JP", "DejaVu Sans"], "font.size":11})
    fig, axes = plt.subplots(1, 2, figsize=(10.8, 4.2), gridspec_kw={"width_ratios":[4,3]})
    fig.subplots_adjust(left=.15, right=.98, bottom=.22, top=.73, wspace=.13)
    fig.suptitle("训练隐藏场和更换读出分别带来了多少力精度收益？", x=.03, y=.98, ha="left", fontsize=17)
    specs = [
        (errors, ["初始场\n线性","训练后\n线性","初始场\n二次","训练后\n二次"],
         "测试力 MAE，三种子均值", "Blues", None),
        (delta, [f"种子 {s}" for s in SEEDS], "训练贡献，固定二次读出", "RdBu",
         TwoSlopeNorm(vmin=-max(np.abs(delta).max(),1.e-6), vcenter=0., vmax=max(np.abs(delta).max(),1.e-6))),
    ]
    for ax,(values,labels,title,cmap,norm) in zip(axes,specs):
        mesh = ax.imshow(values, aspect="auto", cmap=cmap, norm=norm)
        for i, row in enumerate(values):
            for j, val in enumerate(row):
                rgba = mesh.cmap(mesh.norm(val))
                color = "white" if np.dot(rgba[:3], [.21,.72,.07]) < .5 else "#101a22"
                label = f"{val:+.3f}" if ax is axes[1] else f"{val:.3f}"
                ax.text(j,i,label,ha="center",va="center",color=color)
        ax.set_title(title, loc="left", fontsize=13)
        ax.set_xticks(range(len(labels)),labels)
        ax.set_yticks(range(len(PANELS)),LABELS if ax is axes[0] else [])
        ax.tick_params(length=0)
        for spine in ax.spines.values():
            spine.set_visible(False)
    fig.text(.03,.04,"单位 eV/Å。右图为初始场减去训练后场的测试力 MAE；正值表示训练降低了误差。",fontsize=10)
    fig.savefig(OUT / "comparison.png",dpi=170,facecolor="white")
    plt.close(fig)


if __name__ == "__main__":
    main()
