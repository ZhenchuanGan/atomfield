"""Show paired changes per seed in the MD22 replication, using independently audited results."""
import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter
import numpy as np


OUT = Path(__file__).resolve().parent / "results/quadratic_replication"


def main():
    with (OUT / "summary.csv").open() as src:
        rows = {(r["panel"], int(r["seed"]), r["model"]): r for r in csv.DictReader(src)}
    panels = ("ala3_256", "stachyose_256", "nanotube_256")
    names = ("短肽 · 42 原子", "水苏糖 · 87 原子", "碳管 · 370 原子")
    keys = ("test_force_mae_eV_A", "test_energy_mae_eV", "wall_s")
    titles = ("测试力 MAE", "测试分子能量 MAE", "完整训练时间")
    plt.rcParams.update({"font.family":["Noto Sans CJK JP", "DejaVu Sans"], "font.size":10})
    fig, axes = plt.subplots(1, 3, figsize=(11, 4.4), sharey=True)
    fig.subplots_adjust(left=.145, right=.98, top=.75, bottom=.21, wspace=.16)
    y = np.arange(len(names))[::-1]
    for ax, key, title in zip(axes, keys, titles):
        ratios = []
        ax.axvline(1., color="#686868", lw=1, ls="--", zorder=1)
        for j, panel in enumerate(panels):
            values = [float(rows[panel, s, "field_shared"][key]) / float(rows[panel, s, "painn"][key])
                      for s in (43, 44, 45)]
            ratios.extend(values)
            ax.plot([min(values), max(values)], [y[j], y[j]], color="#a9b1b8", lw=1.2, zorder=2)
            for index, (v, color, marker) in enumerate(zip(values, ("#007687", "#ad4b14", "#59449d"), ("o", "D", "^"))):
                ax.scatter(v, y[j] + (1-index)*.10, color=color, marker=marker, s=40,
                           label=f"种子 {43+index}" if j==0 else None, zorder=3)
        ax.set_xscale("log")
        lo,hi = min(1., *ratios),max(1., *ratios)
        margin = max(.09, np.log(hi/lo)*.12)
        ax.set_xlim(lo*np.exp(-margin), hi*np.exp(margin))
        ax.set_ylim(-.5, 2.5)
        candidates = (1.,2.,3.,4.,6.,8.,10.) if key == "wall_s" else (.25,.33,.5,.67,.8,1.,1.25,1.5,2.,3.,4.)
        ticks = [t for t in candidates if lo*np.exp(-margin) <= t <= hi*np.exp(margin)]
        ax.set_xticks(ticks)
        ax.xaxis.set_major_formatter(FuncFormatter(lambda x, _: f"{x:g}×"))
        ax.minorticks_off()
        ax.set_title(title, loc="left", fontsize=13)
        ax.set_yticks(y, names)
        ax.grid(axis="y", color="#eceef0")
        ax.tick_params(length=0, pad=5)
        for spine in ax.spines.values():
            spine.set_visible(False)
    fig.suptitle("AtomField 相对 PaiNN 的测试误差与训练时间", x=.035, y=.985, ha="left", fontsize=17)
    fig.text(.035, .86, "各点为同一体系、同一种子的比值。低于 1 表示 AtomField 误差更低或用时更短。", fontsize=10)
    fig.legend(*axes[0].get_legend_handles_labels(), loc="lower left", bbox_to_anchor=(.025,.01),
               ncol=3, frameon=False)
    fig.text(.51, .06, "每个体系 256 训练 / 32 验证 / 64 测试构型，同一张 RTX 4090", fontsize=9)
    fig.savefig(OUT/"comparison.png", dpi=160, facecolor="white")
    plt.close(fig)


if __name__ == "__main__":
    main()
