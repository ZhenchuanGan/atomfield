"""Show paired force changes and complete process times in the MD22 field-training experiment."""
import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


OUT = Path(__file__).resolve().parent / "results/quadratic_end_to_end"
PANELS = ("ala3_256", "stachyose_256", "nanotube_256")
NAMES = ("短肽 · 42", "水苏糖 · 87", "碳管 · 370")
SEEDS = (43, 44, 45)


def main():
    with (OUT / "summary.csv").open() as src:
        rows = {(r["panel"], int(r["seed"]), r["method"]): r for r in csv.DictReader(src)}

    def values(panel, method, metric):
        return np.array([float(rows[panel, seed, method][metric]) for seed in SEEDS])

    plt.rcParams.update({"font.family": ["Noto Sans CJK JP", "DejaVu Sans"], "font.size": 10})
    fig, (gain, time) = plt.subplots(1, 2, figsize=(10.8, 4.25), gridspec_kw={"width_ratios": [1.15, 1]})
    fig.subplots_adjust(left=.12, right=.96, top=.79, bottom=.27, wspace=.30)
    y = np.arange(len(PANELS))[::-1]
    colors = ("#117778", "#b05a1b", "#73559c")
    gain.axvline(0, color="#999", linewidth=1, linestyle="--")
    for row, panel in enumerate(PANELS):
        delta = values(panel, "initial_ls", "test_force_mae_eV_A") - values(panel, "joint_trained_ls", "test_force_mae_eV_A")
        gain.plot([min(delta), max(delta)], [y[row], y[row]], color="#bfc5c7", lw=1)
        for j, (value, color, marker) in enumerate(zip(delta, colors, ("o", "D", "^"))):
            gain.scatter(value, y[row]+.10*(1-j), s=43, marker=marker, color=color, zorder=3,
                         label=f"种子 {SEEDS[j]}" if row == 0 else None)
    gain.set_xlabel("初始场 MAE 减去训练后场 MAE（eV/Å）")
    gain.set_title("相同二次读出下，训练隐藏场的收益", loc="left", fontsize=12)
    for j, (method, label, color) in enumerate((
            ("initial_ls", "初始场＋拟合", "#558e97"),
            ("joint_trained_ls", "联合训练＋重拟合", "#38536e"),
            ("painn", "PaiNN", "#c48646"))):
        seconds = [values(panel, method, "wall_s").mean() for panel in PANELS]
        bars = time.barh(y + .23*(1-j), seconds, height=.19, color=color, label=label)
        time.bar_label(bars, fmt="%.1f", padding=3, fontsize=8)
    time.set_xlim(right=time.get_xlim()[1]*1.13)
    time.set_xlabel("墙钟时间（秒），三种子均值")
    time.set_title("从启动到写出测试预测的完整用时", loc="left", fontsize=12)
    for ax in (gain, time):
        ax.set_ylim(-.52, 2.52)
        ax.set_yticks(y, NAMES)
        ax.tick_params(length=0)
        ax.grid(axis="x", color="#eee", zorder=0)
        ax.set_axisbelow(True)
        for spine in ax.spines.values():
            spine.set_visible(False)
        ax.legend(loc="upper left", bbox_to_anchor=(-.02, -.20), frameon=False, ncol=3,
                  columnspacing=.8, handlelength=1, fontsize=9)
    fig.suptitle("MD22 · 二次读出从第一步参与训练后", x=.035, y=.98, ha="left", fontsize=16)
    fig.savefig(OUT / "comparison.png", dpi=170, facecolor="white")
    plt.close(fig)


if __name__ == "__main__":
    main()
