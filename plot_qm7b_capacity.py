"""Compare the three QM7b architectures on the previously unused molecules."""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


OUT = Path(__file__).resolve().parent / "results/qm7b_capacity/confirmation"
MODES = ("frozen", "trained", "refit")
LABELS = ("冻结初始场或特征", "端到端训练", "训练后重拟合")
MODELS = (("field4", "AtomField · 4 通道", "#8c9196", "s"),
          ("field12", "AtomField · 12 通道", "#097483", "o"),
          ("painn4", "PaiNN · 4 通道", "#a95228", "D"))


def main():
    results = json.loads((OUT / "summary.json").read_text())["groups"]
    plt.rcParams.update({"font.family":["Noto Sans CJK JP","DejaVu Sans"],"font.size":10})
    fig, axes = plt.subplots(1, 2, figsize=(9.4, 4.4))
    fig.subplots_adjust(left=.085,right=.98,top=.78,bottom=.26,wspace=.25)
    for ax, metric, title in zip(axes, ("aniso_frob_mae","iso_mae"),
                                 ("各向异性张量误差","平均极化率误差")):
        for j, (key, name, color, marker) in enumerate(MODELS):
            for i, mode in enumerate(MODES):
                values = np.asarray(results[f"{key}/{mode}"][metric]["by_seed"])
                x = i + .18*(j-1)
                ax.plot([x,x], [values.min(),values.max()], lw=2, color=color)
                ax.scatter([x], [values.mean()], marker=marker, color=color, s=40,
                           label=name if i==0 else None, zorder=3)
        ax.set_title(title,loc="left")
        ax.set_xticks(range(3),LABELS)
        ax.set_xlim(-.45,2.45)
        ax.set_ylabel("误差（$a_0^3$）")
        ax.set_ylim(bottom=0)
        ax.grid(axis="y",color="#e0e2e4",lw=.6)
        ax.spines[["top","right"]].set_visible(False)
    fig.suptitle("QM7b 极化率 · 512 个新分子上的参数量对照",x=.035,y=.98,ha="left",fontsize=15)
    fig.text(.035,.87,"点为三个初始化种子的平均误差，竖线为种子间范围。",fontsize=10)
    fig.legend(*axes[0].get_legend_handles_labels(),loc="lower center",ncol=3,frameon=False)
    fig.savefig(OUT/"comparison.png",dpi=165,facecolor="white")
    plt.close(fig)


if __name__=="__main__":
    main()
