"""Plot paired force/torque errors and the triplet of torsional wells."""
import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


ROOT = Path(__file__).resolve().parent/"results/ethane_m3"
COLORS = {"abb":"#126a71", "compressed":"#8e579b", "direct":"#be682c"}
NAMES = {"abb":"完整 AtomField", "compressed":"场投影 m=3", "direct":"直接三阶矩"}
STAGES = ("rigid","cc","ch","angle")
LABELS = ("刚性扭转","+ C–C 伸缩","+ C–H 伸缩","+ 键角扰动")


def main():
    plt.rcParams.update({"font.family":["Noto Sans CJK JP","DejaVu Sans"],"font.size":10,"axes.unicode_minus":False})
    fig,axes = plt.subplots(2,2,figsize=(10.7,7.8))
    with (ROOT/"paired.csv").open() as f:
        rows=[row for row in csv.DictReader(f) if row["budget"]=="24"]
    for ax,metric,title,unit in zip(axes[0],("force","torque"),("全原子力","扭矩"),("eV/Å","eV/rad")):
        for j,kind in enumerate(COLORS):
            points=[[float(row[metric]) for row in rows if row["model"]==kind and row["stage"]==stage] for stage in STAGES]
            x=np.arange(4)+(j-1)*.09
            ax.plot(x,np.mean(points,axis=1),color=COLORS[kind],marker=("o","D","s")[j],ms=5,label=NAMES[kind])
            ax.vlines(x,np.min(points,axis=1),np.max(points,axis=1),lw=1.1,color=COLORS[kind],alpha=.65)
        ax.set_yscale("log")
        ax.set_xticks(range(4),LABELS)
        ax.set_title(f"{title} · 16 个留出构型",loc="left",fontweight="bold")
        ax.set_ylabel(f"MAE（{unit}）")
        ax.grid(axis="y",alpha=.2)
    with (ROOT/"barrier_evaluation/curves.csv").open() as f:
        records=[row for row in csv.DictReader(f) if row["stage"]=="angle" and row["budget"]=="24" and float(row["angle_deg"]) in (60,180,300)]
    for ax,curve,title in zip(axes[1],("angle_0","angle_1"),("新形状一","新形状二")):
        for kind in ("reference",*COLORS):
            g=[row for row in records if row["curve_id"]==curve and row["model"]==("abb" if kind=="reference" else kind)]
            curves=[]
            for seed in ("43","44","45"):
                ys=np.array([float(row[("reference" if kind=="reference" else "predicted")+"_relative_meV"])
                             for row in sorted((r for r in g if r["seed"]==seed),key=lambda x:float(x["angle_deg"]))])
                curves.append(ys-ys.mean())
            v=np.mean(curves,axis=0)
            ax.plot([60,180,300],v,label="PBE0 参考" if kind=="reference" else NAMES[kind],
                    color=COLORS.get(kind,"#212e39"),marker={"abb":"o","direct":"s","compressed":"D","reference":"X"}[kind],ms=5,
                    linestyle={"reference":"-","abb":"-","direct":":","compressed":"--"}[kind])
        ax.set_xticks([60,180,300],["60°","180°","300°"])
        ax.set_ylabel("偏离三点均值的能量（meV）")
        ax.set_title(f"{title} · 三个势阱的相对深度",loc="left",fontweight="bold")
        ax.grid(axis="y",alpha=.2)
    for ax in axes.flat:
        ax.spines[["top","right"]].set_visible(False)
    handles,labels=axes[1,0].get_legend_handles_labels()
    fig.legend(handles,labels,loc="lower center",ncol=4,frameon=False)
    fig.subplots_adjust(top=.95,bottom=.12,left=.105,right=.98,hspace=.38,wspace=.29)
    fig.savefig(ROOT/"comparison.png", dpi=175, facecolor="white")
    plt.close(fig)


if __name__=="__main__":
    main()
