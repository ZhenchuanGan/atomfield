"""Plot held-out tensor error and principal-axis error for the QM7b experiment."""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


ROOT = Path(__file__).resolve().parent
OUT = ROOT / "results/qm7b_tensor"
STYLES = {"frozen": ("冻结初始化", ":"), "trained": ("端到端", "-"), "refit": ("训练后重拟合", "--")}
FAMILIES = {"field": ("AtomField", "#146a78"), "painn": ("PaiNN", "#aa4c28")}


def errors(pred, ref, threshold):
    delta = pred-ref
    delta -= np.trace(delta,axis1=1,axis2=2)[:,None,None]*np.eye(3)/3
    evals, reference_axes = np.linalg.eigh(ref)
    _, predicted_axes = np.linalg.eigh(pred)
    selected = (evals[:,-1] - evals[:,-2]) > threshold
    cosine = (reference_axes[selected,:,-1] * predicted_axes[selected,:,-1]).sum(1)
    return np.linalg.norm(delta,axis=(1,2)), np.degrees(np.arccos(np.clip(abs(cosine),0,1)))


def main():
    with np.load(ROOT/"data/qm7b_polarizability.npz") as data, np.load(OUT/"split.npz") as split:
        order = {int(k):i for i,k in enumerate(data["id"])}
        ref = data["alpha"][[order[k] for k in split["test"]]]
        test_ids = split["test"]
        train_e = np.linalg.eigvalsh(data["alpha"][[order[k] for k in split["train"]]])
        threshold = np.median(train_e[:,-1]-train_e[:,-2])
    plt.rcParams.update({"font.family":["Noto Sans CJK JP","DejaVu Sans"],"font.size":10})
    fig, axes = plt.subplots(1,2,figsize=(10.8,4.7),sharey=True)
    fig.subplots_adjust(left=.085,right=.98,top=.77,bottom=.23,wspace=.17)
    grids = (np.linspace(0,25,300),np.linspace(0,40,300))
    for family,(name,color) in FAMILIES.items():
        for mode,(title,style) in STYLES.items():
            values = [[],[]]
            for seed in (43,44,45):
                with np.load(OUT/family/mode/f"seed{seed}"/"test_predictions.npz") as data:
                    np.testing.assert_array_equal(test_ids,data["id"])
                    for panel,err in enumerate(errors(data["alpha_pred"],ref,threshold)):
                        values[panel].append(np.searchsorted(np.sort(err),grids[panel],side="right")/len(err))
            for k,ax in enumerate(axes):
                ax.plot(grids[k],100*np.mean(values[k],axis=0),color=color,ls=style,lw=2,label=f"{name} · {title}")
    for ax, label, title in zip(axes,("无迹张量 Frobenius 误差（$a_0^3$）","最大极化率主轴的角误差（°）"),
                               ("各向异性张量 · 512 个分子","极化主轴 · 283 个方向明确的分子")):
        ax.set_title(title,loc="left")
        ax.set_xlabel(label)
        ax.set_ylim(0,101)
        ax.grid(color="#ddd",lw=.6)
        ax.spines[["top","right"]].set_visible(False)
    axes[0].set_ylabel("误差低于横轴值的分子比例（%）")
    fig.suptitle("QM7b 完整极化率 · 更靠左上的曲线误差更低",x=.033,y=.98,ha="left",fontsize=16)
    fig.legend(*axes[0].get_legend_handles_labels(),loc="lower center",ncol=3,frameon=False,
               fontsize=9,bbox_to_anchor=(.5,-.004))
    fig.savefig(OUT/"comparison.png",dpi=165,facecolor="white")
    plt.close(fig)


if __name__=="__main__":
    main()
