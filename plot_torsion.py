"""Plot held-out torsion energies and torques, one column for each independent seed."""

import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from torsion_train import SEEDS, TEST_BANDS

ROOT=Path("results/torsion")
COLORS={"full":"#117782","shell_average":"#ba4c21","center":"#76559c"}
LABELS={"full":"Full field","shell_average":"Spherical average","center":"Center rebuild"}


def main():
    with (ROOT/"predictions.csv").open() as f:
        records=list(csv.DictReader(f))
    fig,axes=plt.subplots(2,3,figsize=(12.5,6.3),sharex=True,sharey="row",layout="constrained")
    for col,seed in enumerate(SEEDS):
        for row,(field,unit) in enumerate((("rel_eV","Relative energy (eV)"),("torque_eV_rad","Torsional torque (eV/rad)"))):
            ax=axes[row,col]
            for a,b in TEST_BANDS:ax.axvspan(a,b,color="#c5dafa",alpha=.52,lw=0)
            for mode in COLORS:
                data=[r for r in records if r['seed']==str(seed) and r['mode']==mode]
                x=[float(r["angle_deg"]) for r in data]
                y=[float(r["pred_"+field]) for r in data]
                ax.plot(x,y,color=COLORS[mode],lw=1.7,label=LABELS[mode])
            y=[float(r["target_"+field]) for r in data]
            ax.plot(x,y,"--",color="#202020",lw=1.4,label="PBE0 reference")
            ax.spines[["top","right"]].set_visible(False)
            ax.grid(axis="y",alpha=.17)
            ax.set_xticks([0,45,90,135,180])
            if row==0:ax.set_title(f"Seed {seed}")
            if row==1:ax.set_xlabel("Dihedral angle (degrees)")
            if col==0:ax.set_ylabel(unit)
    fig.legend(*axes[0,0].get_legend_handles_labels(),loc="outside lower center",ncol=4,frameon=False)
    fig.suptitle("Rigid HOOH scan   ·   shaded bands are held-out test angles",fontsize=14)
    fig.savefig(ROOT/"torsion_curves.png",dpi=170)
    plt.close(fig)


if __name__=="__main__":
    main()
