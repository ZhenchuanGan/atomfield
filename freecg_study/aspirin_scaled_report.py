"""Plot the validation curves for the scaled AtomField and the first 500 FreeCG epochs."""
import argparse
import json
import re
import statistics
from pathlib import Path

from matplotlib import pyplot as plt

from prepare_large_benchmark import EV_PER_KCAL_MOL
from .data import OUT


def plot(folder):
    config = json.loads((folder/"config.json").read_text())
    archive = OUT/"rMD17/aspirin/freecg"
    reference = json.loads((archive/"config.json").read_text())
    for key in ("source_sha256","split_sha256"):
        if config[key] != reference[key]:
            raise ValueError(f"Archives differ in {key}")
    history = json.loads((folder/"curve.json").read_text())
    current = history[-1]["epoch"]
    baseline = {}
    for line in (archive/"run.log").read_text().splitlines():
        match = re.fullmatch(r"VALIDATION (\d+) (\[.*\])",line)
        if match and int(match[1]) <= 500:
            metrics = json.loads(match[2])
            baseline[int(match[1])] = (metrics[1]*EV_PER_KCAL_MOL, metrics[2]*EV_PER_KCAL_MOL)
    if len(baseline) != 500 or config["stage"] != "full" or len(config["val_rows"]) != reference["sizes"][1]:
        raise ValueError("Expected the full paired aspirin validation benchmark")
    fig,axes=plt.subplots(1,2,figsize=(10,4.1),layout="constrained")
    fig.suptitle(f"rMD17 aspirin   |   Validation on 50 conformations   |   AtomField epoch {current}/500")
    epochs=sorted(baseline)
    for k,(metric,unit) in enumerate((("energy_mae_eV","Energy MAE  (eV / molecule)"),
                                      ("force_mae_eV_A","Force MAE  (eV / Å)"))):
        ax=axes[k]
        ax.semilogy(epochs,[baseline[e][k] for e in epochs],color="#316981",label="FreeCG · 9 layers × 256")
        ax.semilogy([r["epoch"] for r in history],[r["val"][metric] for r in history],
                    color="#ac4a25",label=f"AtomField · 2 layers × {config['channels']}")
        ax.plot(current,history[-1]["val"][metric],"o",ms=4,color="#ac4a25")
        ax.set(xlabel="Epoch",ylabel=unit,xlim=(-3,503))
        ax.grid(axis="y",alpha=.23)
        ax.spines[["top","right"]].set_visible(False)
        ax.legend(frameon=False,fontsize=8)
    out=folder/"validation_comparison.png"
    tmp=out.with_suffix(".tmp.png")
    fig.savefig(tmp,dpi=155)
    plt.close(fig)
    tmp.replace(out)
    if current:
        seconds=statistics.median(r["epoch_seconds"] for r in history[-20:] if r["epoch"])
        print(f"Epoch {current}, recent median {seconds:.1f} s/epoch; wrote {out}")


if __name__ == "__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder",type=Path)
    plot(parser.parse_args().folder)
