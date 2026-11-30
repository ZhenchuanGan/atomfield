"""Audit and compare independently trained ethane models using matched quadratic heads."""
import csv
import json

import numpy as np
import torch

from benchmark_large_training import file_sha, save_json
from benchmark_torsion_depth import ETHANE_OUT as OUT, Surface, pooled_metrics
from probe_torsion_readout import RIDGE


MODELS = {"abb": ("partial3","quadratic"),
          "painn2": ("painn2","painn_quadratic"),
          "painn3": ("painn3","painn3_quadratic")}
METRICS = ("stretch_mae_eV_A","torque_mae_eV_rad","cartesian_force_mae_eV_A","energy_mae_eV")


def selected_records(surface, graph, seed, name):
    variant, stem = MODELS[name]
    run = OUT/graph/variant/f"seed{seed}"
    model = json.loads((run/"metrics.json").read_text())
    timing = json.loads((run/"timing.json").read_text())
    folder = OUT/"field_readout"/graph/f"seed{seed}"
    readout = json.loads((folder/f"{stem}_metrics.json").read_text())
    assert (readout["graph"],readout["seed"]) == (graph,seed)
    assert model["data_sha256"] == readout["data_sha256"] == surface.sha
    assert model["checkpoint_sha256"] == readout["source_sha256"] == file_sha(run/"best.pt")
    assert model["epochs"] == 120 and model["batch"] == 8
    assert min(model["history"],key=lambda entry:entry["selection_score"])["epoch"] == model["best_epoch"]
    fit = readout["selected"]["quadratic"]
    candidates = readout["candidates"]["quadratic"]
    assert [c["ridge"] for c in candidates] == list(RIDGE)
    assert fit["val_score"] == min(c["val_score"] for c in candidates) and len(fit["weights"]) == 28
    rows = []
    ids = surface.ids["test"]
    ref = surface.force[ids].numpy()
    for head,path,prefix,reported in (
            ("original",run/"test_predictions.npz","",model["scores"]["test"]),
            ("quadratic",folder/f"{stem}_predictions.npz","quadratic_",fit["splits"]["test"])):
        with np.load(path) as stored:
            np.testing.assert_array_equal(ids,stored["ids"])
            values = [stored[prefix+k] for k in ("energy","force","torque")]
        np.testing.assert_allclose(values[2],(values[1]*surface.tangent[ids].numpy()).sum((1,2)),atol=1.e-10)
        scores = pooled_metrics(surface,ids,values)
        scores["stretch_mae_eV_A"] = float(np.abs((values[1]-ref)[:,surface.stretch_start:,0].sum(1)).mean())
        for key in METRICS:
            if key in reported:
                np.testing.assert_allclose(scores[key],reported[key],atol=1.e-10,rtol=1.e-8)
        record = dict(graph=graph,model=name,head=head,seed=seed,best_epoch=model["best_epoch"],
                      backbone_wall_s=timing["wall_seconds"],ridge=fit["ridge"] if head=="quadratic" else None,
                      rank=fit["rank"] if head=="quadratic" else None,
                      **{key:scores[key] for key in METRICS})
        for length in surface.roles["test"]:
            sub = scores[str(length)]
            for key in ("min_angle_deg","target_min_angle_deg","barrier_meV","target_barrier_meV","periodicity_error_meV"):
                record[f"{key}_{length}"] = sub[key]
        record["barrier_mae_meV"] = float(np.mean([abs(scores[str(l)]["barrier_meV"]-
                                                      scores[str(l)]["target_barrier_meV"]) for l in surface.roles["test"]]))
        rows.append(record)
    return rows,model["batch_order_sha256"]


def main():
    torch.set_num_threads(1)
    summary, all_rows = {},[]
    for graph in ("bond","radius"):
        surface = Surface("cpu",graph,"ethane")
        jobs = [selected_records(surface,graph,seed,model) for seed in (43,44,45) for model in MODELS]
        for i in range(0,len(jobs),len(MODELS)):
            assert len({order for _,order in jobs[i:i+len(MODELS)]}) == 1
        rows = [r for pair,_ in jobs for r in pair]
        all_rows.extend(rows)
        summary[graph] = {}
        for model in MODELS:
            for head in ("original","quadratic"):
                sample = [r for r in rows if r["model"]==model and r["head"]==head]
                summary[graph][f"{model}_{head}"] = {
                    k:dict(by_seed=[r[k] for r in sample],mean=float(np.mean([r[k] for r in sample])))
                    for k in (*METRICS,"barrier_mae_meV","backbone_wall_s")
                }
        summary[graph]["data_sha256"] = surface.sha
    with (OUT/"paired.csv").open("w",newline="") as stream:
        writer = csv.DictWriter(stream,fieldnames=list(all_rows[0]))
        writer.writeheader()
        writer.writerows(all_rows)
    save_json(OUT/"summary.json",summary)
    plot()


def plot():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(2,2,sharex=True,sharey=True,figsize=(8.3,5.2),layout="constrained")
    styles = {"abb":("ABB","#196884"),"painn2":("PaiNN 2 layers","#aa5034"),"painn3":("PaiNN 3 layers","#777294")}
    for i,(graph,title) in enumerate((("bond","Covalent graph"),("radius","3 Å radius graph"))):
        surface = Surface("cpu",graph,"ethane")
        test = surface.ids["test"]
        for ax,length in zip(axes[i],surface.roles["test"]):
            subset = surface.length[test] == length
            phi = surface.angle[test][subset]
            anchor = np.flatnonzero(phi==60)[0]
            ref = surface.energy[test][subset].numpy()
            ax.plot(phi,1000*(ref-ref[anchor]),color="black",lw=1.7,label="Reference")
            for name,(_,stem) in MODELS.items():
                sample = []
                for seed in (43,44,45):
                    path = OUT/"field_readout"/graph/f"seed{seed}"/f"{stem}_predictions.npz"
                    with np.load(path) as a:
                        e = a["quadratic_energy"][subset]
                    sample.append(1000*(e-e[anchor]))
                sample = np.stack(sample)
                label,color = styles[name]
                ax.plot(phi,sample.mean(0),color=color,label=label)
                ax.fill_between(phi,sample.min(0),sample.max(0),color=color,alpha=.12)
            ax.set_title(f"{title} · C–C {length:.3f} Å",loc="left",fontsize=10)
            ax.spines[["top","right"]].set_visible(False)
            ax.grid(alpha=.17)
        axes[i,0].set_ylabel("Relative energy (meV)")
    for ax in axes[1]:
        ax.set_xlabel("Torsion angle (degrees)")
    axes[0,0].legend(frameon=False,fontsize=8)
    fig.savefig(OUT/"torsion_curves.png",dpi=175)
    plt.close(fig)


if __name__=="__main__":
    main()
