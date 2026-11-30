"""Audit and summarize the held-out bond-length depth comparisons."""
import argparse
import csv
import json

import numpy as np
import torch

from benchmark_large_training import file_sha, save_json
from benchmark_torsion_depth import (
    CONFIGS, OUT, PARTIAL_CONFIGS, TIED_CONFIGS, Surface, pooled_metrics, predict, state_digest,
)
from torsion_depth_field import ProjectedField


def audit(graph, model, depth, seed, surface):
    folder = OUT/graph/f"{model}{depth}"/f"seed{seed}"
    metadata = json.loads((folder/"metrics.json").read_text())
    timing = json.loads((folder/"timing.json").read_text())
    assert (metadata["graph"],metadata["model"],metadata["depth"],metadata["seed"]) == (graph,model,depth,seed)
    assert metadata["data_sha256"] == surface.sha and metadata["checkpoint_sha256"] == file_sha(folder/"best.pt")
    assert metadata["epochs"] == 120 and metadata["batch"] == 16 and timing["wall_seconds"] > 0
    history = metadata["history"]
    assert len(history)==121 and min(history,key=lambda h:h["selection_score"])["epoch"]==metadata["best_epoch"]
    with np.load(folder/"test_predictions.npz") as source:
        ids = source["ids"]
        np.testing.assert_array_equal(ids,surface.ids["test"])
        values = [source[key] for key in ("energy","force","torque")]
        for x in values:
            assert np.isfinite(x).all()
        np.testing.assert_allclose(values[2],np.einsum("fij,fij->f",values[1],surface.tangent[ids].numpy()),atol=1.e-10)
        if graph=="bond" and model=="spherical":
            assert np.abs(values[2]).max()<1.e-8
        actual = pooled_metrics(surface,ids,values)
    reported = metadata["scores"]["test"]
    for key,value in actual.items():
        if isinstance(value,dict):
            np.testing.assert_allclose(list(value.values()),list(reported[key].values()),atol=1.e-10)
        else:
            np.testing.assert_allclose(value,reported[key],atol=1.e-10)
    row = dict(graph=graph,model=model,depth=depth,seed=seed,device=metadata["device"],
               parameters=metadata["parameters"],best_epoch=metadata["best_epoch"],wall_seconds=timing["wall_seconds"])
    if model in ("tied", "partial"):
        state = torch.load(folder/"best.pt",map_location="cpu",weights_only=True)
        n_layers = 1 if model == "tied" else 2
        assert row["parameters"] == 16+37*n_layers
        assert {int(key.split(".")[1]) for key in state if key.startswith("layers.")} == set(range(n_layers))
        torch.manual_seed(seed)
        replay_model = ProjectedField(depth,False,surface.neighbors,share_layers=model=="tied",
                                     share_after_first=model=="partial").double()
        assert state_digest(replay_model) == metadata["initial_state_sha256"]
        replay_model.load_state_dict(state)
        sample_indices = np.array([0,len(ids)//2,len(ids)-1])
        replay = predict(replay_model,surface,ids[sample_indices],False)
        for expected,replayed in zip(values,replay):
            np.testing.assert_allclose(replayed.detach().numpy(),expected[sample_indices],atol=1.e-9,rtol=1.e-8)
        row["initial_state_sha256"] = metadata["initial_state_sha256"]
        row["batch_order_sha256"] = metadata["batch_order_sha256"]
        if model == "partial" and depth == 2:
            original = OUT/graph/"full2"/f"seed{seed}"
            with np.load(original/"test_predictions.npz") as old:
                np.testing.assert_array_equal(old["ids"],ids)
                for expected,key in zip(values,("energy","force","torque")):
                    np.testing.assert_allclose(expected,old[key],atol=1.e-7,rtol=1.e-6)
    row.update({k:v for k,v in actual.items() if not isinstance(v,dict)})
    for length in ("1.45","1.5"):
        row.update({f"{k}_{length}":float(v) for k,v in actual[length].items()})
    return row


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--tied",action="store_const",const="tied",dest="sharing")
    modes.add_argument("--partial",action="store_const",const="partial",dest="sharing")
    sharing = parser.parse_args().sharing
    configs = {"tied":TIED_CONFIGS,"partial":PARTIAL_CONFIGS}.get(sharing,CONFIGS)
    torch.set_num_threads(1)
    rows = []
    summary = {}
    criteria = ("energy_mae_eV","cartesian_force_mae_eV_A","torque_mae_eV_rad","wall_seconds",
                "torque_136_eV_rad_1.45","torque_136_eV_rad_1.5","trans_minus_128_meV_1.45","trans_minus_128_meV_1.5")
    for graph in ("bond","radius"):
        surface = Surface("cpu",graph)
        test_ids = surface.ids["test"]
        target = pooled_metrics(surface,test_ids,[getattr(surface,k)[test_ids].numpy() for k in ("energy","force","torque")])
        summary[graph] = dict(target=target,models={})
        for model,depth in configs:
            sample = [audit(graph,model,depth,seed,surface) for seed in (43,44,45)]
            rows.extend(sample)
            summary[graph]["models"][f"{model}{depth}"] = {
                k:dict(mean=float(np.mean([r[k] for r in sample])),by_seed=[r[k] for r in sample])
                for k in criteria
            }
    if sharing:
        for graph in ("bond","radius"):
            for seed in (43,44,45):
                group = [r for r in rows if r["graph"]==graph and r["seed"]==seed]
                for key in ("initial_state_sha256","batch_order_sha256"):
                    assert len({r[key] for r in group}) == 1
        counts = [
            ("both_torque_signs",lambda r,length:r[f"torque_136_eV_rad_{length}"] < -1.e-6),
            ("both_rebounds",lambda r,length:r[f"trans_minus_128_meV_{length}"] > 0),
            ("both_minimum_angles_within_4_deg",
             lambda r,length:abs(r[f"min_angle_deg_{length}"]-r[f"target_min_angle_deg_{length}"]) <= 4),
        ]
        for graph,res in summary.items():
            for model in res["models"]:
                sample = [r for r in rows if r["graph"]==graph and model==f'{r["model"]}{r["depth"]}']
                res["models"][model]["parameters"] = sample[0]["parameters"]
                for key,check in counts:
                    res["models"][model][key] = sum(all(check(r,l) for l in ("1.45","1.5")) for r in sample)
                res["models"][model]["complete_shallow_wells"] = sum(
                    all(check(r,l) for _,check in counts for l in ("1.45","1.5")) for r in sample
                )
    prefix = sharing+"_" if sharing else ""
    with (OUT/f"{prefix}paired.csv").open("w",newline="") as target:
        writer = csv.DictWriter(target,fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    save_json(OUT/f"{prefix}summary.json",summary)
    if sharing:
        plot_sharing(summary,sharing)
    else:
        plot(summary)


def plot_sharing(summary, sharing):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    depths = (2,3,4)
    full = json.loads((OUT/"summary.json").read_text())
    series = [(full,"full","Independent layer weights","#a35436",.08)]
    if sharing == "partial":
        series += [(json.loads((OUT/"tied_summary.json").read_text()),"tied","Fully shared · 53 parameters","#18637c",-.10),
                   (summary,"partial","First layer separate · 90 parameters","#6d538a",-.01)]
    else:
        series.append((summary,"tied","Shared weights · 53 parameters","#18637c",-.08))
    fig,axes = plt.subplots(1,2,figsize=(8.5,3.6),sharey=True,layout="constrained")
    for ax,(graph,title) in zip(axes,(("bond","Three-bond graph"),("radius","3 Å radius graph"))):
        for result,prefix,label,color,offset in series:
            stats = [result[graph]["models"][f"{prefix}{d}"]["torque_mae_eV_rad"] for d in depths]
            ax.plot(np.array(depths)+offset,[p["mean"] for p in stats],marker="D",color=color,label=label)
            for depth,record in zip(depths,stats):
                ax.scatter(depth+offset+np.array([-.035,0,.035]),record["by_seed"],s=17,color=color,alpha=.60)
        ax.set_title(title,loc="left")
        ax.set_xlabel("Number of interactions")
        ax.set_xticks(depths)
        ax.grid(axis="y",alpha=.22)
        ax.spines[["top","right"]].set_visible(False)
    axes[0].set_ylabel("Held-out torque MAE (eV/rad)")
    axes[0].legend(frameon=False,fontsize=8)
    fig.savefig(OUT/f"{sharing}_torque_by_depth.png",dpi=175)
    plt.close(fig)


def plot(summary):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1,2,figsize=(8.8,3.45),layout="constrained",sharey=True)
    rows = (("full","Projected AtomField",(2,3,4),"#175c85"),
            ("spherical","Spherical AtomField",(2,3,4),"#9e6137"),
            ("painn","PaiNN",(2,4),"#1b795c"),
            ("exact","Exact AtomField",(2,),"#686477"))
    for ax, (graph,title) in zip(axes,(("bond","Three-bond graph"),("radius","3 Å radius graph"))):
        for model,label,depths,color in rows:
            records = [summary[graph]["models"][f"{model}{d}"]["torque_mae_eV_rad"] for d in depths]
            ax.plot(depths,[r["mean"] for r in records],color=color,marker="D",label=label)
            for d,record in zip(depths,records):
                ax.scatter(d+np.array([-.08,0.,.08]),record["by_seed"],s=14,alpha=.6,color=color)
        ax.set_title(title,loc="left")
        ax.set_xlabel("Interaction layers")
        ax.set_xticks((2,3,4))
        ax.set_yscale("log")
        ax.grid(axis="y",alpha=.25)
        ax.spines[["top","right"]].set_visible(False)
    axes[0].set_ylabel("Held-out torque MAE (eV/rad)")
    axes[0].legend(frameon=False,fontsize=8)
    fig.savefig(OUT/"torque_by_depth.png",dpi=175)
    plt.close(fig)


if __name__ == "__main__":
    main()
