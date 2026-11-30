"""Compare three-scale linear and mixed quadratic readouts on identical frozen fields."""
import argparse
import json
import os
from time import perf_counter

import numpy as np
import torch

from benchmark_large_training import file_sha, save_json
from benchmark_md22_field_probe import OUT, refit
from benchmark_md22_varpro import Panel
from compare_md22_probe_width import VARIANCES, read_previous
from export_large_quadratic import load_model
from fit_large_readout import scores
from md22_varpro_fit import _fixed_field, coordinate_columns, force_columns_by_coordinate, pool_quadratic_channels
from summarize_md22_painn import RMD17_SYSTEMS, SYSTEMS, run_paths

PANELS = (*SYSTEMS, *RMD17_SYSTEMS)
ARMS = ("single", "multiscale", "multiscale_mixed")


def feature_row(model, d, pos, graph, center, arm):
    variances = (VARIANCES[1],) if arm == "single" else VARIANCES
    h, *averages = model.atomic_channels(d.z,pos,graph,probe_variance=variances)
    h = h.double()
    centered = h-center[d.z]
    elements = len(d.elements)
    base = pool_quadratic_channels(centered,d.z,model.quadratic_pairs,elements)
    differences = [average.double()-h for average in averages]

    def pool(values):
        return values.new_zeros((elements,values.shape[1])).index_add(0,d.z,values).flatten()

    features = [base, *(pool(diff) for diff in differences)]
    if arm == "multiscale_mixed":
        midscale = differences[1]
        mixed = (centered.unsqueeze(2)*midscale.unsqueeze(1)).flatten(1)
        features.append(pool(mixed))
    return torch.cat(features)


def multiscale_columns(model, d, plans, center, *, progress_every=0, fast_columns=False):
    """Evaluate all candidate readout basis values and force Jacobians."""
    values,forces = [], []
    start = perf_counter()
    with _fixed_field(model,True):
        for pos, graph in zip(d.pos,plans):
            p = pos.detach().requires_grad_()
            row = feature_row(model,d,p,graph,center,"multiscale_mixed")
            if fast_columns:
                check_first = len(forces) == 0
                jac = force_columns_by_coordinate(row, p, retain_graph=check_first)
                if check_first:
                    reference = coordinate_columns(row, p, 7)
                    torch.testing.assert_close(jac, reference, rtol=2e-4, atol=2e-6)
            else:
                jac = coordinate_columns(row, p, 7)
            forces.append(jac.cpu().numpy())
            values.append(row.detach().cpu().numpy())
            if progress_every and len(values) % progress_every == 0:
                seconds_per_frame = (perf_counter() - start) / len(values)
                remaining = seconds_per_frame * (len(plans) - len(values)) / 60
                print(f"Readout features {len(values)}/{len(plans)}, {seconds_per_frame:.2f} s/frame, "
                      f"about {remaining:.1f} min of feature extraction left", flush=True)
    values,forces = np.stack(values),np.stack(forces)
    n = len(d.elements)
    channels = center.shape[1]
    base = n * (channels + channels*(channels+1)//2)
    probe = n * channels
    single = np.r_[np.arange(base), np.arange(base+probe, base+2*probe)]
    return values, forces, (single, np.arange(base+3*probe), np.arange(values.shape[1]))


def measure(model,d,plans,center,heads,predictions,choice):
    names = ("single","selected")
    arms = {"single":"single", "selected":choice}
    coefficients = {name:torch.as_tensor(heads[arm]["weights"],device=d.device,dtype=torch.float64)
                    for name,arm in arms.items()}
    idx = d.splits["test"]
    visited = np.linspace(0,len(idx)-1,12,dtype=int)

    def predict(j,name):
        i, arm = idx[j], arms[name]
        pos = torch.as_tensor(d.xyz[i],dtype=d.pos.dtype,device=d.device).requires_grad_()
        energy = feature_row(model,d,pos,plans[i],center,arm)@coefficients[name]+heads[arm]["intercept"]
        force = -torch.autograd.grad(energy,pos)[0]
        return energy.detach().item(), force.detach().cpu().numpy()

    # Replay the fitted readout through its deployment path before timing.
    for j in visited[:3]:
        for name,arm in arms.items():
            energy, force = predict(j,name)
            np.testing.assert_allclose(energy, predictions[arm][0][j], atol=.006,rtol=.002)
            np.testing.assert_allclose(force, predictions[arm][1][j], atol=.007,rtol=.002)
    durations = {name:[] for name in names}
    for trial,j in enumerate(np.tile(visited,3)):
        for name in (names if trial%2==0 else names[::-1]):
            start = perf_counter()
            predict(j,name)
            torch.cuda.synchronize(d.device)
            durations[name].append(1000*(perf_counter()-start))
    return {name:dict(p50_ms=float(np.median(times)),n=len(times)) for name,times in durations.items()}


def publish(model,d,plans,center,heads,folder,seed,source_hash,*,fit_seconds=None):
    validation, test = (d.splits[name] for name in ("val","test"))
    predictions = {}
    for arm, head in heads.items():
        coef = torch.as_tensor(head["weights"],device=d.device,dtype=torch.float64)
        if "feature_basis_scores" not in head:
            head["feature_basis_scores"] = {name:head[name] for name in ("val","test")}
        # Float32 field pullbacks can accumulate in a different order when
        # contracting all weights at once. Selection and reporting use deployed forces.
        for name, ids in (("val",validation),("test",test)):
            energy, force = [],[]
            for i in ids:
                p = d.pos[i].detach().requires_grad_()
                e = feature_row(model,d,p,plans[i],center,arm)@coef+head["intercept"]
                f = -torch.autograd.grad(e,p)[0]
                energy.append(e.detach().item())
                force.append(f.detach().cpu().numpy())
            energy, force = np.asarray(energy), np.asarray(force)
            assert np.isfinite(energy).all() and np.isfinite(force).all()
            head[name] = scores(energy,force,d.e[ids],d.force[ids],d.se,d.sf)
            if name == "test":
                predictions[arm] = energy,force
    choice = min(ARMS,key=lambda arm:heads[arm]["val"]["selection_score"])
    timing = measure(model,d,plans,center,heads,predictions,choice)
    np.savez_compressed(folder/"test_predictions.npz",frame_idx=d.ids[test],reference_eV=d.reference,
       **{arm+"_"+key:value for arm,pair in predictions.items()
          for key,value in zip(("centered_energy_eV","force_eV_A"),pair)})
    save_json(folder/"metrics.json",dict(panel=d.name,seed=seed,device=d.device,data_sha256=file_sha(d.path),
              checkpoint_sha256=source_hash,heads=heads,selected=choice,latency=timing,
              train_center=center.cpu().tolist(),frozen_head_fit_seconds=fit_seconds))
    print(d.name,seed,choice,{m: round(r["test"]["force_mae_eV_A"],5) for m,r in heads.items()},flush=True)


def run(panel,seed,device):
    folder = OUT/"multiscale"/panel/f"seed{seed}"
    folder.mkdir(parents=True,exist_ok=True)
    previous = json.loads((folder/"metrics.json").read_text()) if (folder/"metrics.json").is_file() else None
    if previous and "feature_basis_scores" in previous["heads"]["single"]:
        return
    start = perf_counter()
    d = Panel(panel,device)
    field_dir, _ = run_paths(panel, seed)
    source = field_dir/"best.pt"
    source_hash = file_sha(source)
    model = load_model(torch.load(source,map_location=device,weights_only=True),device)
    plans = d.topology(model)
    reference = None
    if panel in SYSTEMS:
        reference = read_previous(d,panel,seed,source_hash)
        center = torch.as_tensor(reference["train_center"],dtype=torch.float64,device=device)
    else:
        with (field_dir/"metrics.json").open() as f:
            archived = json.load(f)
        assert archived["checkpoint_sha256"] == source_hash and archived["data_sha256"] == file_sha(d.path)
        train = d.splits["train"]
        center = torch.zeros((len(d.elements),4), device=device,dtype=torch.float64)
        with torch.no_grad():
            for i in train:
                center.index_add_(0,d.z,model.atomic_channels(d.z,d.pos[i],plans[i]).double())
        center /= len(train)*torch.bincount(d.z)[:,None]
    if previous:
        assert previous["data_sha256"] == file_sha(d.path) and previous["checkpoint_sha256"] == source_hash
        publish(model,d,plans,center,previous["heads"],folder,seed,source_hash)
        return
    values, forces, indices = multiscale_columns(model, d, plans, center)
    heads = {}
    for arm,cols in zip(ARMS,indices):
        head,_,_ = refit(d,values[:,cols],forces[...,cols],len(cols))
        heads[arm] = head
    if reference is not None:
        np.testing.assert_allclose(heads["single"]["test"]["force_mae_eV_A"],
                                   reference["heads"]["center_probe"]["test"]["force_mae_eV_A"],atol=.001,rtol=.002)
    publish(model,d,plans,center,heads,folder,seed,source_hash,fit_seconds=perf_counter()-start)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--panel",choices=PANELS,required=True)
    parser.add_argument("--seed", type=int, choices=(43,44,45), nargs="+",default=(43,44,45))
    parser.add_argument("--device",default="cuda:0")
    args = parser.parse_args()
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG",":4096:8")
    torch.set_num_threads(1)
    torch.cuda.set_device(args.device)
    torch.backends.cuda.matmul.allow_tf32=False
    torch.use_deterministic_algorithms(True)
    for seed in args.seed:
        run(args.panel,seed,args.device)


if __name__ == "__main__":
    main()
