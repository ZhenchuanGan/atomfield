"""End-to-end cost on the small QM9 split, timed outside each fresh Python process.

From the project root, for example:
  /tmp/atom-field-nequip/bin/python benchmark_full_qm9.py --repeats 3 --cpu 4
"""
from time import perf_counter
PROCESS_ENTRY = perf_counter()

import argparse
import csv
import hashlib
import json
import os
from pathlib import Path
import statistics
import subprocess
import sys


DATA = Path("data/qm9_small.npz")
HOLDOUT = Path("data/qm9_fresh.npz")
DEFAULT_OUTPUT = Path("results/cost_cg/full_qm9")
NAMES = ("field_shared", "nequip_l1", "nequip_l2", "nequip_l3", "nequip_l4")


def worker(family, out):
    import numpy as np
    import torch
    from training import energy_force_loss
    if family == "field_shared":
        from atom_field import AtomFieldPotential
        from width_energy import width_energy
    else:
        from nequip_baseline import NequIPEnergy

    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.manual_seed(43)
    rng = np.random.default_rng(43)
    with np.load(DATA) as data:
        tr, va, test = [data[key] for key in ("train_idx", "val_idx", "test_idx")]
        zz, xyz, labels, ids = [data[key] for key in ("z","pos","energy","qm9_id")]
    with np.load(HOLDOUT) as extra:
        assert not set(ids) & set(extra["qm9_id"])
        n0 = len(zz)
        fresh = np.arange(n0,n0+len(extra["z"]))
        zz, xyz, labels, ids = [np.concatenate((old,extra[k])) for old,k in
                                zip((zz,xyz,labels,ids),("z","pos","energy","qm9_id"))]
    assert [len(idx) for idx in (tr, va, test, fresh)] == [64,16,16,12]
    species = np.unique(zz[tr][zz[tr]>0])
    counts = np.stack([(zz == s).sum(1) for s in species], axis=1)
    sizes = counts.sum(1)
    np.testing.assert_array_equal(sizes, (zz>0).sum(1))
    reference = np.linalg.lstsq(counts[tr],labels[tr],rcond=None)[0]
    scale = float(np.std(labels[tr] / sizes[tr]))
    residual = torch.tensor(labels-counts@reference,dtype=torch.float32)
    target64 = labels-counts@reference
    num_edges = 0
    for i in tr:
        pts = xyz[i][zz[i]>0]
        num_edges += (((pts[:,None]-pts[None,:])**2).sum(-1)<9.).sum() - len(pts)
    neighbors = float(num_edges/sizes[tr].sum())
    types = torch.tensor(np.searchsorted(species,zz),dtype=torch.long)
    pos = torch.tensor(xyz,dtype=torch.float32)
    mask = torch.tensor(zz>0)
    ns = torch.from_numpy(sizes)
    params = dict(elements=len(species), features=4, layers=2, cutoff_A=3.0)
    if family == "field_shared":
        model = AtomFieldPotential(len(species))
        params["shared_width_A"] = 0.6
    else:
        lmax = int(family.removeprefix("nequip_l"))
        model = NequIPEnergy(len(species),neighbors,3.0,l_max=lmax)
        params["lmax"] = lmax
        params["cg_by_layer"] = [
            dict(instructions=len(comp.instructions), input=str(comp.irreps_in1),
                 edge=str(comp.irreps_in2), output=str(comp.irreps_out))
            for name,comp in model.named_modules() if name.endswith(".tp")]
    optimizer = torch.optim.Adam(model.parameters(),lr=.003)
    params["parameters"] = sum(p.numel() for p in model.parameters())

    def predict(idx):
        # On every call rebuild the 3 Å graph and all coordinate-dependent quantities.
        n = int(sizes[idx].max())
        z, x, m = types[idx,:n], pos[idx,:n], mask[idx,:n]
        if family == "field_shared":
            return width_energy(model,z,x,m)
        batch = torch.arange(len(idx)).repeat_interleave(ns[idx])
        return model(z[m],x[m],batch)

    @torch.no_grad()
    def evaluate(idx):
        model.eval()
        pred = torch.cat([predict(idx[start:start+8]) for start in range(0,len(idx),8)]).numpy()
        error = pred-target64[idx]
        return float(np.abs(error).mean()), pred+counts[idx]@reference

    threshold_seconds = None
    order_hash = hashlib.sha256()
    best = float("inf")
    best_epoch = None
    out.mkdir(parents=True,exist_ok=True)
    init = {"train":evaluate(tr)[0],"val":evaluate(va)[0]}
    phase_start = perf_counter()
    with (out/"history.csv").open("w",newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["epoch","train_mae_eV","validation_mae_eV","wall_seconds_since_worker_entry"])
        for epoch in range(1,201):
            model.train()
            perm = rng.permutation(tr)
            order_hash.update(ids[perm].astype("<i8").tobytes())
            for start in range(0,len(tr),8):
                idx = perm[start:start+8]
                pred = predict(idx)
                loss = energy_force_loss(pred,residual[idx],ns[idx],scale)
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                optimizer.step()
            train_mae, val_mae = evaluate(tr)[0],evaluate(va)[0]
            if not np.isfinite([train_mae,val_mae]).all():
                raise ValueError("Nonfinite evaluation")
            elapsed = perf_counter() - PROCESS_ENTRY
            if threshold_seconds is None and val_mae <= 0.30:
                threshold_seconds = elapsed
            writer.writerow([epoch,train_mae,val_mae,elapsed])
            handle.flush()
            if val_mae < best:
                best, best_epoch = val_mae,epoch
                torch.save(model.state_dict(),out/"best.pt")
    epochs_seconds = perf_counter()-phase_start
    model.load_state_dict(torch.load(out/"best.pt",weights_only=True,map_location="cpu"))
    np.testing.assert_allclose(evaluate(va)[0],best,atol=1e-9,rtol=0)
    scores = {}
    with (out/"predictions.csv").open("w",newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["split","qm9_id","energy_eV","prediction_eV"])
        for split, idx in (("original16",test),("extra12",fresh)):
            scores[split], preds = evaluate(idx)
            writer.writerows(zip([split]*len(idx),ids[idx],labels[idx],preds))
    scores["combined28"] = (16*scores["original16"]+12*scores["extra12"])/28
    result = dict(model=family, config=params, dtype="float32",seed=43,epochs=200,batch_size=8,
                  lr=.003,threads=torch.get_num_threads(), torch_version=str(torch.__version__),
                  cpu_affinity=sorted(os.sched_getaffinity(0)), energy_scale=scale, reference_eV=reference.tolist(),
                  order_sha256=order_hash.hexdigest(), initial_mae_eV=init,
                  time_to_validation_mae_030=threshold_seconds,
                  best_epoch=best_epoch,best_val_mae_eV=best, test_mae_eV=scores, epochs_seconds=epochs_seconds)
    (out/"metrics.json").write_text(json.dumps(result,indent=2,allow_nan=False)+"\n")


def run(args):
    args.output.mkdir(parents=True,exist_ok=True)
    env = dict(os.environ,OMP_NUM_THREADS="1",OPENBLAS_NUM_THREADS="1",MKL_NUM_THREADS="1")
    trials = {m:[] for m in args.models}
    hashes = set()
    for rep in range(args.repeats):
        # Rotate order to reduce correlation with run order and host temperature.
        order = args.models[rep%len(args.models):]+args.models[:rep%len(args.models)]
        for model in order:
            directory = args.output/f"run{rep+1}"/model
            directory.mkdir(parents=True,exist_ok=True)
            cmd = ["taskset","-c",str(args.cpu),sys.executable,__file__,"--worker",model,"--output",str(directory)]
            with (directory/"process.log").open("w") as log:
                start = perf_counter()
                subprocess.run(cmd,env=env,stdout=log,stderr=subprocess.STDOUT,check=True)
                seconds = perf_counter()-start
            result = json.loads((directory/"metrics.json").read_text())
            hashes.add(result["order_sha256"])
            if len(hashes) != 1:
                raise ValueError("Batch order was not identical")
            trials[model].append(dict(seconds=seconds, **result))
            print(rep+1,model,round(seconds,3),result["best_epoch"],result["test_mae_eV"],flush=True)
            summary = dict(data_sha256={str(p):hashlib.sha256(p.read_bytes()).hexdigest()
                                         for p in (DATA,HOLDOUT)},
                           protocol="Independent fresh worker per trial, external process wall time from "
                                    "spawn through exit. Includes runtime imports, file input, decomposition "
                                    "of train-only elemental references, model initialization, optimizer, "
                                    "200 epochs with train/validation evaluation, best checkpoint writes and "
                                    "reload, test evaluation, CSV + metrics output. No warmup. "
                                    "Common OS file caches and installed dependencies.",
                           trials=trials,median_seconds={m:statistics.median(t["seconds"] for t in runs)
                                                        for m,runs in trials.items() if runs})
            (args.output/"summary.json").write_text(json.dumps(summary,indent=2,allow_nan=False)+"\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--worker",choices=NAMES)
    parser.add_argument("--models",nargs="+",choices=NAMES,default=list(NAMES))
    parser.add_argument("--output",type=Path,default=DEFAULT_OUTPUT)
    parser.add_argument("--cpu",type=int,default=4)
    parser.add_argument("--repeats",type=int,default=3)
    args = parser.parse_args()
    if args.worker:
        worker(args.worker,args.output)
    else:
        run(args)
