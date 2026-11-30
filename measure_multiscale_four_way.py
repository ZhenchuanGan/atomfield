"""Replay and time the four models with matched single-geometry E/F calls."""
import argparse
import json
import os
from time import perf_counter

import numpy as np
import torch

from benchmark_large_training import CUTOFF, file_sha, save_json
from benchmark_md22_field_probe import OUT as PROBES
from benchmark_md22_varpro import Panel
from compare_mace import OUT as MACE
from compare_md22_multiscale_probe import feature_row
from export_large_quadratic import load_model
from extract_large_readout import radius_edges
from run_multiscale_four_way import FREECG, OUT
from summarize_md22_painn import RMD17_SYSTEMS, SYSTEMS, run_paths
from summarize_quadratic_replication import SEEDS, read


PANELS = (*SYSTEMS, *RMD17_SYSTEMS)
MODELS = ("atomfield_multiscale", "painn", "mace", "freecg")


def load_predictor(method,d,seed):
    idx = d.splits["test"]
    field, painn = run_paths(d.name,seed)
    if method == "atomfield_multiscale":
        folder = PROBES/"multiscale"/d.name/f"seed{seed}"
        m = read(folder/"metrics.json")
        assert m["checkpoint_sha256"]==file_sha(field/"best.pt")
        center = m.get("train_center")
        if center is None:
            center = read(PROBES/d.name/f"seed{seed}"/"metrics.json")["train_center"]
        center = torch.as_tensor(center,dtype=torch.float64,device=d.device)
        model = load_model(torch.load(field/"best.pt",map_location=d.device,weights_only=True),d.device)
        head = m["selected"]
        coeff = torch.as_tensor(m["heads"][head]["weights"],dtype=torch.float64,device=d.device)
        bias = m["heads"][head]["intercept"]
        def prepare(edges):
            return model.prepare_topology(d.z,edges)

        def energy(pos,plan):
            return feature_row(model,d,pos,plan,center,head)@coeff+bias
        with np.load(folder/"test_predictions.npz") as a:
            np.testing.assert_array_equal(a["frame_idx"],d.ids[idx])
            reference = a[head+"_centered_energy_eV"],a[head+"_force_eV_A"]
        return energy,prepare,reference

    folder = {"painn":painn,"mace":MACE/d.name/f"seed{seed}","freecg":FREECG/d.name/f"seed{seed}"}[method]
    m = read(folder/"metrics.json")
    if method == "painn":
        from painn_torsion import BondPaiNN
        model = BondPaiNN(d.elements)
    elif method == "mace":
        from mace_baseline import MaceEnergy
        model = MaceEnergy(d.elements,d.z,m["avg_train_neighbors"],CUTOFF)
    else:
        from freecg_baseline import FreeCGEnergy
        model = FreeCGEnergy(d.elements,d.z,CUTOFF,m["settings"]["energy_scale"])
    assert file_sha(folder/"best.pt")==m["checkpoint_sha256"]
    ck = torch.load(folder/"best.pt",map_location=d.device,weights_only=True)
    model.to(d.device).load_state_dict(ck["state_dict"])
    model.eval().requires_grad_(False)
    def prepare(edges):
        return edges.T if method == "painn" else [edges]

    def energy(pos,graph):
        if method=="painn":
            return model(pos[None],d.z,graph).reshape(())
        return model(pos[None],graph).reshape(())
    with np.load(folder/"test_predictions.npz") as a:
        np.testing.assert_array_equal(a["frame_idx"],d.ids[idx])
        reference = a["energy_eV"]-d.reference,a["force_eV_A"]
    return energy,prepare,reference


def run(method,panel,device):
    d = Panel(panel,device)
    test = d.splits["test"]
    visited = np.linspace(0,len(test)-1,12,dtype=int)
    graph_device = "cpu" if method == "atomfield_multiscale" else device
    graphs = [radius_edges(d.xyz[i],CUTOFF,graph_device) for i in test]
    for seed in SEEDS:
        folder = OUT/"latency"/panel/f"seed{seed}"
        folder.mkdir(parents=True,exist_ok=True)
        path = folder/f"{method}.json"
        if path.is_file() and "cached_graph_p50_ms" in read(path):
            continue
        model, prepare, reference = load_predictor(method,d,seed)
        plans = [prepare(edges) for edges in graphs]

        def predict(j,*,rebuild_graph):
            coords = d.xyz[test[j]]
            graph = prepare(radius_edges(coords,CUTOFF,graph_device)) if rebuild_graph else plans[j]
            pos = torch.as_tensor(coords,device=device,dtype=torch.float32).requires_grad_()
            e = model(pos,graph)
            f = -torch.autograd.grad(e,pos)[0]
            return e.item(),f.detach().cpu().numpy()

        for i,j in enumerate(visited):
            e,f = predict(j,rebuild_graph=True)
            if i < 3:
                np.testing.assert_allclose(e,reference[0][j],atol=.008,rtol=.002)
                np.testing.assert_allclose(f,reference[1][j],atol=.008,rtol=.003)
        times = {True: [], False: []}
        torch.cuda.synchronize(device)
        for trial,j in enumerate(np.tile(visited,3)):
            for rebuild in ((True,False) if trial%2==0 else (False,True)):
                start = perf_counter()
                predict(j,rebuild_graph=rebuild)
                torch.cuda.synchronize(device)
                times[rebuild].append(1000*(perf_counter()-start))
        full, cached = times[True], times[False]
        save_json(path,dict(model=method,panel=panel,seed=seed,device=device,n=len(full),
                            gpu=torch.cuda.get_device_name(device),p50_ms=float(np.median(full)),
                            p90_ms=float(np.quantile(full,.9)),cached_graph_p50_ms=float(np.median(cached)),
                            cached_graph_p90_ms=float(np.quantile(cached,.9)),
                            scope="Host coordinates to host energy and forces, including radius graph construction."))
        print(method,panel,seed,round(float(np.median(full)),2),flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model",choices=MODELS,required=True)
    parser.add_argument("--panel",choices=PANELS,nargs="+",default=PANELS)
    parser.add_argument("--device",default="cuda:0")
    args = parser.parse_args()
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG",":4096:8")
    torch.set_num_threads(1)
    torch.cuda.set_device(args.device)
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=False
    torch.use_deterministic_algorithms(True)
    for panel in args.panel:
        run(args.model,panel,args.device)


if __name__ == "__main__":
    main()
