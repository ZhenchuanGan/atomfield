"""Fit an optimal linear head to each replication's frozen backbone, outside the primary timings.

    taskset -c 10 /tmp/atom-field-nequip/bin/python control_linear_replication.py
"""
import argparse
import json
import os

for key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[key] = "1"

import numpy as np
import torch

from benchmark_large_training import file_sha, save_json
from extract_large_readout import radius_edges
from fit_large_readout import scores, solve_on_train
from large_field_energy import build_large_field
from run_quadratic_replication import DATA, OLD, OUT, PANELS, SEEDS


def fit_one(panel, seed, device):
    directory = OUT / panel / f"seed{seed}"
    primary = (OLD if panel == "ala3_256" and seed == 43 else directory) / "field_shared"
    source = primary / "backbone/best.pt"
    checkpoint_hash = file_sha(source)
    data_path = DATA / f"{panel}.npz"
    data_hash = file_sha(data_path)
    base_metrics = json.loads((primary / "backbone/metrics.json").read_text())
    assert base_metrics["seed"] == seed and base_metrics["data_sha256"] == data_hash
    assert base_metrics["checkpoint_sha256"] == checkpoint_hash
    quadratic = torch.load(primary / "refit.pt", map_location="cpu", weights_only=True)
    assert quadratic["parent_sha256"] == checkpoint_hash
    folder = directory / "linear_control"
    folder.mkdir(exist_ok=True, parents=True)
    metrics_path = folder / "metrics.json"
    predictions_path = folder / "test_predictions.npz"
    if metrics_path.exists() and predictions_path.exists():
        previous = json.loads(metrics_path.read_text())
        if (previous["source_checkpoint_sha256"], previous["data_sha256"]) != (checkpoint_hash, data_hash):
            raise ValueError(f"Stale control at {folder}")
        if previous["test_predictions_sha256"] == file_sha(predictions_path):
            return
    ck = torch.load(source, map_location="cpu", weights_only=True)
    with np.load(data_path) as data:
        xyz, energy, force, frames = (data[k] for k in ("pos", "energy", "force", "frame_idx"))
        species, types = np.unique(data["z"], return_inverse=True)
        splits = {s: data[s + "_idx"] for s in ("train", "val", "test")}
    tr = splits["train"]
    assert species.tolist() == ck["elements"] and ck["model"] == "field_shared"
    assert ck["epoch"] == base_metrics["selected_epoch"]
    rel_e = energy - ck["train_mean_eV"]
    se = rel_e[tr].std()
    sf = np.sqrt(np.mean(force[tr].astype(np.float64)**2))
    np.testing.assert_allclose((se, sf), (base_metrics["train_energy_std_eV"], base_metrics["train_force_rms_eV_A"]))
    model = build_large_field(len(species), "shared")
    model.load_state_dict(ck["state_dict"])
    model.to(device).eval().requires_grad_(False)
    z = torch.as_tensor(types, device=device)
    pos = torch.tensor(xyz, device=device, dtype=torch.float32)

    def feature_columns(i):
        p = pos[i].detach().requires_grad_()
        edges = radius_edges(xyz[i], ck["cutoff_A"], device)
        assert edges.shape[1] == base_metrics["edge_counts"][i]
        h = model.atomic_channels(z, p, edges).double()
        sums = h.new_zeros(len(species), h.shape[1]).index_add(0, z, h)
        return p, sums.flatten()

    n_weights = len(species) * 4
    x = np.empty((len(tr), n_weights))
    d = np.empty((len(tr), *pos.shape[1:], n_weights))
    for row, i in enumerate(tr):
        p, column = feature_columns(i)
        gradients = [torch.autograd.grad(c, p, retain_graph=j+1 < n_weights)[0]
                     for j, c in enumerate(column.unbind())]
        x[row] = column.detach().cpu().numpy()
        d[row] = -torch.stack(gradients, dim=-1).cpu().numpy()
    w, bias, solver = solve_on_train(x, d, rel_e[tr], force[tr], se, sf, "joint")
    weights = torch.as_tensor(w, device=device)
    results = {"train":scores(x @ w + bias, d @ w, rel_e[tr], force[tr], se, sf)}
    for split in ("val", "test"):
        ids = splits[split]
        pe, pf = [], []
        for i in ids:
            p, column = feature_columns(i)
            e = column @ weights + bias
            pf.append((-torch.autograd.grad(e, p)[0]).cpu().numpy())
            pe.append(e.item())
        results[split] = scores(np.asarray(pe), np.asarray(pf), rel_e[ids], force[ids], se, sf)
        if split == "test":
            with predictions_path.with_suffix(".tmp").open("wb") as f:
                np.savez_compressed(f, frame_idx=frames[ids], energy_eV=np.asarray(pe) + ck["train_mean_eV"],
                                    force_eV_A=np.asarray(pf))
            predictions_path.with_suffix(".tmp").replace(predictions_path)
    assert results["train"]["joint_loss"] <= solver["train_residual_sumsq_per_frame"] + 1e-8
    save_json(metrics_path, dict(panel=panel, seed=seed, source_checkpoint_sha256=checkpoint_hash,
              data_sha256=data_hash, test_predictions_sha256=file_sha(predictions_path),
              selected_backbone_epoch=ck["epoch"], species=species.tolist(), n_train=len(tr),
              n_head_weights=n_weights, weights=w.tolist(), relative_intercept_eV=bias, solver=solver,
              train_order_sha256=base_metrics["train_order_sha256"], splits=results))
    print(panel, seed, results["test"], flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--panel", choices=PANELS)
    parser.add_argument("--seed", choices=SEEDS, type=int)
    parser.add_argument("--device", default="cuda:0")
    args = parser.parse_args()
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.cuda.set_device(args.device)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    for seed in (args.seed,) if args.seed else SEEDS:
        for panel in (args.panel,) if args.panel else PANELS:
            fit_one(panel, seed, args.device)
