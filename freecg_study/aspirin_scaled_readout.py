"""Fit a restricted ridge correction to an already trained scaled AtomField.

Only the existing center and three probe linear coefficients and the molecular
intercept can change. The field and the trained quadratic and mixed terms keep
their checkpoint values. All reported validation estimates use direct forces.
"""
import argparse
import fcntl
import hashlib
import json
from pathlib import Path
from time import perf_counter

import numpy as np
from scipy.linalg import svd
import torch

from benchmark_large_training import save_json
from fit_large_quadratic import train_matrix
from fit_large_readout import scores
from md22_varpro_fit import coordinate_columns, force_columns_by_coordinate
from prepare_large_benchmark import EV_PER_KCAL_MOL
from .aspirin_scaled_model import ScaledAtomField
from .train import Data, atomic_torch


RIDGES = (1e-8, 1e-6, 1e-4, 1e-2)


def load_snapshot(path):
    # Training atomically replaces best.pt; hash and load from the same inode.
    with path.open("rb") as f:
        sha = hashlib.sha256()
        for block in iter(lambda: f.read(1 << 20), b""):
            sha.update(block)
        f.seek(0)
        return torch.load(f, map_location="cpu", weights_only=True), sha.hexdigest()


def active_columns(model, limit):
    channels = model.feature_mean.shape[-1]
    probe_start = channels + model.pairs.shape[-1]
    indices = torch.linspace(0,channels-1,min(limit,channels),device=model.coeff.device).round().long()
    return torch.cat((indices, *(indices+probe_start+k*channels for k in range(3)))), indices


def extract_train(model, data, z, ids, indices, scale):
    rows, jac, e, force = [], [], [], []
    for count, i in enumerate(ids, start=1):
        p = torch.as_tensor(data.pos[i],device=z.device,dtype=model.coeff.dtype).requires_grad_()
        energy = model(z,p[None])[0]*scale
        f, = torch.autograd.grad(-energy,p)
        raw = model._readout_inputs(z,p[None])[0]
        scaled = (raw-model.feature_mean[z])/model.feature_std[z]
        local = scaled.index_select(-1,indices).flatten(1)
        pooled = local.new_zeros((len(model.coeff),local.shape[1])).index_add(0,z,local).flatten()*scale
        column_function = coordinate_columns if len(pooled) <= p.numel() else force_columns_by_coordinate
        j = column_function(pooled,p,chunk_size=3)
        rows.append(pooled.detach().cpu().numpy())
        jac.append(j.detach().cpu().numpy())
        e.append(energy.item())
        force.append(f.detach().cpu().numpy())
        if count % 25 == 0 or count == len(ids):
            print(f"Training Jacobian {count}/{len(ids)}",flush=True)
    return np.stack(rows).astype(float),np.stack(jac).astype(float),np.array(e),np.stack(force)


def corrections(x, jac, de, df, energy_scale, force_scale, force_weight):
    a, y = train_matrix(x,jac,de,df,energy_scale,force_scale/np.sqrt(force_weight))
    scale = np.linalg.norm(a,axis=0)
    used = scale > 0
    if not np.any(used):
        raise ValueError("All candidate coefficients have zero training derivatives")
    u, s, vt = svd(a[:,used]/scale[used],full_matrices=False,check_finite=True)
    rhs = u.T @ y
    for ridge in RIDGES:
        w = np.zeros(x.shape[1])
        w[used] = (vt.T @ ((s/(s*s+ridge*s[0]**2))*rhs))/scale[used]
        yield ridge, w, float(np.mean(de-x@w))


def metrics(model,data,z,ids,config):
    energies, forces = [], []
    for group in np.array_split(ids, (len(ids)+1)//2):
        pos = torch.as_tensor(data.pos[group],device=z.device,dtype=model.coeff.dtype).requires_grad_()
        energy = model(z,pos) * config["energy_scale_eV"]
        force, = torch.autograd.grad(-energy.sum(),pos)
        energies.extend(energy.detach().cpu().numpy())
        forces.extend(force.detach().cpu().numpy())
    ref = (data.y[ids]-data.y[config["train_rows"]].mean())*EV_PER_KCAL_MOL
    val = scores(np.asarray(energies),np.asarray(forces),ref,data.force[ids].astype(float)*EV_PER_KCAL_MOL,
                 config["energy_scale_eV"],config["force_scale_eV_A"])
    mse = float(np.mean((np.asarray(energies)-ref)**2))
    val["freecg_joint_loss_kcal"] = (.05*mse+.95*val["force_rmse_eV_A"]**2)/EV_PER_KCAL_MOL**2
    return val


def sample(ids,limit):
    if limit is None:
        return ids
    if not 1 <= limit <= len(ids):
        raise ValueError("Subset limit must be positive and within the split size")
    return np.sort(np.random.default_rng(43).choice(ids,limit,replace=False))


def run(checkpoint,device,train_limit,val_limit,channel_limit):
    start = perf_counter()
    state, source_sha = load_snapshot(checkpoint)
    cfg = state["config"]
    data = Data("rMD17","aspirin")
    split_sha = hashlib.sha256(np.r_[data.train,data.val,data.test].astype("<i8").tobytes()).hexdigest()
    tr, va = data.train, data.val
    if cfg["stage"] == "small":
        order = np.random.default_rng(3451).permutation(tr)
        tr, va = order[:32], order[32:48]
    if (cfg["source_sha256"] != data.sha or cfg["split_sha256"] != split_sha
            or cfg["energy_center_kcal_mol"] != float(data.center+data.y[tr].mean())):
        raise ValueError("Different data, split, or training reference in checkpoint")
    np.testing.assert_array_equal(tr,cfg["train_rows"])
    np.testing.assert_array_equal(va,cfg["val_rows"])
    kinds, z = np.unique(data.z,return_inverse=True)
    np.testing.assert_array_equal(kinds,cfg["elements"])
    train, val = sample(tr,train_limit),sample(va,val_limit)
    model = ScaledAtomField(len(kinds),cfg["channels"],cfg["cutoff_A"]).to(device=device,dtype=state["weights"]["coeff"].dtype)
    model.load_state_dict(state["weights"])
    model.eval().requires_grad_(False)
    z = torch.tensor(z,dtype=torch.long,device=device)
    active, indices = active_columns(model,channel_limit)
    parent_w, parent_b = model.coeff.clone(), model.intercept.clone()
    name = f"epoch{state['epoch']}_{source_sha[:12]}_train{len(train)}_val{len(val)}_channels{len(indices)}"
    out = checkpoint.parent / "linear_probe_ridge" / name
    out.mkdir(exist_ok=True,parents=True)
    settings = dict(source_sha256=source_sha,data_sha256=data.sha,split_sha256=split_sha,
                    epoch=state["epoch"],channels=cfg["channels"],train_rows=train.tolist(),val_rows=val.tolist(),
                    correction="existing per-element linear center and three probes plus intercept",
                    candidate_coefficients=len(kinds)*len(active)+1,channel_indices=indices.cpu().tolist(),ridges=RIDGES,
                    fit_force_weight=cfg["force_weight"])
    with (out/"job.lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        if (out/"comparison.json").exists() and (out/"calibrated.pt").exists():
            print(f"Completed: {out}",flush=True)
            return
        raw = metrics(model,data,z,val,cfg)
        x, j, pred_e, pred_f = extract_train(model,data,z,train,indices,cfg["energy_scale_eV"])
        de = (data.y[train]-data.y[tr].mean())*EV_PER_KCAL_MOL-pred_e
        df = data.force[train].astype(float)*EV_PER_KCAL_MOL-pred_f
        best, winner, best_w, best_b = raw, "unchanged", parent_w, parent_b
        grid = {}
        for ridge, w, b in corrections(x,j,de,df,cfg["energy_scale_eV"],cfg["force_scale_eV_A"],cfg["force_weight"]):
            model.coeff[:,active] = parent_w[:,active]+model.coeff.new_tensor(w.reshape(len(kinds),-1))
            model.intercept.copy_(parent_b+b/cfg["energy_scale_eV"])
            value = metrics(model,data,z,val,cfg)
            grid[str(ridge)] = value
            if value["freecg_joint_loss_kcal"] < best["freecg_joint_loss_kcal"]:
                best, winner = value, ridge
                best_w, best_b = model.coeff.clone(), model.intercept.clone()
        model.coeff.copy_(best_w)
        model.intercept.copy_(best_b)
        atomic_torch(out/"calibrated.pt",dict(config=cfg, epoch=state["epoch"],weights=model.cpu().state_dict(),
                    calibration=settings,selected_ridge=winner))
        save_json(out/"comparison.json",dict(settings=settings,original=raw,calibrated=best,selected=winner,
                  grid=grid,selection="minimum FreeCG validation joint MSE: 0.05 energy + 0.95 force; unchanged permitted",
                  elapsed_seconds=perf_counter()-start))
        print(f"Saved {out}. Validation force MAE {raw['force_mae_eV_A']:.7f} -> {best['force_mae_eV_A']:.7f} eV/Å",flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint",type=Path)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--train-limit",type=int,help="Optional training subset for a pipeline check")
    parser.add_argument("--val-limit",type=int,help="Optional validation subset for a pipeline check")
    parser.add_argument("--channels-per-probe",type=int,default=32,
                        help="Choose up to this many evenly spaced channels before fitting.")
    args = parser.parse_args()
    if args.channels_per_probe < 1:
        parser.error("channels-per-probe must be positive")
    torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=False
    run(args.checkpoint,args.device,args.train_limit,args.val_limit,args.channels_per_probe)
