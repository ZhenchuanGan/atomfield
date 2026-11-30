"""Frozen C16 aspirin field, dense FP64 features and forces, at 4 Å."""
import argparse
import fcntl
import json
from pathlib import Path
from time import perf_counter

import numpy as np
from scipy.linalg import svd
import torch

from benchmark_large_training import file_sha, save_json
from compare_md22_multiscale_probe import feature_row
from diagnose_md22_readout_ridge import RIDGES
from fit_large_quadratic import train_matrix
from fit_large_readout import scores
from md22_varpro_fit import force_columns_by_coordinate
from .aspirin_varpro import AspirinPanel, OUT_VARPRO, force_mae_floor, load_model


ARM = "multiscale_mixed"


def extract(panel, model, plans, ids, center):
    t = perf_counter()
    energies, forces = [], []
    for k, i in enumerate(ids, start=1):
        p = panel.pos[i].detach().requires_grad_()
        row = feature_row(model, panel, p, plans[i], center, ARM)
        jac = force_columns_by_coordinate(row, p)
        energies.append(row.detach().cpu().numpy())
        forces.append(jac.detach().cpu().numpy())
        if k % 25 == 0 or k == len(ids):
            elapsed = perf_counter()-t
            print(f"FP64 features {k}/{len(ids)}, {elapsed/k:.2f} s/frame", flush=True)
    return np.stack(energies), np.stack(forces)


def predict(panel, model, plans, ids, center, weights, intercept):
    coef = center.new_tensor(weights)
    e, f = [], []
    for i in ids:
        p = panel.pos[i].detach().requires_grad_()
        energy = feature_row(model, panel, p, plans[i], center, ARM) @ coef + intercept
        force, = torch.autograd.grad(-energy, p)
        e.append(energy.item())
        f.append(force.cpu().numpy())
    return np.array(e), np.stack(f)


def restore_locked(path, device):
    """Restore the exact dense-FP64 field, center, selected weights and intercept for deployment."""
    state = torch.load(path, map_location=device, weights_only=True)
    model = load_model(state["field"], device).double()
    model.load_state_dict(state["field"]["state_dict"])
    model.backend = "dense"
    return model, state["center"], state["heads"][state["selected_force_weight"]]


def evaluate(panel, model, plans, ids, center, head):
    energy, force = predict(panel, model, plans, ids, center, head["weights"], head["intercept"])
    out = scores(energy, force, panel.e[ids], panel.force[ids], panel.se, panel.sf)
    out["force_per_frame"] = np.abs(force-panel.force[ids]).mean(axis=(1,2)).tolist()
    out["energy_per_frame"] = np.abs(energy-panel.e[ids]).tolist()
    return out


def solve(panel, train, val, train_features, val_features, force_weight):
    x, j = train_features
    xv, jv = val_features
    # Dividing the force normalization by sqrt(lambda) multiplies its squared loss by lambda.
    A, y = train_matrix(x, j, panel.e[train], panel.force[train], panel.se, panel.sf / np.sqrt(force_weight))
    scale = np.linalg.norm(A, axis=0)
    active = scale > 0
    U, s, vt = svd(A[:, active] / scale[active], full_matrices=False)
    rhs = U.T @ y
    rank_tol = max(A.shape) * np.finfo(np.float64).eps * s[0]
    best = None
    for ridge in RIDGES:
        if ridge == 0.:
            inv = np.divide(1., s, out=np.zeros_like(s), where=s > rank_tol)
        else:
            inv = s / (s*s + ridge*s[0]**2)
        coef = np.zeros(x.shape[1], dtype=np.float64)
        coef[active] = vt.T @ (inv*rhs) / scale[active]
        intercept = float((panel.e[train] - x @ coef).mean())
        val_metrics = scores(xv@coef+intercept, jv@coef, panel.e[val], panel.force[val], panel.se, panel.sf)
        if best is None or val_metrics["selection_score"] < best["val_basis"]["selection_score"]:
            best = dict(ridge=ridge, weights=coef.tolist(), intercept=intercept, force_weight=force_weight,
                        val_basis=val_metrics, rank=int(np.count_nonzero(s > rank_tol)),
                        condition=float(s[0]/s[-1]))
    return best


def cached_features(folder, panel, model, plans, ids, name, center):
    """Read an exact FP64 extraction and check it against the independent dense forward."""
    with np.load(folder / f"{name}.npz", allow_pickle=False) as bundle:
        np.testing.assert_array_equal(bundle["ids"], panel.ids[ids])
        if str(bundle["source_sha"]) != panel.source_sha256 or str(bundle["split_sha"]) != panel.split_sha256:
            raise ValueError(f"{name} data source or split mismatch")
        x, j = bundle["x"], bundle["j"]
    if x.shape != (len(ids),1368) or j.shape != (*panel.pos[ids].shape, x.shape[1]):
        raise ValueError(f"Unexpected {name} feature dimensions")
    if x.dtype != np.float64 or j.dtype != np.float64 or not np.isfinite(x).all() or not np.isfinite(j).all():
        raise ValueError(f"Invalid {name} FP64 features")
    # A moderate-norm head checks first derivatives without amplification from an ill-conditioned fit.
    subset = np.unique(np.linspace(0, len(ids)-1, min(3,len(ids)), dtype=int))
    coef = np.random.default_rng(197).standard_normal(x.shape[1])
    e, f = predict(panel,model,plans,ids[subset],center,coef,0.)
    np.testing.assert_allclose(x[subset]@coef,e,rtol=1e-9,atol=1e-10)
    np.testing.assert_allclose(j[subset]@coef,f,rtol=1e-9,atol=1e-10)
    return x, j


def sample(panel, pilot):
    t, v = panel.splits["train"], panel.splits["val"]
    if not pilot:
        return t, v, np.array([], dtype=np.int64)
    rng = np.random.default_rng(671)
    t, v = rng.choice(t, 64, replace=False), rng.permutation(v)
    panel.se = float(panel.e[t].std())
    panel.sf = float(np.sqrt((panel.force[t]**2).mean()))
    return t, v[:25], v[25:]


def run(device, *, oracle_only=False, pilot=False, cache=None):
    start = perf_counter()
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    panel = AspirinPanel(device, load_test=False)
    # Match coordinates seen by the FP32 baseline; promote them before ANY field operation.
    panel.pos = panel.pos.double()
    train, val, held = sample(panel, pilot)
    seed = 43
    source = OUT_VARPRO / f"channels16/frozen/seed{seed}"
    ck = source / "best.pt"
    frozen = torch.load(ck, map_location=device, weights_only=True)
    if frozen["epoch"] != 0 or frozen["split_sha256"] != panel.split_sha256 or frozen["source_sha256"] != panel.source_sha256:
        raise ValueError("Mismatch between aspirin split and initialization checkpoint")
    model = load_model(frozen, device).double().requires_grad_(False)
    model.backend = "dense"
    model.base.field.cutoff = 4.
    variant = "cpu_cache_fp64" if cache is not None else "dense_fp64"
    folder = OUT_VARPRO / f"channels16/{variant}/seed{seed}/cutoff4"
    if pilot:
        folder /= "pilot64"
    folder.mkdir(exist_ok=True, parents=True)
    metadata = dict(seed=seed, channels=16, cutoff_A=4., initial_sha256=file_sha(ck),
                    source_sha256=panel.source_sha256, split_sha256=panel.split_sha256,
                    readout=ARM, backend="dense", dtype="float64", feature_backend=variant,
                    coordinate_input="FP32 aspirin coordinates promoted to FP64",
                    train_rows=panel.ids[train].tolist(), val_rows=panel.ids[val].tolist(),
                    held_rows=panel.ids[held].tolist(), train_energy_mean_eV=panel.reference,
                    energy_scale_eV=panel.se, force_scale_eV_A=panel.sf)
    completed = folder/("oracle.json" if oracle_only else "fit.json")
    if completed.exists():
        record = json.loads(completed.read_text())
        if record["provenance"] != metadata:
            raise ValueError(f"Different provenance in {completed}")
        if oracle_only or (folder/"locked.pt").exists() and file_sha(folder/"locked.pt") == record["checkpoint_sha256"]:
            print(f"Loaded completed result {completed}", flush=True)
            return
    plans = panel.topology(model)
    center = panel.pos.new_zeros(len(panel.counts),16)
    with torch.no_grad():
        for i in train:
            center.index_add_(0,panel.z,model.atomic_channels(panel.z,panel.pos[i],plans[i]))
        center /= len(train)*torch.bincount(panel.z)[:,None]

    # Both solves and the diagnostic consume the same high-precision val Jacobian.
    if cache is None:
        val_X, val_J = extract(panel, model, plans, val, center)
    else:
        original_center = np.load(cache / "center.npy", allow_pickle=False)
        np.testing.assert_allclose(center.cpu().numpy(), original_center, atol=2e-13, rtol=2e-13)
        center = torch.as_tensor(original_center, device=device, dtype=torch.float64)
        val_X, val_J = cached_features(cache,panel,model,plans,val,"val",center)
    target = panel.force[val].ravel()
    w, floor, rank = force_mae_floor(val_J.reshape(len(target), -1), target)
    _, replay = predict(panel, model, plans, val, center, w, 0.)
    oracle = dict(scope="validation labels used only to diagnose feature span", rank=rank,
                  relative_singular_value_tolerance=max(len(target), val_J.shape[-1])*np.finfo(np.float64).eps,
                  basis_force_mae_eV_A=floor, deployed_force_mae_eV_A=float(np.abs(replay.ravel()-target).mean()))
    save_json(folder/"oracle.json", dict(provenance=metadata, oracle=oracle, train_center=center.cpu().tolist()))
    print(f"Validation diagnostic, force MAE: {floor:.7f} basis; {oracle['deployed_force_mae_eV_A']:.7f} dense FP64 replay", flush=True)
    if oracle_only:
        return

    print("Fitting readouts for both force weights using a single training extraction", flush=True)
    train_features = (extract(panel, model, plans, train, center) if cache is None else
                      cached_features(cache,panel,model,plans,train,"train",center))
    heads, held_scores = {}, {}
    # Weights select their own ridge via the original joint validation score.
    for mult in (1,10):
        head = solve(panel, train, val, train_features, (val_X,val_J), mult)
        head["val"] = evaluate(panel, model, plans, val, center, head)
        coef = np.asarray(head["weights"])
        train_e = train_features[0] @ coef + head["intercept"]
        head["train_basis"] = scores(train_e, train_features[1]@coef, panel.e[train], panel.force[train], panel.se, panel.sf)
        head["val_dense_basis_force_mae_delta_eV_A"] = head["val"]["force_mae_eV_A"] - head["val_basis"]["force_mae_eV_A"]
        heads[str(mult)] = head
        if len(held):
            held_scores[str(mult)] = evaluate(panel, model, plans, held, center, head)
        print(f"weight {mult}: validation E {head['val']['energy_mae_eV']:.7f} eV, "
              f"F {head['val']['force_mae_eV_A']:.7f} eV/Å", flush=True)
    selected = min(heads, key=lambda k: heads[k]["val"]["selection_score"])
    # The fitted field is FP64; replay must preserve this parameter dtype and dense backend.
    lock = dict(provenance=metadata, field=dict(frozen, cutoff_A=4., state_dict=model.state_dict()),
                center=center, heads=heads, selected_force_weight=selected)
    tmp = folder/"locked.tmp"
    torch.save(lock,tmp)
    tmp.replace(folder/"locked.pt")
    save_json(folder/"fit.json", dict(provenance=metadata, heads=heads, selected_force_weight=selected,
              held=held_scores, val_oracle=oracle, checkpoint_sha256=file_sha(folder/"locked.pt"),
              elapsed_seconds=perf_counter()-start))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--cache",type=Path,help="Consume FP64 train/val features from the parallel CPU extractor.")
    parser.add_argument("--oracle-only", action="store_true", help="Evaluate the validation feature span only.")
    parser.add_argument("--pilot", action="store_true", help="Use 64 train and divide the 50 validation frames into 25/25.")
    args = parser.parse_args()
    if args.cache is None:
        run(args.device, oracle_only=args.oracle_only, pilot=args.pilot)
    else:
        output = OUT_VARPRO / "channels16/cpu_cache_fp64/seed43/cutoff4"
        if args.pilot:
            output /= "pilot64"
        output.mkdir(parents=True, exist_ok=True)
        with (output/"job.lock").open("a") as lock:
            try:
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                parser.exit(1, "This FP64 readout fit is already running.\n")
            run(args.device, oracle_only=args.oracle_only, pilot=args.pilot, cache=args.cache)
