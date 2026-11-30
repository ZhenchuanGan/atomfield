"""C16/4 Å aspirin: compare a frozen field to four full variable-projection updates."""
import argparse
import fcntl
import hashlib
import json

import numpy as np
import torch

from init_field_provenance import reconstruct_initial_field
from .aspirin_paired_eval import make_protocol, predict, targets
from .aspirin_scaled_model import ScaledAtomField
from .data import OUT
from .train import Data, atomic_json, atomic_torch

FOLDER = OUT / "rMD17/aspirin/paired_c16_4A_varpro"
SEEDS = (43, 44, 45)
RIDGES = (1e-6, 1e-8, 1e-10, 1e-12, 1e-14)
OUTER_RIDGE = 1e-8
STEPS = 4
LR = 0.003


def protocol(data):
    rows = make_protocol(data)
    return dict(**rows, seeds=list(SEEDS), channels=16, cutoff_A=4.0, updates=STEPS,
                outer_ridge=OUTER_RIDGE, lr=LR, ridge_grid=list(RIDGES), force_weight=10,
                field_training="full-batch Adam on 800 training frames; fixed initial calibration, weights of energy/force loss, and initial feature penalties; re-solve readout after every field update",
                heads="step 0 vs fixed final step; each fits five ridges on 800 and selects by force component MAE on 150 using direct deployment; refit selected ridge on 950",
                penalty_refit="use initial 800-frame penalty multiplied by 950/800 to preserve per-frame loss",
                main_endpoint="force component MAE on identical 256 source rows, actual GPU FP32, batch=2, TF32 disabled",
                secondary_endpoint="molecular energy MAE; CPU FP32 selection and replay independently reported",
                leakage_scope="the earlier, different 8-step C4 model reported aggregated metrics on all 99,000 official test rows; current models do not use holdout labels before final paired evaluation")


def initial_field(seed):
    model = ScaledAtomField(3, 16, 4.0)
    model.field.load_state_dict(reconstruct_initial_field(3, seed, channels=16).base.field.state_dict())
    return model.double().requires_grad_(False)


def load_field(path, seed, signature):
    item = torch.load(path, map_location="cpu", weights_only=True)
    if item["protocol"] != signature:
        raise ValueError(f"Protocol mismatch in {path}")
    model = initial_field(seed)
    model.load_state_dict(item["model"])
    return model, item


def set_head(model, head):
    weights, intercept = head
    with torch.no_grad():
        model.coeff.copy_(torch.as_tensor(weights).reshape_as(model.coeff))
        model.intercept.fill_(float(intercept))


def prepare(data, plan, z, signature):
    xyz = torch.from_numpy(data.pos[plan["fit_rows"]]).double()
    for seed in SEEDS:
        folder = FOLDER / f"seed{seed}"
        folder.mkdir(exist_ok=True)
        path = folder / "step0.pt"
        if path.exists():
            load_field(path, seed, signature)
            continue
        model = initial_field(seed)
        model.calibrate(z, xyz, batch_size=2)
        atomic_torch(path, dict(protocol=signature, model=model.state_dict()))
        print(f"Calibrated step 0 for seed {seed}", flush=True)


def train(data, plan, z, seed, signature, workers):
    from .aspirin_paired_gradient import field_gradient
    from .aspirin_paired_profile import extract, profiles
    folder = FOLDER / f"seed{seed}"
    fit_rows, select = plan["fit_rows"], plan["select_rows"]
    rows = fit_rows + select
    nfit = len(fit_rows)
    energies, forces = targets(data, rows)
    se = float(energies[:nfit].std())
    sf = float(np.sqrt(np.mean(forces[:nfit]**2)))
    for step in range(STEPS + 1):
        arm = "frozen" if step == 0 else "trained"
        endpoint = step in (0, STEPS)
        snapshot = folder / f"step{step}.pt"
        next_snapshot = folder / f"step{step+1}.pt"
        bundle = folder / f"{arm}_candidates.npz"
        if (not endpoint or bundle.exists()) and (step == STEPS or next_snapshot.exists()):
            continue
        model, item = load_field(snapshot, seed, signature)
        optimizer = torch.optim.Adam(model.field.parameters(), lr=LR)
        if step:
            optimizer.load_state_dict(item["optimizer"])
        print(f"Seed {seed} step {step}: extracting features", flush=True)
        x, j = extract(model, z, data.pos[rows if endpoint else fit_rows], workers)
        ridges = RIDGES if endpoint else (OUTER_RIDGE,)
        penalty_path = folder / "field_penalty.npy"
        initial_penalty = None if step == 0 else np.load(penalty_path)
        fit_heads, penalty = profiles(x[:nfit], j[:nfit], energies[:nfit], forces[:nfit], se, sf, ridges, initial_penalty)
        if step == 0:
            np.save(penalty_path, penalty)
        grad_head = fit_heads[ridges.index(OUTER_RIDGE)]
        if endpoint:
            refit, _ = profiles(x, j, energies, forces, se, sf, RIDGES, penalty * (len(rows)/nfit))
            tmp = bundle.with_suffix(".tmp.npz")
            np.savez(tmp, protocol=signature, ridges=RIDGES, fit_weights=np.stack([h[0] for h in fit_heads]),
                     fit_intercepts=[h[1] for h in fit_heads], refit_weights=np.stack([h[0] for h in refit]),
                     refit_intercepts=[h[1] for h in refit])
            tmp.replace(bundle)
        del x, j
        if step < STEPS and not next_snapshot.exists():
            set_head(model, grad_head)
            print(f"Seed {seed} step {step}: differentiating profiled loss", flush=True)
            grads = field_gradient(model, z, data.pos[fit_rows], energies[:nfit], forces[:nfit], se, sf, workers)
            if len(grads) != len(list(model.field.parameters())) or not all(torch.isfinite(g).all() for g in grads):
                raise FloatingPointError("Invalid field parameter gradient")
            for param, grad in zip(model.field.parameters(), grads):
                param.grad = grad
            optimizer.step()
            atomic_torch(next_snapshot, dict(protocol=signature, model=model.state_dict(), optimizer=optimizer.state_dict(),
                                             grad_norm=float(torch.sqrt(sum(g.square().sum() for g in grads)))))
        print(f"Seed {seed} step {step} complete", flush=True)


def evaluate(data, plan, z, signature, device):
    tag = torch.device(device).type
    if tag == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("GPU FP32 evaluation requires a working CUDA device")
    select = plan["select_rows"]
    selected = {}
    # Lock the choices for all six arms using the selection rows before reading held-out labels.
    for seed in SEEDS:
        for arm, step in (("frozen", 0), ("trained", STEPS)):
            folder = FOLDER / f"seed{seed}"
            model, _ = load_field(folder / f"step{step}.pt", seed, signature)
            with np.load(folder / f"{arm}_candidates.npz") as heads:
                assert heads["protocol"].item() == signature
                scores = []
                for w, b in zip(heads["fit_weights"], heads["fit_intercepts"]):
                    set_head(model, (w, b))
                    _, force = predict(model, z, data.pos[select], device)
                    score = float(np.abs(force - targets(data, select)[1]).mean())
                    if not np.isfinite(score):
                        raise FloatingPointError("Nonfinite selection force error")
                    scores.append(score)
                best = int(np.argmin(scores))
                set_head(model, (heads["refit_weights"][best], heads["refit_intercepts"][best]))
                selected[seed, arm] = (model, best)
                atomic_json(folder / f"{tag}_{arm}_selection.json", dict(protocol=signature, deployment=device,
                            selection_force_mae=scores, ridges=list(RIDGES), selected_ridge=RIDGES[best]))
    holdout = plan["holdout_rows"]
    e_true, f_true = targets(data, holdout)
    for (seed, arm), (model, best) in selected.items():
        energy, force = predict(model, z, data.pos[holdout], device)
        if not (np.isfinite(energy).all() and np.isfinite(force).all()):
            raise FloatingPointError("Nonfinite held-out predictions")
        path = FOLDER / f"seed{seed}" / f"{tag}_{arm}.npz"
        tmp = path.with_suffix(".tmp.npz")
        np.savez(tmp, holdout_rows=holdout, energy=energy, force=force, target_energy=e_true,
                 target_force=f_true, ridge=RIDGES[best], protocol=signature)
        tmp.replace(path)
    from .aspirin_paired_eval import summarize
    summary = summarize(FOLDER, tag)
    print(json.dumps(summary["equal_seed_mean"], indent=2), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("prepare", "train", "evaluate"))
    parser.add_argument("--workers", type=int, default=10)
    parser.add_argument("--seed", type=int, choices=SEEDS)
    parser.add_argument("--device", choices=("cuda:0", "cpu"), default="cuda:0")
    args = parser.parse_args()
    torch.set_num_threads(2)
    data = Data("rMD17", "aspirin")
    plan = protocol(data)
    z = torch.from_numpy(np.unique(data.z, return_inverse=True)[1])
    FOLDER.mkdir(parents=True, exist_ok=True)
    # Steps are deterministic and commits are atomic; only one writer may run at a time.
    with (FOLDER / "run.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        path = FOLDER / "protocol.json"
        if path.exists():
            if json.loads(path.read_text()) != plan:
                raise RuntimeError("The locked protocol differs from this invocation")
        elif args.action == "prepare":
            atomic_json(path, plan)
        else:
            raise RuntimeError("Prepare the locked protocol first")
        signature = hashlib.sha256(path.read_bytes()).hexdigest()
        if args.action == "prepare":
            prepare(data, plan, z, signature)
        elif args.action == "train":
            for seed in (SEEDS if args.seed is None else [args.seed]):
                train(data, plan, z, seed, signature, args.workers)
        else:
            evaluate(data, plan, z, signature, args.device)


if __name__ == "__main__":
    main()
