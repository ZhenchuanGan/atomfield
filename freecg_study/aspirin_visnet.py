"""Train standalone ViSNet on the archived FreeCG aspirin train/validation split."""
import argparse
import fcntl
import hashlib
import json
from pathlib import Path
from time import monotonic

import numpy as np
import torch

from prepare_large_benchmark import EV_PER_KCAL_MOL
from .data import OUT, file_for
from .train import Data, atomic_json, atomic_torch
from .visnet_official import build_visnet, load_official


ASPIRIN = OUT / "rMD17/aspirin"


def prepare_inputs(cfg, smoke, device):
    data = Data("rMD17", "aspirin")
    freecg = json.loads((ASPIRIN / "freecg/config.json").read_text())
    splits = [data.train, data.val, data.test]
    split_hash = hashlib.sha256(np.concatenate(splits).astype("<i8").tobytes()).hexdigest()
    if (split_hash != freecg["split_sha256"] or data.sha != freecg["source_sha256"]
            or [len(ix) for ix in splits] != [950, 50, 99000]):
        raise ValueError("Aspirin data differ from the locked FreeCG run")
    with np.load(ASPIRIN / "splits.npz", allow_pickle=False) as archive:
        for name, ix in zip(("train", "val", "test"), splits):
            np.testing.assert_array_equal(archive["idx_" + name], ix)
    tr, va = data.train, data.val
    if smoke:
        tr, va = tr[:2 * cfg["batch_size"]], va[:4]
    ids = np.r_[tr, va]
    center = float(data.y[tr].mean())
    scale = float(data.y[tr].std(ddof=1))
    meta = dict(source_sha256=data.sha, split_sha256=split_hash, shared_sizes=freecg["sizes"],
                train_ids=tr.tolist(), val_ids=va.tolist(), energy_center_kcal_mol=data.center+center,
                energy_std_kcal_mol=scale, kcal_mol_to_eV=EV_PER_KCAL_MOL)
    z = torch.as_tensor(data.z, dtype=torch.long, device=device)
    matrices = tuple(torch.as_tensor(x, device=device, dtype=torch.float32)
                     for x in (data.pos[ids], data.y[ids]-center, data.force[ids]))
    if not smoke:
        np.testing.assert_allclose([meta["energy_center_kcal_mol"], scale],
                                   [freecg["normalization_center"], freecg["normalization_scale"]], atol=1e-10, rtol=0)
    return z, matrices, meta


def energies(model, z, pos, scale):
    b, n, _ = pos.shape
    group = torch.arange(b, device=pos.device).repeat_interleave(n)
    output = model(z.repeat(b), pos.reshape(-1, 3), group).reshape(b)
    return output * scale


def run_batches(model, z, matrices, scale, ids, batch_size, cfg, ema, stage, optimizer=None, start_step=0):
    """Official loss smoothing and equal-batch monitor, paired with per-frame MAE."""
    training = optimizer is not None
    model.train(training)
    xyz, energies_ref, forces_ref = matrices
    stats = xyz.new_zeros(3, dtype=torch.float64)
    nbatches = 0
    for ix in ids.split(batch_size):
        pos = xyz[ix].detach().requires_grad_()
        y = energies(model, z, pos, scale)
        force = -torch.autograd.grad(y.sum(), pos, create_graph=training)[0]
        e_err, f_err = y - energies_ref[ix], force - forces_ref[ix]
        loss_y, loss_dy = e_err.square().mean(), f_err.square().mean()
        alpha = cfg["loss_scale_y"]
        previous = ema.get(stage, loss_y.detach())
        loss_y = alpha * loss_y + (1.-alpha) * previous
        ema[stage] = loss_y.detach()
        loss = cfg["energy_weight"] * loss_y + cfg["force_weight"] * loss_dy
        if training:
            step = start_step + nbatches
            if step < cfg["lr_warmup_steps"]:
                for group in optimizer.param_groups:
                    group["lr"] = cfg["lr"] * (step+1) / cfg["lr_warmup_steps"]
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
        stats += torch.stack((loss.detach(), len(ix)*e_err.detach().abs().mean(),
                              len(ix)*f_err.detach().abs().mean())).double()
        nbatches += 1
    monitor, e_sum, f_sum = stats.cpu().tolist()
    if not np.isfinite([monitor, e_sum, f_sum]).all():
        raise ArithmeticError(f"Nonfinite ViSNet {stage} metrics")
    return dict(official_loss=monitor/nbatches, energy_mae_eV=e_sum/len(ids)*EV_PER_KCAL_MOL,
                force_mae_eV_A=f_sum/len(ids)*EV_PER_KCAL_MOL, frames=len(ids), batches=nbatches)


def check_force(model, z, coordinates, scale):
    """Compare coordinate autograd and a directional central difference in eV."""
    pos = coordinates.detach().requires_grad_()
    energy = energies(model, z, pos, scale).sum()
    force = -torch.autograd.grad(energy, pos)[0]
    direction = torch.nn.functional.normalize(force.detach().flatten(), dim=0).reshape_as(pos)
    with torch.no_grad():
        delta = .002
        eplus = energies(model, z, pos + delta*direction, scale).sum()
        eminus = energies(model, z, pos - delta*direction, scale).sum()
        fd = float((eminus-eplus)/(2*delta))*EV_PER_KCAL_MOL
        projected = float((force*direction).sum())*EV_PER_KCAL_MOL
    if projected <= 0 or not np.isclose(fd, projected, rtol=.025, atol=.0005):
        raise ArithmeticError(f"Force derivative check failed: finite difference {fd}, autograd {projected}")
    return dict(step_A=delta, projected_force_eV_A=projected, finite_difference_eV_A=fd)


def check_labels(matrices, meta):
    """Reconstruct sampled raw labels independently from the stored centered tensors."""
    source_ids = [meta["train_ids"][0], meta["val_ids"][0]]
    local_ids = [0, len(meta["train_ids"])]
    with np.load(file_for("rMD17", "aspirin"), allow_pickle=False) as source:
        original_energies = source["energies"][source_ids].astype(np.float32).ravel().astype(np.float64)
        original_forces = source["forces"][source_ids].astype(np.float32)
    restored = matrices[1][local_ids].detach().cpu().double().numpy() + meta["energy_center_kcal_mol"]
    forces = matrices[2][local_ids].detach().cpu().numpy()
    np.testing.assert_allclose(restored, original_energies, rtol=0, atol=2e-6)
    np.testing.assert_array_equal(forces, original_forces)
    return dict(frame_ids=source_ids, restored_energy_max_error_eV=float(
        np.abs(restored-original_energies).max()*EV_PER_KCAL_MOL), restored_force_max_error_eV_A=0.)


def run(args, folder):
    started = monotonic()
    device = torch.device(args.device)
    if device.type == "cuda":
        torch.cuda.set_device(device)
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
    torch.set_num_threads(1)
    cfg, upstream = load_official()
    if cfg["loss_type"] != "MSE" or cfg["loss_scale_dy"] != 1. or cfg["precision"] != 32:
        raise ValueError("The runner expects the pinned ViSNet-rMD17.yml training recipe")
    cap = 1 if args.smoke else args.max_epochs
    if not 1 <= cap <= cfg["num_epochs"]:
        raise ValueError(f"Epoch cap must be between 1 and {cfg['num_epochs']}")
    torch.manual_seed(cfg["seed"])
    z, matrices, data_meta = prepare_inputs(cfg, args.smoke, device)
    model = build_visnet(cfg).to(device)
    nt, nv = len(data_meta["train_ids"]), len(data_meta["val_ids"])
    scale = data_meta["energy_std_kcal_mol"]
    params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    provenance = dict(dataset="rMD17", target="aspirin", model="ViSNet", parameters=params, recipe=cfg,
                      upstream=upstream, data=data_meta, validation_only=True, smoke=args.smoke,
                      seed=cfg["seed"], training_order="torch.randperm, dedicated seeded CPU generator",
                      units="FP32 centered kcal/mol energy and kcal/(mol Angstrom) force; reporting eV",
                      precision="FP32, TF32 disabled", torch_version=str(torch.__version__))
    cfgpath = folder/"config.json"
    if cfgpath.exists() and json.loads(cfgpath.read_text()) != provenance:
        raise ValueError(f"Existing ViSNet configuration differs at {folder}")
    atomic_json(cfgpath, provenance)
    opt = torch.optim.AdamW(model.parameters(), lr=cfg["lr"], weight_decay=cfg["weight_decay"])
    sched = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, "min", factor=cfg["lr_factor"],
                                                       patience=cfg["lr_patience"], min_lr=cfg["lr_min"])
    shuffle = torch.Generator().manual_seed(cfg["seed"])
    history, ema = [], {}
    elapsed, step = 0., 0
    latest, best_file = folder/"resume.pt", folder/"best.pt"
    best = None
    if latest.exists():
        ck = torch.load(latest, weights_only=True, map_location=device)
        if ck["provenance"] != provenance:
            raise ValueError("ViSNet resume data or model configuration changed")
        model.load_state_dict(ck["weights"])
        opt.load_state_dict(ck["optimizer"])
        sched.load_state_dict(ck["scheduler"])
        shuffle.set_state(ck["shuffle"].cpu())
        ema, history, step, elapsed = ck["ema"], ck["history"], ck["step"], ck["wall_s"]
        if len(history) != ck["epoch"] or not history or history[-1]["updates"] != step:
            raise ValueError("Inconsistent ViSNet resume epoch or update count")
        best = min(history, key=lambda x: x["val"]["official_loss"])
        # Reconstruct a best file after an interruption between the two atomic writes.
        if best["epoch"] == len(history):
            atomic_torch(best_file, dict(weights=model.state_dict(), epoch=best["epoch"],
                                         validation=best["val"], provenance=provenance))
        elif not best_file.exists():
            raise FileNotFoundError(f"Missing best ViSNet checkpoint at {best_file}")
        else:
            stored = torch.load(best_file, map_location="cpu", weights_only=True)
            if stored["epoch"] != best["epoch"] or stored["provenance"] != provenance:
                raise ValueError("Best ViSNet checkpoint differs from its training history")
            del stored
        del ck
    tr = torch.arange(nt, device=device)
    va = torch.arange(nt, nt+nv, device=device)
    result_file = folder / "result.json"
    if result_file.exists():
        if best is None:
            raise ValueError(f"Missing resume checkpoint for existing result in {folder}")
        if len(history) >= cap or len(history) - best["epoch"] >= cfg["early_stopping_patience"]:
            print(result_file, flush=True)
            return
        result_file.unlink()
    for epoch in range(len(history)+1, cap+1):
        if best is not None and (epoch-1)-best["epoch"] >= cfg["early_stopping_patience"]:
            break
        order = torch.randperm(nt, generator=shuffle).to(device)
        train = run_batches(model, z, matrices, scale, tr[order], cfg["batch_size"], cfg, ema, "train", opt, step)
        step += train["batches"]
        val = run_batches(model, z, matrices, scale, va, cfg["inference_batch_size"], cfg, ema, "val")
        sched.step(val["official_loss"])
        row = dict(epoch=epoch, updates=step, train=train, val=val, lr=opt.param_groups[0]["lr"],
                   wall_s=elapsed+monotonic()-started)
        history.append(row)
        improved = best is None or val["official_loss"] < best["val"]["official_loss"]
        if improved:
            best = row
        atomic_torch(latest, dict(weights=model.state_dict(), epoch=epoch, optimizer=opt.state_dict(),
                                  scheduler=sched.state_dict(), ema=ema, shuffle=shuffle.get_state(),
                                  step=step, provenance=provenance, history=history, wall_s=row["wall_s"]))
        if improved:
            atomic_torch(best_file, dict(weights=model.state_dict(), epoch=epoch, validation=val, provenance=provenance))
        atomic_json(folder/"curve.json", history)
        atomic_json(folder/"progress.json", dict(current=row, best=best, requested_cap=cap))
        print(f"epoch {epoch}/{cap}  val E {val['energy_mae_eV']:.6f} eV  "
              f"F {val['force_mae_eV_A']:.6f} eV/A  wall {row['wall_s']:.1f}s", flush=True)
    result = dict(status="complete", validation_only=True, test_frames_scored=0, smoke=args.smoke,
                  last=history[-1], best=best, requested_cap=cap, parameters=params,
                  early_stopped=len(history)-best["epoch"] >= cfg["early_stopping_patience"])
    if args.smoke:
        model.eval()
        result["raw_label_check"] = check_labels(matrices, data_meta)
        result["conservative_force_check"] = check_force(model,z,matrices[0][nt:nt+1],scale)
        result["train_replay"] = run_batches(model,z,matrices,scale,tr,cfg["inference_batch_size"],cfg,{},"train_eval")
    atomic_json(folder/"curve.json", history)
    atomic_json(folder/"progress.json", dict(status="complete", current=history[-1], best=best, requested_cap=cap))
    atomic_json(folder/"result.json", result)
    print(folder/"result.json", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--max-epochs", type=int, default=500, help="Total epochs to reach on this invocation")
    parser.add_argument("--smoke", action="store_true", help="Two real model updates in a separate smoke directory")
    args = parser.parse_args()
    folder = ASPIRIN / ("visnet_smoke" if args.smoke else "visnet")
    folder.mkdir(exist_ok=True, parents=True)
    with (folder/"runner.lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX|fcntl.LOCK_NB)
        except BlockingIOError:
            parser.exit(1, f"ViSNet is already running in {folder}\n")
        run(args, folder)


if __name__ == "__main__":
    main()
