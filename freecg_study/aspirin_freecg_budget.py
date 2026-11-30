"""Full-width FreeCG on the archived 256/32 aspirin train/validation split at fixed wall budgets."""
from time import perf_counter
START = perf_counter()

import json
import os
import subprocess
import numpy as np
import torch

from .data import ROOT, OUT
from .train import atomic_json, choices, digest
from .models import Batch, build
from prepare_large_benchmark import EV_PER_KCAL_MOL

def hardware_sample():
    command = ["nvidia-smi", "-i", os.environ.get("CUDA_VISIBLE_DEVICES", "0"),
               "--query-gpu=name,temperature.gpu,clocks.current.sm,clocks_event_reasons.sw_thermal_slowdown",
               "--format=csv,noheader,nounits"]
    try:
        fields = subprocess.check_output(command, text=True, stderr=subprocess.DEVNULL).strip().split(", ")
        return dict(gpu=fields[0], temperature_C=int(fields[1]), clock_MHz=int(fields[2]),
                    software_thermal_slowdown=fields[3])
    except (OSError, subprocess.SubprocessError, ValueError, IndexError):
        return None


def run():
    torch.manual_seed(1)
    torch.set_num_threads(1)
    torch.cuda.set_device("cuda:0")
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    data_path = ROOT / "data/large_benchmark/rmd17_aspirin_256.npz"
    reference = json.loads((ROOT/"results/md22_field_probe/multiscale/rmd17_aspirin_256/seed43/metrics.json").read_text())
    if reference["data_sha256"] != digest(data_path):
        raise ValueError("Compact aspirin dataset differs from the AtomField reference")
    with np.load(data_path) as raw:
        tr, va = raw["train_idx"], raw["val_idx"]
        ids = np.r_[tr, va]
        z = raw["z"]
        xyz = raw["pos"][ids]
        pos = xyz.astype(np.float32)
        en = raw["energy"][ids]/EV_PER_KCAL_MOL
        force = torch.tensor(raw["force"][ids]/EV_PER_KCAL_MOL, device="cuda:0", dtype=torch.float32)
    def neighbors(r):
        return np.square(r[:, :, None]-r[:, None, :]).sum(-1)<9.
    np.testing.assert_array_equal(neighbors(pos), neighbors(xyz))
    scale = float(en[:len(tr)].std(ddof=1))
    y = torch.tensor(en-en[:len(tr)].mean(), device="cuda:0", dtype=torch.float32)
    model = build("freecg", 3., "aspirin", False, None).to("cuda:0")
    cfg = choices("rMD17", "aspirin")
    params = [p for p in model.parameters() if p.requires_grad]
    ema = [p.detach().clone() for p in params]
    optimizer = torch.optim.AdamW(params, lr=cfg["lr"], weight_decay=0.)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, factor=.8, patience=cfg["lr_patience"], min_lr=1e-7)
    def errors(ix, train):
        batch = Batch(np.broadcast_to(z, (len(ix),len(z))), pos[ix], "cuda:0", 3., True)
        e = model(batch)*scale
        f = -torch.autograd.grad(e.sum(), batch.pos, create_graph=train)[0].reshape(len(ix),len(z),3)
        de, df = e-y[ix], f-force[ix]
        loss = .05*de.square().mean() + .95*df.square().mean()
        if train:
            loss.backward()
        return (float(loss.detach()), float(de.detach().abs().mean())*EV_PER_KCAL_MOL,
                float(df.detach().abs().mean())*EV_PER_KCAL_MOL)
    path = OUT/"budget256_aspirin_full_freecg"
    path.mkdir(exist_ok=True)
    target = reference["heads"][reference["selected"]]["val"]
    backbone_seconds = json.loads((ROOT/"results/rmd17_varpro/rmd17_aspirin_256/seed43/timing.json").read_text())["wall_seconds"]
    archived_budget = backbone_seconds + reference["frozen_head_fit_seconds"]
    budgets = (90, 160, archived_budget)
    result = dict(seed=1, atomfield_reference_seed=43, train=len(tr), validation=len(va), cutoff_A=3.,
                  source_sha256=reference["data_sha256"], parameters=sum(p.numel() for p in params),
                  atomfield_validation={k:target[k] for k in ("energy_mae_eV","force_mae_eV_A")},
                  budgets_s=list(budgets), validation_curve=[], at_budget={},
                  best_rule="Lowest 0.05 energy MSE + 0.95 all-component force MSE among completed validations in budget")
    epoch = steps = 0
    while perf_counter()-START < max(budgets):
        epoch += 1
        order = torch.randperm(len(tr), generator=torch.Generator().manual_seed(100000+epoch)).numpy()
        model.train()
        for i in range(0,len(tr),cfg["batch"]):
            ix = order[i:i+cfg["batch"]]
            optimizer.zero_grad(set_to_none=True)
            errors(ix, True)
            if steps < cfg["warmup"]:
                optimizer.param_groups[0]["lr"] = cfg["lr"]*(steps+1)/cfg["warmup"]
            optimizer.step()
            with torch.no_grad():
                torch._foreach_lerp_(ema,params,.001)
            steps += 1
        with torch.no_grad():
            old=[p.detach().clone() for p in params]
            torch._foreach_copy_(params,ema)
        model.eval()
        values=np.array([errors(np.arange(i,min(i+cfg["batch"],len(ids))),False)
                         for i in range(len(tr),len(ids),cfg["batch"])])
        score,energy,forces=values.mean(0).tolist()
        with torch.no_grad():
            torch._foreach_copy_(params,old)
        del old
        torch.cuda.synchronize()
        elapsed=perf_counter()-START
        row=dict(epoch=epoch,updates=steps,wall_s=elapsed,val_loss=score,energy_mae_eV=energy,
                 force_mae_eV_A=forces, hardware=hardware_sample())
        result["validation_curve"].append(row)
        scheduler.step(score)
        for budget in budgets:
            eligible=[r for r in result["validation_curve"] if r["wall_s"]<=budget]
            if eligible:
                result["at_budget"][str(budget)] = min(eligible,key=lambda r:r["val_loss"])
        atomic_json(path/"curve.json",result)
        print(f"EPOCH {epoch} updates={steps} seconds={elapsed:.2f} E={energy:.6f} F={forces:.6f}",flush=True)
    atomic_json(path/"result.json",result)
    print("AT_BUDGET",json.dumps(result["at_budget"]),flush=True)


if __name__ == "__main__":
    run()
