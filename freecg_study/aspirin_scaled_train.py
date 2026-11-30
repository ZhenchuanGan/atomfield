"""Train a widened, two-layer AtomField on the shared rMD17 aspirin split."""
import argparse
import fcntl
import hashlib
import json
import math
from pathlib import Path
import re
from time import monotonic

import numpy as np
import torch

from prepare_large_benchmark import EV_PER_KCAL_MOL
from .aspirin_scaled_model import ScaledAtomField
from .data import OUT
from .train import Data, atomic_json, atomic_torch


ROOT = OUT / "rMD17" / "aspirin"
N_EPOCHS = {"small": 16, "full": 500, "fit32": 500}


def reference_500(source, split):
    meta = json.loads((ROOT / "freecg/config.json").read_text())
    if meta["source_sha256"] != source or meta["split_sha256"] != split:
        raise ValueError("FreeCG data or split differs from the requested run")
    records = {}
    for line in (ROOT / "freecg/run.log").read_text().splitlines():
        match = re.fullmatch(r"VALIDATION (\d+) (\[.*\])", line)
        if match and int(match[1]) <= 500:
            records[int(match[1])] = json.loads(match[2])
    if set(records) != set(range(1, 501)):
        raise ValueError("Incomplete FreeCG validation curve for epochs 1 through 500")
    best = min(records, key=lambda e: records[e][0])
    def row(epoch):
        loss, energy, force, *_ = records[epoch]
        return dict(epoch=epoch, joint_loss_kcal=loss, energy_mae_eV=energy*EV_PER_KCAL_MOL,
                    force_mae_eV_A=force*EV_PER_KCAL_MOL)
    return dict(epoch500=row(500), best_within_500=row(best))


def prepare(args):
    data = Data("rMD17", "aspirin")
    with np.load(ROOT / "splits.npz") as ids:
        for name in ("train", "val", "test"):
            np.testing.assert_array_equal(ids["idx_"+name], getattr(data, name))
    split = hashlib.sha256(np.r_[data.train,data.val,data.test].astype("<i8").tobytes()).hexdigest()
    train_only = args.stage == "fit32"
    ref = None if train_only else reference_500(data.sha, split)
    if args.stage in ("small", "fit32"):
        order = np.random.default_rng(3451).permutation(data.train)
        tr, va = order[:32], order[32:32] if train_only else order[32:48]
    else:
        tr, va = data.train, data.val
    elements, species = np.unique(data.z, return_inverse=True)
    ids = np.r_[tr,va]
    device = torch.device(args.device)
    # FreeCG rounds the raw kcal/mol labels to FP32 before computing its center.
    # Small checks use their own training-only centering; the full run uses all 950.
    shift = data.y[tr].mean()
    energy = (data.y[ids]-shift) * EV_PER_KCAL_MOL
    force = data.force[ids].astype(np.float64) * EV_PER_KCAL_MOL
    energy_scale = float(energy[:len(tr)].std(ddof=1))
    force_scale = float(np.sqrt(np.mean(force[:len(tr)]**2)))
    config = dict(dataset="rMD17", target="aspirin", stage=args.stage, channels=args.channels,
                  cutoff_A=4., seed=args.seed, elements=elements.tolist(), source_sha256=data.sha, split_sha256=split,
                  train_rows=tr.tolist(), val_rows=va.tolist(), energy_center_kcal_mol=float(data.center+shift),
                  energy_scale_eV=energy_scale, force_scale_eV_A=force_scale, epochs=N_EPOCHS[args.stage],
                  batch_size=args.batch, field_lr=args.field_lr, readout_lr=args.readout_lr,
                  force_weight=10., precision="float32", tf32=False, optimizer="Adam",
                  loss="energy MSE / train energy variance + 10 * force MSE / train force second moment",
                  selection="minimum 0.05 * molecular energy MSE + 0.95 * Cartesian force MSE in FreeCG native units",
                  warmup_epochs=1, lr_schedule="cosine to 0.1x after warmup",
                  gpu=torch.cuda.get_device_name(device) if device.type=="cuda" else "CPU")
    if train_only:
        config.update(selection="minimum training force MAE over fixed-weight evaluations",
                      goal_force_mae_eV_A=0.010, eval_every_epochs=16)
    if args.profile_intercept:
        config["intercept_policy"]="minibatch energy differences with unbiased variance; refit molecular offset on all training energies each epoch"
    tensors = [torch.as_tensor(a, dtype=torch.float32, device=device) for a in (data.pos[ids],energy,force)]
    return config, torch.as_tensor(species, device=device), tensors, ref


def run(args, folder):
    started = monotonic()
    torch.set_num_threads(1)
    torch.manual_seed(args.seed)
    if args.device.startswith("cuda"):
        torch.cuda.set_device(args.device)
        torch.backends.cuda.matmul.allow_tf32=False
        torch.backends.cudnn.allow_tf32=False
    config,z,(pos,energy,force),ref = prepare(args)
    nt = len(config["train_rows"])
    train_only = args.stage == "fit32"
    model = ScaledAtomField(len(config["elements"]),args.channels,config["cutoff_A"]).to(args.device)
    field_params = list(model.field.parameters())
    opt = torch.optim.Adam([dict(params=field_params,lr=args.field_lr),
                            dict(params=[model.coeff,model.intercept],lr=args.readout_lr)])
    config["field_parameters"] = sum(p.numel() for p in field_params)
    config["readout_parameters"] = model.coeff.numel()+model.intercept.numel()
    config["parameters"] = sum(p.numel() for p in model.parameters() if p.requires_grad)
    config_path=folder/"config.json"
    if config_path.exists() and json.loads(config_path.read_text()) != config:
        raise ValueError("Existing run uses a different configuration; use a separate output directory")
    atomic_json(config_path,config)
    total_epochs=config["epochs"]
    e_scale, f_scale = config["energy_scale_eV"],config["force_scale_eV_A"]
    train_ids=torch.arange(nt,device=args.device)
    val_ids=torch.arange(nt,len(pos),device=args.device)
    history=[]
    best=None
    epoch=0
    spent=0.
    ck=folder/"resume.pt"
    if ck.exists():
        state=torch.load(ck,map_location=args.device,weights_only=True)
        if state["config"]!=config:
            raise ValueError("Resume checkpoint differs from requested configuration")
        model.load_state_dict(state["weights"])
        opt.load_state_dict(state["optimizer"])
        history,best,epoch,spent=state["history"],state["best"],state["epoch"],state["wall_s"]
    else:
        model.calibrate(z,pos[:nt],batch_size=args.batch)

    @torch.no_grad()
    def update_intercept():
        predicted=torch.cat([model(z,pos[i]) for i in train_ids.split(args.batch)])
        model.intercept.add_(energy[:nt].mean()/e_scale-predicted.mean())

    def errors(ids, training):
        x=pos[ids].detach().requires_grad_()
        prediction=model(z,x)*e_scale
        predicted_force,=torch.autograd.grad(-prediction.sum(),x,create_graph=training)
        de,df=prediction-energy[ids],predicted_force-force[ids]
        ms_e,ms_f=de.square().mean(),df.square().mean()
        fitted_energy_mse=de.var(unbiased=True) if training and args.profile_intercept and len(ids)>1 else ms_e
        objective=fitted_energy_mse/e_scale**2+config["force_weight"]*ms_f/f_scale**2
        if training:
            objective.backward()
        return torch.stack((de.abs().mean(),df.abs().mean(),ms_e,ms_f,objective)).detach()

    def evaluate(ids, training=False):
        stats=pos.new_zeros(5, dtype=torch.float64)
        for indices in ids.split(args.batch):
            if training:
                opt.zero_grad(set_to_none=True)
            measured=errors(indices,training)
            if training:
                torch.nn.utils.clip_grad_norm_(model.parameters(),10., error_if_nonfinite=True)
                opt.step()
            stats += len(indices)*measured
        e,f,me,mf,obj=(stats/len(ids)).tolist()
        if not all(math.isfinite(v) for v in (e,f,me,mf,obj)):
            raise FloatingPointError("Nonfinite scaled AtomField loss")
        return dict(energy_mae_eV=e,force_mae_eV_A=f,objective=obj,
                    freecg_joint_loss_kcal=(.05*me+.95*mf)/EV_PER_KCAL_MOL**2)

    def save_row(row):
        nonlocal best
        metric_key = ("train", "force_mae_eV_A") if train_only else ("val", "freecg_joint_loss_kcal")
        stage, metric = metric_key
        if best is None or row[stage][metric] < best[stage][metric]:
            best=row
            atomic_torch(folder/"best.pt",dict(config=config,epoch=row["epoch"],weights=model.state_dict(),metrics=row))
        history.append(row)
        wall=spent + monotonic()-started
        atomic_torch(ck,dict(config=config,epoch=row["epoch"],weights=model.state_dict(),optimizer=opt.state_dict(),
                            history=history,best=best,wall_s=wall))
        atomic_json(folder/"curve.json",history)
        additional = {} if train_only else dict(freecg_500=ref["epoch500"])
        atomic_json(folder/"progress.json",dict(current=row,best=best,**additional,
                                               status="complete" if row["epoch"]==total_epochs else "running"))
        print(f"epoch {row['epoch']}/{total_epochs} {stage} E {row[stage]['energy_mae_eV']:.6f} eV "
              f"F {row[stage]['force_mae_eV_A']:.6f} eV/A; elapsed {wall:.1f}s",flush=True)

    if not history:
        if args.profile_intercept:
            update_intercept()
        row=dict(epoch=0,train=evaluate(train_ids) if args.stage!="full" else None,
                 val=None if train_only else evaluate(val_ids),
                 wall_s=spent+monotonic()-started)
        save_row(row)
    for epoch in range(epoch+1,total_epochs+1):
        if train_only and best["train"]["force_mae_eV_A"] <= config["goal_force_mae_eV_A"]:
            break
        epoch_start=monotonic()
        progress=(epoch-1)/max(1,total_epochs-1)
        fraction=.1+.9*(1+math.cos(math.pi*progress))/2
        if epoch==1:
            fraction=.25
        for group,base in zip(opt.param_groups,(args.field_lr,args.readout_lr)):
            group["lr"]=base*fraction
        model.train()
        order=torch.randperm(nt,generator=torch.Generator().manual_seed(100000+epoch)).to(pos.device)
        online=evaluate(order,training=True)
        model.eval()
        if args.profile_intercept:
            update_intercept()
        if train_only and epoch not in (1,total_epochs) and epoch % config["eval_every_epochs"]:
            continue
        val=None if train_only else evaluate(val_ids)
        train=evaluate(train_ids) if args.stage!="full" or epoch==total_epochs else None
        row=dict(epoch=epoch,updates=epoch*math.ceil(nt/args.batch),train_online=online,train=train,val=val,
                 lr_field=args.field_lr*fraction,lr_readout=args.readout_lr*fraction,
                 epoch_seconds=monotonic()-epoch_start,wall_s=spent+monotonic()-started)
        save_row(row)
    if train_only:
        # The frozen-readout follow-up loads the weights selected on these same 32 rows.
        hit = best["train"]["force_mae_eV_A"] <= config["goal_force_mae_eV_A"]
        result = dict(final=history[-1],best=best,first=history[0],n_train=nt,n_val=0,n_test=0,
                      parameters=config["parameters"],goal_met=hit,
                      stop_reason="training force target reached" if hit else "epoch budget exhausted")
        atomic_json(folder/"result.json",result)
        atomic_json(folder/"progress.json",dict(status="complete",current=history[-1],best=best))
        return
    # Publishing the summary also repairs an interrupted last-epoch publication.
    atomic_json(folder/"curve.json",history)
    atomic_json(folder/"progress.json",dict(status="complete",current=history[-1],best=best,freecg_500=ref["epoch500"]))
    result=dict(final=history[-1],best=best,first=history[0],n_train=nt,n_val=len(val_ids),
                parameters=config["parameters"],freecg_validation_reference=ref,validation_only=True)
    if args.stage=="full":
        for label,a,b in (("epoch500",history[-1],ref["epoch500"]),("best_within_500",best,ref["best_within_500"])):
            result[label+"_force_ratio"]=a["val"]["force_mae_eV_A"]/b["force_mae_eV_A"]
    atomic_json(folder/"result.json",result)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage",choices=tuple(N_EPOCHS),required=True)
    parser.add_argument("--channels",type=int,required=True)
    parser.add_argument("--seed",type=int,default=43)
    parser.add_argument("--batch",type=int,default=16)
    parser.add_argument("--device",default="cuda:0")
    parser.add_argument("--field-lr",type=float)
    parser.add_argument("--readout-lr",type=float)
    parser.add_argument("--profile-intercept",action="store_true")
    parser.add_argument("--trial",type=str,default="",help="Optional subdirectory to distinguish small fit recipes")
    args=parser.parse_args()
    if args.channels<1 or args.batch<1:
        parser.error("Channels and batch size must be positive")
    # Roughly preserve the aggregate initial update as the number of inputs
    # grows linearly for field maps and quadratically for the mixed head.
    if args.field_lr is None:
        args.field_lr=0.0003 * (32 / args.channels)**0.5
    if args.readout_lr is None:
        args.readout_lr=0.0004 * (32 / args.channels)**2
    if min(args.field_lr,args.readout_lr)<=0:
        parser.error("Channels, batch and learning rates must be positive")
    root=ROOT/"atomfield_scaled"/f"c{args.channels}_seed{args.seed}"
    folder=root/{"full": "full500", "small": "small32", "fit32": "fit32"}[args.stage]
    if args.trial:
        if not re.fullmatch(r"[A-Za-z0-9_-]+",args.trial):
            parser.error("Invalid trial name")
        folder=folder/args.trial
    folder.mkdir(parents=True,exist_ok=True)
    with (folder/"job.lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        run(args,folder)
