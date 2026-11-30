"""From-scratch, resumable FreeCG paper-protocol comparison. One process per job."""
import argparse
import gc
import hashlib
import json
import os
from pathlib import Path
import time

import numpy as np
import torch

from .data import DATA, MODELS, OUT, QM9, TASKS, file_for, splits
from .models import Batch, SPECIES, build


def digest(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1<<20), b""):
            h.update(block)
    return h.hexdigest()


def atomic_json(path, obj):
    temp = path.with_suffix(".tmp.json")
    temp.write_text(json.dumps(obj, indent=2, allow_nan=False)+"\n")
    temp.replace(path)


def atomic_torch(path, obj):
    temp = path.with_suffix(".tmp.pt")
    torch.save(obj, temp)
    temp.replace(path)


def choices(dataset, target):
    # Table 5 gives two cutoffs and rates for MD17/MD22 without per-system mapping.
    large = dataset == "MD22" and target in ("AT-AT-CG-CG","buckyball-catcher","dw_nanotube")
    return dict(epochs=1500 if dataset=="QM9" else 3000, batch=32 if dataset=="QM9" else 4,
                lr=(1e-4 if dataset=="QM9" or large else 2e-4),
                cutoff=4. if large else 5., warmup=10000 if dataset=="QM9" else 1000,
                lr_patience=15 if dataset=="QM9" else 30, early_stop=600)


class Data:
    def __init__(self, dataset, target):
        self.md = dataset!="QM9"
        path = file_for(dataset,target)
        self.sha = digest(path)
        self.force = None
        with np.load(path) as archive:
            if self.md:
                revised = dataset=="rMD17"
                self.z = archive["nuclear_charges" if revised else "z"].astype(np.int64)
                self.pos = archive["coords" if revised else "R"].astype(np.float32)
                self.y = archive["energies" if revised else "E"].reshape(-1).astype(np.float32).astype(np.float64)
                self.force = archive["forces" if revised else "F"].astype(np.float32)
            else:
                self.z = archive["z"]
                self.pos = archive["pos"]
                self.y = archive["y"][:,QM9.index(target)].astype(np.float64)
        self.train,self.val,self.test = splits(dataset,target,len(self.y))
        self.prior = np.zeros(len(self.y),np.float64)
        if dataset=="QM9" and target in ("u0","u298","h298","g298"):
            atomrefs=json.loads(Path(__file__).with_name("qm9_atomrefs.json").read_text())
            index=QM9.index(target)
            refs=np.asarray(atomrefs[str(index)])
            self.prior = sum((self.z==k).sum(1)*v for k,v in zip(SPECIES,refs))
        residual = self.y-self.prior
        self.center = 0. if target=="mu" else float(residual[self.train].mean())
        self.scale = float(residual[self.train].std(ddof=1))
        self.y = residual - self.center

    def atoms(self, ids):
        return np.broadcast_to(self.z, (len(ids),len(self.z))) if self.md else self.z[ids]

    def avg_neighbors(self, cutoff):
        n_edges = n_atoms = 0
        for ids in np.array_split(self.train, max(1,len(self.train)//32)):
            z = self.atoms(ids)
            r = self.pos[ids]
            mask = z>0
            near=(((r[:,:,None]-r[:,None,:])**2).sum(-1)<cutoff**2) & mask[:,:,None] & mask[:,None,:]
            near &= near.cumsum(2)<=32
            n_edges+=int(near.sum()-near.diagonal(axis1=1,axis2=2).sum())
            n_atoms+=int(mask.sum())
        return n_edges/n_atoms


def run(args):
    torch.set_num_threads(1)
    torch.manual_seed(1)
    torch.cuda.set_device(args.device)
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=False
    cfg = choices(args.dataset,args.target)
    folder=OUT/args.dataset/args.target/args.model
    folder.mkdir(parents=True,exist_ok=True)
    if (folder/"test.json").is_file():
        return
    d=Data(args.dataset,args.target)
    tr,va,te=d.train,d.val,d.test
    for name, ix in (("idx_train",tr),("idx_val",va),("idx_test",te)):
        assert len(ix)>0
    assert np.array_equal(np.sort(np.r_[tr,va,te]),np.arange(len(d.y)))
    shared=folder.parent/"splits.npz"
    if not shared.exists():
        tmp=shared.with_name(f"splits.{os.getpid()}.npz")
        np.savez_compressed(tmp,idx_train=tr,idx_val=va,idx_test=te)
        tmp.replace(shared)
    with np.load(shared) as s:
        for key, ix in zip(("idx_train","idx_val","idx_test"),(tr,va,te)):
            np.testing.assert_array_equal(s[key],ix)
    model=build(args.model,cfg["cutoff"],args.target,not d.md,
                d.avg_neighbors(cfg["cutoff"]) if args.model=="mace" else None).to(args.device)
    trainable=[v for v in model.parameters() if v.requires_grad]
    optimizer=torch.optim.AdamW(trainable,lr=cfg["lr"],weight_decay=0.)
    schedule=torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer,factor=.8,patience=cfg["lr_patience"],min_lr=1e-7)
    shadow=[v.detach().clone() for v in trainable]
    provenance=dict(dataset=args.dataset,target=args.target,model=args.model,seed=1,source_sha256=d.sha,
                    split_sha256=hashlib.sha256(np.r_[tr,va,te].astype("<i8").tobytes()).hexdigest(),
                    sizes=[len(tr),len(va),len(te)],parameters=sum(p.numel() for p in trainable),
                    normalization_center=d.center,normalization_scale=d.scale,config=cfg)
    atomic_json(folder/"config.json",provenance)
    latest=folder/"resume.pt"
    epoch0=0
    step=0
    best=float("inf")
    best_epoch=0
    micro=cfg["batch"]
    wall=0.
    if latest.exists():
        ck=torch.load(latest,map_location=args.device,weights_only=True)
        assert ck["provenance"]==provenance
        model.load_state_dict(ck["model"])
        optimizer.load_state_dict(ck["optim"])
        schedule.load_state_dict(ck["schedule"])
        shadow=ck["shadow"]
        epoch0,step,best,best_epoch,micro,wall=(ck[k] for k in ("epoch","step","best","best_epoch","micro","wall"))
        del ck
    start=time.monotonic()

    def segment(ix, training, gradient_weight):
        b=Batch(d.atoms(ix),d.pos[ix],args.device,cfg["cutoff"],d.md)
        with torch.set_grad_enabled(training or d.md):
            pred=model(b)*d.scale
            truth=torch.as_tensor(d.y[ix],dtype=pred.dtype,device=args.device)
            err=pred-truth
            sq=err.square().mean()
            f_mae=f_mse=0.
            if d.md:
                force=-torch.autograd.grad(pred.sum(),b.pos,create_graph=training)[0]
                f_true=torch.as_tensor(d.force[ix].reshape(-1,3),device=args.device)
                f_err=force-f_true
                f_sq=f_err.square().mean()
                loss=.05*sq+.95*f_sq
                f_mae,f_mse=float(f_err.detach().abs().mean()),float(f_sq.detach())
            else:
                loss=sq
            if not torch.isfinite(loss):
                raise FloatingPointError("Nonfinite loss")
            if training:
                (loss*gradient_weight).backward()
        return np.array([float(loss.detach()),float(err.detach().abs().mean()),f_mae,float(sq.detach()),f_mse])

    def batch(ix,training,limit):
        acc=np.zeros(5)
        for i in range(0,len(ix),limit):
            piece=ix[i:i+limit]
            weight=len(piece)/len(ix)
            acc+=weight*segment(piece,training,weight)
        return acc

    def evaluate(ids,limit):
        model.eval()
        stats=np.zeros(5)
        for lo in range(0,len(ids),limit):
            piece=ids[lo:lo+limit]
            stats+=len(piece)*batch(piece,False,limit)
        return stats/len(ids)

    print("BEGIN",args.dataset,args.target,args.model,provenance,flush=True)
    epoch=epoch0
    stop_at = epoch0 if epoch0 and epoch0-best_epoch>=cfg["early_stop"] else cfg["epochs"]
    for epoch in range(epoch0+1,stop_at+1):
        shuffle=torch.randperm(len(tr),generator=torch.Generator().manual_seed(100000+epoch)).numpy()
        model.train()
        for off in range(0,len(tr),cfg["batch"]):
            ix=tr[shuffle[off:off+cfg["batch"]]]
            retry=True
            while retry:
                retry=False
                optimizer.zero_grad(set_to_none=True)
                try:
                    batch(ix,True,micro)
                except torch.OutOfMemoryError:
                    if micro==1:
                        raise
                    micro=max(1,micro//2)
                    retry=True
                if retry:
                    gc.collect()
                    torch.cuda.empty_cache()
            if step<cfg["warmup"]:
                optimizer.param_groups[0]["lr"]=cfg["lr"]*(step+1)/cfg["warmup"]
            optimizer.step()
            with torch.no_grad():
                torch._foreach_lerp_(shadow,trainable,.001)
            step+=1
            if step in (1,10,50,100) or step%1000==0:
                print(f"epoch={epoch} step={step} micro={micro} wall={wall+time.monotonic()-start:.2f}",flush=True)
        with torch.no_grad():
            original=[p.detach().clone() for p in trainable]
            torch._foreach_copy_(trainable,shadow)
        metrics=evaluate(va,micro)
        score=float(metrics[0])
        if not np.isfinite(metrics).all():
            raise FloatingPointError("Nonfinite validation metrics")
        if score<best:
            best,best_epoch=score,epoch
            atomic_torch(folder/"best.pt",dict(weights=model.state_dict(),epoch=epoch,val=metrics.tolist(),provenance=provenance))
        with torch.no_grad():
            torch._foreach_copy_(trainable,original)
        del original
        schedule.step(score)
        elapsed=wall+time.monotonic()-start
        state=dict(epoch=epoch,step=step,best=best,best_epoch=best_epoch,micro=micro,wall=elapsed,lr=optimizer.param_groups[0]["lr"])
        atomic_json(folder/"progress.json",dict(**state,val_objective=score,val_mae=float(metrics[1]),val_force_mae=float(metrics[2]) if d.md else None))
        print("VALIDATION",epoch,metrics.tolist(),flush=True)
        atomic_torch(latest,dict(**state,model=model.state_dict(),optim=optimizer.state_dict(),schedule=schedule.state_dict(),
                                 shadow=shadow,provenance=provenance))
        if epoch-best_epoch>=cfg["early_stop"]:
            break
        if args.stage_epochs and epoch>=args.stage_epochs and epoch<cfg["epochs"]:
            return
    best_ck=torch.load(folder/"best.pt",map_location=args.device,weights_only=True)
    model.load_state_dict(best_ck["weights"])
    scores=evaluate(te,micro)
    if not np.isfinite(scores).all():
        raise FloatingPointError("Nonfinite test metrics")
    atomic_json(folder/"test.json",dict(**provenance,epochs=epoch,best_epoch=best_ck["epoch"],test_mae=float(scores[1]),
                test_force_mae=float(scores[2]) if d.md else None,n_evaluated=len(te),seconds=wall+time.monotonic()-start))


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset",choices=TASKS)
    parser.add_argument("target")
    parser.add_argument("model",choices=MODELS)
    parser.add_argument("--device",default="cuda:0")
    parser.add_argument("--stage-epochs",type=int,help="Yield after saving this epoch. The full run resumes from that checkpoint.")
    args=parser.parse_args()
    if args.target not in TASKS[args.dataset]:
        parser.error("Target not in selected dataset")
    run(args)
