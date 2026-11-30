"""Learn the two-layer field from the locked C16/4 Å mixed-head fit on the aspirin split."""
import argparse
import fcntl
import json
import multiprocessing as mp
from pathlib import Path
from time import perf_counter

import numpy as np
from scipy.linalg import svd
import torch

from benchmark_large_training import file_sha, save_json
from benchmark_md22_varpro import LR, STEPS
from compare_md22_multiscale_probe import feature_row
from fit_large_quadratic import train_matrix
from . import aspirin_fp64_cpu_features as features
from .aspirin_fp64_cutoff import ARM, evaluate, restore_locked
from .aspirin_varpro import AspirinPanel, OUT_VARPRO
from .fp64_field_pairs import frozen_coordinate_pairs


SOURCE = OUT_VARPRO/"channels16/cpu_cache_fp64/seed43/cutoff4"


def init_worker(panel, model, center, head, multiplier):
    torch.set_num_threads(1)
    features.init_worker(panel, model, center)
    global COEF, INTERCEPT, WEIGHT
    COEF = center.new_tensor(head["weights"])
    INTERCEPT, WEIGHT = head["intercept"], multiplier


def gradient(i):
    panel, model = features.PANEL, features.MODEL
    params = tuple(model.base.field.parameters())
    p = panel.pos[i].detach().requires_grad_()
    row = feature_row(model, panel, p, features.topology(i), features.CENTER, ARM)
    energy = row @ COEF + INTERCEPT
    force, = torch.autograd.grad(-energy, p, create_graph=True)
    e_term = ((energy - panel.e_gpu[i]) / panel.se).square()
    f_term = ((force - panel.f_gpu[i]) / panel.sf).square().mean()
    grads = torch.autograd.grad(e_term + WEIGHT*f_term, params)
    return np.concatenate([g.detach().numpy().ravel() for g in grads])


def collect(panel, model, center, head, multiplier, train, workers, fn):
    if workers == 1:
        init_worker(panel,model,center,head,multiplier)
        return [fn(i) for i in train]
    # The parent may already have evaluated an autograd graph. Fresh interpreters
    # avoid inheriting its thread pool across later outer steps.
    with mp.get_context("spawn").Pool(workers, initializer=init_worker,
                                      initargs=(panel,model,center,head,multiplier)) as pool:
        return list(pool.imap(fn, train, chunksize=2))


def apply_grad(panel, model, center, head, multiplier, train, workers, optimizer):
    model.requires_grad_(False)
    model.base.field.requires_grad_(True)
    model.backend = "dense"
    optimizer.zero_grad(set_to_none=True)
    grads = collect(panel,model,center,head,multiplier,train,workers,gradient)
    avg = np.mean(grads, axis=0)
    if not np.isfinite(avg).all():
        raise FloatingPointError("Nonfinite gradient from joint energy/force supervision")
    flat = torch.from_numpy(avg)
    for p,g in zip(model.base.field.parameters(), flat.split([p.numel() for p in model.base.field.parameters()])):
        p.grad = g.reshape_as(p)
    optimizer.step()
    optimizer.zero_grad(set_to_none=True)
    model.requires_grad_(False)
    return float(np.linalg.norm(avg))


def reprofile(panel, model, train, center, old_head, weight, workers):
    model.requires_grad_(False)
    model.backend = frozen_coordinate_pairs
    rows = collect(panel, model, center, old_head, weight, train, workers, features.feature_force)
    model.backend = "dense"
    x, j = (np.stack(v) for v in zip(*rows))
    del rows
    A, y = train_matrix(x, j, panel.e[train], panel.force[train], panel.se, panel.sf/np.sqrt(weight))
    del j
    scale = np.linalg.norm(A,axis=0)
    active = scale > 0
    # Identical to the unregularized branch of aspirin_fp64_cutoff.solve. No validation rows here.
    u, s, vt = svd(A[:,active]/scale[active], full_matrices=False)
    keep = s > s[0]*max(A.shape)*np.finfo(float).eps
    coef = np.zeros(x.shape[1])
    coef[active] = (vt[keep].T @ ((u[:,keep].T @ y)/s[keep]))/scale[active]
    return dict(weights=coef.tolist(), intercept=float((panel.e[train]-x@coef).mean()),
                ridge=0., rank=int(keep.sum()), force_weight=weight)


def stored(path, value):
    tmp=path.with_suffix(".tmp")
    torch.save(value,tmp)
    tmp.replace(path)


def run(panel, source, folder, workers, lr, steps):
    started=perf_counter()
    baseline=json.loads((source/"fit.json").read_text())
    ck=source/"locked.pt"
    if file_sha(ck)!=baseline["checkpoint_sha256"]:
        raise ValueError("Frozen fit and saved checkpoint differ")
    state=torch.load(ck,map_location="cpu",weights_only=True)
    meta=baseline["provenance"]
    tr,va=panel.splits["train"],panel.splits["val"]
    if (state["provenance"]!=meta or meta["source_sha256"]!=panel.source_sha256
            or meta["split_sha256"]!=panel.split_sha256 or (meta["channels"],meta["cutoff_A"])!=(16,4.)):
        raise ValueError("Model or aspirin source/split does not match the locked 4 Å run")
    for split,ids in (("train",tr),("val",va)):
        np.testing.assert_array_equal(panel.ids[ids],meta[split+"_rows"])
    panel.pos=panel.pos.double()
    model,center,head=restore_locked(ck,"cpu")
    selected=state["selected_force_weight"]
    weight=int(selected)
    if head["ridge"]!=0. or selected!=baseline["selected_force_weight"]:
        raise ValueError("The locked C16 reference used zero ridge. This run implements its exact unregularized profile.")
    optimizer=torch.optim.Adam(model.base.field.parameters(),lr=lr)
    settings=dict(meta, learning="full_train_force_energy_mixed_varpro", init_checkpoint_sha256=file_sha(ck),
                  lr=lr, force_weight=weight, ridge=0., center_policy="fixed initial training mean",
                  head_policy="same full training split each step, locked force weight and zero ridge",
                  selection="original normalized validation energy MAE + force MAE", training_seed=43)
    plans={i:model.prepare_topology(panel.z, features.radius_edges(panel.xyz[i],4.,"cpu")) for i in va}
    history=[]
    for step in range(steps+1):
        path=folder/f"step{step}.pt"
        elapsed=perf_counter()
        if path.exists():
            prior=torch.load(path,map_location="cpu",weights_only=True)
            if prior["config"]!=settings:
                raise ValueError(f"Different training state in {path}")
            model.load_state_dict(prior["model"])
            optimizer.load_state_dict(prior["optimizer"])
            head,row=prior["head"],prior["row"]
        else:
            norm=None
            if step:
                norm=apply_grad(panel,model,center,head,weight,tr,workers,optimizer)
                head=reprofile(panel,model,tr,center,head,weight,workers)
            metric=evaluate(panel,model,plans,va,center,head)
            if not np.isfinite(metric["selection_score"]):
                raise FloatingPointError("Nonfinite validation predictions")
            if step==0:
                for name in ("energy_mae_eV","force_mae_eV_A"):
                    np.testing.assert_allclose(metric[name],head["val"][name],atol=2e-7,rtol=1e-6)
            row=dict(step=step, gradient_norm=norm, val=metric,seconds=perf_counter()-elapsed)
            stored(path,dict(config=settings,model=model.state_dict(),optimizer=optimizer.state_dict(),head=head,row=row))
        history.append(row)
        save_json(folder/"history.json",dict(provenance=settings,history=history))
        print(f"Step {step} validation energy {row['val']['energy_mae_eV']:.8f}, "
              f"force {row['val']['force_mae_eV_A']:.8f}, elapsed {row['seconds']:.1f}s",flush=True)
    best=min(history,key=lambda r:r["val"]["selection_score"])["step"]
    saved=torch.load(folder/f"step{best}.pt",map_location="cpu",weights_only=True)
    head=dict(saved["head"],val=saved["row"]["val"])
    lock=folder/"locked.pt"
    field=dict(state["field"],epoch=best,state_dict=saved["model"])
    stored(lock,dict(provenance=settings,field=field,center=center,selected_force_weight=selected,heads={selected:head}))
    save_json(folder/"fit.json",dict(provenance=settings, best_step=best, steps=steps, history=history,
              heads={selected:head},selected_force_weight=selected,checkpoint_sha256=file_sha(lock),
              elapsed_seconds=sum(r["seconds"] for r in history),invocation_seconds=perf_counter()-started))


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers",type=int,default=6)
    parser.add_argument("--lr",type=float,default=LR)
    parser.add_argument("--steps",type=int,default=1,help=f"Full-batch field updates. Historical longer run: {STEPS}.")
    args=parser.parse_args()
    if args.steps<1 or args.workers<1 or not np.isfinite(args.lr) or args.lr<=0:
        parser.error("Provide positive steps, workers and learning rate")
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    if not (SOURCE/"locked.pt").is_file():
        parser.error("Run run_aspirin_fp64_cpu_features.sh to create the initial locked 950/50 checkpoint.")
    folder=SOURCE/f"learned_lr{args.lr:g}"
    folder.mkdir(exist_ok=True)
    with (folder/"job.lock").open("a") as lock:
        try:
            fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        except BlockingIOError:
            parser.exit(1,"A field fit is already running in this folder.\n")
        run(AspirinPanel("cpu",load_test=False),SOURCE,folder,args.workers,args.lr,args.steps)
