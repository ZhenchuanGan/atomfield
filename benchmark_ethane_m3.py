"""Paired variable-projection fits on the four stages of ethane deformation."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
from torch import nn

from benchmark_torsion_depth import Surface
from probe_torsion_readout import extract


OUT = Path(__file__).resolve().parent / "results/ethane_m3"
STAGES = ("rigid", "cc", "ch", "angle")
MODELS = ("abb", "direct", "compressed")
SEEDS = (43, 44, 45)
BUDGETS = (8, 24)
STEPS = 8
RIDGES = (1.e-10, 1.e-8, 1.e-6, 1.e-4, 1.e-2)
TARGETS = (.02, .05, .10, .20)
BATCH = 4


def save_json(path, data):
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")
    temp.replace(path)


def folder(kind, stage, budget, seed):
    return OUT / "fits" / kind / stage / f"n{budget}" / f"seed{seed}"


def model_for(kind):
    edge_mask = torch.zeros(8, 8, dtype=torch.bool)
    i, j = [0, 0, 0, 0, 4, 4, 4], [1, 2, 3, 4, 5, 6, 7]
    edge_mask[i, j] = edge_mask[j, i] = True
    neighbors = Surface.pad_neighbors(edge_mask)
    if kind == "direct":
        from ethane_m3 import DirectM3
        return DirectM3()
    from ethane_m3_compressed import CompressedM3
    return CompressedM3(neighbors, compress=kind=="compressed")


class Stage:
    def __init__(self, stage, budget, device, data_path=None):
        path = OUT / f"{stage}.npz" if data_path is None else Path(data_path)
        self.sha = sha256(path.read_bytes()).hexdigest()
        with np.load(path) as data:
            assert set(data["stage"]) == {stage}
            pos, z = data["pos"], data["z"]
            split = data["split"]
            self.train = np.flatnonzero((split == "train") & (data["train8"] if budget == 8 else True))
            self.val = np.flatnonzero(split == "val")
            self.test = np.flatnonzero(split == "test")
            assert (len(self.train),len(self.val),len(self.test)) == (budget,8,16)
            self.angle = data["angle_deg"]
            for i, j in ((self.train,self.val),(self.train,self.test),(self.val,self.test)):
                assert not set(self.angle[i]).intersection(self.angle[j])
            self.tangent = data["tangent"]
            self.e = data["energy"] - data["energy"][self.train].mean()
            self.f = data["force"]
            np.testing.assert_allclose(data["torque"], (self.f*self.tangent).sum((1,2)), atol=1.e-12)
        self.pos = torch.as_tensor(pos, dtype=torch.float64, device=device)
        self.z = torch.as_tensor(np.unique(z, return_inverse=True)[1], device=device)
        self.se = self.e[self.train].std()
        self.sf = np.sqrt(np.mean(self.f[self.train]**2))
        self.force_scale = self.sf * np.sqrt(24.)
        self.y = np.r_[self.e[self.train]/self.se, self.f[self.train].ravel()/self.force_scale]


class Potential(nn.Module):
    def __init__(self, field, z):
        super().__init__()
        self.field = field
        self.register_buffer("z", z)
        self.register_buffer("elements", torch.nn.functional.one_hot(z, 2).double())
        self.register_buffer("pairs", torch.triu_indices(4, 4))
        self.register_buffer("zero", torch.zeros(1, dtype=torch.float64))
        self.register_buffer("w", torch.zeros(28, dtype=torch.float64))
        self.register_buffer("center", torch.zeros(28, dtype=torch.float64))

    def forward(self, pos):
        h = self.field.probe_channels(pos, self.z, self.zero).squeeze(-2)
        p, q = self.pairs
        atomic = torch.cat((h, h[...,p]*h[...,q]), dim=-1)
        x = torch.einsum("bnc,ne->bec", atomic, self.elements).flatten(1)
        return (x-self.center) @ self.w

    def energy_force(self, pos, create_graph=False):
        pos = pos.detach().requires_grad_()
        e = self(pos)
        f, = torch.autograd.grad(-e.sum(), pos, create_graph=create_graph)
        return e, f


def cartesian_metrics(d, ids, energy, force):
    de, df = energy-d.e[ids], force-d.f[ids]
    pos = d.pos[ids].detach().cpu().numpy()
    t = d.tangent[ids]
    n = pos[:,4]-pos[:,0]
    n /= np.linalg.norm(n,axis=-1,keepdims=True)
    hydrogens = [1,2,3,5,6,7]
    ch = pos[:,hydrogens]-pos[:,[0,0,0,4,4,4]]
    bond = ch/np.linalg.norm(ch,axis=-1,keepdims=True)
    phi_hat = np.cross(n[:,None],bond)
    phi_hat /= np.linalg.norm(phi_hat,axis=-1,keepdims=True)
    # Unit H displacement with other nuclei fixed for CH stretch; per-radian
    # polar bending moves that H at its current C-H radius.
    theta_dir = np.cross(phi_hat,bond)*np.linalg.norm(ch,axis=-1,keepdims=True)
    em, fm = np.mean(abs(de)),np.mean(abs(df))
    return dict(energy_meV=float(1000*em),force=float(fm),
                torque=float(np.mean(abs((df*t).sum((1,2))))),
                cc=float(np.mean(abs((df[:,4:].sum(1)*n).sum(-1)))),
                ch=float(np.mean(abs((df[:,hydrogens]*bond).sum(-1)))),
                bend=float(np.mean(abs((df[:,hydrogens]*theta_dir).sum(-1)))),
                selection=float(em/d.se+fm/d.sf))


def design_features(model, d, ids):
    return extract(lambda p,v:model.field.probe_channels(p,d.z,v), d, batch=BATCH,
                   indices=ids, quadratic=True, subtract_anchor=False)


class Inner:
    def __init__(self, d, x, f):
        self.d = d
        self.center = x.mean(0)
        self.design = np.concatenate(((x-self.center)/d.se, f.reshape(-1,28)/d.force_scale))
        self.column_scale = np.linalg.norm(self.design,axis=0)
        self.column_scale[self.column_scale==0.] = 1.
        self.s0 = np.linalg.svd(self.design/self.column_scale, compute_uv=False)[0]

    def decompose(self, x, f):
        self.center = x.mean(0)
        a = np.concatenate(((x-self.center)/self.d.se, f.reshape(-1,28)/self.d.force_scale))
        u,s,self.vt = np.linalg.svd(a/self.column_scale, full_matrices=False)
        self.uty, self.s = u.T@self.d.y, s

    def weights(self, ridge):
        return self.vt.T @ (self.s*self.uty/(self.s**2+ridge*self.s0**2)) / self.column_scale


def evaluate(model, d, ids):
    result = [model.energy_force(d.pos[ids[i:i+BATCH]]) for i in range(0,len(ids),BATCH)]
    return [torch.cat([one[k].detach() for one in result]).cpu().numpy() for k in (0,1)]


def fit_run(kind, stage, budget, seed, device, output_dir=None, *, data_path=None):
    if data_path is not None and output_dir is None:
        raise ValueError("An alternate dataset requires a separate fit directory")
    out = folder(kind,stage,budget,seed) if output_dir is None else output_dir
    out.mkdir(parents=True,exist_ok=True)
    d = Stage(stage,budget,device,data_path=data_path)
    path = out/"metrics.json"
    if path.exists():
        if json.loads(path.read_text())["data_sha256"] != d.sha:
            raise RuntimeError(f"Different data in {path}")
        return
    start = perf_counter()
    torch.manual_seed(seed)
    model = Potential(model_for(kind),d.z).to(device=device,dtype=torch.float64)
    params = [p for name,p in model.field.named_parameters() if name!="head"]
    model.requires_grad_(False)
    optimizer = torch.optim.Adam(params, lr=.003)
    best, history = np.inf,[]
    for step in range(STEPS+1):
        x, f = design_features(model,d,d.train)
        if step==0:
            inner = Inner(d,x,f)
        inner.decompose(x,f)
        if step==0:
            xv,fv = design_features(model,d,d.val)
            def score(ridge):
                w = inner.weights(ridge)
                return cartesian_metrics(d,d.val,(xv-inner.center)@w,fv@w)["selection"]
            ridge = min(RIDGES,key=score)
        w = inner.weights(ridge)
        model.w.copy_(torch.as_tensor(w,device=device))
        model.center.copy_(torch.as_tensor(inner.center,device=device))
        if data_path is not None and step == 0:
            torch.save(model.state_dict(),out/"initial.pt")
        val = cartesian_metrics(d,d.val,*evaluate(model,d,d.val))
        if not np.isfinite(val["selection"]):
            raise ArithmeticError("Nonfinite validation error")
        history.append(dict(step=step,**val))
        if val["selection"]<best:
            best,best_step = val["selection"],step
            torch.save(model.state_dict(),out/"best.pt")
        if step==STEPS:
            break
        for p in params:
            p.requires_grad_(True)
        optimizer.zero_grad(set_to_none=True)
        for i in range(0,budget,BATCH):
            ids = d.train[i:i+BATCH]
            et,ft = model.energy_force(d.pos[ids],create_graph=True)
            e = torch.as_tensor(d.e[ids],device=device)
            force = torch.as_tensor(d.f[ids],device=device)
            loss = ((et-e)/d.se).square().mean()+((ft-force)/d.sf).square().mean()
            (loss*(len(ids)/budget)).backward()
        if any(p.grad is None or not torch.isfinite(p.grad).all() for p in params):
            raise ArithmeticError("Missing or nonfinite outer gradient")
        optimizer.step()
        model.requires_grad_(False)
    model.load_state_dict(torch.load(out/"best.pt",map_location=device,weights_only=True))
    pred = {}
    scores = {}
    for split,ids in (("val",d.val),("test",d.test)):
        e,f = evaluate(model,d,ids)
        scores[split] = cartesian_metrics(d,ids,e,f)
        pred.update({split+"_ids":ids,split+"_energy":e,split+"_force":f})
    np.testing.assert_allclose(scores["val"]["selection"],best,atol=1e-8)
    np.savez_compressed(out/"predictions.npz",**pred)
    save_json(path,dict(model=kind,stage=stage,budget=budget,seed=seed,**scores,best_step=best_step,
                        history=history,ridge=ridge,field_parameters=sum(p.numel() for p in params),
                        data_sha256=d.sha,seconds=perf_counter()-start,device=device))
    print(kind,stage,budget,seed,round(scores["test"]["force"],5),round(scores["test"]["torque"],5),
          f"{perf_counter()-start:.1f}s",flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model",choices=MODELS,required=True)
    p.add_argument("--stage",choices=STAGES,nargs="+",default=STAGES)
    p.add_argument("--seed",type=int,choices=SEEDS,nargs="+",default=SEEDS)
    p.add_argument("--budget",type=int,choices=BUDGETS,nargs="+",default=BUDGETS)
    p.add_argument("--device",default="cuda:0")
    p.add_argument("--single-run-output",type=Path,help="New directory for one independent, timed reproduction")
    args=p.parse_args()
    if args.single_run_output is not None:
        if len(args.stage)*len(args.budget)*len(args.seed)!=1 or args.single_run_output.exists():
            p.error("A timed reproduction needs exactly one fit and a new output directory")
    torch.set_num_threads(1)
    for stage in args.stage:
        for budget in args.budget:
            for seed in args.seed:
                fit_run(args.model,stage,budget,seed,args.device,args.single_run_output)


if __name__=="__main__":
    main()
