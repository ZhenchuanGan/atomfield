"""Train matched AtomField bridges on a rigid molecular torsion scan.

All energy differences use the 0 degree training geometry as the anchor.
Conservative Cartesian forces are differentiated before energy anchoring.
"""

import argparse
import csv
import hashlib
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

from atom_field import AtomFieldPotential

MODES = ("full", "shell_average", "center")
SEEDS = (43, 44, 45)
TEST_BANDS = ((38, 60), (112, 136))
VAL_BANDS = ((76, 92), (152, 162))


def split_at(angle):
    for split, bands in (("test", TEST_BANDS), ("val", VAL_BANDS)):
        if any(lo <= angle <= hi for lo, hi in bands):
            return split
    if any(abs(angle-edge) <= 2 for band in TEST_BANDS+VAL_BANDS for edge in band):
        return "guard"
    return "train"


class Scan:
    def __init__(self, path, device, bond_only=False):
        axes = np.load(path)
        self.fingerprint = hashlib.sha256(Path(path).read_bytes()).hexdigest()
        self.degrees = axes["angle_deg"]
        self.split = np.array([split_at(a) for a in self.degrees])
        self.anchor = list(self.degrees).index(0)
        as_double = lambda x: torch.as_tensor(x, device=device, dtype=torch.float64)
        self.pos = as_double(axes["pos"])
        self.tangent = as_double(axes["tangent"])
        self.force = as_double(axes["force"])
        self.torque = (self.tangent*self.force).sum(dim=(1,2))
        self.energy = as_double(axes["energy"] - axes["energy"][self.anchor])
        elements, numbers = np.unique(axes["z"], return_inverse=True)
        self.z = torch.as_tensor(numbers, device=device)
        atom_ids = torch.arange(len(numbers), device=device)
        self.edge_mask = ((atom_ids[:,None]-atom_ids[None,:]).abs()==1) if bond_only else None
        self.species = elements.tolist()
        train = self.indices("train")
        self.E_scale = self.energy[train].std(unbiased=False).item()
        self.F_scale = self.force[train].square().mean().sqrt().item()
        self.T_scale = self.torque[train].square().mean().sqrt().item()
        if min(self.E_scale, self.F_scale, self.T_scale) <= 0:
            raise ValueError("All train-set normalization scales must be positive")

    def indices(self, split):
        return np.flatnonzero(self.split==split)


def predictions(model, scan, ids, mode, order, train):
    from torsion_energy import torsion_energy
    pts = scan.pos[np.append(ids, scan.anchor)].detach().requires_grad_(True)
    energies = torsion_energy(model, scan.z.expand(len(pts), -1), pts, mode, order=order, edge_mask=scan.edge_mask)
    forces = -torch.autograd.grad(energies.sum(), pts, create_graph=train)[0][:-1]
    rel = energies[:-1] - energies[-1]
    torque = (forces * scan.tangent[ids]).sum((1,2))
    return rel, forces, torque


def evaluate(model, scan, ids, mode, order, batch_size, predict_fn=predictions):
    collected = [[], [], []]
    for start in range(0, len(ids), batch_size):
        result = predict_fn(model, scan, ids[start:start+batch_size], mode, order, False)
        for parts, x in zip(collected, result):
            parts.append(x.detach().cpu().numpy())
    return tuple(np.concatenate(x) for x in collected)


def score(scan, ids, guess):
    dE = guess[0]-scan.energy[ids].cpu().numpy()
    dF = guess[1]-scan.force[ids].cpu().numpy()
    dT = guess[2]-scan.torque[ids].cpu().numpy()
    result = {k: float(np.abs(v).mean()) for k,v in
              (("energy_mae_eV", dE),("cartesian_force_mae_eV_A",dF),("torque_mae_eV_rad",dT))}
    result["selection_score"] = result["energy_mae_eV"]/scan.E_scale + result["torque_mae_eV_rad"]/scan.T_scale
    return result


def fit(args, scan, predict_fn=predictions, model_settings=None, model_factory=AtomFieldPotential):
    torch.manual_seed(args.seed)
    rng = np.random.default_rng(args.seed)
    model = model_factory(len(scan.species)).double().to(args.device)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)
    folder = args.root/f"{args.mode}_seed{args.seed}"
    folder.mkdir(exist_ok=True, parents=True)
    digest = hashlib.sha256()
    for param in model.state_dict().values():
        digest.update(param.detach().cpu().contiguous().numpy().tobytes())
    history = dict(mode=args.mode, bond_only=args.bond_only, seed=args.seed, order=args.order, initialization_sha256=digest.hexdigest(),
                   protocol=dict(epochs=args.epochs, lr=args.lr, batch_size=args.batch, device=args.device,
                                 train_loss="sum normalized MSE(relative E, Cartesian force, projected torque)",
                                 selection="validation MAE(relative E)/train std(E) + MAE(torque)/train RMS(torque)",
                                 dtype="float64", torch_version=str(torch.__version__)),
                   data_sha256=scan.fingerprint, scales=dict(energy_eV=scan.E_scale, force_eV_A=scan.F_scale,
                                                            torque_eV_rad=scan.T_scale),
                   species=scan.species, parameter_count=sum(p.numel() for p in model.parameters()),
                   split={s: scan.degrees[scan.indices(s)].tolist() for s in ("train","val","guard","test")},
                   history=[], complete=False)
    if model_settings is not None:
        history["model_settings"] = model_settings
    train_ids, val_ids = scan.indices("train"), scan.indices("val")
    start, best = perf_counter(), float("inf")
    order_hash = hashlib.sha256()
    for epoch in range(1, args.epochs+1):
        order = rng.permutation(train_ids)
        order_hash.update(order.astype("<i8").tobytes())
        for j in range(0,len(order),args.batch):
            idx=order[j:j+args.batch]
            energy, force, torque = predict_fn(model,scan,idx,args.mode,args.order,True)
            loss = (((energy-scan.energy[idx])/scan.E_scale).square().mean()
                    + ((force-scan.force[idx])/scan.F_scale).square().mean()
                    + ((torque-scan.torque[idx])/scan.T_scale).square().mean())
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
        val = score(scan,val_ids,evaluate(model,scan,val_ids,args.mode,args.order,args.batch,predict_fn))
        if not np.isfinite(val["selection_score"]):
            raise RuntimeError(f"Nonfinite validation objective, epoch {epoch}")
        history["history"].append(dict(epoch=epoch, **val))
        if val["selection_score"] < best:
            best=val["selection_score"]
            history.update(best_epoch=epoch, best_val=val)
            checkpoint = dict(mode=args.mode, seed=args.seed, epoch=epoch, state_dict=model.state_dict(), order=args.order)
            if model_settings is not None:
                checkpoint["model_settings"] = model_settings
            torch.save(checkpoint, folder/"best.tmp")
            (folder/"best.tmp").replace(folder/"best.pt")
        history.update(epochs_run=epoch,complete=epoch==args.epochs,seconds=perf_counter()-start,
                       batch_order_sha256=order_hash.hexdigest())
        (folder/"hist.tmp").write_text(json.dumps(history,indent=2)+"\n")
        (folder/"hist.tmp").replace(folder/"history.json")
        if epoch%25==0 or epoch==1:
            print(args.mode,args.seed,epoch,val,flush=True)


def final_eval(args, scan):
    records, audit, summary, extrema = [], {}, {}, {}
    for seed in SEEDS:
        paired=[]
        for mode in MODES:
            key=f"{mode}_seed{seed}"
            h=json.loads((args.root/key/"history.json").read_text())
            if not (h["complete"] and h["epochs_run"]==args.epochs and h["data_sha256"]==scan.fingerprint
                    and h["seed"]==seed and h["mode"]==mode and h["bond_only"]==args.bond_only):
                raise RuntimeError(f"Incomplete run: {key}")
            paired.append((h["initialization_sha256"],h["batch_order_sha256"],h["protocol"]["batch_size"],h["protocol"]["lr"]))
            if min(h["history"],key=lambda r:r["selection_score"])["epoch"] != h["best_epoch"]:
                raise RuntimeError(f"Unexpected epoch: {key}")
            p=args.root/key/"best.pt"
            audit[key]=dict(best_epoch=h["best_epoch"],path=str(p),sha256=hashlib.sha256(p.read_bytes()).hexdigest())
        assert len(set(paired))==1
    (args.root/"selection.json").write_text(json.dumps(audit,indent=2)+"\n")
    for seed in SEEDS:
        for mode in MODES:
            key=f"{mode}_seed{seed}"
            ck=torch.load(audit[key]["path"],weights_only=True,map_location=args.device)
            if ck["epoch"]!=audit[key]["best_epoch"]:raise RuntimeError("Epoch mismatch")
            model=AtomFieldPotential(len(scan.species)).double().to(args.device)
            model.load_state_dict(ck["state_dict"])
            ids=np.arange(len(scan.degrees))
            guess=evaluate(model,scan,ids,mode,ck["order"],args.batch)
            parts={s:scan.indices(s) for s in ["train","val","test"]}
            parts.update({f"test_{a}_{b}":ids[(scan.degrees>=a)&(scan.degrees<=b)] for a,b in TEST_BANDS})
            summary[key]={s:score(scan,idx,[x[idx] for x in guess]) for s,idx in parts.items()}
            original_best=json.loads((args.root/key/"history.json").read_text())["best_val"]
            if abs(summary[key]["val"]["selection_score"]-original_best["selection_score"])>2e-5:
                raise RuntimeError("Validation checkpoint replay mismatch")
            min_index = int(guess[0].argmin())
            target_min_index = int(scan.energy.argmin())
            extrema[key] = dict(pred_min_angle_deg=float(scan.degrees[min_index]),
                                target_min_angle_deg=float(scan.degrees[target_min_index]),
                                pred_trans_minus_min_eV=float(guess[0][-1]-guess[0][min_index]),
                                target_trans_minus_min_eV=float(scan.energy[-1]-scan.energy[target_min_index]))
            for j,angle in enumerate(scan.degrees):
                records.append(dict(seed=seed,mode=mode,angle_deg=angle,split=scan.split[j],
                                    target_rel_eV=scan.energy[j].item(),pred_rel_eV=guess[0][j],
                                    target_torque_eV_rad=scan.torque[j].item(),pred_torque_eV_rad=guess[2][j],
                                    cartesian_force_mae_eV_A=np.abs(guess[1][j]-scan.force[j].cpu().numpy()).mean()))
    with (args.root/"predictions.csv").open("w",newline="") as f:
        writer=csv.DictWriter(f,fieldnames=records[0]);writer.writeheader();writer.writerows(records)
    (args.root/"metrics.json").write_text(json.dumps(summary,indent=2)+"\n")
    (args.root/"extrema.json").write_text(json.dumps(extrema,indent=2)+"\n")
    for k,s in summary.items():print(k,s["test"])


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode",choices=MODES,default="full")
    parser.add_argument("--seed",type=int,default=43)
    parser.add_argument("--order",type=int,default=12)
    parser.add_argument("--device",default="cpu")
    parser.add_argument("--epochs",type=int,default=200)
    parser.add_argument("--lr",type=float,default=.003)
    parser.add_argument("--batch",type=int,default=8)
    parser.add_argument("--threads",type=int,default=1)
    parser.add_argument("--data",type=Path,default=Path("data/torsion_scan.npz"))
    parser.add_argument("--root",type=Path,default=Path("results/torsion"))
    parser.add_argument("--evaluate",action="store_true")
    parser.add_argument("--bond-only",action="store_true")
    args=parser.parse_args()
    torch.set_num_threads(args.threads)
    scan=Scan(args.data,args.device,args.bond_only)
    if args.evaluate:final_eval(args,scan)
    else:fit(args,scan)
