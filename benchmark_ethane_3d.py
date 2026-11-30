"""Train on mixed molecular perturbations using energy and Cartesian force supervision."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
from time import perf_counter

import numpy as np
import torch

from benchmark_large_training import file_sha, save_json
from benchmark_torsion_depth import Surface
from probe_torsion_readout import RIDGE, extract, fit
from torsion_depth_field import ProjectedField


OUT = Path(__file__).resolve().parent/"results/ethane_3d"
EPOCHS = 100
BATCH = 8


def output_for(molecule):
    return OUT if molecule=="ethane" else OUT.parent/"h2o2_3d"


class Configurations:
    def __init__(self, device, molecule="ethane"):
        self.root = output_for(molecule)
        path = self.root/"geometries.npz"
        self.sha = file_sha(path)
        meta = json.loads((self.root/"data.json").read_text())
        assert self.sha == meta["data_sha256"]
        with np.load(path) as data:
            self.pos = torch.as_tensor(data["pos"],device=device)
            self.force = torch.as_tensor(data["force"],device=device)
            self.angle = data["base_angle_deg"]
            self.amplitude = data["amplitude_A"]
            self.ids = {k:np.flatnonzero(data["split"]==k) for k in ("train","val","test")}
            self.anchor = self.ids["train"][0]
            self.energy = torch.as_tensor(data["energy"]-data["energy"][self.anchor],device=device)
            species, kinds = np.unique(data["z"],return_inverse=True)
            self.species = species.tolist()
            self.z = torch.as_tensor(kinds,device=device)
        for name, ids in self.ids.items():
            np.testing.assert_array_equal(np.unique(self.angle[ids]),meta["angles_by_split_deg"][name])
        assert sum(len(np.unique(self.angle[idx])) for idx in self.ids.values()) == len(np.unique(self.angle))
        # The rigid scan uses the same atom order and central covalent graph.
        reference = Surface(device,"radius",molecule)
        assert torch.equal(self.z,reference.z)
        self.edges = reference.edges
        self.neighbors = reference.neighbors
        self.basis_neighbors = reference.basis_neighbors
        tr = self.ids["train"]
        self.se = self.energy[tr].std(unbiased=False).item()
        self.sf = self.force[tr].square().mean().sqrt().item()


def make_model(data, kind):
    if kind=="abb":
        return ProjectedField(3,False,data.neighbors,share_after_first=True,basis_neighbors=data.basis_neighbors)
    from painn_torsion import BondPaiNN
    return BondPaiNN(data.species,depth=3)


def forward(model, data, ids, train=False):
    pos = data.pos[np.r_[ids,data.anchor]].detach().requires_grad_()
    energy = model(pos,data.z,data.edges)
    force, = torch.autograd.grad(-energy.sum(),pos,create_graph=train)
    return energy[:-1]-energy[-1],force[:-1]


def predict(model, data, ids):
    rows = [forward(model,data,ids[i:i+BATCH]) for i in range(0,len(ids),BATCH)]
    return tuple(torch.cat([r[j].detach() for r in rows]).cpu().numpy() for j in range(2))


def errors(data, ids, energy, force):
    delta_e = energy-data.energy[ids].cpu().numpy()
    delta_f = force-data.force[ids].cpu().numpy()
    em, fm = float(np.mean(abs(delta_e))),float(np.mean(abs(delta_f)))
    return dict(energy_mae_eV=em,force_mae_eV_A=fm,force_rmse_eV_A=float(np.sqrt(np.mean(delta_f**2))),
                selection=em/data.se+fm/data.sf)


def refit(model, data, kind):
    model.eval().requires_grad_(False)
    if kind=="abb":
        def channels(pos, v):
            return model.probe_channels(pos,data.z,v)
    else:
        def channels(pos, v):
            return model.atomic_channels(pos,data.z,data.edges).unsqueeze(-2)
    x, f = extract(channels,data,batch=2 if kind=="abb" else BATCH,quadratic=True,subtract_anchor=False)
    tr, va = data.ids["train"],data.ids["val"]
    e = data.energy.cpu().numpy()
    ref_f = data.force.cpu().numpy()
    x = x-x[tr].mean(0)
    offset = float(e[tr].mean())
    scale_f = data.sf*np.sqrt(3*len(data.z))
    design = np.concatenate((x[tr]/data.se,f[tr].reshape(-1,28)/scale_f))
    target = np.r_[(e[tr]-offset)/data.se,ref_f[tr].ravel()/scale_f]
    candidates = []
    for ridge in RIDGE:
        weights,diag = fit(design,target,ridge)
        val = errors(data,va,x[va]@weights+offset,f[va]@weights)
        candidates.append(dict(ridge=ridge,weights=weights.tolist(),val=val,**diag))
    selected = min(candidates,key=lambda item:item["val"]["selection"])
    w = np.array(selected["weights"])
    return (x@w+offset,f@w),dict(selected=selected,candidates=candidates,energy_offset_eV=offset)


def run(args, out):
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.manual_seed(args.seed)
    rng = np.random.default_rng(args.seed)
    data = Configurations(args.device,args.molecule)
    model = make_model(data,args.model).to(dtype=torch.float64,device=args.device)
    optimizer = torch.optim.Adam(model.parameters(),lr=.003)
    tr,va,te = (data.ids[p] for p in ("train","val","test"))
    best, history = float("inf"),[]
    order_hash = hashlib.sha256()
    for epoch in range(EPOCHS+1):
        if epoch:
            order = rng.permutation(tr)
            order_hash.update(order.astype("<i8").tobytes())
            for start in range(0,len(order),BATCH):
                ids = order[start:start+BATCH]
                e,f = forward(model,data,ids,True)
                loss = (((e-data.energy[ids])/data.se).square().mean()
                        +((f-data.force[ids])/data.sf).square().mean())
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                optimizer.step()
        val = errors(data,va,*predict(model,data,va))
        if not np.isfinite(val["selection"]):
            raise ArithmeticError(f"Nonfinite score at epoch {epoch}")
        history.append(dict(epoch=epoch,**val))
        if val["selection"]<best:
            best,best_epoch = val["selection"],epoch
            torch.save(model.state_dict(),out/"best.pt")
        if epoch%20==0:
            print(epoch,val,flush=True)
    model.load_state_dict(torch.load(out/"best.pt",map_location=args.device,weights_only=True))
    del optimizer
    fixed, head = refit(model,data,args.model)
    results = {}
    for split, ids in data.ids.items():
        original = predict(model,data,ids)
        quadratic = tuple(v[ids] for v in fixed)
        results[split] = {k:errors(data,ids,*v) for k,v in (("original",original),("quadratic",quadratic))}
        if split=="test":
            np.savez_compressed(out/"predictions.npz",ids=te,original_energy=original[0],original_force=original[1],
                                quadratic_energy=quadratic[0],quadratic_force=quadratic[1])
    np.testing.assert_allclose(results["val"]["original"]["selection"],best,atol=1.e-7)
    save_json(out/"metrics.json",dict(model=args.model,seed=args.seed,epochs=EPOCHS,batch=BATCH,
              data_sha256=data.sha,backbone_epoch=best_epoch,checkpoint_sha256=file_sha(out/"best.pt"),
              batch_order_sha256=order_hash.hexdigest(),history=history,head=head,splits=results,device=args.device))
    if args.device.startswith("cuda"):
        torch.cuda.synchronize()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model",choices=("abb","painn"),required=True)
    p.add_argument("--seed",type=int,choices=(43,44,45),required=True)
    p.add_argument("--device",default="cpu")
    p.add_argument("--molecule",choices=("ethane","h2o2"),default="ethane")
    p.add_argument("--worker",action="store_true")
    args = p.parse_args()
    out = output_for(args.molecule)/args.model/f"seed{args.seed}"
    out.mkdir(parents=True,exist_ok=True)
    if args.worker:
        run(args,out)
        return
    if (out/"timing.json").is_file():
        raise FileExistsError(out/"timing.json")
    env = dict(os.environ,OMP_NUM_THREADS="1",OPENBLAS_NUM_THREADS="1",MKL_NUM_THREADS="1")
    with (out/"run.log").open("w") as log:
        start = perf_counter()
        subprocess.run([sys.executable,str(Path(__file__).resolve()),*sys.argv[1:],"--worker"],
                       env=env,stdout=log,stderr=subprocess.STDOUT,check=True)
    seconds = perf_counter()-start
    save_json(out/"timing.json",dict(wall_seconds=seconds,scope="Fresh process through training, train-only refit, validation selection and inference"))
    print(args.model,args.seed,round(seconds,2),flush=True)


if __name__=="__main__":
    main()
