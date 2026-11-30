"""Profile a quadratic readout during full-batch E/F optimization of a shared ABB field."""
import argparse
import gc
import json
import os
from pathlib import Path
import subprocess
import sys
from time import perf_counter

import numpy as np
import torch

from benchmark_ethane_3d import BATCH, Configurations, errors, make_model, output_for
from benchmark_large_training import file_sha, save_json
from benchmark_torsion_depth import state_digest
from probe_torsion_readout import extract
from summarize_ethane_3d import FieldEnergy


STEPS = 8
LR = {"warm":.0003,"initial":.003}


def frame_predictions(model, data, ids, *, gradient=False, batch=BATCH):
    energy, force = [],[]
    for i in range(0,len(ids),batch):
        subset = ids[i:i+batch]
        pos = data.pos[subset].detach().requires_grad_()
        e = model(pos,data.z,data.edges)
        f, = torch.autograd.grad(-e.sum(),pos,create_graph=gradient)
        if gradient:
            loss = (((e-data.energy[subset])/data.se).square().mean()
                    +((f-data.force[subset])/data.sf).square().mean())
            (loss*len(subset)/len(ids)).backward()
        energy.append(e.detach())
        force.append(f.detach())
    return tuple(torch.cat(v).cpu().numpy() for v in (energy,force))


class ProfiledReadout(FieldEnergy):
    def __init__(self, field, species):
        super().__init__(field,[0.]*(14*species),species)
        self.register_buffer("bias",torch.zeros((),dtype=torch.float64))

    def forward(self,pos,z,edges):
        return super().forward(pos,z,edges)+self.bias


class Profile:
    def __init__(self, data, ridge):
        self.data = data
        self.ids = data.ids["train"]
        e = data.energy[self.ids].cpu().numpy()
        force = data.force[self.ids].cpu().numpy()
        self.energy_mean = float(e.mean())
        self.force_scale = np.sqrt(3*len(data.z))*data.sf
        self.target = np.r_[(e-self.energy_mean)/data.se,force.ravel()/self.force_scale]
        self.ridge = ridge
        self.scale = None

    def install(self, model):
        x,force = extract(lambda p,v:model.field.probe_channels(p,self.data.z,v),
                          self.data,indices=self.ids,batch=2 if len(self.data.z)>4 else 8,
                          quadratic=True,subtract_anchor=False)
        center = x.mean(0)
        design = np.concatenate(((x-center)/self.data.se, force.reshape(-1,x.shape[1])/self.force_scale))
        if self.scale is None:
            self.scale = np.linalg.norm(design,axis=0)
            self.scale[self.scale==0] = 1.
            s0 = np.linalg.svd(design/self.scale,compute_uv=False)[0]
            self.penalty = self.ridge*s0**2
        scaled = design/self.scale
        u,s,vt = np.linalg.svd(scaled,full_matrices=False)
        keep = s>s[0]*1.e-12
        inverse = np.zeros_like(s)
        inverse[keep] = s[keep]/(s[keep]**2+self.penalty)
        coeff = vt.T@(inverse*(u.T@self.target))
        residual = scaled@coeff-self.target
        w = coeff/self.scale
        bias = self.energy_mean-center@w
        with torch.no_grad():
            model.coefficients.copy_(model.coefficients.new_tensor(w).view_as(model.coefficients))
            model.bias.fill_(float(bias))
        objective = (residual@residual + self.penalty*(coeff@coeff))/len(self.ids)
        stationarity = np.linalg.norm(scaled.T@residual+self.penalty*coeff,ord=np.inf)
        return dict(objective=float(objective),unpenalized=float((residual@residual)/len(self.ids)),
                    rank=int(keep.sum()),stationarity=float(stationarity),
                    ridge=self.ridge,fixed_penalty=float(self.penalty),max_abs_weight=float(np.max(abs(w))))


def run(args,out):
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.manual_seed(args.seed)
    data = Configurations(args.device,args.molecule)
    source = data.root/"abb"/f"seed{args.seed}"
    ref = json.loads((source/"metrics.json").read_text())
    assert ref["data_sha256"]==data.sha and ref["checkpoint_sha256"]==file_sha(source/"best.pt")
    field = make_model(data,"abb").double()
    if args.start=="warm":
        field.load_state_dict(torch.load(source/"best.pt",map_location="cpu",weights_only=True))
    model = ProfiledReadout(field,len(data.species)).to(args.device)
    field.head.requires_grad_(False)
    params = [p for p in field.parameters() if p.requires_grad]
    optimizer = torch.optim.Adam(params,lr=LR[args.start])
    profiler = Profile(data,ref["head"]["selected"]["ridge"])
    tr,va,te = (data.ids[k] for k in ("train","val","test"))
    init_state = state_digest(field)
    best,history = float("inf"),[]
    for step in range(STEPS+1):
        if step:
            optimizer.step()
        field.requires_grad_(False)
        inner = profiler.install(model)
        val = errors(data,va,*frame_predictions(model,data,va))
        if step==0 and args.start=="warm":
            baseline = ref["splits"]["val"]["quadratic"]
            for key in ("energy_mae_eV","force_mae_eV_A"):
                np.testing.assert_allclose(val[key],baseline[key],atol=2.e-6,rtol=1.e-5)
        digest = state_digest(field)
        if val["selection"]<best:
            best,best_step = val["selection"],step
            torch.save(model.state_dict(),out/"best.pt")
        if step == 0:
            torch.save(model.state_dict(),out/"step0.pt")
        optimizer.zero_grad(set_to_none=True)
        for p in params:
            p.requires_grad_(step<STEPS)
        e,f = frame_predictions(model,data,tr,gradient=step<STEPS,batch=4 if len(data.z)>4 else BATCH)
        train = errors(data,tr,e,f)
        outer_loss = float(np.mean(((e-data.energy[tr].cpu().numpy())/data.se)**2)
                           +np.mean(((f-data.force[tr].cpu().numpy())/data.sf)**2))
        np.testing.assert_allclose(outer_loss,inner["unpenalized"],rtol=1.e-5,atol=1.e-7)
        grad = float(torch.stack([p.grad.norm() for p in params]).norm()) if step<STEPS else None
        if not np.isfinite(val["selection"]) or (grad is not None and not np.isfinite(grad)):
            raise ArithmeticError(f"Nonfinite variable projection iterate {step}")
        history.append(dict(step=step,field_sha256=digest,inner=inner,train=train,val=val,gradient_norm=grad))
        save_json(out/"history.json",history)
        print(step,"train",train["force_mae_eV_A"],"val",val["force_mae_eV_A"],"score",val["selection"],flush=True)
    model.requires_grad_(False)
    results, predictions = {},dict(ids=te)
    for label in ("step0","best"):
        model.load_state_dict(torch.load(out/f"{label}.pt",map_location=args.device,weights_only=True))
        results[label] = {}
        for split,ids in data.ids.items():
            e,f = frame_predictions(model,data,ids)
            results[label][split] = errors(data,ids,e,f)
            if split=="test":
                predictions[label+"_energy"] = e
                predictions[label+"_force"] = f
    np.savez_compressed(out/"test_predictions.npz",**predictions)
    save_json(out/"metrics.json",dict(molecule=args.molecule,start=args.start,seed=args.seed,data_sha256=data.sha,
              outer_updates=STEPS,train_n=len(tr),val_n=len(va),test_n=len(te),best_step=best_step,
              lr=LR[args.start],initial_field_sha256=init_state,source_sha256=ref["checkpoint_sha256"],
              best_sha256=file_sha(out/"best.pt"),step0_sha256=file_sha(out/"step0.pt"),splits=results))
    if args.device.startswith("cuda"):
        torch.cuda.synchronize()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--molecule",choices=("ethane","h2o2"),required=True)
    p.add_argument("--start",choices=LR,required=True)
    p.add_argument("--seed",type=int,choices=(43,44,45),required=True)
    p.add_argument("--device",default="cuda:0")
    p.add_argument("--worker",action="store_true")
    args = p.parse_args()
    out = output_for(args.molecule)/"varpro"/args.start/f"seed{args.seed}"
    out.mkdir(parents=True,exist_ok=True)
    if args.worker:
        run(args,out)
        gc.collect()
        if args.device.startswith("cuda"):
            torch.cuda.synchronize(args.device)
            with torch.cuda.device(args.device):
                torch.cuda.empty_cache()
        return
    if (out/"timing.json").is_file():
        raise FileExistsError(out/"timing.json")
    env = dict(os.environ,OMP_NUM_THREADS="1",OPENBLAS_NUM_THREADS="1",MKL_NUM_THREADS="1")
    with (out/"run.log").open("w") as log:
        start = perf_counter()
        subprocess.run([sys.executable,str(Path(__file__).resolve()),*sys.argv[1:],"--worker"],
                       stdout=log,stderr=subprocess.STDOUT,env=env,check=True)
    seconds = perf_counter()-start
    save_json(out/"timing.json",dict(wall_seconds=seconds,scope="Eight outer updates, nine full-train head solves and both checkpoint replays"))
    print(args.molecule,args.start,args.seed,round(seconds,2),flush=True)


if __name__=="__main__":
    main()
