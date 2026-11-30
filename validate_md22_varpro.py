"""Check the profiled energy-and-force loss derivative against refitted finite differences."""
import argparse
import json
from pathlib import Path

import numpy as np
import torch

from extract_large_readout import radius_edges
from large_field_energy import build_large_field
from md22_varpro_fit import solve_readout


def check(model_factory=None, direction_group="all", steps=(1.e-3,3.e-4,1.e-4)):
    # Perturb the field in a direction containing both widths, mixing matrices,
    # embeddings and interaction strengths. Every perturbed state gets a fresh LS optimum.
    torch.manual_seed(43)
    if model_factory is None:
        model = build_large_field(2,"shared",readout="element").double()
        model.backend = "reference"
    else:
        model = model_factory(2).double()
    z = torch.tensor([0,1,1,0,1], dtype=torch.long)
    pos0 = torch.tensor([[0.,0.,0.],[1.28,0.,0.],[-.36,1.27,0.],[.26,.32,1.43],[1.43,1.25,.53]],dtype=torch.double)
    frames = pos0 + .195 * torch.randn(16,len(z),3,dtype=torch.double)
    d = frames.detach().clone().requires_grad_()
    i,j = torch.triu_indices(len(z),len(z),offset=1)
    r = (d[:,i]-d[:,j]).norm(dim=-1)
    targets = ((1+.4*(z[i]==z[j]))*(torch.cos(1.7*r)+.25*torch.exp(-r.square()))).sum(-1)
    e = targets.detach().numpy()
    e = e - e.mean()
    f = (-torch.autograd.grad(targets.sum(),d)[0]).numpy()
    se, sf = e.std(), np.mean(f**2)**.5
    indices = np.arange(len(frames))
    plans = [model.prepare_topology(z,radius_edges(p.numpy(),3.0,"cpu")) for p in frames]

    names, params = zip(*model.base.field.named_parameters())
    initial = [p.detach().clone() for p in params]
    groups = {"all": lambda name: True,
              "first_width": lambda name: name == "layers.0.log_tau",
              "second_width": lambda name: name == "layers.1.log_tau",
              "embedding_and_mixing": lambda name: not name.endswith("log_tau")}
    direction = [torch.randn_like(p) if groups[direction_group](name) else torch.zeros_like(p)
                 for name,p in zip(names,params)]
    norm = sum(v.square().sum() for v in direction).sqrt()
    direction = [v/norm for v in direction]
    def solve(delta):
        with torch.no_grad():
            for p, start, vec in zip(params, initial, direction):
                p.copy_(start+delta*vec)
        diagnostics = solve_readout(model,z,frames,plans,indices,e,f,se,sf,cache_pair_vjp=False,chunk_size=7)
        if diagnostics["rank"] != diagnostics["n_weights"] or diagnostics["stationarity"] > 5e-7:
            raise ArithmeticError(f"Ill-defined optimum for gradient check: {diagnostics}")
        return diagnostics

    base = solve(0.)
    loss_e, loss_f = [], []
    for k,p in enumerate(frames):
        coords=p.detach().requires_grad_()
        energy=model(z,coords,plans[k])
        force=-torch.autograd.grad(energy,coords,create_graph=True)[0]
        loss_e.append(((energy-e[k])/se)**2)
        loss_f.append(((force-torch.from_numpy(f[k]))/sf).square().mean())
    le,lf=torch.stack(loss_e).mean(),torch.stack(loss_f).mean()
    def directional(loss):
        gg=torch.autograd.grad(loss,params,retain_graph=True)
        return float(sum(torch.sum(gi*vi) for gi,vi in zip(gg,direction)))
    ge,gf=directional(le),directional(lf)
    np.testing.assert_allclose(float((le+lf).detach()),base["objective"],rtol=3e-8,atol=1e-10)
    checks=[]
    for step in steps:
        minus,plus=solve(-step), solve(step)
        finite=(plus["objective"]-minus["objective"])/(2*step)
        checks.append(dict(step=step, refitted_central_derivative=finite, absolute_error=abs(finite-ge-gf)))
    np.testing.assert_allclose(checks[-1]["refitted_central_derivative"],ge+gf,rtol=3e-4,atol=3e-6)
    if abs(gf) < 1.e-5:
        raise ArithmeticError("The test must exercise mixed force derivatives")
    return dict(precision="float64",frames=len(frames),weights=base["n_weights"],rank=base["rank"],
                stationarity=base["stationarity"],profiled_loss=base["objective"],energy_directional=ge,
                force_directional=gf,envelope_derivative=ge+gf,central_differences=checks)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out",type=Path,default=Path(__file__).resolve().parent/"results/md22_varpro/gradient_check.json")
    out=p.parse_args().out
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    result=check()
    out.parent.mkdir(parents=True,exist_ok=True)
    out.write_text(json.dumps(result,indent=2,allow_nan=False)+"\n")
    print(json.dumps(result,indent=2))
