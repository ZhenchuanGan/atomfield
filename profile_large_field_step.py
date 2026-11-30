"""Measure one conservative force-training step on the first real frame of a split."""
import argparse
import json
import statistics
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

from large_field_energy import build_large_field


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device",default="cuda:0")
    parser.add_argument("--dataset",choices=("aspirin","ala3","stachyose","nanotube"),required=True)
    parser.add_argument("--width",choices=("shared","distinct"),required=True)
    parser.add_argument("--host-topology",action="store_true")
    parser.add_argument("--steps",type=int,default=3)
    args=parser.parse_args()
    torch.set_num_threads(1)
    torch.cuda.set_device(args.device)
    torch.backends.cuda.matmul.allow_tf32=False
    torch.manual_seed(43)
    with np.load(Path('data/large_benchmark')/(args.dataset+'.npz')) as d:
        species,types=np.unique(d["z"],return_inverse=True)
        frame_id=int(d["frame_idx"][0])
        coords=torch.tensor(d["pos"][0],device=args.device,dtype=torch.float32)
        f_target=torch.tensor(d["force"][0],device=args.device,dtype=torch.float32)
    z=torch.tensor(types,device=args.device)
    delta=coords[:,None]-coords[None]
    neighbors=delta.square().sum(-1)<9.
    neighbors.fill_diagonal_(False)
    model=build_large_field(len(species),args.width).to(args.device)
    if args.host_topology:model.plan_device="cpu"
    plan=model.prepare_topology(z,neighbors.nonzero().T)
    def step():
        model.zero_grad(set_to_none=True)
        pos=coords.detach().requires_grad_()
        en=model(z,pos,plan)
        force=-torch.autograd.grad(en,pos,create_graph=True)[0]
        (en.square()+(force-f_target).square().mean()).backward()
    step()
    torch.cuda.synchronize()
    times=[]
    for _ in range(args.steps):
        start=perf_counter()
        step()
        torch.cuda.synchronize()
        times.append(perf_counter()-start)
    result=dict(dataset=args.dataset,width=args.width,atoms=len(z),frame_idx=frame_id,
                cuda_device=args.device,host_topology=args.host_topology,
                step_seconds=times,median_seconds=statistics.median(times),
                pairs=int(sum(int(a)**2 for a in np.diff(plan['offsets']))),
                peak_MiB=torch.cuda.max_memory_allocated()/2**20)
    path=Path("results/large_benchmark")/args.dataset/("probe_"+args.width+"_"+args.device.replace(":","")+".json")
    path.write_text(json.dumps(result,indent=2)+"\n")
    print(result)
