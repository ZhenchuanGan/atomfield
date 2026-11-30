"""Measure optimizer steps on training molecules for capacity planning; no test labels."""
import argparse
import gc
import time

import numpy as np
import torch

from .data import OUT, MODELS
from .models import Batch, build
from .train import Data, atomic_json, choices


def measure(model_name,dataset,target):
    cfg=choices(dataset,target)
    d=Data(dataset,target)
    size=cfg["batch"]
    net=build(model_name,cfg["cutoff"],target,not d.md,8.).cuda().train()
    params=[p for p in net.parameters() if p.requires_grad]
    opt=torch.optim.AdamW(params,lr=cfg["lr"],weight_decay=0.)
    shadow=[p.detach().clone() for p in params]
    micro=size
    times=[]
    for ix in np.array_split(d.train[:8*size],8):
        while True:
            opt.zero_grad(set_to_none=True)
            torch.cuda.synchronize()
            start=time.perf_counter()
            success=False
            try:
                for off in range(0,size,micro):
                    j=ix[off:off+micro]
                    b=Batch(d.atoms(j),d.pos[j],"cuda",cfg["cutoff"],d.md)
                    y=net(b)*d.scale
                    loss=(y-torch.as_tensor(d.y[j],device="cuda")).square().mean()
                    if d.md:
                        force=-torch.autograd.grad(y.sum(),b.pos,create_graph=True)[0]
                        truth=torch.as_tensor(d.force[j].reshape(-1,3),device="cuda")
                        loss=.05*loss+.95*(force-truth).square().mean()
                    (loss*(len(j)/size)).backward()
                opt.step()
                with torch.no_grad():
                    torch._foreach_lerp_(shadow,params,.001)
                torch.cuda.synchronize()
                times.append(time.perf_counter()-start)
                success=True
            except torch.OutOfMemoryError:
                if micro==1:
                    raise
                micro=max(1,micro//2)
            if success:
                break
            opt.zero_grad(set_to_none=True)
            gc.collect()
            torch.cuda.empty_cache()
    return dict(model=model_name,dataset=dataset,target=target,batch=size,micro=micro,
                median_step_s=float(np.median(times[2:])),timings_s=times,
                peak_GiB=torch.cuda.max_memory_allocated()/2**30)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model",choices=MODELS)
    parser.add_argument("dataset")
    parser.add_argument("target",nargs="+")
    args=parser.parse_args()
    torch.set_num_threads(1)
    torch.manual_seed(1)
    torch.backends.cuda.matmul.allow_tf32=False
    path=OUT/"timing"
    path.mkdir(parents=True,exist_ok=True)
    for target in args.target:
        torch.cuda.reset_peak_memory_stats()
        row=measure(args.model,args.dataset,target)
        atomic_json(path/f"{args.model}_{args.dataset}_{target}.json",row)
        print(row,flush=True)
        gc.collect()
        torch.cuda.empty_cache()
