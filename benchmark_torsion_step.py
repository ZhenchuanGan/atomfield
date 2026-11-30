"""Same-device cost of energy, Cartesian forces and joint loss backward on eight scan angles."""
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
from torsion_train import MODES, Scan, predictions
from atom_field import AtomFieldPotential


def main():
    dev="cuda:0"
    torch.set_num_threads(1)
    scan=Scan("data/torsion_scan.npz",dev)
    ids=scan.indices("train")[::5][:8]
    times={}
    for mode in MODES:
        torch.manual_seed(43)
        model=AtomFieldPotential(2).double().to(dev)
        def step():
            model.zero_grad(set_to_none=True)
            e,f,t=predictions(model,scan,ids,mode,12,True)
            loss=(((e-scan.energy[ids])/scan.E_scale).square().mean()+
                  ((f-scan.force[ids])/scan.F_scale).square().mean()+
                  ((t-scan.torque[ids])/scan.T_scale).square().mean())
            loss.backward()
        for _ in range(5):step()
        trials=[]
        for _ in range(5):
            torch.cuda.synchronize()
            start=perf_counter()
            for _ in range(10):step()
            torch.cuda.synchronize()
            trials.append((perf_counter()-start)*100)
        times[mode]=float(np.median(trials))
    result=dict(device=torch.cuda.get_device_name(0),dtype="float64",batch=len(ids),order=12,
                includes="anchored E, force and torque loss, and parameter backward; no Adam or I/O",
                median_ms_per_batch=times)
    Path("results/torsion/runtime.json").write_text(json.dumps(result,indent=2)+"\n")
    print(result)


if __name__=="__main__":
    main()
