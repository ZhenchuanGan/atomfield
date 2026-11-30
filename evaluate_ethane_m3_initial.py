"""Reconstruct the selected fits' frozen, same-seed step-zero controls."""
import argparse
import json
import numpy as np
import torch

from benchmark_ethane_m3 import (BUDGETS, MODELS, OUT, SEEDS, STAGES, Inner, Potential,
                                 Stage, cartesian_metrics, design_features, evaluate, folder, model_for)
from summarize_ethane_m3 import write_csv


def main(device):
    torch.set_num_threads(1)
    rows=[]
    for stage in STAGES:
        for budget in BUDGETS:
            d=Stage(stage,budget,device)
            for kind in MODELS:
                for seed in SEEDS:
                    m=json.loads((folder(kind,stage,budget,seed)/"metrics.json").read_text())
                    assert m["data_sha256"]==d.sha
                    torch.manual_seed(seed)
                    model=Potential(model_for(kind),d.z).to(device=device,dtype=torch.float64).requires_grad_(False)
                    x,f=design_features(model,d,d.train)
                    inner=Inner(d,x,f)
                    inner.decompose(x,f)
                    model.w.copy_(torch.as_tensor(inner.weights(m["ridge"]),device=device))
                    model.center.copy_(torch.as_tensor(inner.center,device=device))
                    val=cartesian_metrics(d,d.val,*evaluate(model,d,d.val))
                    np.testing.assert_allclose(val["selection"],m["history"][0]["selection"],rtol=1.e-6,atol=1.e-8)
                    test=cartesian_metrics(d,d.test,*evaluate(model,d,d.test))
                    rows.append(dict(stage=stage,budget=budget,model=kind,seed=seed,step=m["best_step"],
                                     initial_force=test["force"],selected_force=m["test"]["force"],
                                     initial_torque=test["torque"],selected_torque=m["test"]["torque"]))
    write_csv(OUT/"initial_paired.csv",rows)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--device",default="cuda:0")
    main(p.parse_args().device)
