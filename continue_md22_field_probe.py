"""Matched warm-start variable projection with and without the field probe."""
import argparse
import json
import os
from time import perf_counter

import numpy as np
from scipy.linalg import svd
import torch

from benchmark_large_training import file_sha, save_json
from benchmark_md22_field_probe import MODELS, OUT, WIDTH, mode_bases, mode_rmse, molecular_features
from benchmark_md22_varpro import OUT as CHECKPOINTS, Panel
from export_large_quadratic import load_model
from fit_large_quadratic import train_matrix
from fit_large_readout import scores
from md22_varpro_fit import _fixed_field, coordinate_columns

STEPS = 2
LR = .0003


def predict(model, d, plans, center, probe, weights, intercept, ids, *, gradient=False):
    energies, forces = [], []
    for i in ids:
        p = d.pos[i].detach().requires_grad_()
        energy = molecular_features(model,d,p,plans[i],center,probe)@weights+intercept
        force = -torch.autograd.grad(energy,p,create_graph=gradient)[0]
        if gradient:
            loss = ((energy-d.e_gpu[i])/d.se).square()+((force-d.f_gpu[i])/d.sf).square().mean()
            (loss/len(ids)).backward()
        energies.append(energy.detach())
        forces.append(force.detach())
    pe = torch.stack(energies).cpu().numpy()
    pf = torch.stack(forces).cpu().numpy()
    return scores(pe,pf,d.e[ids],d.force[ids],d.se,d.sf), pe, pf


def fit(model, d, plans, center, probe, ridge, normalization):
    ids = d.splits["train"]
    values, forces = [], []
    with _fixed_field(model, True):
        for i in ids:
            p = d.pos[i].detach().requires_grad_()
            row = molecular_features(model,d,p,plans[i],center,probe)
            forces.append(coordinate_columns(row,p,7).cpu().numpy())
            values.append(row.detach().cpu().numpy())
    values, forces = np.stack(values), np.stack(forces)
    matrix,y = train_matrix(values,forces,d.e[ids],d.force[ids],d.se,d.sf)
    if normalization is None:
        scale = np.linalg.norm(matrix,axis=0)
    else:
        scale, penalty = normalization
    u,s,vt = svd(matrix/scale,full_matrices=False)
    if normalization is None:
        penalty = ridge*s[0]**2
    weights = (vt.T @ ((u.T@y)*s/(s*s+penalty)))/scale
    intercept = float((d.e[ids]-values@weights).mean())
    if not np.isfinite(weights).all():
        raise FloatingPointError("Nonfinite profiled readout weights")
    return torch.as_tensor(weights,device=d.device), intercept, (scale,penalty)


def run(panel, seed, device):
    d = Panel(panel,device)
    base = CHECKPOINTS/panel/f"seed{seed}"/"best.pt"
    frozen = OUT/panel/f"seed{seed}"/"metrics.json"
    frozen_metrics = json.loads(frozen.read_text())
    assert frozen_metrics["checkpoint_sha256"] == file_sha(base)
    assert frozen_metrics["data_sha256"] == file_sha(d.path)
    assert frozen_metrics["width_A"] == WIDTH
    ck = torch.load(base,map_location=device,weights_only=True)
    center = torch.as_tensor(frozen_metrics["train_center"],dtype=torch.float64,device=device)
    splits = d.splits
    bases = mode_bases(d)
    for name in MODELS:
        output = OUT/"joint"/panel/f"seed{seed}"/name
        output.mkdir(parents=True,exist_ok=True)
        if (output/"metrics.json").is_file():
            continue
        probe = name == "center_probe"
        ridge = frozen_metrics["heads"][name]["ridge"]
        model = load_model(ck,device)
        field = model.base.field
        plans = d.topology(model)
        optimizer = torch.optim.Adam(field.parameters(), lr=LR)
        history = []
        normalization = None
        best_score = float("inf")
        torch.cuda.synchronize(device)
        start = perf_counter()
        for step in range(STEPS+1):
            field.requires_grad_(False)
            weights,intercept,normalization = fit(model,d,plans,center,probe,ridge,normalization)
            val,_,_ = predict(model,d,plans,center,probe,weights,intercept,splits["val"])
            if step == 0:
                np.testing.assert_allclose(val["force_mae_eV_A"],frozen_metrics["heads"][name]["val"]["force_mae_eV_A"],
                                           atol=.001,rtol=.003)
            if val["selection_score"] < best_score:
                best_score = val["selection_score"]
                best_step = step
                torch.save(dict(**{**ck, "state_dict": model.state_dict()}, readout_weights=weights.cpu(),
                                readout_intercept=intercept, train_center=center.cpu(), probe_width_A=WIDTH if probe else None),
                           output/"best.pt")
            record = dict(step=step,val=val)
            if step < STEPS:
                optimizer.zero_grad(set_to_none=True)
                field.requires_grad_(True)
                train,_,_ = predict(model,d,plans,center,probe,weights,intercept,splits["train"],gradient=True)
                grad = torch.stack([p.grad.detach().double().norm() for p in field.parameters()]).norm().item()
                if not np.isfinite(grad):
                    raise FloatingPointError("Nonfinite field gradient")
                optimizer.step()
                record.update(train=train, gradient_norm=grad)
            history.append(record)
            save_json(output/"history.json",history)
            print(panel,seed,name,step,"val force",val["force_mae_eV_A"],flush=True)
        selected = torch.load(output/"best.pt",map_location=device,weights_only=True)
        model.load_state_dict(selected["state_dict"])
        model.requires_grad_(False)
        test,energy,force = predict(model,d,plans,center,probe,selected["readout_weights"],
                                    selected["readout_intercept"],splits["test"])
        test["projected_force_rmse_eV_A"] = mode_rmse(force,d,bases)
        np.savez_compressed(output/"test_predictions.npz",frame_idx=d.ids[splits["test"]],
                            energy_eV=energy+d.reference,force_eV_A=force)
        torch.cuda.synchronize(device)
        save_json(output/"metrics.json",dict(panel=panel,seed=seed,model=name,ridge=ridge,
                  data_sha256=file_sha(d.path),source_checkpoint_sha256=file_sha(base),
                  checkpoint_sha256=file_sha(output/"best.pt"),steps=STEPS,lr=LR,best_step=best_step,
                  test=test,training_wall_seconds=perf_counter()-start,device=device))
        print(panel,seed,name,"test force",test["force_mae_eV_A"],flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--panel",choices=("ala3_256","buckyball_256"),required=True)
    parser.add_argument("--seed",type=int,nargs="+",choices=(43,44,45),default=(43,44,45))
    parser.add_argument("--device",default="cuda:0")
    args = parser.parse_args()
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG",":4096:8")
    torch.set_num_threads(1)
    torch.cuda.set_device(args.device)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.use_deterministic_algorithms(True)
    for seed in args.seed:
        run(args.panel,seed,args.device)


if __name__ == "__main__":
    main()
