"""Frozen AtomField ablation with one Gaussian average minus the center value."""
import argparse
import os
from pathlib import Path
from time import perf_counter

import numpy as np
from scipy.linalg import svd
import torch

from benchmark_large_training import file_sha, save_json
from benchmark_md22_varpro import OUT as CHECKPOINTS, Panel
from diagnose_force_by_geometry import directions, orthogonal_columns
from diagnose_md22_readout_ridge import RIDGES
from export_large_quadratic import load_model
from fit_large_quadratic import train_matrix
from fit_large_readout import scores
from md22_varpro_fit import _fixed_field, coordinate_columns, pool_quadratic_channels
from summarize_md22_painn import SYSTEMS

OUT = Path(__file__).resolve().parent / "results/md22_field_probe"
WIDTH = .5
MODELS = ("center", "center_probe")


def molecular_features(model, d, pos, plan, center, with_probe, *, width=WIDTH):
    if with_probe:
        h, average = model.atomic_channels(d.z, pos, plan, probe_variance=width**2)
    else:
        h = model.atomic_channels(d.z, pos, plan)
    row = pool_quadratic_channels(h.double()-center[d.z], d.z, model.quadratic_pairs, len(d.elements))
    if with_probe:
        difference = average.double()-h.double()
        pooled = difference.new_zeros((len(d.elements), 4)).index_add(0, d.z, difference)
        row = torch.cat((row, pooled.flatten()))
    return row


def fit_head(d, values, forces, count):
    train, val = d.splits["train"], d.splits["val"]
    values, forces = values[:, :count], forces[..., :count]
    x, y = train_matrix(values[train], forces[train], d.e[train], d.force[train], d.se, d.sf)
    scale = np.linalg.norm(x, axis=0)
    u, s, vt = svd(x/scale, full_matrices=False)
    rhs = u.T @ y
    candidates = []
    for ridge in RIDGES:
        inverse = s/(s*s + ridge*s[0]**2)
        coefficients = (vt.T @ (inverse*rhs))/scale
        intercept = float((d.e[train]-values[train]@coefficients).mean())
        pe = values[val]@coefficients + intercept
        pf = forces[val]@coefficients
        metric = scores(pe, pf, d.e[val], d.force[val], d.se, d.sf)
        candidates.append((metric, ridge, coefficients, intercept))
    metric, ridge, coefficients, intercept = min(candidates, key=lambda c:c[0]["selection_score"])
    return dict(val=metric, ridge=ridge, condition=float(s[0]/s[-1]), count=count,
                intercept=intercept, weights=coefficients.tolist())


def refit(d, values, forces, count):
    head = fit_head(d, values, forces, count)
    test = d.splits["test"]
    weights = np.asarray(head["weights"])
    energy = values[test, :count]@weights + head["intercept"]
    force = forces[test, ..., :count]@weights
    head["test"] = scores(energy,force,d.e[test],d.force[test],d.se,d.sf)
    return head, energy, force


def mode_bases(d):
    elements = d.elements[d.z.cpu().numpy()]
    cutoff = np.where((elements[:,None]==1) | (elements[None,:]==1), 1.3, 1.75)
    delta = d.xyz[:, :, None]-d.xyz[:, None, :]
    distances = np.linalg.norm(delta, axis=-1)
    graphs = (distances > 0.) & (distances < cutoff)
    assert np.all(graphs == graphs[0])
    graph = graphs[0]
    bonds = np.argwhere(np.triu(graph, k=1))
    angles = np.array([(i,j,k) for j, row in enumerate(graph)
                       for l, i in enumerate(np.flatnonzero(row)) for k in np.flatnonzero(row)[l+1:]])
    bases = []
    for i in d.splits["test"]:
        grad_length, grad_angle, _, _ = directions(d.xyz[i], bonds, angles)
        stretch = orthogonal_columns(grad_length)
        bend = orthogonal_columns(grad_angle, stretch, rank_tol=.03)
        bases.append((stretch,bend))
    return bases


def mode_rmse(force, d, bases):
    error = force-d.force[d.splits["test"]]
    values = np.array([[np.sum((row.ravel()@basis)**2) for basis in basis_pair]
                       for row,basis_pair in zip(error, bases)])
    return dict(zip(("stretch", "bend"), np.sqrt(values.mean(0)/error[0].size).tolist()))


def time_heads(model,d,plans,center,heads,predictions,*,probe_widths=None):
    # Host-to-host E/F, with topology and model resident. Interleave the two heads.
    if probe_widths is None:
        probe_widths = {"center": None, "center_probe": WIDTH}
    names = tuple(probe_widths)
    coeff = {name:d.pos.new_tensor(heads[name]["weights"],dtype=torch.float64) for name in names}
    test = d.splits["test"]
    visited = np.linspace(0,len(test)-1,12,dtype=int)
    def predict(j,name):
        i = test[j]
        pos = torch.as_tensor(d.xyz[i],dtype=d.pos.dtype,device=d.device).requires_grad_()
        width = probe_widths[name]
        row = molecular_features(model,d,pos,plans[i],center,width is not None, width=width)
        energy = row@coeff[name]+heads[name]["intercept"]
        force = -torch.autograd.grad(energy,pos)[0]
        return energy.detach().item(), force.detach().cpu().numpy()
    for j in visited[:3]:
        for name in names:
            energy,force = predict(j,name)
            np.testing.assert_allclose(energy,predictions[name][0][j],atol=.003,rtol=.001)
            np.testing.assert_allclose(force,predictions[name][1][j],atol=.005,rtol=.002)
    times = {name: [] for name in names}
    torch.cuda.synchronize(d.device)
    for trial,j in enumerate(np.tile(visited, 3)):
        for name in (names if trial%2==0 else names[::-1]):
            start = perf_counter()
            predict(j,name)
            torch.cuda.synchronize(d.device)
            times[name].append(1000*(perf_counter()-start))
    return {name:dict(n=len(times[name]),p50_ms=float(np.median(times[name])),
                      p90_ms=float(np.quantile(times[name],.9))) for name in names}


def run(panel,seed,device):
    d = Panel(panel,device)
    folder = OUT/panel/f"seed{seed}"
    folder.mkdir(parents=True,exist_ok=True)
    source = CHECKPOINTS/panel/f"seed{seed}"
    path = source/"best.pt"
    model = load_model(torch.load(path,map_location=device,weights_only=True),device)
    plans = d.topology(model)
    train = d.splits["train"]
    center = torch.zeros((len(d.elements),4),device=device,dtype=torch.float64)
    with torch.no_grad():
        for i in train:
            center.index_add_(0,d.z,model.atomic_channels(d.z,d.pos[i],plans[i]).double())
        center /= len(train)*torch.bincount(d.z)[:,None]
        i = int(train[0])
        ordinary = model.atomic_channels(d.z,d.pos[i],plans[i])
        h,zero_probe = model.atomic_channels(d.z,d.pos[i],plans[i],probe_variance=0.)
        torch.testing.assert_close(h,ordinary,rtol=1e-5,atol=2e-7)
        torch.testing.assert_close(zero_probe,ordinary,rtol=1e-5,atol=2e-7)
    values,forces = [],[]
    with _fixed_field(model, True):
        for pos,plan in zip(d.pos,plans):
            p = pos.detach().requires_grad_()
            row = molecular_features(model,d,p,plan,center,True)
            jacobian = coordinate_columns(row,p,7)
            values.append(row.detach().cpu().numpy())
            forces.append(jacobian.cpu().numpy())
    values,forces = np.stack(values),np.stack(forces)
    n = 14*len(d.elements)
    heads,predictions = {},{}
    bases = mode_bases(d) if panel in ("ala3_256", "buckyball_256") else None
    for name,count in zip(MODELS,(n,values.shape[1])):
        head,energy,force = refit(d,values,forces,count)
        if bases is not None:
            head["test"]["projected_force_rmse_eV_A"] = mode_rmse(force,d,bases)
        heads[name] = head
        predictions[name] = (energy,force)
    timings = time_heads(model,d,plans,center,heads,predictions)
    test = d.splits["test"]
    with np.load(source/"test_predictions.npz") as archived:
        np.testing.assert_array_equal(archived["frame_idx"],d.ids[test])
        original = scores(archived["energy_eV"]-d.reference,archived["force_eV_A"],
                          d.e[test],d.force[test],d.se,d.sf)
        if bases is not None:
            original["projected_force_rmse_eV_A"] = mode_rmse(archived["force_eV_A"],d,bases)
    np.savez_compressed(folder/"test_predictions.npz",frame_idx=d.ids[test],reference_eV=d.reference,
       **{name+"_"+key:value for name, pair in predictions.items()
          for key,value in zip(("centered_energy_eV","force_eV_A"),pair)})
    save_json(folder/"metrics.json",dict(panel=panel,seed=seed,device=device,width_A=WIDTH,
          checkpoint_sha256=file_sha(path),data_sha256=file_sha(d.path),train_center=center.cpu().tolist(),
          original=original,heads=heads,timing=timings))
    print(panel,seed,original["force_mae_eV_A"],*[heads[m]["test"]["force_mae_eV_A"] for m in MODELS],flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--panel",choices=SYSTEMS,required=True)
    parser.add_argument("--seed",type=int,nargs="+",choices=(43,44,45),default=(43,44,45))
    parser.add_argument("--device",default="cuda:0")
    args = parser.parse_args()
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    torch.set_num_threads(1)
    torch.cuda.set_device(args.device)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.use_deterministic_algorithms(True)
    for seed in args.seed:
        run(args.panel,seed,args.device)


if __name__ == "__main__":
    main()
