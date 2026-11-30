"""Fit scalar energy readouts on frozen ABB fields using centered Gaussian averages."""
import csv
import json
from contextlib import nullcontext

import numpy as np
import torch

from benchmark_large_training import file_sha, save_json
from benchmark_torsion_depth import OUT as DEPTH, Surface, evaluate, pooled_metrics
from torsion_depth_field import ProjectedField


OUT = DEPTH/"field_readout"
SIGMA = (0., .2, .35, .5, .7, .9, 1.1)
MULTI = (0, 2, 4, 6)
RIDGE = (0., 1.e-8, 1.e-6, 1.e-4, 1.e-2, .1)


def extract(channels, surface, batch=8, *, quadratic=False, subtract_anchor=True, indices=None):
    values, forces = [], []
    element = torch.nn.functional.one_hot(surface.z, 2).double()
    probe_variance = surface.pos.new_tensor((0.,) if quadratic else SIGMA).square()
    eye = torch.eye(28 if quadratic else 2*len(SIGMA)*4,dtype=torch.float64,device=surface.pos.device)
    p,q = torch.triu_indices(4,4,device=surface.pos.device)
    indices = np.arange(len(surface.pos)) if indices is None else np.asarray(indices)
    for start in range(0,len(indices),batch):
        pos = surface.pos[indices[start:start+batch]].detach().requires_grad_()
        h = channels(pos,probe_variance)
        if quadratic:
            h = torch.cat((h,h[...,p]*h[...,q]),dim=-1)
        molecular = torch.einsum("bnsc,ne->bsec",h,element).flatten(1)
        total = molecular.sum(0)
        columns = []
        for left in range(0,len(eye),4):
            grad, = torch.autograd.grad(total,pos,grad_outputs=eye[left:left+4],
                                        is_grads_batched=True,retain_graph=left+4<len(eye))
            columns.append(-grad.movedim(0,-1).detach().cpu().numpy())
        values.append(molecular.detach().cpu().numpy())
        forces.append(np.concatenate(columns,axis=-1))
    energy = np.concatenate(values)
    if subtract_anchor:
        anchor = int(np.flatnonzero(indices==surface.anchor)[0])
        energy = energy-energy[anchor]
    return energy,np.concatenate(forces)


def fit(x, y, ridge):
    scale = np.linalg.norm(x,axis=0)
    scale[scale==0] = 1.
    u, s, vt = np.linalg.svd(x/scale,full_matrices=False)
    keep = s > 1.e-12*s[0]
    inverse = np.zeros_like(s)
    inverse[keep] = s[keep]/(s[keep]**2+ridge*s[0]**2)
    w = (vt.T@(inverse*(u.T@y)))/scale
    return w,dict(rank=int(keep.sum()),condition=float(s[0]/s[keep][-1]),
                  train_scaled_mse=float(np.mean((x@w-y)**2)))


def cell(graph, seed, surface, *, quadratic=False, painn=False, painn_depth=2, force_inclusive=False):
    source = surface.root/graph/(f"painn{painn_depth}" if painn else "partial3")/f"seed{seed}"
    metadata = json.loads((source/"metrics.json").read_text())
    digest = file_sha(source/"best.pt")
    assert digest==metadata["checkpoint_sha256"] and surface.sha==metadata["data_sha256"]
    if painn:
        stem = "painn_quadratic_" if painn_depth==2 else f"painn{painn_depth}_quadratic_"
    else:
        stem = "quadratic_" if quadratic else ""
    if force_inclusive:
        stem = "force_inclusive_"+stem
    folder = surface.root/"field_readout"/graph/f"seed{seed}"
    metrics_path = folder/f"{stem}metrics.json"
    predictions_path = folder/f"{stem}predictions.npz"
    if surface.molecule=="ethane" and metrics_path.is_file() and predictions_path.is_file():
        previous = json.loads(metrics_path.read_text())
        if previous["source_sha256"]==digest and previous["data_sha256"]==surface.sha:
            print(graph,seed,stem,"already fitted to this checkpoint",flush=True)
            return
    if painn:
        from painn_torsion import BondPaiNN
        model = BondPaiNN(surface.species,depth=painn_depth).double()
        def channels(pos, _):
            return model.atomic_channels(pos,surface.z,surface.edges).unsqueeze(-2)
    else:
        model = ProjectedField(3,False,surface.neighbors,share_after_first=True,
                               basis_neighbors=surface.basis_neighbors).double()
        def channels(pos, variance):
            return model.probe_channels(pos,surface.z,variance)
    model.load_state_dict(torch.load(source/"best.pt",weights_only=True,map_location="cpu"))
    model.to(surface.pos.device)
    model.eval().requires_grad_(False)
    basis_batch = 2 if surface.molecule=="ethane" and graph=="radius" and not painn else 8
    bases, fb = extract(channels,surface,batch=basis_batch,quadratic=quadratic)
    tangent = surface.tangent.cpu().numpy()
    tb = np.einsum("nijc,nij->nc",fb,tangent)
    stretch_basis = fb[:,surface.stretch_start:,0,:].sum(1)
    energy, force, torque = (getattr(surface,key).cpu().numpy() for key in ("energy","force","torque"))
    stretch = force[:,surface.stretch_start:,0].sum(1)
    train, val, test = (surface.ids[key] for key in ("train","val","test"))
    if painn:
        original = evaluate(model,surface,test,metadata["batch"])
        with np.load(source/"test_predictions.npz") as old:
            np.testing.assert_array_equal(test,old["ids"])
            for replayed,key in zip(original,("energy","force","torque")):
                np.testing.assert_allclose(replayed,old[key],atol=1.e-8,rtol=1.e-7)
    stretch_scale = float(np.sqrt(np.mean(stretch[train]**2)))
    matrix = np.concatenate((bases[train]/surface.E_scale,
                             fb[train].reshape(-1,bases.shape[1])/(np.sqrt(3*len(surface.z))*surface.F_scale),
                             tb[train]/surface.T_scale))
    target = np.r_[energy[train]/surface.E_scale,force[train].ravel()/(np.sqrt(3*len(surface.z))*surface.F_scale),
                   torque[train]/surface.T_scale]
    folder.mkdir(parents=True,exist_ok=True)
    center = np.arange(8)

    def trial(probes, ridge):
        columns = np.concatenate([np.arange(8*i,8*(i+1)) for i in probes])
        coeff, diagnostics = fit(matrix[:,columns],target,ridge)
        weights = np.zeros(bases.shape[1])
        weights[columns] = coeff
        return weights,dict(sigmas_A=[SIGMA[i] for i in probes],ridge=ridge,**diagnostics)

    def validation(weights):
        score = (np.mean(np.abs((bases@weights-energy)[val]))/surface.E_scale
                 +np.mean(np.abs((tb@weights-torque)[val]))/surface.T_scale
                 +np.mean(np.abs((stretch_basis@weights-stretch)[val]))/stretch_scale)
        if force_inclusive:
            score += np.mean(np.abs((fb@weights-force)[val]))/surface.F_scale
        return float(score)

    summaries = {"candidates":{},"selected":{}}
    predictions = {"ids":test}
    if quadratic:
        trials = {"quadratic":[]}
        for ridge in RIDGE:
            w,meta = fit(matrix,target,ridge)
            trials["quadratic"].append((w,dict(sigmas_A=[0.],ridge=ridge,**meta)))
        fits = {}
    else:
        initial = np.zeros(bases.shape[1])
        initial[center] = model.head.detach().cpu().numpy().ravel()
        with np.load(source/"test_predictions.npz") as old:
            np.testing.assert_array_equal(test,old["ids"])
            for got,key in ((bases@initial,"energy"),(fb@initial,"force"),(tb@initial,"torque")):
                np.testing.assert_allclose(got[test],old[key],atol=1.e-8,rtol=1.e-7)
        trials = {"center": [trial((0,),0.)],
                  "single": [trial((i,),0.) for i in range(1,len(SIGMA))],
                  "multi": [trial(MULTI,r) for r in RIDGE]}
        fits = {"original": (initial,dict(sigmas_A=[0.]))}
    for name,candidates in trials.items():
        for w,meta in candidates:
            meta["val_score"] = validation(w)
        fits[name] = min(candidates,key=lambda candidate:candidate[1]["val_score"])
        summaries["candidates"][name] = [meta for _,meta in candidates]
    for name,(w,meta) in fits.items():
        outputs = bases@w,fb@w,tb@w
        by_split = {}
        for role,ids in surface.ids.items():
            by_split[role] = pooled_metrics(surface,ids,[v[ids] for v in outputs])
            delta = (stretch_basis@w-stretch)[ids]
            by_split[role]["stretch_mae_eV_A"] = float(np.abs(delta).mean())
            for length in np.unique(surface.length[ids]):
                part = surface.length[ids]==length
                by_split[role][str(length)]["stretch_mae_eV_A"] = float(np.abs(delta[part]).mean())
        summaries["selected"][name] = dict(meta,weights=w.tolist(),splits=by_split)
        for key,v in zip(("energy","force","torque"),outputs):
            predictions[f"{name}_{key}"] = v[test]
    np.savez_compressed(predictions_path,**predictions)
    save_json(metrics_path,dict(graph=graph,seed=seed,source_sha256=digest,data_sha256=surface.sha,
                                force_inclusive_validation=force_inclusive,**summaries))
    for name in fits:
        record = summaries["selected"][name]
        score = record["splits"]["test"]
        print(graph,seed,name,record["sigmas_A"],
              tuple(round(score[k],6) for k in ("stretch_mae_eV_A","torque_mae_eV_rad","cartesian_force_mae_eV_A")),flush=True)


def main():
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--graph",choices=("bond","radius"))
    parser.add_argument("--seed",choices=(43,44,45),type=int)
    parser.add_argument("--molecule",choices=("h2o2","ethane"),default="h2o2")
    parser.add_argument("--device",default="cpu")
    parser.add_argument("--painn-depth",type=int,choices=(2,3),default=2)
    parser.add_argument("--force-inclusive",action="store_true",
                        help="Add normalized Cartesian force MAE to validation selection and save a separate fit.")
    parser.add_argument("--summarize",action="store_true")
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--center-quadratic",action="store_true",help="Fit a 28-coefficient readout of center features.")
    modes.add_argument("--painn-quadratic",action="store_true",help="Fit the same readout on PaiNN scalar channels.")
    args = parser.parse_args()
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    if args.summarize:
        if args.molecule=="ethane":
            parser.error("Summarize ethane using summarize_ethane_torsion.py")
        summarize(matched=args.painn_quadratic)
    elif args.graph is None or args.seed is None:
        parser.error("Pass --graph and --seed to fit one checkpoint")
    else:
        if args.molecule=="ethane" and not (args.painn_quadratic or args.center_quadratic):
            parser.error("Select the same quadratic readout for either ethane backbone")
        cell(args.graph,args.seed,Surface(args.device,args.graph,args.molecule),
             quadratic=args.center_quadratic or args.painn_quadratic,painn=args.painn_quadratic,
             painn_depth=args.painn_depth,force_inclusive=args.force_inclusive)


def summarize(*, matched=False):
    rows, summary = [], {}
    methods = ("original","center","single","quadratic","multi","painn2")
    if matched:
        methods += ("painn_quadratic",)
    for graph in ("bond","radius"):
        surface = Surface("cpu",graph)
        ids = surface.ids["test"]
        reference = surface.force[ids].numpy()
        for seed in (43,44,45):
            folder = OUT/graph/f"seed{seed}"
            result = json.loads((folder/"metrics.json").read_text())
            quadratic = json.loads((folder/"quadratic_metrics.json").read_text())
            assert result["data_sha256"] == quadratic["data_sha256"] == surface.sha
            assert result["source_sha256"] == quadratic["source_sha256"]
            result["selected"].update(quadratic["selected"])
            result["candidates"].update(quadratic["candidates"])
            families = ("center","single","multi","quadratic")
            if matched:
                pq = json.loads((folder/"painn_quadratic_metrics.json").read_text())
                assert pq["data_sha256"] == surface.sha
                assert pq["source_sha256"] == file_sha(DEPTH/graph/"painn2"/f"seed{seed}"/"best.pt")
                abb_candidates = quadratic["candidates"]["quadratic"]
                painn_candidates = pq["candidates"]["quadratic"]
                assert [c["ridge"] for c in abb_candidates] == [c["ridge"] for c in painn_candidates] == list(RIDGE)
                assert len(pq["selected"]["quadratic"]["weights"]) == len(quadratic["selected"]["quadratic"]["weights"]) == 28
                for key in ("selected","candidates"):
                    result[key]["painn_quadratic"] = pq[key]["quadratic"]
                families += ("painn_quadratic",)
            for family in families:
                choices = result["candidates"][family]
                assert result["selected"][family]["val_score"] == min(x["val_score"] for x in choices)
            matched_pred = np.load(folder/"painn_quadratic_predictions.npz") if matched else nullcontext()
            with np.load(folder/"predictions.npz") as fit_pred, np.load(folder/"quadratic_predictions.npz") as quad_pred, np.load(
                    DEPTH/graph/"painn2"/f"seed{seed}"/"test_predictions.npz") as painn_pred, matched_pred as pq_pred:
                for archive in (fit_pred,quad_pred,painn_pred):
                    np.testing.assert_array_equal(ids,archive["ids"])
                if matched:
                    np.testing.assert_array_equal(ids,pq_pred["ids"])
                for name in methods:
                    archive = {"quadratic":quad_pred,"painn2":painn_pred,"painn_quadratic":pq_pred}.get(name,fit_pred)
                    prefix = {"painn2":"","painn_quadratic":"quadratic_"}.get(name,f"{name}_")
                    vals = tuple(archive[prefix+key] for key in ("energy","force","torque"))
                    score = pooled_metrics(surface,ids,vals)
                    score["stretch_mae_eV_A"] = float(np.abs((vals[1]-reference)[:,2:,0].sum(1)).mean())
                    row = dict(graph=graph,seed=seed,method=name,sigmas_A="",ridge=None)
                    if name!="painn2":
                        selected = result["selected"][name]
                        row.update(sigmas_A="" if name=="painn_quadratic" else " ".join(map(str,selected["sigmas_A"])),
                                   ridge=selected.get("ridge"))
                        reported = selected["splits"]["test"]
                        for key in ("stretch_mae_eV_A","torque_mae_eV_rad","cartesian_force_mae_eV_A","energy_mae_eV"):
                            np.testing.assert_allclose(score[key],reported[key],atol=1.e-10)
                    for key in ("stretch_mae_eV_A","torque_mae_eV_rad","cartesian_force_mae_eV_A","energy_mae_eV"):
                        row[key] = score[key]
                    rows.append(row)
        summary[graph] = {}
        for name in methods:
            group = [r for r in rows if r["graph"]==graph and r["method"]==name]
            summary[graph][name] = {
                key:dict(mean=float(np.mean([r[key] for r in group])),by_seed=[r[key] for r in group])
                for key in ("stretch_mae_eV_A","torque_mae_eV_rad","cartesian_force_mae_eV_A","energy_mae_eV")
            }
    prefix = "matched_" if matched else ""
    with (OUT/f"{prefix}paired.csv").open("w",newline="") as file:
        writer = csv.DictWriter(file,fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)
    save_json(OUT/f"{prefix}summary.json",summary)


if __name__=="__main__":
    main()
