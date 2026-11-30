"""Train ethane on two matched angular-coverage designs; test on novel methyl shapes."""
import argparse
import json

import numpy as np
import torch

from benchmark_ethane_m3 import BATCH, MODELS, OUT, SEEDS, STEPS, Potential, Stage, cartesian_metrics, evaluate, fit_run, model_for, save_json
from evaluate_ethane_m3_barriers import digest, score_curve, write_csv
from evaluate_ethane_m3_orbits import VARIABLES, centered_components, measures


ROOT = OUT/"coverage"
ARMS = ("sector", "orbit")
BUDGET = 24
OBSERVABLES = (("energy_meV","energy"),("torque_eV_rad","torque"))


def fit_dir(arm,kind,seed):
    return ROOT/"fits"/arm/kind/f"seed{seed}"


def check_arms():
    data = {}
    for arm in ARMS:
        with np.load(ROOT/(arm+".npz")) as f:
            data[arm] = {k:f[k] for k in f}
    a,b=data.values()
    for ids in (a,b):
        train, val, test = (ids["split"]==k for k in ("train","val","test"))
        if not (train.sum()==24 and val.sum()==8 and test.sum()==16):
            raise ValueError("Unexpected fit sizes")
        groups, count = np.unique(ids["shape_id"][train],return_counts=True)
        if len(groups)!=8 or not (count==3).all():
            raise ValueError("Each training shape must be represented by exactly three angles")
        assert set(groups).isdisjoint(ids["shape_id"][val | test])
        assert set(ids["shape_id"][val]).isdisjoint(ids["shape_id"][test])
    for role in ("val","test"):
        for key in ("shape_id","pos","energy","force","tangent","angle_deg"):
            np.testing.assert_array_equal(a[key][a["split"]==role],b[key][b["split"]==role])
    t = a["split"]=="train"
    u = b["split"]=="train"
    assert set(a["shape_id"][t])==set(b["shape_id"][u])
    for name in np.unique(a["shape_id"][t]):
        aa = np.sort(a["angle_deg"][t & (a["shape_id"]==name)])
        bb = np.sort(b["angle_deg"][u & (b["shape_id"]==name)])
        np.testing.assert_allclose(np.diff(bb),[120.,120.],atol=1.e-10)
        if aa[-1]-aa[0]>=120:
            raise ValueError("Sector control unexpectedly spans different torsional sectors")
    return data


def train(args):
    check_arms()
    for arm in ARMS:
        for kind in MODELS:
            for seed in SEEDS:
                fit_run(kind,"angle",BUDGET,seed,args.device,output_dir=fit_dir(arm,kind,seed),
                        data_path=ROOT/(arm+".npz"))


def scan(model, reference, pos, key):
    chunks=[model.energy_force(p) for p in pos.split(BATCH)]
    energy,force=(torch.cat([c[k].detach() for c in chunks]).cpu().numpy() for k in (0,1))
    torque=(reference["tangent"]*force).sum((1,2))
    values,observations,blocks=[],[],{v:[] for v in VARIABLES}
    for curve in np.unique(reference["curve_id"]):
        ix=np.flatnonzero(reference["curve_id"]==curve)
        angles=reference["angle_deg"][ix]
        pe,pf,pt=energy[ix],force[ix],torque[ix]
        re,rf,rt=reference["energy"][ix],reference["force"][ix],reference["torque"][ix]
        metrics=score_curve(angles,pe,pf,pt,re,rf,rt)
        details=[dict(**key,curve_id=curve,angle_deg=a,reference_relative_meV=1000*(re[j]-re[0]),
                      predicted_relative_meV=1000*(pe[j]-pe[0]),reference_torque_eV_rad=rt[j],
                      predicted_torque_eV_rad=pt[j],force_mae_eV_A=np.abs(pf[j]-rf[j]).mean())
                 for j,a in enumerate(angles)]
        for var,label in OBSERVABLES:
            comp=centered_components(details[:-1],var)
            metrics["nonperiodic_"+label+"_r2"]=measures([comp],var)["nonperiodic_r2"]
            blocks[var].append(comp)
        values.append(dict(**key,curve_id=curve,**metrics))
        observations.extend(details)
    summaries={k:float(np.mean([r[k] for r in values])) for k in (
        "barrier_mae_meV","scan_torque_mae","scan_force_mae","scan_relative_energy_mae_meV",
        "min_error_nearest_deg","min_error_worst_deg","n_predicted_minima")}
    for var,label in OBSERVABLES:
        m=measures(blocks[var],var)
        for k in ("nonperiodic_r2","nonperiodic_rmse","periodic_error_rmse","reference_nonperiodic_rms"):
            summaries[label+"_"+k]=m[k]
    return observations,values,summaries,(energy,force,torque)


def score(args):
    arms=check_arms()
    archive=ROOT/"new_barriers.npz"
    manifest=json.loads((ROOT/"new_barriers_protocol.json").read_text())
    if digest(archive)!=manifest["reference_sha256"] or digest(ROOT/"design.json")!=manifest["design_sha256"]:
        raise ValueError("Independent scans differ from the locked reference manifest")
    for arm in ARMS:
        assert digest(ROOT/(arm+".npz"))==manifest["datasets_sha256"][arm]
        assert str(arms[arm]["design_sha256"])==manifest["design_sha256"]
    with np.load(archive) as f:
        ref={k:f[k] for k in f}
    np.testing.assert_allclose(ref["torque"], (ref["force"]*ref["tangent"]).sum((1,2)),atol=1e-12)
    curves=np.unique(ref["curve_id"])
    assert len(curves)==4 and len(ref["pos"])==100
    if "shape_id" in ref:
        assert set(ref["shape_id"]).isdisjoint(arms["orbit"]["shape_id"])
    pos=torch.as_tensor(ref["pos"],device=args.device,dtype=torch.float64)
    observations,values,paired = [],[],[]
    for arm in ARMS:
        d=Stage("angle",BUDGET,args.device,data_path=ROOT/(arm+".npz"))
        for kind in MODELS:
            for seed in SEEDS:
                out=fit_dir(arm,kind,seed)
                fit=json.loads((out/"metrics.json").read_text())
                assert d.sha==fit["data_sha256"] and (fit["seed"],fit["model"],fit["stage"],fit["budget"])==(seed,kind,"angle",BUDGET)
                model=Potential(model_for(kind),d.z).to(device=args.device,dtype=torch.float64)
                model.eval().requires_grad_(False)
                stored={}
                for start,checkpoint,step in (("initial","initial.pt",0),("selected","best.pt",fit["best_step"])):
                    model.load_state_dict(torch.load(out/checkpoint,map_location=args.device,weights_only=True))
                    val=cartesian_metrics(d,d.val,*evaluate(model,d,d.val))
                    np.testing.assert_allclose(val["selection"],fit["history"][step]["selection"],rtol=2.e-7,atol=1e-8)
                    et,ft=evaluate(model,d,d.test)
                    test=cartesian_metrics(d,d.test,et,ft)
                    if start=="selected":
                        for k in ("energy_meV","force","torque"):
                            np.testing.assert_allclose(test[k],fit["test"][k],rtol=2.e-7,atol=1e-8)
                    key=dict(arm=arm,model=kind,seed=seed,state=start,step=step)
                    obs,rows,summary,arrays=scan(model,ref,pos,key)
                    for name,a in zip(("scan_energy","scan_force","scan_torque"),arrays):
                        stored[f"{start}_{name}"]=a
                    stored[f"{start}_test_energy"],stored[f"{start}_test_force"]=et,ft
                    observations.extend(obs)
                    values.extend(rows)
                    paired.append(dict(**key,main_energy_meV=test["energy_meV"],main_force_mae=test["force"],
                                       main_torque_mae=test["torque"],**summary))
                stored["reference_sha256"]=digest(archive)
                np.savez_compressed(out/"independent_predictions.npz",**stored)
    scores_dir=ROOT/"evaluation"
    scores_dir.mkdir(exist_ok=True)
    write_csv(scores_dir/"curves.csv",observations)
    write_csv(scores_dir/"curve_metrics.csv",values)
    write_csv(scores_dir/"paired.csv",paired)
    metrics=list(paired[0])[5:]
    means=[]
    for arm in ARMS:
        for kind in MODELS:
            selected=[r for r in paired if r["arm"]==arm and r["model"]==kind and r["state"]=="selected"]
            initial=[r for r in paired if r["arm"]==arm and r["model"]==kind and r["state"]=="initial"]
            assert [r["seed"] for r in selected]==[r["seed"] for r in initial]==list(SEEDS)
            means.append(dict(arm=arm,model=kind,n_seeds=len(selected),**{
                p+k:float(np.mean(vals)) for k in metrics for p,vals in (
                    ("selected_",[r[k] for r in selected]),("initial_",[r[k] for r in initial]),
                    ("selected_minus_initial_",[s[k]-i[k] for s,i in zip(selected,initial)]))}))
    write_csv(scores_dir/"summary.csv",means)
    save_json(scores_dir/"protocol.json",dict(budget=BUDGET,seeds=list(SEEDS),model=list(MODELS),arms=list(ARMS),
        fit_steps=STEPS,main_test_frames=16,curves=curves.tolist(),curve_evaluation="Drop duplicate 360° frame; pool the centered 120°-triples across four curves before computing nonperiodic R2 separately for each seed.",
        curve_means="All curves have 24 unique angles; ordinary energy, torque, full force and barrier metrics weight all four equally.",
        force_supervision="Identical normalized energy and Cartesian forces, no torque term; val uses only the common 8 geometries.",
        main_sha256={arm:digest(ROOT/(arm+".npz")) for arm in ARMS},curve_sha256=digest(archive),
        initial="Same-seed initial field with training-fitted head and validation-selected fixed ridge; compare with validation-selected field update.",
        device=args.device))
    print(f"Scored {len(paired)} checkpoint states, {len(values)} fixed-shape scans",flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device",default="cuda:1")
    parser.add_argument("--mode",choices=("train","score","all"),default="all")
    args=parser.parse_args()
    torch.set_num_threads(1)
    if args.mode in ("train","all"):
        train(args)
    if args.mode in ("score","all"):
        score(args)
