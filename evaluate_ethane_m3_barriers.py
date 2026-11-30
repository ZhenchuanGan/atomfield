"""Score ethane model checkpoints along fixed-internal-geometry reference scans."""
import argparse
import csv
from hashlib import sha256
import json
from pathlib import Path

import numpy as np
import torch

from benchmark_ethane_m3 import BATCH, BUDGETS, MODELS, OUT, SEEDS, STAGES, Potential, folder, model_for, save_json


MIN_TIE_EV = 1.e-7
SCORE_KEYS = ("barrier_mae_meV", "scan_relative_energy_mae_meV", "scan_torque_mae",
              "scan_force_mae", "min_error_nearest_deg", "min_error_worst_deg")
MODE_KEYS = ("reference_nonperiodic_energy_rms_meV", "predicted_nonperiodic_energy_rms_meV",
             "nonperiodic_energy_error_rms_meV", "reference_nonperiodic_torque_rms",
             "predicted_nonperiodic_torque_rms", "nonperiodic_torque_error_rms")


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def write_csv(path, rows):
    temp = path.with_suffix(".tmp")
    with temp.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    temp.replace(path)


def minimum(energy, angle):
    return angle[energy <= energy.min() + MIN_TIE_EV]


def score_curve(angles, e, force, torque, ref_e, ref_force, ref_torque):
    period = int(angles[-1])
    if angles[0] != 0 or period not in (120,360) or not np.all(np.diff(angles)>0.):
        raise ValueError("Expected an ordered, endpoint-inclusive canonical scan")
    # The endpoint repeats the first shape, up to permutations for a symmetric
    # methyl group. All angular averages weight unique frames uniformly.
    predicted_barrier, ref_barrier = (float(1000*np.ptp(v[:-1])) for v in (e,ref_e))
    pmins, rmins = (minimum(v[:-1], angles[:-1]) for v in (e,ref_e))
    circular = np.abs((pmins[:,None]-rmins+period/2) % period - period/2)
    nearest = circular.min(axis=1)
    erel, ref_rel = e-e[0], ref_e-ref_e[0]
    metrics = dict(n_unique_angles=len(angles)-1, minimum_modulus_deg=period,
                   reference_min_deg="|".join(f"{v:g}" for v in rmins),
                   predicted_min_deg="|".join(f"{v:g}" for v in pmins),
                   min_error_nearest_deg=float(nearest.min()), min_error_worst_deg=float(nearest.max()),
                   n_predicted_minima=len(pmins), n_reference_minima=len(rmins),
                   reference_grid_barrier_meV=ref_barrier,predicted_grid_barrier_meV=predicted_barrier,
                   barrier_mae_meV=abs(predicted_barrier-ref_barrier),
                   scan_relative_energy_mae_meV=float(1000*np.abs((erel-ref_rel)[:-1]).mean()),
                   scan_torque_mae=float(np.abs((torque-ref_torque)[:-1]).mean()),
                   scan_force_mae=float(np.abs((force-ref_force)[:-1]).mean()),
                   endpoint_pred_energy_gap_meV=float(1000*(e[-1]-e[0])),
                   endpoint_ref_energy_gap_meV=float(1000*(ref_e[-1]-ref_e[0])))
    # A 120-degree symmetric scan has no interior triples to quantify an
    # inequivalence of the methyl arrangements. Its endpoint check is above.
    for suffix, pred, true in (("energy_meV",1000*erel,1000*ref_rel),
                               ("torque",torque,ref_torque)):
        group = "energy" if suffix.startswith("energy") else "torque"
        unit = "_meV" if group == "energy" else ""
        outputs = {f"reference_nonperiodic_{group}_rms{unit}":None,
                   f"predicted_nonperiodic_{group}_rms{unit}":None,
                   f"nonperiodic_{group}_error_rms{unit}":None,
                   f"reference_120_range_{suffix}":None, f"predicted_120_range_{suffix}":None}
        if period == 360:
            np.testing.assert_array_equal(angles, np.arange(0,361,15))
            # Corresponding columns contain phi, phi+120, phi+240.
            ref, est = (v[:-1].reshape(3,8) for v in (true,pred))
            ref_resid, pred_resid = (v - v.mean(axis=0) for v in (ref,est))
            for key, value in zip(outputs, (np.sqrt(np.mean(ref_resid**2)),
                    np.sqrt(np.mean(pred_resid**2)),np.sqrt(np.mean((pred_resid-ref_resid)**2)),
                    np.ptp(ref,axis=0).max(),np.ptp(est,axis=0).max())):
                outputs[key] = float(value)
        metrics.update(outputs)
    return metrics


def aggregate(rows, groups):
    collected = {}
    for row in rows:
        key = tuple(row[name] for name in groups)
        collected.setdefault(key, []).append(row)
    values = []
    for key, items in collected.items():
        record = dict(zip(groups,key))
        record["n_curves_with_seeds"] = len(items)
        record["n_seeds"] = len({r["seed"] for r in items})
        for name in SCORE_KEYS+MODE_KEYS:
            observed = [r[name] for r in items if r[name] is not None]
            record[name] = float(np.mean(observed)) if observed else None
        values.append(record)
    return values


def once(kind,stage,budget,seed,reference,device,*,skip_missing):
    run = folder(kind,stage,budget,seed)
    finished = run/"metrics.json"
    if not finished.is_file():
        if skip_missing:
            return [],[]
        raise FileNotFoundError(f"Missing completed fit {finished}. Use --skip-missing for a preview.")
    training = json.loads(finished.read_text())
    if training["data_sha256"] != digest(OUT/f"{stage}.npz"):
        raise ValueError(f"Training archive differs for {run}")
    if (training["model"],training["stage"],training["budget"],training["seed"])!=(kind,stage,budget,seed):
        raise ValueError(f"Checkpoint metadata mismatch in {run}")
    checkpoint = run/"best.pt"
    ckhash = digest(checkpoint)
    z = torch.as_tensor(np.unique(reference["z"],return_inverse=True)[1],device=device)
    model = Potential(model_for(kind),z).to(dtype=torch.float64,device=device)
    state = torch.load(checkpoint,map_location=device,weights_only=True)
    model.load_state_dict(state)
    model.eval().requires_grad_(False)
    metrics, frames = [], []
    for curve in np.unique(reference["curve_id"][reference["stage"]==stage]):
        ix = np.flatnonzero(reference["curve_id"]==curve)
        pos = torch.as_tensor(reference["pos"][ix], dtype=torch.float64, device=device)
        pred = [model.energy_force(batch) for batch in pos.split(BATCH)]
        e, f = (torch.cat([r[i].detach() for r in pred]).cpu().numpy() for i in (0,1))
        torque = np.einsum("bij,bij->b",f,reference["tangent"][ix])
        if not (np.isfinite(e).all() and np.isfinite(f).all()):
            raise ArithmeticError(f"Nonfinite prediction for {run} on {curve}")
        key=dict(model=kind,stage=stage,budget=budget,seed=seed,curve_id=curve)
        angle, re, rf, rt = (reference[k][ix] for k in ("angle_deg","energy","force","torque"))
        scores=score_curve(angle,e,f,torque,re,rf,rt)
        metrics.append(dict(**key,cc_A=reference["cc_A"][ix[0]],checkpoint_sha256=ckhash,**scores))
        for j,a in enumerate(angle):
            frame=dict(**key,angle_deg=a,cc_A=reference["cc_A"][ix[j]],
                       reference_relative_meV=1000*(re[j]-re[0]),
                       predicted_relative_meV=1000*(e[j]-e[0]),reference_torque_eV_rad=rt[j],
                       predicted_torque_eV_rad=torque[j],force_mae_eV_A=np.abs(f[j]-rf[j]).mean())
            for prefix, force in (("reference",rf[j]),("predicted",f[j])):
                for i,xyz in enumerate(force):
                    frame.update({f"{prefix}_F{i}_{axis}":v for axis,v in zip("xyz",xyz)})
            frames.append(frame)
    return metrics,frames


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--device",default="cpu")
    p.add_argument("--model",nargs="+",choices=MODELS,default=MODELS)
    p.add_argument("--stage",nargs="+",choices=STAGES,default=STAGES)
    p.add_argument("--budget",nargs="+",type=int,choices=BUDGETS,default=BUDGETS)
    p.add_argument("--seed",nargs="+",type=int,choices=SEEDS,default=SEEDS)
    p.add_argument("--skip-missing",action="store_true",help="Ignore fits whose final metrics file has not been written")
    p.add_argument("--output",type=Path)
    args=p.parse_args()
    for selection in (args.model,args.stage,args.budget,args.seed):
        if len(set(selection))!=len(selection):
            p.error("Duplicate selections are not supported")
    subset=any(set(s)!=set(all_) for s,all_ in zip((args.model,args.stage,args.budget,args.seed),
                                                   (MODELS,STAGES,BUDGETS,SEEDS)))
    full=not subset and not args.skip_missing
    out=args.output or (OUT/("barrier_evaluation" if full else "barrier_preview"))
    if not full and out.resolve()==(OUT/"barrier_evaluation").resolve():
        p.error("Choose another output directory for a subset or unfinished sweep")
    protocol=json.loads((OUT/"barriers_protocol.json").read_text())
    path=OUT/"barriers.npz"
    if digest(path)!=protocol["reference_sha256"] or digest(OUT/"data.npz")!=protocol["main_sha256"]:
        raise ValueError("Barrier archive or primary labels differ from their manifest")
    with np.load(path) as archive:
        reference={k:archive[k] for k in archive}
    np.testing.assert_allclose(reference["torque"],(reference["force"]*reference["tangent"]).sum((1,2)),atol=1e-12)
    torch.set_num_threads(1)
    metrics,frames=[],[]
    runs=0
    for stage in args.stage:
        for kind in args.model:
            for budget in args.budget:
                for seed in args.seed:
                    curve_metrics,rows=once(kind,stage,budget,seed,reference,args.device,skip_missing=args.skip_missing)
                    if rows:
                        metrics.extend(curve_metrics)
                        frames.extend(rows)
                        runs+=1
    if not metrics:
        print("No completed checkpoints for this selection.")
        return
    out.mkdir(parents=True,exist_ok=True)
    for name,rows in (("curves",frames),("curve_metrics",metrics),
                      ("paired",aggregate(metrics,("stage","model","budget","seed"))),
                      ("summary",aggregate(metrics,("stage","model","budget")))):
        write_csv(out/(name+".csv"),rows)
    save_json(out/"protocol.json",dict(n_checkpoints=runs,n_curves_with_seeds=len(metrics),
        device=args.device,reference_sha256=protocol["reference_sha256"],selection=dict(model=args.model,
        stage=args.stage,budget=args.budget,seed=args.seed,skip_missing=args.skip_missing),
        energy="meV relative to 0 degrees separately for prediction and reference",
        torque="eV/rad; force dotted with the derivative of coordinates for a twist of the right methyl",
        force="all 24 Cartesian components in eV/Angstrom",
        minima=f"All unique angles within {MIN_TIE_EV:g} eV of sampled minimum. Nearest and worst compare each predicted minimum to its closest reference minimum using the physical period.",
        means="Skip the repeated endpoint. Average unique frames within each curve, then curves and seeds equally within each stage/model/budget.",
        nonperiodic="On the two asymmetric stages, remove the per-triple mean of values at phi+120k degrees (k=0,1,2). Report RMS of remaining reference, prediction and their difference.",
        rigid_scope=protocol["rigid_scope"],deformed_scope=protocol["deformed_scope"]))
    print(f"{out}: {runs} checkpoints; {len(metrics)} model-curves; {len(frames)} angular predictions",flush=True)


if __name__=="__main__":
    main()
