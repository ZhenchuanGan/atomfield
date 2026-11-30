"""Bond-graph HOOH scan: selected full-field models and exact invariant controls."""
import argparse
import csv
import hashlib
import json
from pathlib import Path

import numpy as np
import torch

from atom_field import AtomFieldPotential
from torsion_train import Scan, SEEDS, TEST_BANDS, evaluate, score


def key_metrics(energy, torque, ref, ids):
    return {
        "energy_mae_eV": float(np.abs(energy[ids]-ref.energy[ids].cpu().numpy()).mean()),
        "torque_mae_eV_rad": float(np.abs(torque[ids]-ref.torque[ids].cpu().numpy()).mean()),
        "pred_energy_span_eV": float(np.ptp(energy[ids])),
        "pred_max_abs_torque_eV_rad": float(np.abs(torque[ids]).max()),
    }


def run(root, data, device):
    scan = Scan(data, device, bond_only=True)
    all_ids = np.arange(len(scan.degrees))
    subsets = {"test": scan.indices("test"), "val": scan.indices("val"), "all": all_ids}
    for lo, hi in TEST_BANDS:
        subsets[f"test_{lo}_{hi}"] = all_ids[(scan.degrees>=lo) & (scan.degrees<=hi)]
    lock = {}
    for seed in SEEDS:
        folder = root / f"full_seed{seed}"
        h = json.loads((folder/"history.json").read_text())
        if not (h["complete"] and h["epochs_run"] == 200 and h["bond_only"]
                and h["mode"] == "full" and h["data_sha256"] == scan.fingerprint
                and h["best_epoch"] == min(h["history"],key=lambda r:r["selection_score"])["epoch"]):
            raise ValueError(f"incomplete or mismatched seed {seed}")
        lock[seed] = {"path":str(folder/"best.pt"),"sha256":hashlib.sha256((folder/"best.pt").read_bytes()).hexdigest(),
                      "best_epoch":h["best_epoch"],"best_val":h["best_val"]}
    (root/"selection.json").write_text(json.dumps(lock,indent=2)+"\n")
    metrics = {"reference":{}, "flat": {}, "full": {}, "control_check": {}}
    e_ref, tau_ref = scan.energy.cpu().numpy(),scan.torque.cpu().numpy()
    zeros = np.zeros_like(e_ref)
    for part, ids in subsets.items():
        metrics["flat"][part] = key_metrics(zeros,zeros,scan,ids)
        metrics["reference"][part] = {"energy_span_eV":float(np.ptp(e_ref[ids])),
                                       "max_abs_torque_eV_rad":float(abs(tau_ref[ids]).max())}
    rows=[]
    for seed,sel in lock.items():
        model=AtomFieldPotential(len(scan.species)).double().to(device)
        ck=torch.load(sel["path"], map_location=device, weights_only=True)
        assert ck["seed"] == seed and ck["epoch"] == sel["best_epoch"]
        model.load_state_dict(ck["state_dict"])
        estimate=evaluate(model,scan,all_ids,"full",6,8)
        ee,ff,tt=estimate
        metrics["full"][seed]={}
        for part,ids in subsets.items():
            metrics["full"][seed][part]=key_metrics(ee,tt,scan,ids)
            metrics["full"][seed][part]["cartesian_force_mae_eV_A"]=float(abs(ff[ids]-scan.force[ids].cpu().numpy()).mean())
        val=scan.indices("val")
        check=score(scan,val,tuple(y[val] for y in estimate))
        assert abs(check["selection_score"]-sel["best_val"]["selection_score"]) < 5e-8
        for i,a in enumerate(scan.degrees):
            rows.append(dict(seed=seed,angle_deg=a,split=scan.split[i],ref_energy_eV=e_ref[i],
                             pred_energy_eV=ee[i],ref_torque_eV_rad=tau_ref[i],pred_torque_eV_rad=tt[i]))
        metrics["control_check"][seed]={}
        for mode,order in (("center",6),("shell_average",6),("shell_average",12)):
            ec,_,tc=evaluate(model,scan,all_ids,mode,order,8)
            ce,ct=abs(ec).max(),abs(tc).max()
            metrics["control_check"][seed][f"{mode}_q{order}"]={"all_max_abs_rel_energy_eV":float(ce),
                                                               "all_max_abs_torque_eV_rad":float(ct)}
            assert ce<2e-7 and ct<2e-7
    with (root/"predictions.csv").open("w",newline="") as f:
        w=csv.DictWriter(f,fieldnames=rows[0]);w.writeheader();w.writerows(rows)
    (root/"metrics.json").write_text(json.dumps(metrics,indent=2)+"\n")
    print(json.dumps(metrics,indent=2))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root",type=Path,default=Path("results/torsion_bond"))
    p.add_argument("--data",type=Path,default=Path("data/torsion_scan.npz"))
    p.add_argument("--device",default="cpu")
    a=p.parse_args()
    torch.set_num_threads(1)
    run(a.root,a.data,a.device)
