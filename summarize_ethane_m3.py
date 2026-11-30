"""Check saved predictions and summarize paired sample budgets and force targets."""
import csv
from collections import defaultdict
import json
from hashlib import sha256

import numpy as np

from benchmark_ethane_m3 import BUDGETS, MODELS, OUT, SEEDS, STAGES, TARGETS, folder, save_json


def write_csv(path, rows):
    with path.open("w",newline="") as out:
        writer = csv.DictWriter(out,fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main():
    rows, targets = [],[]
    indexed = {}
    metrics = ("energy_meV","force","torque","cc","ch","bend")
    for stage in STAGES:
        path = OUT / f"{stage}.npz"
        digest = sha256(path.read_bytes()).hexdigest()
        with np.load(path) as archive:
            roles, angles, nested = (archive[k] for k in ("split","angle_deg","train8"))
            e,f,t=(archive[k] for k in ("energy","force","tangent"))
        for kind in MODELS:
            for seed in SEEDS:
                for budget in BUDGETS:
                    out = folder(kind,stage,budget,seed)
                    m = json.loads((out/"metrics.json").read_text())
                    assert m["data_sha256"] == digest
                    selected = min(m["history"],key=lambda s:s["selection"])
                    assert selected["step"] == m["best_step"]
                    with np.load(out/"predictions.npz") as a:
                        tr = (roles=="train") & (nested if budget==8 else True)
                        for split in ("val","test"):
                            ids = np.flatnonzero(roles == split)
                            np.testing.assert_array_equal(a[split+"_ids"],ids)
                            np.testing.assert_allclose(np.mean(abs(a[split+"_energy"]-(e[ids]-e[tr].mean())))*1e3,m[split]["energy_meV"])
                            err = a[split+"_force"]-f[ids]
                            np.testing.assert_allclose(np.mean(abs(err)),m[split]["force"])
                            np.testing.assert_allclose(np.mean(abs((err*t[ids]).sum((1,2)))),m[split]["torque"])
                        rigid = {}
                        if stage=="rigid":
                            sign_energy=a["test_energy"][angles[ids]==0][0]-a["test_energy"][angles[ids]==60][0]
                            ref=e[ids][angles[ids]==0][0]-e[ids][angles[ids]==60][0]
                            rigid=dict(rigid_endpoints_meV=1000*sign_energy,rigid_endpoint_error_meV=1000*abs(sign_energy-ref))
                    row=dict(stage=stage,model=kind,budget=budget,seed=seed,field_params=m["field_parameters"],
                             step=m["best_step"],ridge=m["ridge"],val_force=m["val"]["force"],
                             **{k:m["test"][k] for k in metrics},
                             rigid_endpoints_meV=rigid.get("rigid_endpoints_meV",""),
                             rigid_endpoint_error_meV=rigid.get("rigid_endpoint_error_meV",""))
                    indexed[stage,kind,seed,budget]=row
                    rows.append(row)
                for target in TARGETS:
                    choices=[indexed[stage,kind,seed,n] for n in BUDGETS if indexed[stage,kind,seed,n]["val_force"]<=target]
                    best=choices[0] if choices else None
                    targets.append(dict(stage=stage,model=kind,seed=seed,threshold=target,
                                        budget=best["budget"] if best else "",val_force=best["val_force"] if best else "",
                                        test_force=best["force"] if best else "",confirmed=int(bool(best and best["force"]<=target))))
    both=[]
    means=[]
    for stage in STAGES:
        for budget in BUDGETS:
            full = [indexed[stage,"abb",s,budget] for s in SEEDS]
            for kind in MODELS:
                current=[indexed[stage,kind,s,budget] for s in SEEDS]
                mean={k:float(np.mean([r[k] for r in current])) for k in metrics}
                means.append(dict(stage=stage,budget=budget,model=kind,**mean))
                if kind!="abb":
                    both.append(dict(stage=stage,budget=budget,relative_to=kind,
                                     full_lower_force=sum(a["force"]<b["force"] for a,b in zip(full,current)),
                                     full_lower_torque=sum(a["torque"]<b["torque"] for a,b in zip(full,current)),
                                     full_lower_both=sum(a["torque"]<b["torque"] and a["force"]<b["force"] for a,b in zip(full,current))))
    write_csv(OUT/"paired.csv",rows)
    write_csv(OUT/"mean.csv",means)
    write_csv(OUT/"paired_wins.csv",both)
    write_csv(OUT/"force_targets.csv",targets)
    save_json(OUT/"selection_protocol.json",dict(model=MODELS,seeds=SEEDS,stages=STAGES,budgets=BUDGETS,
        steps=8,lr=.003,targets_eV_A=TARGETS,criterion="Smallest budget below target on validation per seed, checked on test",
        mean="Equal seeds within each setup. MAE over held-out frames/components.",
        loss="Train-standardized energy and all Cartesian forces; torque is evaluation only.",
        head="Same 2x(4 linear + 10 quadratic) atom-local coefficients and fitted molecular intercept.",
        regularization="Ridge selected by validation energy+force MAE at step zero; column scales and penalty then fixed.",
        test_angles=angles[roles=="test"].tolist()))


if __name__=="__main__":
    main()
