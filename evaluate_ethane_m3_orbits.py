"""Recover within-orbit symmetry breaking on the independent ethane scans.

For each deformed curve, remove the mean within each (phi,phi+120,phi+240)
triple. Compare the predicted and reference residuals over the 24 unique angles.
Energy is in meV and torque in eV/rad. Pooled rows stack residuals before
taking norms and correlations. The all-seeds rows describe these checkpoints
on the same two fixed shapes; repeated reference frames are not new labels.
"""
import csv
from collections import defaultdict
from pathlib import Path

import numpy as np


OUT = Path(__file__).resolve().parent / "results/ethane_m3/barrier_evaluation"
VARIABLES = {"energy_meV": "relative_meV", "torque_eV_rad": "torque_eV_rad"}
# Do not report correlations of roundoff-level predictions in periodic models.
ZERO_RMS = {"energy_meV": 1.e-7, "torque_eV_rad": 1.e-10}


def centered_components(rows, variable):
    field = VARIABLES[variable]
    rows = sorted(rows, key=lambda r: float(r["angle_deg"]))
    np.testing.assert_array_equal([float(r["angle_deg"]) for r in rows], np.arange(0., 360., 15.))
    v = np.array([[float(r[f"{prefix}_{field}"]) for prefix in ("reference", "predicted")]
                  for r in rows]).reshape(3, 8, 2)
    if variable == "energy_meV":
        # The angular profile has an arbitrary additive constant for each curve.
        v -= v.mean(axis=(0,1))
    orbit_mean = v.mean(axis=0)
    within = v - orbit_mean
    periodic = np.broadcast_to(orbit_mean, v.shape)
    return np.column_stack((within.reshape(-1, 2), periodic.reshape(-1, 2)))


def measures(blocks, variable):
    v = np.concatenate(blocks)
    r, p, mr, mp = v.T
    r2, p2 = r@r, p@p
    error_ss = (p-r)@(p-r)
    shared_ss = (mp-mr)@(mp-mr)
    check_ss = (p+mp-r-mr)@(p+mp-r-mr)
    np.testing.assert_allclose(error_ss + shared_ss, check_ss, rtol=1.e-10, atol=1.e-18)
    rms_p = np.sqrt(p2/len(p))
    corr = (r@p)/np.sqrt(r2*p2) if rms_p > ZERO_RMS[variable] else ""
    return dict(angle_observations=len(p), orbit_observations=len(p)//3,
                reference_nonperiodic_rms=np.sqrt(r2/len(r)),
                prediction_nonperiodic_rms=rms_p,
                nonperiodic_r2=1.-error_ss/r2, nonperiodic_correlation=corr,
                nonperiodic_mae=np.abs(p-r).mean(), nonperiodic_rmse=np.sqrt(error_ss/len(r)),
                periodic_error_rmse=np.sqrt(shared_ss/len(r)),
                full_curve_rmse=np.sqrt(check_ss/len(r)),
                nonperiodic_error_fraction=error_ss/check_ss)


def main():
    groups = defaultdict(list)
    with (OUT / "curves.csv").open() as f:
        for r in csv.DictReader(f):
            if r["stage"] in ("ch", "angle") and float(r["angle_deg"]) < 360.:
                key = r["stage"], r["model"], int(r["budget"]), int(r["seed"]), r["curve_id"]
                groups[key].append(r)
    if len(groups) != 2*3*2*3*2:
        raise ValueError("Expected two curves for each stage, model, budget and seed")
    # Verify that the same quantum references were attached to all checkpoints.
    with np.load(OUT.parent / "barriers.npz") as f:
        reference = {curve: (f["energy"][f["curve_id"] == curve], f["torque"][f["curve_id"] == curve])
                     for curve in np.unique(f["curve_id"])}
    buckets = defaultdict(list)
    for (stage, model, budget, seed, curve), rows in groups.items():
        rows = sorted(rows, key=lambda r: float(r["angle_deg"]))
        e,t = reference[curve]
        np.testing.assert_allclose([float(r["reference_relative_meV"]) for r in rows],
                                   1.e3*(e[:-1]-e[0]), rtol=0., atol=1.e-8)
        np.testing.assert_allclose([float(r["reference_torque_eV_rad"]) for r in rows],
                                   t[:-1], rtol=0., atol=1.e-10)
        for variable in VARIABLES:
            x = centered_components(rows, variable)
            for pooled_seed in (str(seed), "all"):
                for pooled_curve in (curve, "pooled"):
                    buckets[stage,model,budget,pooled_seed,pooled_curve,variable].append(x)
    out = []
    for (stage, model, budget, seed, curve, variable), blocks in sorted(buckets.items()):
        out.append(dict(stage=stage, model=model, budget=budget, seed=seed, curve_id=curve,
                        observable=variable, **measures(blocks, variable)))
    dest = OUT / "orbit_recovery.csv"
    tmp = dest.with_suffix(".tmp.csv")
    with tmp.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(out[0]))
        w.writeheader()
        w.writerows(out)
    tmp.replace(dest)
    print(f"Wrote {len(out)} diagnostic rows to {dest}")


def reference_spectrum():
    """Power outside the 120-degree-periodic subspace, pooled over scan shapes."""
    paths = (OUT.parent/"barriers.npz", OUT.parent/"coverage/new_barriers.npz")
    power = defaultdict(lambda: np.zeros(13))
    for path in paths:
        if not path.exists():
            continue
        with np.load(path) as d:
            for curve in np.unique(d["curve_id"]):
                ids = np.flatnonzero((d["curve_id"]==curve) & (d["angle_deg"]<360))
                if len(ids)!=24:
                    continue
                ids=ids[np.argsort(d["angle_deg"][ids])]
                np.testing.assert_array_equal(d["angle_deg"][ids], np.arange(0,360,15))
                for key in ("energy","torque"):
                    y=d[key][ids]
                    amplitude=np.abs(np.fft.rfft(y-y.mean()))**2
                    amplitude[1:-1]*=2
                    amplitude[::3]=0
                    power[str(curve).split("_")[0],key]+=amplitude
    with (OUT/"reference_harmonics.csv").open("w",newline="") as f:
        writer=csv.writer(f)
        writer.writerow(("scan_group","observable","frequency_per_turn","share_of_nonperiodic_power"))
        for (group,key),values in sorted(power.items()):
            for m in range(1,13):
                if m%3:
                    writer.writerow((group,key,m,values[m]/values.sum()))


if __name__ == "__main__":
    main()
    reference_spectrum()
