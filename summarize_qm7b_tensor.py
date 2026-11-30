"""Audit saved QM7b predictions, paired held-out errors and full elapsed process times."""
import argparse
import csv
import hashlib
import json
from pathlib import Path

import numpy as np

from qm7b_tensor_metrics import score, training_gap_threshold


ROOT = Path(__file__).resolve().parent
OUT = ROOT / "results/qm7b_tensor"
DATA = ROOT / "data/qm7b_polarizability.npz"
SEEDS = (43, 44, 45)
FAMILIES = ("field", "painn")
PRIMARY_MODES = ("trained", "frozen")


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def stats(values):
    values = np.array([v for v in values if v is not None])
    if not len(values):
        return None
    return dict(mean=float(np.mean(values)), sd=float(np.std(values, ddof=1)) if len(values)>1 else None,
                by_seed=values.tolist())


def molecule_errors(predictions, target):
    delta = predictions - target
    iso = delta.trace(axis1=-2, axis2=-1)/3
    frob_sq = (delta**2).sum(axis=(-1, -2))
    # Orthogonal decomposition gives an independent calculation of each traceless error.
    return dict(iso_mae=np.abs(iso), aniso_frob_mae=np.sqrt(np.maximum(frob_sq-3*iso**2, 0)),
                full_frob_mae=np.sqrt(frob_sq))


def read_json(path):
    return json.loads(path.read_text())


def write_csv(path, rows):
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def paired_summary(first, second, rows, errors, samples):
    """Positive error differences favor the second model."""
    pair_rows = []
    comparisons = {}
    for metric in ("iso_mae", "aniso_frob_mae", "full_frob_mae"):
        per_seed = np.array([errors[(*first, s)][metric]-errors[(*second, s)][metric] for s in SEEDS])
        for i, seed in enumerate(SEEDS):
            difference = rows[(*first, seed)][metric] - rows[(*second, seed)][metric]
            np.testing.assert_allclose(per_seed[i].mean(), difference, atol=2.e-8)
            pair_rows.append(dict(first="/".join(first), second="/".join(second), seed=seed, metric=metric,
                                  error_reduction=float(difference), test_molecules_improved=int((per_seed[i]>0).sum())))
        per_molecule = per_seed.mean(axis=0)
        boot = per_molecule[samples].mean(axis=1)
        comparisons[metric] = dict(**stats(per_seed.mean(axis=1)),
                                positive_seeds=int((per_seed.mean(axis=1)>0).sum()),
                                paired_test_molecule_ci95=np.quantile(boot, [.025,.975]).tolist())
    return pair_rows, comparisons


def verify_refit(run, saved, timing):
    import torch
    parent = run.parents[1]/"trained"/run.name
    parent_ck = parent/"best.pt"
    assert saved["parent_sha256"] == digest(parent_ck)
    trained = torch.load(parent_ck, map_location="cpu", weights_only=True)
    assert saved["parent_epoch"] == trained["selected_epoch"]
    current = torch.load(run/"features.pt", map_location="cpu", weights_only=True)["model"]
    expected = {name.removeprefix("features."): v for name, v in trained["model"].items()
                if name.startswith("features.")}
    assert expected.keys() == current.keys()
    for key, weight in current.items():
        assert torch.equal(expected[key], weight), f"Refitted features differ from parent at {key}"
    parent_time = read_json(parent/"timing.json")["wall_seconds"]
    np.testing.assert_allclose(timing["cumulative_wall_seconds"], parent_time+timing["wall_seconds"])


def audit(out=OUT, *, primary_only=False):
    modes = PRIMARY_MODES if primary_only else (*PRIMARY_MODES, "refit")
    with np.load(DATA) as data:
        z, target, ids = data["z"], data["alpha"], data["id"]
    data_sha = digest(DATA)
    split_sha = digest(out/"split.npz")
    if data_sha != read_json(DATA.with_suffix(".json"))["output_sha256"]:
        raise ValueError("QM7b data SHA differs from provenance")
    train, val, test = np.split(np.random.default_rng(42).permutation(len(ids))[:1152], [512,640])
    with np.load(out/"split.npz") as split:
        for idx, name in ((train, "train"), (val, "val"), (test, "test")):
            np.testing.assert_array_equal(ids[idx], split[name])
    gap = training_gap_threshold(target[train])
    species = np.unique(z[z>0])
    counts = np.column_stack([np.ones(len(ids))]+[(z==a).sum(axis=1) for a in species])
    scalar = counts[test] @ np.linalg.lstsq(counts[train], target[train].trace(axis1=1,axis2=2)/3, rcond=None)[0]
    baseline = score(scalar[:,None,None]*np.eye(3), target[test], gap_threshold=gap)
    rows, errors, graph_hashes, devices = {}, {}, set(), set()
    for family in FAMILIES:
        for mode in modes:
            for seed in SEEDS:
                run = out/family/mode/f"seed{seed}"
                pred_file = run/"test_predictions.npz"
                with np.load(pred_file) as pred:
                    np.testing.assert_array_equal(pred["id"], ids[test])
                    prediction = pred["alpha_pred"]
                    rotation, rotated = pred["rotation"], pred["rotated_pred"]
                    rotated_reference = rotation @ prediction[:len(rotation)] @ rotation.swapaxes(1,2)
                    np.testing.assert_allclose(np.linalg.det(rotation), 1, atol=1.e-6)
                    rotation_max = float(np.abs(rotated_reference - rotated).max())
                    rotation_relative = float(np.linalg.norm(rotated_reference-rotated)/np.linalg.norm(rotated_reference))
                metrics = score(prediction, target[test], gap_threshold=gap)
                column = molecule_errors(prediction, target[test])
                for key, values in column.items():
                    np.testing.assert_allclose(values.mean(), metrics[key], atol=2.e-8)
                saved = read_json(run/"metrics.json")
                timing = read_json(run/"timing.json")
                assert (saved["family"], saved["mode"], saved["seed"]) == (family, mode, seed)
                assert (saved["data_sha256"], saved["split_sha256"]) == (data_sha, split_sha)
                graph_hashes.add(saved["radius_graph_sha256"])
                devices.add((saved["device_name"], tuple(saved["cpu_affinity"])))
                np.testing.assert_allclose(saved["relative_rotation_error"], rotation_relative, atol=1.e-12)
                np.testing.assert_allclose(saved["max_rotation_error"], rotation_max, atol=1.e-10)
                assert rotation_relative < 1.e-4
                for key, val_metric in metrics.items():
                    if val_metric is None:
                        assert saved["scores"]["test"][key] is None
                    else:
                        np.testing.assert_allclose(saved["scores"]["test"][key], val_metric, rtol=1.e-6, atol=1.e-6)
                for key, expected in baseline.items():
                    if expected is None:
                        assert saved["counts_control"][key] is None
                    else:
                        np.testing.assert_allclose(saved["counts_control"][key], expected)
                epoch = None
                if mode == "trained":
                    history = read_json(run/"history.json")
                    epoch = min(history, key=lambda h:h["selection"])["epoch"]
                    assert epoch == saved["best_epoch"] and len(history) == 1 + saved["epochs"]
                    source = run/"best.pt"
                else:
                    fit = saved["fit"]
                    for component in ("isotropic", "anisotropic"):
                        selected = int(np.argmin(fit[component]["validation_errors"]))
                        assert fit[component]["ridge"] == fit["ridge_grid"][selected]
                    source = run/"features.pt"
                wall = timing["wall_seconds"]
                assert wall > 0 and np.isfinite(wall)
                total = wall
                if mode == "refit":
                    verify_refit(run, saved, timing)
                    total = timing["cumulative_wall_seconds"]
                rows[family,mode,seed] = dict(family=family, mode=mode, seed=seed, **metrics,
                                              wall_seconds=total, worker_wall_seconds=wall,
                                              best_epoch=epoch if mode != "refit" else saved["parent_epoch"],
                                              peak_MiB=saved["peak_MiB"],
                                              max_rotation_error=rotation_max, relative_rotation_error=rotation_relative,
                                              prediction_sha256=digest(pred_file), weights_sha256=digest(source))
                errors[family,mode,seed] = column
    assert len(graph_hashes) == len(devices) == 1, "Graph or timing hardware differs among runs"
    pairs = []
    report = dict(partitions=dict(train=len(train), val=len(val), test=len(test)), data_sha256=data_sha,
                  split_sha256=split_sha, radius_graph_sha256=graph_hashes.pop(), timing_hardware=devices.pop(),
                  seeds=list(SEEDS), modes=modes, baseline=baseline,
                  time_convention="For refits, wall_seconds adds the original measured training process to the "
                                  "independently measured reload, train-only refit and prediction process.",
                  uncertainty="Two-sided paired 95% percentile intervals, 8192 bootstrap draws of held-out molecules, "
                              "conditional on this split and the three observed seeds. The same molecules are resampled "
                              "for every seed and method. Positive error reductions favor the second model.",
                  models={}, paired={})
    for method in ((f, m) for f in FAMILIES for m in modes):
        report["models"]["/".join(method)] = {k: stats([rows[(*method,s)][k] for s in SEEDS])
                                            for k in (*baseline,"wall_seconds","worker_wall_seconds",
                                                      "max_rotation_error","relative_rotation_error")}
    comparisons = [(("painn",m),("field",m)) for m in modes] + [((f,"frozen"),(f,"trained")) for f in FAMILIES]
    if not primary_only:
        comparisons += [((f,m),(f,"refit")) for f in FAMILIES for m in PRIMARY_MODES]
    samples = np.random.default_rng(2026).integers(0,len(test),size=(8192,len(test)))
    for first, second in comparisons:
        extra, summary = paired_summary(first, second, rows, errors, samples)
        pairs.extend(extra)
        report["paired"]["/".join(first)+" minus "+"/".join(second)] = summary
    write_csv(out/"summary.csv", list(rows.values()))
    write_csv(out/"paired.csv", pairs)
    (out/"summary.json").write_text(json.dumps(report, indent=2, allow_nan=False)+"\n")
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--primary-only", action="store_true", help="Summarize the twelve primary runs.")
    audit(primary_only=parser.parse_args().primary_only)
