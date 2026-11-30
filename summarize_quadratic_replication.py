"""Audit paired full training jobs and summarize accuracy across seeds and held-out frames."""
import csv
import hashlib
import json
from pathlib import Path

import numpy as np
import torch

from summarize_large_benchmark import DATA, ROOT, digest


OUT = ROOT / "results/quadratic_replication"
HISTORICAL = ROOT / "results/large_quadratic/full_cost"
PANELS = ("ala3_256", "stachyose_256", "nanotube_256")
SEEDS = (43, 44, 45)
MODELS = ("field_shared", "painn")
ERRORS = ("energy_mae_eV", "force_mae_eV_A", "force_rmse_eV_A")


def read(path):
    return json.loads(path.read_text())


def panel_data(panel):
    file = DATA / f"{panel}.npz"
    manifest = read(file.with_suffix(".json"))
    assert digest(file) == manifest["subset_sha256"]
    with np.load(file) as data:
        tr, va, te = (data[f"{s}_idx"] for s in ("train", "val", "test"))
        frame = data["frame_idx"]
        assert (len(tr), len(va), len(te)) == (256, 32, 64)
        np.testing.assert_array_equal(np.sort(np.r_[tr, va, te]), np.arange(len(frame)))
        assert np.unique(frame).size == len(frame)
        for ids in (tr, va, te):
            assert np.all(np.diff(frame[ids]) > 0)
        assert frame[tr].max() < frame[va].min() < frame[te].min() and frame[va].max() < frame[te].min()
        with np.load(DATA / f"{panel.removesuffix('_256')}.npz") as pilot:
            assert not np.intersect1d(frame, pilot["frame_idx"]).size
        return dict(frame=frame, tr=tr, te=te, energy=data["energy"][te], force=data["force"][te],
                    mean_energy=data["energy"][tr].mean(), atoms=len(data["z"]), species=np.unique(data["z"]),
                    sha=manifest["subset_sha256"])


def audit_run(panel, seed, model, data):
    directory = HISTORICAL if (panel, seed) == ("ala3_256", 43) else OUT / panel / f"seed{seed}"
    job = directory / model
    base = job / "backbone" if model == "field_shared" else job
    m = read(base / "metrics.json")
    hist = read(base / "history.json")
    timing = read(job / "timing.json")
    tr, te, frame = (data[k] for k in ("tr", "te", "frame"))
    order = hashlib.sha256()
    rng = np.random.default_rng(seed)
    for _ in range(16):
        order.update(frame[rng.permutation(tr)].astype("<i8").tobytes())
    assert m["data_sha256"] == data["sha"] and m["train_order_sha256"] == order.hexdigest()
    assert m["split_size"] == {"train": 256, "val": 32, "test": 64}
    assert m["checkpoint_sha256"] == digest(base / "best.pt")
    assert m["seed"] == seed and m["model"] == model and m["atoms"] == data["atoms"]
    assert m["epochs"] == len(hist) == 16 and m["updates"] == 16 * len(tr)
    assert m["batch_size"] == 1 and m["cutoff_A"] == 3 and m["adam_lr"] == .003
    assert m["fp32_tf32"] is False
    assert [h["epoch"] for h in hist] == list(range(1, 17))
    validation_scores = [h["val"]["energy_mae_eV"] / m["train_energy_std_eV"] +
                         h["val"]["force_mae_eV_A"] / m["train_force_rms_eV_A"] for h in hist]
    np.testing.assert_allclose(validation_scores, [h["val"]["selection_score"] for h in hist])
    assert m["selected_epoch"] == min(hist, key=lambda h: h["val"]["selection_score"])["epoch"]
    assert m["device"] == "cuda:0" and m["device_name"] == "NVIDIA GeForce RTX 4090" and m["cpu_affinity"] == [10]
    assert timing["wall_seconds"] >= m["fit_wall_s"] > 0
    params, peak = m["params"], m["peak_tensor_MiB"]
    reported = m
    if model == "field_shared":
        refit = read(job / "metrics.json")
        assert refit["checkpoint_sha256"] == digest(job / "refit.pt")
        assert refit["data_sha256"] == m["data_sha256"] and refit["n_train"] == len(tr)
        assert refit.get("seed", 43) == seed and refit.get("device", "cuda:0") == m["device"]
        assert refit["n_head_weights"] == 14 * len(data["species"])
        assert refit["parent_epoch"] == m["selected_epoch"] and refit["affine_constants"] == 1
        ck = torch.load(job / "refit.pt", weights_only=True, map_location="cpu")
        orig = torch.load(base / "best.pt", weights_only=True, map_location="cpu")
        assert ck["readout"] == "element" and ck["parent_sha256"] == m["checkpoint_sha256"]
        assert ck["elements"] == orig["elements"] == data["species"].tolist()
        assert ck["state_dict"]["quadratic_weights"].shape == (len(data["species"]), 10)
        for key, param in orig["state_dict"].items():
            if key.startswith("base.field."):
                assert torch.equal(param, ck["state_dict"][key])
        params += ck["state_dict"]["quadratic_weights"].numel()
        peak = max(peak, refit["refit_peak_tensor_MiB"])
        np.testing.assert_allclose(timing["wall_seconds"], timing["backbone_seconds"] + timing["refit_seconds"])
        assert timing["backbone_seconds"] >= read(base / "timing.json")["wall_seconds"]
        assert timing["refit_seconds"] > 0
        reported = refit["splits"]
    with np.load(job / "test_predictions.npz") as pred:
        np.testing.assert_array_equal(frame[te], pred["frame_idx"])
        pe = pred["energy_eV"]
        pf = pred["force_eV_A"].astype(float)
    assert pe.shape == data["energy"].shape and pf.shape == data["force"].shape
    de = pe - data["energy"]
    df = pf - data["force"]
    per_frame = np.stack((np.abs(de), np.abs(df).mean((1, 2)), np.square(df).mean((1, 2))))
    metrics = per_frame.mean(axis=1)
    metrics[2] = np.sqrt(metrics[2])
    np.testing.assert_allclose(metrics, [reported["test"][k] for k in ERRORS], rtol=1e-8, atol=1e-9)
    row = dict(panel=panel, atoms=m["atoms"], seed=seed, model=model, params=params,
               selected_backbone_epoch=m["selected_epoch"], wall_s=timing["wall_seconds"],
               peak_tensor_MiB=peak, data_sha256=data["sha"], train_order_sha256=order.hexdigest(),
               checkpoint_sha256=digest(job / ("refit.pt" if model == "field_shared" else "best.pt")),
               source=str(job.relative_to(ROOT)))
    for split in ("val", "test"):
        row.update({f"{split}_{k}": reported[split][k] for k in ERRORS})
    row.update({f"before_refit_test_{k}": m["test"][k] if model == "field_shared" else None for k in ERRORS})
    return row, per_frame


def distribution(values):
    v = np.asarray(values)
    return dict(mean=float(v.mean()), min=float(v.min()), max=float(v.max()))


def aggregate(panel, data):
    rows = []
    errors = []
    for seed in SEEDS:
        paired = []
        for model in MODELS:
            row, frame_errors = audit_run(panel, seed, model, data)
            rows.append(row)
            paired.append(frame_errors)
        errors.append(paired)
    # Axes: seed, model, metric, test frame. The third metric stores per-frame
    # MSE here so each replicate gives an RMSE over the resampled components.
    errors = np.stack(errors)
    test = errors.mean(axis=-1)
    test[:, :, 2] = np.sqrt(test[:, :, 2])
    paired_diff = test[:, 0] - test[:, 1]
    stats = {}
    for name in MODELS:
        model_rows = [r for r in rows if r["model"] == name]
        stats[name] = {k:distribution([r[k] for r in model_rows]) for k in
                       ("wall_s", "peak_tensor_MiB", *[f"test_{k}" for k in ERRORS])}
        if name == "field_shared":
            stats[name]["before_readout_refit"] = {k:distribution([r[f"before_refit_test_{k}"] for r in model_rows])
                                                    for k in ERRORS}

    # Circular moving blocks retain neighbors in time; use identical sampled
    # indices for both models and all seeds to preserve the paired design.
    n = len(data["te"])
    block = 4
    rng = np.random.default_rng(20261128)
    starts = rng.integers(n, size=(4096, (n + block-1)//block))
    frame_ids = ((starts[...,None] + np.arange(block)) % n).reshape(len(starts), -1)[:, :n]
    boot = np.take(errors, frame_ids, axis=-1).mean(axis=-1)
    boot[:, :, 2] = np.sqrt(boot[:, :, 2])
    boot_diff = (boot[:, 0] - boot[:, 1]).mean(axis=0)
    paired = {}
    for i, name in enumerate(ERRORS):
        diff = paired_diff[:, i]
        paired[name] = {**distribution(diff), "delta_by_seed":diff.tolist(),
                        "field_better_seeds":int((diff < 0).sum()),
                        "field_better_frames_by_seed":(errors[:, 0, i] < errors[:, 1, i]).sum(axis=1).tolist(),
                        "frame_block_bootstrap_95pct":np.quantile(boot_diff[i], [.025,.975]).tolist()}
    ratio = [rows[i]["wall_s"] / rows[i+1]["wall_s"] for i in range(0, len(rows), 2)]
    baseline = dict(energy_mae_eV=float(np.abs(data["energy"] - data["mean_energy"]).mean()),
                    force_mae_eV_A=float(np.abs(data["force"]).mean()),
                    force_rmse_eV_A=float(np.mean(data["force"]**2)**.5))
    return rows, dict(models=stats, delta_field_minus_painn=paired, wall_ratio_field_over_painn=distribution(ratio),
                      wall_ratio_by_seed=ratio, mean_energy_zero_force=baseline)


def main():
    all_rows = []
    report = dict(seeds=SEEDS, test_frames=64, train_frames=256, validation_frames=32,
                  bootstrap="4096 paired circular moving-block resamples of four successive test frames. "
                            "Intervals apply to the mean metric difference conditional on the three trained seeds.",
                  panels={})
    for panel in PANELS:
        rows, panel_report = aggregate(panel, panel_data(panel))
        all_rows.extend(rows)
        report["panels"][panel] = panel_report
    OUT.mkdir(parents=True, exist_ok=True)
    tmp = OUT / "summary.csv.tmp"
    with tmp.open("w", newline="") as out:
        writer = csv.DictWriter(out, fieldnames=all_rows[0].keys())
        writer.writeheader()
        writer.writerows(all_rows)
    tmp.replace(OUT / "summary.csv")
    tmp = OUT / "summary.json.tmp"
    tmp.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    tmp.replace(OUT / "summary.json")
    print(f"Verified {len(all_rows)} runs from {len(PANELS)} panels.")


if __name__ == "__main__":
    main()
