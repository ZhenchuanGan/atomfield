"""Locked source rows, reference labels and FP32 deployment for the paired aspirin study."""
from copy import deepcopy
import hashlib
import json
from pathlib import Path

import numpy as np
import torch

from prepare_large_benchmark import EV_PER_KCAL_MOL
from .data import OUT, ROOT
from .train import atomic_json


def make_protocol(data):
    """Choose the same rows for both arms and all seeds using only source indices."""
    archive = OUT / "rMD17" / "aspirin"
    with np.load(archive / "splits.npz") as saved:
        for name in ("train", "val", "test"):
            np.testing.assert_array_equal(getattr(data, name), saved["idx_" + name])
    split_sha = hashlib.sha256(
        np.concatenate([data.train, data.val, data.test]).astype("<i8").tobytes()
    ).hexdigest()
    reference = json.loads((archive / "freecg" / "config.json").read_text())
    if data.sha != reference["source_sha256"] or split_sha != reference["split_sha256"]:
        raise ValueError("The data or split differs from the archived FreeCG comparison")

    excluded = {}
    for filename in ("aspirin.npz", "rmd17_aspirin.npz", "rmd17_aspirin_256.npz"):
        path = ROOT / "data" / "large_benchmark" / filename
        with np.load(path) as previous:
            excluded[str(path.relative_to(ROOT))] = previous["source_row"].tolist()
    previous_rows = np.unique(np.concatenate(list(excluded.values())))
    candidates = np.setdiff1d(data.test, previous_rows)

    inner_seed = 923   # Match the existing 800/150 aspirin readout protocol.
    holdout_seed = 20261130
    order = np.random.default_rng(inner_seed).permutation(len(data.train))
    holdout = np.sort(np.random.default_rng(holdout_seed).choice(candidates, 256, replace=False))
    return dict(
        source_sha256=data.sha, split_sha256=split_sha, inner_seed=inner_seed,
        holdout_seed=holdout_seed, train_rows=data.train.tolist(),
        fit_rows=data.train[np.sort(order[:800])].tolist(),
        select_rows=data.train[np.sort(order[800:])].tolist(), holdout_rows=holdout.tolist(),
        excluded_previous_window_rows=excluded, holdout_candidate_count=len(candidates),
        holdout_sampling="256 unique source rows sampled uniformly from sorted eligible official test rows",
    )


def targets(data, rows):
    """Use the FreeCG FP32 kcal/mol labels in eV; the fitted intercept absorbs the energy origin."""
    rows = np.asarray(rows, dtype=np.int64)
    # Data.y already uses the original 950 training energies to fix the common zero.
    return data.y[rows] * EV_PER_KCAL_MOL, data.force[rows].astype(np.float64) * EV_PER_KCAL_MOL


def predict(model, z, xyz, device):
    """Apply the full FP32 energy model and differentiate coordinates; z holds local element IDs."""
    device = torch.device(device)
    if device.type not in ("cuda", "cpu"):
        raise ValueError("Choose an explicit cpu or cuda deployment device")
    if device.type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
    deployed = deepcopy(model).to(device=device, dtype=torch.float32).eval().requires_grad_(False)
    local_z = torch.as_tensor(z, dtype=torch.long, device=device)
    positions = torch.as_tensor(xyz, dtype=torch.float32)
    if local_z.ndim != 1 or local_z.numel() != 21 or positions.shape[1:] != (21, 3):
        raise ValueError("Expected aspirin local element IDs [21] and coordinates [frames,21,3]")
    if not len(positions):
        return np.empty(0, dtype=np.float32), np.empty((0, 21, 3), dtype=np.float32)
    energies, forces = [], []
    with torch.enable_grad(), torch.autocast(device_type=device.type, enabled=False):
        for batch in positions.split(2):
            pos = batch.detach().to(device).requires_grad_(True)
            energy = deployed(local_z, pos)
            force, = torch.autograd.grad(-energy.sum(), pos)
            energies.append(energy.detach().cpu())
            forces.append(force.detach().cpu())
    return torch.cat(energies).numpy(), torch.cat(forces).numpy()


def summarize(output, device_name):
    """Summarize the paired errors from the six locked holdout prediction files."""
    output = Path(output)
    rows, reference_e, reference_f = None, None, None
    seeds = (43, 44, 45)
    arms = ("frozen", "trained")
    per_seed = {}
    paired_deltas = []
    for seed in seeds:
        record, frame_mae = {}, {}
        for arm in arms:
            path = output / f"seed{seed}" / f"{device_name}_{arm}.npz"
            with np.load(path, allow_pickle=False) as raw:
                if rows is None:
                    rows, reference_e, reference_f = (raw[key] for key in
                                                      ("holdout_rows", "target_energy", "target_force"))
                    if rows.ndim != 1 or not len(rows) or len(np.unique(rows)) != len(rows):
                        raise ValueError(f"Expected unique holdout rows in {path}")
                    if reference_e.shape != (len(rows),) or reference_f.shape != (len(rows), 21, 3):
                        raise ValueError(f"Unexpected aspirin reference label dimensions in {path}")
                else:
                    for key, expected in (("holdout_rows", rows), ("target_energy", reference_e),
                                          ("target_force", reference_f)):
                        np.testing.assert_array_equal(raw[key], expected, err_msg=f"{path} differs in {key}")
                e = raw["energy"].astype(np.float64)
                f = raw["force"].astype(np.float64)
                if e.shape != reference_e.shape or f.shape != reference_f.shape:
                    raise ValueError(f"Predictions and targets have different shapes in {path}")
                frame_mae[arm] = np.abs(f - reference_f).mean(axis=(1, 2))
                record[arm] = dict(
                    energy_mae_eV=float(np.abs(e - reference_e).mean()),
                    force_mae_eV_A=float(frame_mae[arm].mean()), ridge=float(raw["ridge"].item()),
                )
                if not np.isfinite(list(record[arm].values())).all():
                    raise ValueError(f"Non-finite error or ridge in {path}")
        delta = frame_mae["trained"] - frame_mae["frozen"]
        record.update(force_delta_eV_A=float(delta.mean()),
                      frame_force_delta_eV_A=delta.tolist(), improved_frames=int(np.count_nonzero(delta < 0)))
        paired_deltas.append(delta)
        per_seed[str(seed)] = record

    # Each sampled unit is one full conformer, used in both arms and all seeds.
    bootstrap_seed = 20261201
    draws = np.random.default_rng(bootstrap_seed).integers(len(rows), size=(10000, len(rows)))
    mean_delta = np.mean(paired_deltas, axis=0)
    for seed, delta in zip(seeds, paired_deltas):
        per_seed[str(seed)]["force_delta_ci95_eV_A"] = np.quantile(delta[draws].mean(1), [.025, .975]).tolist()
    equal_seed_mean = {
        arm: {key: float(np.mean([per_seed[str(seed)][arm][key] for seed in seeds]))
              for key in ("energy_mae_eV", "force_mae_eV_A")}
        for arm in arms
    }
    equal_seed_mean.update(force_delta_eV_A=float(mean_delta.mean()),
                           force_delta_ci95_eV_A=np.quantile(mean_delta[draws].mean(1), [.025, .975]).tolist())
    summary = dict(
        device=device_name, holdout_rows=rows.tolist(), n_holdout=len(rows),
        delta_definition="trained minus frozen; negative values indicate lower trained-field force MAE",
        per_seed=per_seed, equal_seed_mean=equal_seed_mean,
        bootstrap=dict(replicates=len(draws), seed=bootstrap_seed, unit="paired conformer, shared across seeds",
                       interval="percentile 95%; conditional on this random holdout and the three fixed seeds"),
    )
    atomic_json(output / f"{device_name}_summary.json", summary)
    return summary
