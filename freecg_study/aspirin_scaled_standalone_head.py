"""Fit the same 32-channel mixed head from zero to any frozen C512 aspirin field."""
import argparse
import fcntl
import hashlib
import json
from pathlib import Path
from time import monotonic

import numpy as np

from prepare_large_benchmark import EV_PER_KCAL_MOL
from .aspirin_scaled_fit_readout import RIDGES, errors, force_moments, read_columns, solutions
from .aspirin_scaled_readout import load_snapshot
from .train import Data, atomic_json


def run(checkpoint, features, out):
    start = monotonic()
    state, sha = load_snapshot(checkpoint)
    cfg = state["config"]
    data = Data("rMD17", "aspirin")
    tr, va = data.train, data.val
    ids = np.r_[tr, va]
    split_sha = hashlib.sha256(np.r_[tr, va, data.test].astype("<i8").tobytes()).hexdigest()
    np.testing.assert_array_equal(cfg["train_rows"], tr)
    np.testing.assert_array_equal(cfg["val_rows"], va)
    np.testing.assert_array_equal(np.load(features/"ids.npy"), ids)
    settings = json.loads((features/"manifest.json").read_text())["settings"]
    provenance = dict(source_sha256=data.sha, split_sha256=split_sha, checkpoint_sha256=sha)
    if (any(settings[k] != v for k, v in provenance.items()) or cfg["source_sha256"] != data.sha
            or cfg["split_sha256"] != split_sha or settings["epoch"] != state["epoch"]):
        raise ValueError("Feature, checkpoint, and training data provenance must match")
    channels = np.load(features/"channels.npy")
    np.testing.assert_array_equal(channels, settings["channels"])
    np.testing.assert_array_equal(channels, np.linspace(0, 511, 32).round().astype(int))
    if cfg["channels"] != 512 or len(tr) != 950 or len(va) != 50:
        raise ValueError("Expected the C512 aspirin 950/50 split")
    if (out/"fit.json").exists() and (out/"mixed.npz").exists():
        previous = json.loads((out/"fit.json").read_text())
        with np.load(out/"mixed.npz") as cached:
            if any(previous[k] != v or cached[k].item() != v for k, v in provenance.items()):
                raise ValueError("Existing fit belongs to a different field or split")
            np.testing.assert_array_equal(channels, cached["channel_ids"])
        if previous["relative_ridge_grid"] != list(RIDGES):
            raise ValueError("Existing fit used a different ridge grid")
        print(f"Already verified {out/'fit.json'}")
        return
    elements, species = np.unique(data.z, return_inverse=True)
    np.testing.assert_array_equal(elements, cfg["elements"])
    h = np.load(features/"h.npy", mmap_mode="r")
    dh = np.load(features/"dh.npy", mmap_mode="r")
    atoms = len(species)
    if (h.shape != (len(ids), atoms, 4, len(channels)) or dh.shape != (len(ids), atoms, 3, *h.shape[1:])
            or h.dtype != np.float64 or dh.dtype != np.float64):
        raise ValueError("Expected float64 per-atom normalized features and negative derivatives")

    energy_scale = cfg["energy_scale_eV"]
    energy = (data.y[ids]+(data.center-cfg["energy_center_kcal_mol"]))*EV_PER_KCAL_MOL
    force = data.force[ids].astype(np.float64).reshape(len(ids), -1)*EV_PER_KCAL_MOL
    x, j = read_columns(h, dh, species, mixed=True, scale=energy_scale)
    if x.shape[1] != 5040:
        raise ValueError("Expected 5,040 coefficients for the fixed mixed head")
    print(f"Loaded and formed the 5,040 mixed columns in {monotonic()-start:.1f}s", flush=True)
    partition = np.random.default_rng(923).permutation(len(tr))
    fit, select = np.sort(partition[:800]), np.sort(partition[800:])
    train, val = np.arange(len(tr)), np.arange(len(tr), len(ids))
    gf, rf = force_moments(j, force, fit, cfg["force_scale_eV_A"], cfg["force_weight"])
    gs, rs = force_moments(j, force, select, cfg["force_scale_eV_A"], cfg["force_weight"])
    inner_spectrum, spectrum = {}, {}
    grid = {}
    best_score = np.inf
    # Each tested model is an absolute readout, with zero contribution from any original head.
    for ridge, w, b in solutions(x, energy, fit, gf, rf, energy_scale, RIDGES, spectrum=inner_spectrum):
        ep = x[select] @ w + b
        fp = j[select] @ w
        score = errors(energy[select]-ep, force[select]-fp)
        grid[str(ridge)] = score
        if score["joint_loss_kcal"] < best_score:
            best_score = score["joint_loss_kcal"]
            chosen = ridge
            inner_energy, inner_force = ep, fp
    if not np.isfinite(best_score):
        raise FloatingPointError("No finite candidate on internal validation rows")
    _, w, b = next(solutions(x, energy, train, gf+gs, rf+rs, energy_scale, [chosen], spectrum=spectrum))
    ep, fp = x@w+b, j@w
    if not np.isfinite(ep).all() or not np.isfinite(fp).all():
        raise FloatingPointError("Nonfinite final predictions")
    tmp = out/"mixed.tmp.npz"
    np.savez(tmp, **provenance, weights=w, intercept_eV=b, channel_ids=channels, train_rows=tr,
             val_rows=va, inner_fit_rows=ids[fit], inner_select_rows=ids[select], ridge=chosen,
             inner_energy=inner_energy, inner_force=inner_force.reshape(len(select), atoms, 3),
             train_energy=ep[train], train_force=fp[train].reshape(len(train), atoms, 3),
             val_energy=ep[val], val_force=fp[val].reshape(len(val), atoms, 3),
             reference_val_energy=energy[val], reference_val_force=force[val].reshape(len(val), atoms, 3))
    tmp.replace(out/"mixed.npz")
    result = dict(**provenance, epoch=state["epoch"], strategy="from zero, no retained readout coefficients",
                  coefficients=len(w), intercept_eV=b, largest_abs_coefficient=np.abs(w).max(),
                  energy_scale_eV=energy_scale, force_scale_eV_A=cfg["force_scale_eV_A"],
                  force_weight=cfg["force_weight"], inner_seed=923, inner_fit=800, inner_holdout=150,
                  training_frames=len(tr), validation_frames=len(va), channel_ids=channels.tolist(),
                  relative_ridge_grid=list(RIDGES), selection_metric="joint_loss_kcal on inner_holdout only",
                  inner_grid=grid, selected_ridge=chosen, selected_at_grid_edge=chosen in (min(RIDGES), max(RIDGES)),
                  gram_spectrum_internal=inner_spectrum, gram_spectrum_refit=spectrum,
                  regularized_gram_condition_upper_bound=(1+chosen)/chosen,
                  note="Gram eigenvalues are for the column-normalized, profiled energy and force design before ridge.",
                  train=errors(energy[train]-ep[train], force[train]-fp[train]),
                  validation=errors(energy[val]-ep[val], force[val]-fp[val]),
                  elapsed_seconds=monotonic()-start)
    atomic_json(out/"fit.json", result)
    print(f"Ridge {chosen}, validation {result['validation']}, time {monotonic()-start:.1f}s", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("features", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    with (args.output/"solve.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        run(args.checkpoint, args.features, args.output)
