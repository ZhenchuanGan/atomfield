"""Fit matched frozen-field readouts with native scale differences or Newton divided differences."""
import argparse
import fcntl
import json
from pathlib import Path
from time import monotonic

import numpy as np

from prepare_large_benchmark import EV_PER_KCAL_MOL
from .aspirin_scaled_fit_readout import pooled_columns
from .aspirin_scaled_readout import load_snapshot
from .aspirin_scaled_verify_refit import split_data
from .aspirin_scaled_weak_ridge import (
    ANCHOR, RIDGES, estimates, group_factor, per_fit_scores, save_model, spectral_path,
)
from .train import atomic_json


VARIANCES = np.square([0., .25, .50, .85])
DEPLOYMENT_GRID = (1e-10, 1e-12, 1e-13, 1e-14, 1e-15, 1e-16, 1e-17, 1e-19, 1e-23)


def probe_map(basis):
    """Rows are outputs; columns are center followed by the three raw differences."""
    matrix = np.eye(len(VARIANCES))
    if basis == "recentered":
        return matrix
    # Each nonzero-width value equals center plus its own difference.
    differences = matrix.copy()
    differences[:, 0] = 1.
    for order in range(1, len(VARIANCES)):
        widths = VARIANCES[order:] - VARIANCES[:-order]
        differences = np.diff(differences, axis=0) / widths[:, None]
        matrix[order] = differences[0]
    return matrix


def normalize_for_frames(raw, types, rows):
    kinds = np.unique(types)
    means, stds = [], []
    for z in kinds:
        local = raw[rows][:, types == z]
        mean = local.mean(axis=(0, 1))
        std = np.sqrt(np.square(local - mean).mean(axis=(0, 1)))
        floor = .02 * np.sqrt(np.square(std).mean(-1, keepdims=True))
        means.append(mean)
        stds.append(np.maximum(1e-7, np.maximum(std, floor)))
    return np.stack(means), np.stack(stds)


def scale_correlations(raw, types, rows):
    """Each correlation is over training configurations and atoms of one element."""
    matrices = []
    for z in np.unique(types):
        local = raw[rows][:, types == z].reshape(-1, raw.shape[-2], raw.shape[-1])
        matrices.extend(np.corrcoef(local[:, :, k].T) for k in range(local.shape[-1]))
    corr = np.stack(matrices)
    pairs = np.abs(corr[:, (1, 1, 2), (2, 3, 3)])
    return dict(training_frames=len(rows), element_channel_groups=len(corr),
                probe_pairs=pairs.size, median_absolute_probe_pair_correlation=float(np.median(pairs)),
                median_four_response_correlation_condition=float(np.median(np.linalg.cond(corr))))


def pooled_design(raw, derivative, matrix, previous_std, types, mean, std, size, energy_scale):
    """Unscale the cached normalized Jacobian, transform probe axes, then form atom products."""
    atoms = len(types)
    x = np.empty((size, 5040))
    j = np.empty((size, 3 * atoms, 5040))
    atom_scale = previous_std[types]
    norm_scale = std[types]
    norm_mean = mean[types]
    for begin in range(0, size, 4):
        ix = slice(begin, min(size, begin + 4))
        local = (raw[ix] - norm_mean) / norm_scale
        unscaled_dh = derivative[ix] * atom_scale
        dj = np.einsum("pq,...qc->...pc", matrix, unscaled_dh) / norm_scale
        x[ix], j[ix] = pooled_columns(local, dj, types, mixed=True)
        x[ix] *= energy_scale
        j[ix] *= energy_scale
    return x, j


def run(checkpoint, features, baseline, out, basis, *, epoch=180, baseline_checkpoint_sha=None):
    start = monotonic()
    state, sha = load_snapshot(checkpoint)
    cfg = state["config"]
    data, species = split_data(cfg)
    types = species.numpy()
    if state["epoch"] != epoch or cfg["channels"] != 512:
        raise ValueError(f"Expected the locked epoch-{epoch} C512 field")
    ids = np.r_[data.train, data.val]
    nt = len(data.train)
    train, val = np.arange(nt), np.arange(nt, len(ids))
    meta = dict(source_sha256=data.sha, split_sha256=cfg["split_sha256"], checkpoint_sha256=sha)
    settings = json.loads((features / "manifest.json").read_text())["settings"]
    channels = np.load(features / "channels.npy")
    np.testing.assert_array_equal(np.load(features / "ids.npy"), ids)
    np.testing.assert_array_equal(channels, settings["channels"])
    np.testing.assert_array_equal(channels, np.linspace(0, 511, 32).round().astype(int))
    if settings["epoch"] != epoch or any(settings[k] != value for k, value in meta.items()):
        raise ValueError("Feature provenance mismatch")
    order = np.random.default_rng(923).permutation(nt)
    fit, hold = np.sort(order[:800]), np.sort(order[800:])
    with np.load(baseline / "mixed.npz", allow_pickle=False) as record:
        for k, value in dict(meta, checkpoint_sha256=baseline_checkpoint_sha or sha).items():
            if record[k].item() != value:
                raise ValueError("Baseline provenance mismatch")
        for key, positions in (("train_rows", train), ("val_rows", val),
                               ("inner_fit_rows", fit), ("inner_select_rows", hold)):
            np.testing.assert_array_equal(record[key], ids[positions])
    h = np.load(features / "h.npy", mmap_mode="r")
    dh = np.load(features / "dh.npy", mmap_mode="r")
    old_mean = state["weights"]["feature_mean"].double().numpy()[:, :, channels]
    old_std = state["weights"]["feature_std"].double().numpy()[:, :, channels]
    matrix = probe_map(basis)
    raw = np.einsum("pq,...qc->...pc", matrix, h * old_std[types] + old_mean[types])
    e = (data.y[ids] + (data.center - cfg["energy_center_kcal_mol"])) * EV_PER_KCAL_MOL
    f = data.force[ids].astype(np.float64).reshape(len(ids), -1) * EV_PER_KCAL_MOL
    energy_scale = cfg["energy_scale_eV"]
    force_factor = np.sqrt(cfg["force_weight"] / f.shape[1]) / cfg["force_scale_eV_A"]
    nrows = f.shape[1] + 1
    inner_mean, inner_std = normalize_for_frames(raw, types, fit)
    full_mean, full_std = normalize_for_frames(raw, types, train)
    out.mkdir(exist_ok=True, parents=True)
    atomic_json(out / "scale_correlations.json", dict(**meta, basis=basis, **scale_correlations(raw, types, train)))
    tmp = out / "normalization.tmp.npz"
    np.savez(tmp, newton_matrix=matrix, variances=VARIANCES, mean=full_mean, std=full_std,
             inner_mean=inner_mean, inner_std=inner_std, channel_ids=channels, basis=basis,
             train_rows=ids[train], inner_fit_rows=ids[fit], **meta)
    tmp.replace(out / "normalization.npz")
    x, j = pooled_design(raw, dh, matrix, old_std, types, inner_mean, inner_std, nt, energy_scale)
    rf, rm = group_factor(x, j, e, f, fit, energy_scale, force_factor)
    print(f"{basis} inner design and QR done at {monotonic()-start:.1f}s", flush=True)
    wi, bi, dfi, snapshot, si = spectral_path(rf, rm, len(fit) * nrows, RIDGES)
    del rf
    epi, fpi = estimates(x, j, wi, bi)
    del x, j
    it = per_fit_scores(fit, e, f, epi, fpi)
    ih = per_fit_scores(hold, e, f, epi, fpi)
    stats = [dict(train=t, holdout=h, max_abs_weight=float(np.max(np.abs(wi[:, k]))),
                  effective_df=float(dfi[k])) for k, (t, h) in enumerate(zip(it, ih))]
    grid = dict(zip(map(str, RIDGES), stats))
    best = min(range(len(RIDGES)), key=lambda k: ih[k]["joint_loss_kcal"])
    indices = [best, RIDGES.index(ANCHOR)]
    selected = [RIDGES[k] for k in indices]
    atomic_json(out / "inner_path.json", dict(inner_grid=grid, role=basis, selected_ridge=selected[0]))
    print(f"{basis} selected {selected[0]}, inner holdout {ih[best]}", flush=True)
    x, j = pooled_design(raw, dh, matrix, old_std, types, full_mean, full_std, len(ids), energy_scale)
    rf, rm = group_factor(x, j, e, f, train, energy_scale, force_factor)
    full_grid = list(dict.fromkeys(selected + list(DEPLOYMENT_GRID)))
    w, b, df, ss, sf = spectral_path(rf, rm, len(train) * nrows, full_grid)
    ip = [RIDGES.index(lam) for lam in DEPLOYMENT_GRID]
    ap = [full_grid.index(lam) for lam in DEPLOYMENT_GRID]
    tmp = out / "fp32_candidates.tmp.npz"
    np.savez(tmp, ridges=DEPLOYMENT_GRID, inner_weights=wi[:, ip].T, inner_intercept_eV=bi[ip],
             full_weights=w[:, ap].T, full_intercept_eV=b[ap], inner_fit_rows=ids[fit],
             inner_select_rows=ids[hold], train_rows=ids[train], channel_ids=channels, **meta)
    tmp.replace(out / "fp32_candidates.npz")
    # Duplicated selected / anchor penalties share an identical projection.
    main = [full_grid.index(lam) for lam in selected]
    w, b, df = w[:, main], b[main], df[main]
    del rf
    ep, fp = estimates(x, j, w[:, :2], b[:2])
    del x, j
    ts = per_fit_scores(train, e, f, ep, fp)
    vs = per_fit_scores(val, e, f, ep, fp)
    for k, inner_index in enumerate(indices):
        dest = out / "anchor_1e-12" if k else out
        role = basis + ("_anchor_1e-12" if k else "_training_selected")
        save_model(dest, meta, cfg, ids, channels, fit, hold, train, val, e, f, selected[k], w[:, k],
                   b[k], epi[hold, inner_index], fpi[hold, :, inner_index], ep[:, k], fp[:, :, k],
                   grid, stats[-1], snapshot, ss, df[k], ts[k], vs[k], role, epoch=epoch)
        print(f"{role}: validation {vs[k]}, max |w|={np.max(np.abs(w[:,k])):.4g}", flush=True)
    np.savez(out / "singular_values.npz", inner=si, full=sf)
    print(f"Total {monotonic()-start:.1f}s", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("features", type=Path)
    parser.add_argument("baseline", type=Path, help="Frozen epoch 180 baseline with mixed.npz")
    parser.add_argument("output", type=Path)
    parser.add_argument("--basis", choices=("newton", "recentered"), required=True)
    args = parser.parse_args()
    args.output.mkdir(exist_ok=True, parents=True)
    with (args.output / "solve.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        run(args.checkpoint, args.features, args.baseline, args.output, args.basis)
