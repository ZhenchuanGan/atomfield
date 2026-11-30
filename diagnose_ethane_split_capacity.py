"""Post-hoc capacity of a frozen ethane readout, subject to its original E/F loss."""
import argparse
import json
from pathlib import Path

import numpy as np
import torch
from scipy.optimize import brentq

from benchmark_ethane_m3 import OUT, SEEDS, Potential, Stage, cartesian_metrics, design_features, model_for


def curve_indices(data):
    groups = []
    for name in np.unique(data["curve_id"]):
        keep = np.flatnonzero((data["curve_id"] == name) & (data["angle_deg"] < 360))
        ids = keep[np.argsort(data["angle_deg"][keep])]
        np.testing.assert_allclose(data["angle_deg"][ids], np.arange(0, 360, 15))
        groups.append(ids)
    return np.stack(groups)


def split_component(values, indices):
    # For each shape and each base angle, subtract the mean over the three sectors.
    grouped = values[indices].reshape((len(indices), 3, 8) + values.shape[1:])
    return (grouped - grouped.mean(1, keepdims=True)).reshape(values[indices].shape)


@torch.no_grad()
def scan_features(model, pos):
    chunks = []
    p, q = model.pairs
    for chunk in pos.split(4):
        h = model.field.probe_channels(chunk, model.z, model.zero).squeeze(-2)
        atomic = torch.cat((h, h[..., p] * h[..., q]), dim=-1)
        chunks.append(torch.einsum("bnc,ne->bec", atomic, model.elements).flatten(1))
    return torch.cat(chunks).cpu().numpy()


def rms(values):
    return float(np.sqrt(np.mean(np.square(values))))


def split_metrics(error, target):
    return dict(rmse_meV=1000 * rms(error), r2=1 - float(np.sum(error**2) / np.sum(target**2)))


def column_svd(matrix):
    norms = np.linalg.norm(matrix, axis=0)
    u, s, vt = np.linalg.svd(matrix / norms, full_matrices=False)
    assert s[-1] > s[0] * 1.e-12
    return norms, u, s, vt


def training_contrasts(d, coverage):
    # Two orthonormal contrasts give the squared error of a centered three-angle orbit.
    contrasts = np.array([[1, -1, 0], [1, 1, -2]]) / np.sqrt([[2], [6]])
    with np.load(coverage / "orbit.npz") as data:
        names = data["shape_id"][d.train]
    matrix = np.zeros((2*len(np.unique(names)), len(names)))
    for row, name in enumerate(np.unique(names)):
        ids = np.flatnonzero(names == name)
        ids = ids[np.argsort(d.angle[d.train[ids]])]
        np.testing.assert_allclose(np.diff(d.angle[d.train[ids]]), [120, 120])
        matrix[2*row:2*row+2, ids] = contrasts
    return matrix


def constrained_solution(matrix, target, baseline, transform, radius):
    # w = baseline + transform @ v. In these coordinates the budget is ||v|| <= radius.
    u, s, vt = np.linalg.svd(matrix @ transform, full_matrices=False)
    rhs = u.T @ (target - matrix @ baseline)
    def coefficients(penalty):
        return s * rhs / (s*s + penalty)
    penalty = 0.
    if np.linalg.norm(coefficients(0.)) > radius:
        # Search in log coordinates so small singular values do not set the tolerance.
        def discrepancy(log_penalty):
            return np.linalg.norm(coefficients(np.exp(log_penalty))) - radius
        penalty = np.exp(brentq(discrepancy, -100., 100.))
    return baseline + transform @ (vt.T @ coefficients(penalty))


def diagnose(seed, d, scan, indices, device, coverage):
    folder = coverage / "fits" / "orbit" / "abb" / f"seed{seed}"
    model = Potential(model_for("abb"), d.z).to(device=device, dtype=torch.float64)
    model.load_state_dict(torch.load(folder / "best.pt", weights_only=True, map_location=device))
    model.eval().requires_grad_(False)
    train_x, train_f = design_features(model, d, d.train)
    center = train_x.mean(0)
    np.testing.assert_allclose(center, model.center.cpu(), atol=1.e-11, rtol=1.e-12)
    train_x -= center
    matrix = np.vstack((train_x / d.se, train_f.reshape(-1, 28) / d.force_scale))
    w = model.w.cpu().numpy()
    def training_metrics(head):
        return dict(joint_loss=float(np.sum((matrix @ head - d.y)**2) / len(d.train)),
                    energy_rmse_meV=1000*rms(train_x @ head - d.e[d.train]),
                    force_rmse_eV_per_A=rms(train_f @ head - d.f[d.train]))
    current_train = training_metrics(w)
    stored = np.load(folder / "independent_predictions.npz")["selected_scan_energy"]
    features = scan_features(model, torch.as_tensor(scan["pos"], device=device, dtype=torch.float64))
    replay = float(np.max(np.abs((features-center) @ w - stored)))
    assert replay < 1.e-9
    design = split_component(features, indices).reshape(-1, 28)
    target = split_component(scan["energy"], indices).ravel()
    current = split_metrics(design @ w - target, target)
    scale, u, s, vt = column_svd(matrix)
    transform = vt.T / scale[:, None] / s
    baseline = transform @ (u.T @ d.y)
    residual = np.linalg.norm(matrix @ baseline - d.y)**2
    base_loss = current_train["joint_loss"] * len(d.train)
    scale_d, ud, sd, vtd = column_svd(design)
    oracle = (vtd.T @ ((ud.T @ target) / sd)) / scale_d
    free = split_metrics(design @ oracle - target, target)
    free.update(training=training_metrics(oracle), condition=float(sd[0]/sd[-1]))
    groups = np.repeat(np.arange(len(indices)), indices.shape[1])
    contrasts = training_contrasts(d, coverage)
    test_x, test_f = design_features(model, d, d.test)
    def test_metrics(head):
        return cartesian_metrics(d, d.test, (test_x-center) @ head, test_f @ head)
    def correct_minima(head):
        pred = ((features-center) @ head)[indices]
        return int(np.sum(pred.argmin(axis=1) == scan["energy"][indices].argmin(axis=1)))
    budgets = {}
    for factor in (1., 1.1):
        cap = base_loss * factor
        radius = np.sqrt(cap - residual)
        head = constrained_solution(design, target, baseline, transform, radius)
        training = training_metrics(head)
        assert training["joint_loss"] <= cap / len(d.train) + 1.e-7
        full = split_metrics(design @ head - target, target)
        held = np.empty_like(target)
        fold_metrics = []
        for group in np.unique(groups):
            keep = groups != group
            trial = constrained_solution(design[keep], target[keep], baseline, transform, radius)
            held[~keep] = design[~keep] @ trial - target[~keep]
            assert training_metrics(trial)["joint_loss"] <= cap / len(d.train) + 1.e-7
            fold_metrics.append(split_metrics(held[~keep], target[~keep]))
        budgets[str(factor)] = dict(all_four=full, training=training,
                                    held_out_whole_shapes=split_metrics(held, target),
                                    held_out_per_shape=fold_metrics)
        train_only = constrained_solution(contrasts @ train_x, contrasts @ d.e[d.train],
                                          baseline, transform, radius)
        fit = training_metrics(train_only)
        assert fit["joint_loss"] <= cap / len(d.train) + 1.e-7
        budgets[str(factor)]["train_only"] = dict(
            split=split_metrics(design @ train_only-target, target),
            correct_scan_minima_of_four=correct_minima(train_only), training=fit, test=test_metrics(train_only))
    return dict(seed=seed, replay_max_eV=replay, original_training=current_train,
                original_split=current, original_correct_minima_of_four=correct_minima(w),
                original_test=test_metrics(w), unconstrained_all_four=free, budgets=budgets)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--output", type=Path, default=OUT / "coverage/evaluation/split_capacity.json")
    args = parser.parse_args()
    torch.set_num_threads(1)
    coverage = OUT / "coverage"
    d = Stage("angle", 24, args.device, data_path=coverage / "orbit.npz")
    with np.load(coverage / "new_barriers.npz") as scan:
        indices = curve_indices(scan)
        result = dict(
            training="24 orbit-training geometries, centered E + Cartesian F, original normalized squared loss without ridge",
            target="orbit-centered energy on four confirmation shapes, 24 unique angles each",
            units="energy in meV and Cartesian force in eV/angstrom in the RMSE fields",
            split_zero_rmse_meV=1000*rms(split_component(scan["energy"], indices)),
            folds=list(map(str, np.unique(scan["curve_id"]))),
            seeds=[diagnose(seed, d, scan, indices, args.device, coverage) for seed in SEEDS])
    args.output.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
