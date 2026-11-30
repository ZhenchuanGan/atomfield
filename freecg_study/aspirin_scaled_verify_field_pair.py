"""Deploy a completely replaced 32-channel head and compare the two frozen fields."""
import argparse
import fcntl
import json
import multiprocessing as mp
from pathlib import Path

import numpy as np
import torch

from prepare_large_benchmark import EV_PER_KCAL_MOL
from .aspirin_scaled_model import ScaledAtomField
from .aspirin_scaled_readout import load_snapshot
from .aspirin_scaled_verify_refit import atomic_npz, differences, head_columns, split_data
from .train import atomic_json, atomic_torch, digest


def load_head(checkpoint, folder):
    snapshot, checkpoint_sha = load_snapshot(checkpoint)
    cfg = snapshot["config"]
    data, types = split_data(cfg)
    energy_mean = data.y[data.train].mean()
    if cfg["energy_center_kcal_mol"] != float(data.center + energy_mean):
        raise ValueError("Model and data use different molecular energy references")

    fit_path = folder / "mixed.npz"
    with np.load(fit_path, allow_pickle=False) as fit:
        for key, reference in (("source_sha256", data.sha), ("split_sha256", cfg["split_sha256"]),
                               ("checkpoint_sha256", checkpoint_sha)):
            if fit[key].item() != reference:
                raise ValueError(f"Different {key} in fitted readout")
        np.testing.assert_array_equal(fit["train_rows"], data.train)
        np.testing.assert_array_equal(fit["val_rows"], data.val)
        ids = fit["channel_ids"]
        np.testing.assert_array_equal(ids, torch.linspace(0, 511, 32).round().long().numpy())
        columns = head_columns(512, ids, "mixed")
        coefficients = fit["weights"].astype(np.float64).reshape(len(cfg["elements"]), len(columns))
        bias_eV = float(fit["intercept_eV"])
        ridge = float(fit["ridge"])
        matrix = (fit["val_energy"], fit["val_force"].reshape(len(data.val), len(data.z), 3))

    original = snapshot["weights"]
    weights = {key: val.double() if val.is_floating_point() else val
               for key, val in original.items()}
    if len(np.unique(columns)) != len(columns) or coefficients.size != 5040:
        raise ValueError("Incorrect column ordering or head dimension")
    if not np.isfinite(coefficients).all() or not np.isfinite(bias_eV):
        raise FloatingPointError("Nonfinite readout weights")
    coeff = torch.zeros_like(weights["coeff"])
    coeff[:, columns] = torch.from_numpy(coefficients)
    active = torch.zeros(coeff.shape[1], dtype=torch.bool)
    active[columns] = True
    if coeff[:, ~active].count_nonzero() or not torch.equal(coeff[:, columns], torch.from_numpy(coefficients)):
        raise AssertionError("Failed full head replacement")
    weights.update(coeff=coeff, intercept=coeff.new_tensor(bias_eV / cfg["energy_scale_eV"]))
    for key in original.keys() - {"coeff", "intercept"}:
        if not torch.equal(weights[key], original[key].to(weights[key])):
            raise AssertionError(f"Field changed during head replacement: {key}")
    truth = ((data.y[data.val] - energy_mean) * EV_PER_KCAL_MOL,
             data.force[data.val].astype(np.float64) * EV_PER_KCAL_MOL)
    info = dict(checkpoint_sha256=checkpoint_sha, fit_sha256=digest(fit_path),
                source_sha256=data.sha, split_sha256=cfg["split_sha256"],
                epoch=snapshot["epoch"], channel_ids=ids.tolist(), fitted_coefficients=coefficients.size,
                intercept_eV=bias_eV, relative_ridge=ridge, energy_center_kcal_mol=cfg["energy_center_kcal_mol"],
                field_and_normalization_unchanged=True, unselected_coefficients_zero=True)
    return cfg, weights, info, types, data, truth, matrix


def predict_frame(i):
    coords = torch.from_numpy(_POSITIONS[i:i+1]).to(_MODEL.coeff).requires_grad_()
    if _DOUBLE_HEAD is None:
        energy = _MODEL(_TYPES, coords) * _SCALE
    else:
        ids, pairs, means, scales, coeff, intercept = _DOUBLE_HEAD
        # Promote the four raw field samples before probe subtraction or any readout operation.
        samples = _MODEL.atomic_fields(_TYPES, coords).double().index_select(-1, ids)
        center = samples[:, :1]
        raw = torch.cat((center, samples[:, 1:] - center), dim=1).transpose(1, 2)
        h, fine, mid, coarse = ((raw - means) / scales).unbind(-2)
        features = torch.cat((h, h[..., pairs[0]] * h[..., pairs[1]], fine, mid, coarse,
                              (h.unsqueeze(-1) * mid.unsqueeze(-2)).flatten(-2)), dim=-1)
        energy = ((features * coeff).sum((-1, -2)) + intercept) * _SCALE
    force, = torch.autograd.grad(-energy.sum(), coords)
    return i, energy.item(), force[0].numpy()


def predict(weights, cfg, data, types, dtype, workers, *, double_head_ids=None):
    # A single-threaded parent constructs the read-only model before fork.
    global _POSITIONS, _MODEL, _TYPES, _SCALE, _DOUBLE_HEAD
    _POSITIONS, _TYPES, _SCALE = data.pos[data.val], types, cfg["energy_scale_eV"]
    _MODEL = ScaledAtomField(len(cfg["elements"]), cfg["channels"], cfg["cutoff_A"]).to(dtype)
    _MODEL.load_state_dict(weights)
    _MODEL.requires_grad_(False).eval()
    _DOUBLE_HEAD = None
    if double_head_ids is not None:
        ids = torch.as_tensor(double_head_ids, dtype=torch.long)
        pairs = torch.triu_indices(len(ids), len(ids))
        columns = torch.from_numpy(head_columns(cfg["channels"], ids.numpy(), "mixed"))
        _DOUBLE_HEAD = (ids, pairs, weights["feature_mean"][types].index_select(-1, ids).double(),
                        weights["feature_std"][types].index_select(-1, ids).double(),
                        weights["coeff"][types].index_select(-1, columns).double(), weights["intercept"].double())
    energies = np.empty(len(data.val))
    forces = np.empty((len(data.val), len(types), 3))
    with mp.get_context("fork").Pool(workers) as pool:
        for i, energy, force in pool.imap_unordered(predict_frame, range(len(data.val))):
            energies[i], forces[i] = energy, force
    if not np.isfinite(energies).all() or not np.isfinite(forces).all():
        raise FloatingPointError("Nonfinite direct predictions")
    return energies, forces


def replay(checkpoint, folder, workers, *, record_roundoff=False):
    torch.set_num_threads(1)
    cfg, weights, info, types, data, truth, matrix = load_head(checkpoint, folder)
    report = dict(info, precision={}, matrix_differences={})
    prediction_file = folder / "direct_predictions.npz"
    locked_file = folder / "mixed_only_locked.pt"
    report_file = folder / "direct.json"
    if report_file.exists():
        previous = json.loads(report_file.read_text())
        if any(previous[key] != value for key, value in info.items()):
            raise ValueError("Existing deployment used a different head or source")
        if (prediction_file.is_file() and locked_file.is_file()
                and previous["predictions_sha256"] == digest(prediction_file)
                and previous["locked_sha256"] == digest(locked_file)):
            if not record_roundoff and previous.get("fp64_matches_matrix_at_1e_6") is False:
                raise ValueError("Stored FP64 deployment exceeds the 1e-6 matrix tolerance")
            print(f"Verified existing replay in {folder}", flush=True)
            return
    arrays = dict(val_rows=data.val, reference_energy=truth[0], reference_force=truth[1])
    for label, dtype in (("fp64", torch.float64), ("fp32", torch.float32)):
        energy, force = predict(weights, cfg, data, types, dtype, workers)
        delta = differences((energy, force), matrix)
        report["matrix_differences"][label] = delta
        if label == "fp64":
            agrees = delta["max_abs_energy_eV"] <= 1e-6 and delta["max_abs_force_eV_A"] <= 1e-6
            report["fp64_matches_matrix_at_1e_6"] = agrees
            if not agrees and not record_roundoff:
                raise ArithmeticError(f"Direct FP64 replay exceeds the 1e-6 matrix tolerance: {delta}")
            if not agrees:
                print("Direct and matrix predictions differ beyond 1e-6; retaining both measurements", flush=True)
        metrics = dict(energy_mae_eV=float(np.abs(energy - truth[0]).mean()),
                       force_mae_eV_A=float(np.abs(force - truth[1]).mean()))
        report["precision"][label] = metrics
        arrays[label + "_energy"] = energy
        arrays[label + "_force"] = force
        print(folder.name, label, metrics, "matrix", delta, flush=True)
    atomic_npz(prediction_file, **arrays)
    deploy_config = dict(cfg, precision="float64", base_checkpoint_precision=cfg["precision"])
    atomic_torch(locked_file, dict(weights=weights, config=deploy_config, epoch=info["epoch"],
                                   fit=info, metrics=dict(val=report["precision"]["fp64"])))
    report["predictions_sha256"] = digest(prediction_file)
    report["locked_sha256"] = digest(locked_file)
    atomic_json(report_file, report)


def replay_mixed_arithmetic(checkpoint, folder, workers):
    """Keep the complete field forward and backward in FP32, all readout calculations in FP64."""
    torch.set_num_threads(1)
    cfg, weights, info, types, data, truth, matrix = load_head(checkpoint, folder)
    energy, force = predict(weights, cfg, data, types, torch.float32, workers, double_head_ids=info["channel_ids"])
    metrics = dict(energy_mae_eV=float(np.mean(np.abs(energy - truth[0]))),
                   force_mae_eV_A=float(np.mean(np.abs(force - truth[1]))))
    report = dict(info, arithmetic="FP32 field sampling and field backward; FP64 probe differences, standardization, features, and readout",
                  n_frames=len(energy), metrics=metrics, matrix_differences=differences((energy, force), matrix))
    atomic_npz(folder / "mixed_precision_predictions.npz", val_rows=data.val, energy=energy, force=force)
    atomic_json(folder / "mixed_precision.json", report)
    print("FP32 field, FP64 readout", metrics, report["matrix_differences"], flush=True)


def compare_predictions(folders, names, output, difference, *, same_field=False):
    reports = [json.loads((folder / "direct.json").read_text()) for folder in folders]
    if same_field and reports[0]["checkpoint_sha256"] != reports[1]["checkpoint_sha256"]:
        raise ValueError("Readout comparison requires the same frozen field checkpoint")
    for key in ("source_sha256", "split_sha256", "channel_ids", "energy_center_kcal_mol", "fitted_coefficients"):
        if reports[0][key] != reports[1][key]:
            raise ValueError(f"Field pair disagrees on {key}")
    payloads = []
    for folder, report in zip(folders, reports):
        archive = folder / "direct_predictions.npz"
        if digest(archive) != report["predictions_sha256"]:
            raise ValueError("Prediction hash mismatch")
        with np.load(archive, allow_pickle=False) as file:
            payloads.append(dict(file))
    first, later = payloads
    for key in ("val_rows", "reference_force", "reference_energy"):
        np.testing.assert_array_equal(first[key], later[key])
    n = len(first["val_rows"])
    draws = np.random.default_rng(43088).integers(n, size=(20000, n))
    summary = dict(channel_ids=reports[0]["channel_ids"], n_validation=n,
                   split_sha256=reports[0]["split_sha256"], sources=dict(zip(names, reports)),
                   difference=difference,
                   uncertainty="Paired bootstrap of validation configurations, conditional on this split, seed and fitted weights; assumes exchangeable frames.",
                   precision={})
    for dtype in ("fp64", "fp32"):
        stats = {}
        for target in ("energy", "force"):
            frame_errors = [np.abs(data[dtype + "_" + target] - data["reference_" + target]).reshape(n, -1).mean(1)
                            for data in payloads]
            diff = frame_errors[0] - frame_errors[1]
            stats[target] = {
                names[0] + "_mae": float(frame_errors[0].mean()),
                names[1] + "_mae": float(frame_errors[1].mean()),
                "delta_mean": float(diff.mean()),
                "delta_median": float(np.median(diff)),
                "delta_mean_percentile95": np.quantile(diff[draws].mean(1), [.025, .975]).tolist(),
                names[1] + "_wins": int(np.sum(diff > 0)),
                names[0] + "_wins": int(np.sum(diff < 0)),
                "ties": int(np.sum(diff == 0)), "per_frame_delta": diff.tolist(),
            }
        summary["precision"][dtype] = stats
    atomic_json(output, summary)
    for dtype, entries in summary["precision"].items():
        for k, v in entries.items():
            print(dtype, k, {a: b for a, b in v.items() if a != "per_frame_delta"}, flush=True)


def compare(root):
    """Paired validation for the original initialization versus epoch-88 comparison."""
    names = ("initial", "epoch88")
    compare_predictions(tuple(root / name for name in names), names, root / "paired_validation.json",
                        "frozen initial minus frozen epoch 88; positive indicates improved accuracy after field training")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="mode", required=True)
    arm = sub.add_parser("replay")
    arm.add_argument("checkpoint", type=Path)
    arm.add_argument("folder", type=Path)
    arm.add_argument("--workers", type=int, default=5)
    arm.add_argument("--record-roundoff", action="store_true",
                     help="Keep measured predictions when FP64 differs from the matrix; record tolerance result.")
    mixed = sub.add_parser("mixed-precision")
    mixed.add_argument("checkpoint", type=Path)
    mixed.add_argument("folder", type=Path)
    mixed.add_argument("--workers", type=int, default=5)
    ridge = sub.add_parser("compare-readouts")
    ridge.add_argument("baseline", type=Path)
    ridge.add_argument("selected", type=Path)
    pair = sub.add_parser("compare")
    pair.add_argument("folder", type=Path)
    args = parser.parse_args()
    if args.mode == "replay":
        if args.workers < 1:
            parser.error("--workers must be positive")
        with (args.folder / "direct.lock").open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            replay(args.checkpoint, args.folder, args.workers, record_roundoff=args.record_roundoff)
    elif args.mode == "mixed-precision":
        if args.workers < 1:
            parser.error("--workers must be positive")
        replay_mixed_arithmetic(args.checkpoint, args.folder, args.workers)
    elif args.mode == "compare-readouts":
        compare_predictions((args.baseline, args.selected), ("baseline", "selected"),
                            args.selected / "paired_validation.json",
                            "Baseline minus selected readout MAE, paired on the same frozen field.",
                            same_field=True)
    else:
        compare(args.folder)
