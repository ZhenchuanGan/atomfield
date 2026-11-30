"""Refit a frozen peptide field using only the original training E/F labels.

Fit one effective constant because every frame has the same composition.
The primary objective is the equally weighted sum of standardized molecular
energy MSE and force-component MSE used in benchmark_large_training.py.
The auxiliary force-only projection measures the least training force RMSE
obtainable in the same frozen linear readout.
"""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np


ROOT = Path(__file__).resolve().parent
RESULTS = ROOT / "results"
EXPERIMENT = RESULTS / "large_readout"
DATA = ROOT / "data/large_benchmark/ala3_256.npz"
MODELS = ("field_shared", "field_distinct")


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def solve_on_train(features, force_basis, relative_e, forces, e_scale, f_scale, mode):
    """All input rows here must be from the training set."""
    num_frames, num_weights = features.shape
    mean_feature = features.mean(axis=0)
    mean_energy = relative_e.mean()
    centered = features - mean_feature
    components = forces.shape[1] * forces.shape[2]
    # Sum of squared rows divided by num_frames exactly equals the objective.
    force_scale = np.sqrt(components) * f_scale
    matrix = force_basis.reshape(-1, num_weights) / force_scale
    target = forces.ravel() / force_scale
    if mode == "joint":
        matrix = np.vstack((centered / e_scale, matrix))
        target = np.concatenate(((relative_e - mean_energy) / e_scale, target))
    elif mode != "force_only":
        raise ValueError(mode)

    weights, _, rank, singular = np.linalg.lstsq(matrix, target, rcond=None)
    intercept = float(mean_energy - mean_feature @ weights)
    residual = matrix @ weights - target
    optimality = np.linalg.norm(matrix.T @ residual)
    relative_optimality = float(optimality / (singular[0] * np.linalg.norm(target)))
    if relative_optimality > 1e-10:
        raise ArithmeticError(f"Large least-squares stationarity residual {relative_optimality}")

    # Independent solve with explicit intercept and uncentered energies.
    if mode == "joint":
        augmented = np.column_stack((matrix, np.zeros(matrix.shape[0])))
        augmented[:num_frames, :-1] = features / e_scale
        augmented[:num_frames, -1] = 1.0 / e_scale
        target_uncentered = target.copy()
        target_uncentered[:num_frames] = relative_e / e_scale
        raw_solution, _, _, _ = np.linalg.lstsq(augmented, target_uncentered, rcond=None)
        np.testing.assert_allclose(augmented @ raw_solution,
                                   augmented @ np.r_[weights, intercept],
                                   atol=1e-7, rtol=1e-8)

    stats = dict(rank=int(rank), columns=num_weights, singular_values=singular.tolist(),
                 condition_number=float(singular[0] / singular[-1]) if rank == num_weights else None,
                 relative_stationarity_residual=relative_optimality,
                 train_residual_sumsq_per_frame=float(residual @ residual / num_frames))
    return weights, intercept, stats


def scores(pred_e, pred_f, energy, forces, e_scale, f_scale):
    err_e = pred_e - energy
    err_f = pred_f - forces
    norm_pred, norm_ref = np.linalg.norm(pred_f), np.linalg.norm(forces)
    e_mae, f_mae = float(np.abs(err_e).mean()), float(np.abs(err_f).mean())
    e_loss = float(np.mean((err_e / e_scale)**2))
    f_loss = float(np.mean((err_f / f_scale)**2))
    return dict(energy_mae_eV=e_mae, force_mae_eV_A=f_mae,
                force_rmse_eV_A=float(np.sqrt(np.mean(err_f**2))),
                force_norm_ratio=float(norm_pred / norm_ref),
                force_cosine=float(np.vdot(pred_f, forces) / (norm_pred * norm_ref)) if norm_pred else None,
                energy_loss=e_loss, force_loss=f_loss, joint_loss=e_loss + f_loss,
                selection_score=e_mae / e_scale + f_mae / f_scale)


def per_frame_oracle(force_basis, forces):
    """Project each training force onto its own local span with unconstrained coefficients."""
    ranks, residual_squares = [], []
    for basis, labels in zip(force_basis, forces):
        matrix = basis.reshape(-1, basis.shape[-1])
        target = labels.ravel()
        weights, _, rank, _ = np.linalg.lstsq(matrix, target, rcond=None)
        residual = target - matrix @ weights
        residual_squares.append(residual @ residual)
        ranks.append(int(rank))
    residual_ss = float(np.sum(residual_squares))
    unexplained = residual_ss / float(np.vdot(forces, forces))
    return dict(method="independent least squares on each labeled training frame; diagnostic only",
                frames=len(ranks), minimum_rank=min(ranks), maximum_rank=max(ranks),
                minimum_force_rmse_eV_A=float(np.sqrt(residual_ss / forces.size)),
                fraction_reference_squared_norm_in_span=1.0-unexplained, unexplained_fraction=unexplained)


def run(model):
    archive = EXPERIMENT / model / "features.npz"
    original = RESULTS / "large_benchmark/ala3_256" / model
    checkpoint = original / "best.pt"
    saved = json.loads((original / "metrics.json").read_text())
    with np.load(DATA) as data, np.load(archive) as frozen:
        data_hash, checkpoint_hash = sha256(DATA), sha256(checkpoint)
        if str(frozen["data_sha256"].item()) != data_hash or saved["data_sha256"] != data_hash:
            raise ValueError("Source data mismatch")
        if str(frozen["checkpoint_sha256"].item()) != checkpoint_hash or saved["checkpoint_sha256"] != checkpoint_hash:
            raise ValueError("Source checkpoint mismatch")
        frame = data["frame_idx"]
        np.testing.assert_array_equal(frozen["frame_idx"], frame)
        splits = {s: data[s + "_idx"] for s in ("train", "val", "test")}
        for split, ids in splits.items():
            np.testing.assert_array_equal(frozen[split + "_idx"], ids)
        species = np.unique(data["z"])
        np.testing.assert_array_equal(frozen["species"], species)
        energy, forces = data["energy"].reshape(-1), data["force"].astype(float)
        features = frozen["features"].astype(float)
        force_basis = frozen["force_basis"].astype(float)
        old_weights = frozen["original_weights"].reshape(-1).astype(float)
        old_bias = float(frozen["original_relative_intercept"])
    assert features.shape == (len(frame), len(species) * 4)
    assert force_basis.shape == (*forces.shape, features.shape[1])
    assert np.isfinite(features).all() and np.isfinite(force_basis).all()

    tr = splits["train"]
    ref = float(energy[tr].mean())
    e_scale = float(energy[tr].std())
    f_scale = float(np.sqrt(np.mean(forces[tr]**2)))
    np.testing.assert_allclose((ref, e_scale, f_scale),
                               (saved["train_mean_eV"], saved["train_energy_std_eV"],
                                saved["train_force_rms_eV_A"]), rtol=1e-12)
    relative_e = energy - ref
    fit = dict(original=(old_weights, old_bias, None))
    for mode in ("joint", "force_only"):
        fit[mode] = solve_on_train(features[tr], force_basis[tr], relative_e[tr],
                                   forces[tr], e_scale, f_scale, mode)

    out = EXPERIMENT / "fits" / model
    out.mkdir(parents=True, exist_ok=True)
    result = dict(source_checkpoint_sha256=checkpoint_hash, data_sha256=data_hash,
                  features_sha256=sha256(archive), benchmark_model=model,
                  source_selected_epoch=saved["selected_epoch"], train_mean_eV=ref,
                  train_energy_std_eV=e_scale, train_force_rms_eV_A=f_scale,
                  species=species.tolist(), columns="element-major, then channel",
                  bias="one molecular constant relative to train_mean_eV; composition fixed",
                  solver="float64 unregularized train-only least squares; rcond=None",
                  primary="joint", models={})
    result["zero_force_mean_energy"] = {
        name: scores(np.zeros_like(ids), np.zeros_like(forces[ids]), relative_e[ids], forces[ids], e_scale, f_scale)
        for name, ids in splits.items()
    }
    prediction = dict(frame_idx=frame, **{s + "_idx": ids for s, ids in splits.items()})
    for mode, (weights, bias, fit_stats) in fit.items():
        relative_pred = features @ weights + bias
        pred_force = force_basis @ weights
        split_scores = {s: scores(relative_pred[ids], pred_force[ids], relative_e[ids],
                                  forces[ids], e_scale, f_scale) for s, ids in splits.items()}
        if mode == "original":
            for split, values in split_scores.items():
                for metric in ("energy_mae_eV", "force_mae_eV_A", "force_rmse_eV_A"):
                    np.testing.assert_allclose(values[metric], saved[split][metric], atol=1e-5, rtol=0)
            with np.load(original / "test_predictions.npz") as archived:
                te = splits["test"]
                np.testing.assert_array_equal(frame[te], archived["frame_idx"])
                np.testing.assert_allclose(relative_pred[te] + ref, archived["energy_eV"],
                                           atol=2e-5, rtol=0)
                np.testing.assert_allclose(pred_force[te], archived["force_eV_A"], atol=2e-5, rtol=0)
        else:
            loss_key = "joint_loss" if mode == "joint" else "force_loss"
            np.testing.assert_allclose(split_scores["train"][loss_key],
                                       fit_stats["train_residual_sumsq_per_frame"], rtol=1e-10)
        result["models"][mode] = dict(weights=weights.tolist(), relative_intercept_eV=bias,
                                       solver_stats=fit_stats, splits=split_scores)
        prediction[mode + "_energy_eV"] = relative_pred + ref
        prediction[mode + "_force_eV_A"] = pred_force
    train = {mode: entry["splits"]["train"] for mode, entry in result["models"].items()}
    assert train["joint"]["joint_loss"] <= min(train[key]["joint_loss"] + 1e-10 for key in ("original", "force_only"))
    assert train["force_only"]["force_loss"] <= train["joint"]["force_loss"] + 1e-10

    # The train-only force projection decomposes squared force error into the
    # residual outside the span and the distance to the optimal readout.
    floor = train["force_only"]["force_loss"]
    result["training_force_projection"] = {
        "minimum_force_rmse_eV_A": train["force_only"]["force_rmse_eV_A"],
        "fraction_reference_squared_norm_in_span": 1.0 - floor,
        "unexplained_fraction": floor, "excess_normalized_force_mse": {},
    }
    best_forces = prediction["force_only_force_eV_A"][tr]
    for mode in ("joint", "original"):
        delta = prediction[mode + "_force_eV_A"][tr] - best_forces
        excess = float(np.mean((delta / f_scale)**2))
        np.testing.assert_allclose(floor + excess, train[mode]["force_loss"], rtol=1e-10)
        result["training_force_projection"]["excess_normalized_force_mse"][mode] = excess
    result["training_per_frame_force_oracle"] = per_frame_oracle(force_basis[tr], forces[tr])
    assert result["training_per_frame_force_oracle"]["unexplained_fraction"] <= floor + 1e-10

    with (out / "predictions.tmp").open("wb") as handle:
        np.savez_compressed(handle, **prediction)
    (out / "predictions.tmp").replace(out / "predictions.npz")
    (out / "fit.tmp").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    (out / "fit.tmp").replace(out / "fit.json")
    for mode, entry in result["models"].items():
        val = entry["splits"]["val"]
        print(f"{model} {mode}: validation E/F MAE {val['energy_mae_eV']:.6f} / {val['force_mae_eV_A']:.6f}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=MODELS)
    args = parser.parse_args()
    for name in (args.model,) if args.model else MODELS:
        run(name)
