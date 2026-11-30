"""Freeze the field, fit atomwise quadratic readouts to the original peptide training set."""
import argparse
import json

import numpy as np
from scipy.linalg import lstsq

from fit_large_readout import DATA, EXPERIMENT as LINEAR, MODELS, RESULTS, scores, sha256


OUT = RESULTS / "large_quadratic"


def design(linear, quad, head):
    if head == "linear":
        return linear
    if head == "tied":
        quad = quad.reshape(*quad.shape[:-1], 4, 10).sum(axis=-2)
    return np.concatenate([linear, quad], axis=-1)


def train_matrix(e, f, target_e, target_f, se, sf):
    # Profiling out one molecular intercept exactly centers the energy rows.
    energy = (e - e.mean(axis=0)) / se
    force_scale = np.sqrt(np.prod(target_f.shape[1:])) * sf
    force = f.reshape(-1, f.shape[-1]) / force_scale
    labels = np.r_[(target_e - target_e.mean()) / se, target_f.ravel() / force_scale]
    return np.vstack((energy, force)), labels


def same_forward_linear_sums(raw_q, centered_q, mu, counts, pairs):
    # The polynomial shift identity recovers sum(h) from moments of the SAME
    # forward. The prior FP32 forward can differ by a few ulps before pooling.
    raw_q = raw_q.reshape(-1,4,10)
    centered_q = centered_q.reshape(-1,4,10)
    sums = np.empty((len(raw_q),4,4))
    left, right = pairs.T
    for s, center in enumerate(mu):
        shift = np.eye(4)[left] * center[right,None] + np.eye(4)[right] * center[left,None]
        delta = raw_q[:,s] - centered_q[:,s] + counts[s] * center[left] * center[right]
        inverse, _, rank, _ = np.linalg.lstsq(shift, delta.T, rcond=None)
        assert rank == len(center)
        np.testing.assert_allclose((shift @ inverse).T, delta, rtol=1e-12, atol=1e-12)
        sums[:,s] = inverse.T
    return sums.reshape(len(raw_q), -1)


def raw_parameters(w, b, mu, counts, pairs, head):
    n_linear = mu.size
    linear = w[:n_linear].copy().reshape(mu.shape)
    intercept = b - np.einsum("s,si,si->", counts, linear, mu)
    if head != "linear":
        coeff = np.broadcast_to(w[n_linear:].reshape(-1, len(pairs)), (len(counts), len(pairs)))
        for k, (i, j) in enumerate(pairs):
            linear[:, i] -= coeff[:, k] * mu[:, j]
            linear[:, j] -= coeff[:, k] * mu[:, i]
            intercept += np.sum(counts * coeff[:, k] * mu[:, i] * mu[:, j])
    return np.r_[linear.ravel(), w[n_linear:]], float(intercept)


def fit_model(name):
    source = LINEAR / name / "features.npz"
    quadratic = OUT / name / "quadratic_features.npz"
    prev = json.loads((LINEAR / "fits" / name / "fit.json").read_text())
    data_hash = sha256(DATA)
    checkpoint_hash = sha256(RESULTS / "large_benchmark" / "ala3_256" / name / "best.pt")
    with np.load(DATA) as data, np.load(source) as lin, np.load(quadratic) as quad:
        frame = data["frame_idx"]
        splits = {s:data[s + "_idx"] for s in ("train", "val", "test")}
        target_e, target_f = data["energy"], data["force"]
        species, counts = np.unique(data["z"], return_counts=True)
        pairs = np.column_stack(np.triu_indices(4))
        np.testing.assert_array_equal(pairs, quad["pairs"])
        for arc in (lin, quad):
            np.testing.assert_array_equal(arc["species"], species)
            np.testing.assert_array_equal(arc["frame_idx"], frame)
            assert str(arc["data_sha256"].item()) == data_hash
            assert str(arc["checkpoint_sha256"].item()) == checkpoint_hash
            for s, ids in splits.items():
                np.testing.assert_array_equal(ids, arc[s + "_idx"])
        e, f = lin["features"], lin["force_basis"]
        raw_q, raw_dq = quad["features"], quad["force_basis"]
        q, dq, mu = quad["centered_features"], quad["centered_force_basis"], quad["element_centers"]
    tr = splits["train"]
    se, sf, reference = np.std(target_e[tr]), np.sqrt(np.mean(target_f[tr]**2)), target_e[tr].mean()
    target_e = target_e - reference
    np.testing.assert_allclose(e[tr].mean(0).reshape(4, 4) / counts[:, None], mu,
                               rtol=1e-8, atol=1e-9)
    np.testing.assert_allclose([se, sf, reference], [prev["train_energy_std_eV"],
                               prev["train_force_rms_eV_A"], prev["train_mean_eV"]], rtol=1e-12)
    current_e = same_forward_linear_sums(raw_q, q, mu, counts, pairs)
    np.testing.assert_allclose(e, current_e, atol=2e-5, rtol=2e-6)
    result = dict(source_checkpoint_sha256=checkpoint_hash, data_sha256=data_hash,
                  linear_features_sha256=sha256(source), quadratic_features_sha256=sha256(quadratic),
                  train_mean_eV=float(reference), species=species.tolist(), element_centers=mu.tolist(),
                  pairs=pairs.tolist(), train_energy_std_eV=float(se), train_force_rms_eV_A=float(sf),
                  primary="element", solver="FP64 column-scaled, pivoted QR on centered train energy and force rows",
                  max_repeat_forward_linear_sum_difference=float(np.max(np.abs(current_e-e))), models={})
    predictions = dict(frame_idx=frame, **{s + "_idx":ids for s, ids in splits.items()})
    for head in ("linear", "tied", "element"):
        energies = e if head == "linear" else current_e
        x = design(energies - (mu * counts[:, None]).ravel(), q, head)
        d = design(f, dq, head)
        rx, rd = design(energies, raw_q, head), design(f, raw_dq, head)
        matrix, y = train_matrix(x[tr], d[tr], target_e[tr], target_f[tr], se, sf)
        raw_matrix, _ = train_matrix(rx[tr], rd[tr], target_e[tr], target_f[tr], se, sf)
        col_scale = np.linalg.norm(matrix, axis=0)
        if np.any(col_scale == 0):
            raise ArithmeticError("Unobservable feature in training design")
        scaled = matrix / col_scale
        gamma, _, rank, _ = lstsq(scaled, y, lapack_driver="gelsy")
        spectrum = np.linalg.svd(scaled, compute_uv=False)
        w = gamma / col_scale
        b = float((target_e[tr] - x[tr] @ w).mean())
        raw_w, raw_b = raw_parameters(w, b, mu, counts, pairs, head)
        ep, fp = x @ w + b, d @ w
        np.testing.assert_allclose(rx @ raw_w + raw_b, ep, atol=1e-7, rtol=1e-7)
        np.testing.assert_allclose(rd @ raw_w, fp, atol=1e-7, rtol=1e-7)
        # Independent raw, unscaled SVD with a molecular intercept profiled out.
        ref_w, _, raw_rank, raw_spectrum = np.linalg.lstsq(raw_matrix, y, rcond=None)
        distance = np.linalg.norm(raw_matrix @ ref_w - matrix @ w) / np.sqrt(len(y))
        if rank != raw_rank or distance > 1e-7:
            raise ArithmeticError(f"Unscaled raw SVD disagrees with centered QR: {rank}, {raw_rank}, {distance}")
        residual = scaled @ gamma - y
        stat = np.linalg.norm(scaled.T @ residual) / (spectrum[0] * np.linalg.norm(y))
        assert stat < 1e-10

        # Quantify solve sensitivity to an additional rounding of the centered design.
        rounded = scaled.astype(np.float32).astype(np.float64)
        rounded_gamma, *_ = lstsq(rounded, y, lapack_driver="gelsy")
        rms_perturb = np.linalg.norm(scaled @ (rounded_gamma - gamma)) / np.sqrt(len(y))

        # Removing all energy rows yields the exact minimum training force RMSE.
        f_matrix = d[tr].reshape(-1, len(w))
        f_norm = np.linalg.norm(f_matrix, axis=0)
        f_w, _, f_rank, _ = lstsq(f_matrix / f_norm, target_f[tr].ravel(), lapack_driver="gelsy")
        f_resid = target_f[tr].ravel() - f_matrix @ (f_w / f_norm)
        f_min = np.sqrt(np.mean(f_resid**2))
        metrics = {s:scores(ep[ids], fp[ids], target_e[ids], target_f[ids], se, sf)
                   for s, ids in splits.items()}
        np.testing.assert_allclose(metrics["train"]["joint_loss"], np.dot(residual, residual) / len(tr),
                                   rtol=1e-9)
        if head == "linear":
            for s in splits:
                for k, value in prev["models"]["joint"]["splits"][s].items():
                    np.testing.assert_allclose(metrics[s][k], value, atol=1e-9, rtol=1e-8)
        result["models"][head] = dict(weights=raw_w.tolist(), relative_intercept_eV=raw_b,
              centered_weights=w.tolist(), centered_relative_intercept_eV=b, splits=metrics,
              solver_stats=dict(rank=int(rank), columns=len(w), condition_scaled=float(spectrum[0]/spectrum[-1]),
                    condition_raw=float(raw_spectrum[0]/raw_spectrum[-1]), relative_stationarity=float(stat),
                    raw_svd_train_prediction_rms_difference=float(distance),
                    rounded_design_train_prediction_rms_difference=float(rms_perturb)),
              training_force_projection=dict(rank=int(f_rank), minimum_force_rmse_eV_A=float(f_min),
                    fraction_reference_squared_norm_in_span=float(1.-(f_min/sf)**2)))
        predictions[head + "_energy_eV"] = ep + reference
        predictions[head + "_force_eV_A"] = fp
        print(name, head, metrics["val"], flush=True)
    objectives = [result["models"][key]["splits"]["train"]["joint_loss"]
                  for key in ("linear", "tied", "element")]
    assert (np.diff(objectives) <= 1e-9).all()

    folder = OUT / "fits" / name
    folder.mkdir(exist_ok=True, parents=True)
    with (folder / "predictions.tmp").open("wb") as file:
        np.savez_compressed(file, **predictions)
    (folder / "predictions.tmp").replace(folder / "predictions.npz")
    (folder / "fit.tmp").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    (folder / "fit.tmp").replace(folder / "fit.json")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=MODELS)
    args = parser.parse_args()
    for model in (args.model,) if args.model else MODELS:
        fit_model(model)
