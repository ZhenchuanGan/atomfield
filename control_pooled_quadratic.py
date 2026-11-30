"""Matched 40-term control: average the atomic channels within an element before multiplication."""
import json

import numpy as np

from fit_large_readout import DATA, EXPERIMENT, MODELS, RESULTS, scores, sha256, solve_on_train


def grouped_features(energy_basis, force_basis, counts, train):
    sums = energy_basis.reshape(len(energy_basis), len(counts), 4)
    centered = sums - sums[train].mean(0)
    jac = force_basis.reshape(*force_basis.shape[:-1], len(counts), 4)
    p, q = np.triu_indices(4)
    # n * mean(h)_p * mean(h)_q and its force columns, after centering. The
    # retained linear columns and intercept make this centering immaterial.
    means = centered / counts[:, None]
    quad = means[..., p] * centered[..., q]
    dq = jac[..., p] * means[..., q][:, None, None] + jac[..., q] * means[..., p][:, None, None]
    return (np.concatenate((energy_basis, quad.reshape(len(sums), -1)), axis=-1),
            np.concatenate((force_basis, dq.reshape(*force_basis.shape[:-1], -1)), axis=-1))


def main():
    with np.load(DATA) as data:
        _, counts = np.unique(data["z"], return_counts=True)
        frame = data["frame_idx"]
        indices = {s: data[s + "_idx"] for s in ("train", "val", "test")}
        train = indices["train"]
        y, force = data["energy"], data["force"]
    y = y - y[train].mean()
    es, fs = y[train].std(), np.sqrt(np.mean(force[train]**2))
    report = {}
    for model in MODELS:
        with np.load(EXPERIMENT / model / "features.npz") as a:
            np.testing.assert_array_equal(a["frame_idx"], frame)
            assert a["data_sha256"].item() == sha256(DATA)
            features, basis = grouped_features(a["features"], a["force_basis"], counts, train)
        w, b, stats = solve_on_train(features[train], basis[train], y[train], force[train], es, fs, "joint")
        pe, pf = features @ w + b, basis @ w
        report[model] = dict(groups=counts.tolist(), n_weights=len(w), solver=stats, splits={
            name: scores(pe[idx], pf[idx], y[idx], force[idx], es, fs) for name, idx in indices.items()})
    path = RESULTS / "large_quadratic" / "pooled_control.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    print(path)


if __name__ == "__main__":
    main()
