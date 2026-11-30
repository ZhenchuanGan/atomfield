"""Train-only scalar and rotation-equivariant tensor ridge fits for QM7b."""
import numpy as np


RIDGES = np.logspace(-6, 2, 9)
EYE = np.eye(3, dtype=np.float64)


def traceless(t):
    symmetric = (t + t.swapaxes(-1, -2)) * .5
    return symmetric - (np.trace(symmetric, axis1=-2, axis2=-1) / 3)[..., None, None] * EYE


def _ridge(x_train, y_train, x_val, y_val, n_train, rows_per_molecule):
    """Columns have unit training RMS, summing over tensor entries within a molecule."""
    scale = np.linalg.norm(x_train, axis=0) / np.sqrt(n_train)
    keep = scale > np.finfo(np.float64).eps * max(x_train.shape) * np.max(scale, initial=0.)
    scaled_train = x_train[:, keep] / scale[keep]
    scaled_val = x_val[:, keep] / scale[keep]
    u, singular, vt = np.linalg.svd(scaled_train, full_matrices=False)
    projection = u.T @ y_train
    ridge_coefficients = vt.T @ (
        singular[:, None] * projection[:, None] /
        (singular[:, None]**2 + n_train * RIDGES[None, :])
    )
    errors = (scaled_val @ ridge_coefficients - y_val[:, None]).reshape(-1, rows_per_molecule, len(RIDGES))
    validation = np.linalg.norm(errors, axis=1).mean(axis=0)
    selected = int(np.argmin(validation))
    weights = np.zeros(scale.shape, dtype=np.float64)
    weights[keep] = ridge_coefficients[:, selected] / scale[keep]
    cutoff = (singular.max(initial=0.) * np.finfo(np.float64).eps * max(scaled_train.shape))
    info = dict(ridge=float(RIDGES[selected]), validation_errors=validation.tolist(),
                feature_rms=scale.tolist(), active=keep.tolist(),
                rank=int((singular > cutoff).sum()), singular_values=singular.tolist(),
                weights=weights.tolist())
    return weights, info


def fit_frozen(counts, x0, x2, alpha, idx_train, idx_val):
    """Fit the molecular trace/3 and traceless matrix using frozen atomwise features.

    counts[M,S] are elemental counts; x0[M,D] and x2[M,K,3,3] are per-element sums
    of atomwise features. A single coefficient controls all entries of each tensor
    channel. Molecular units of the predictions equal those of alpha. Returned
    coefficients act on raw features after symmetrizing and detracing x2.
    """
    counts, x0, x2, alpha = [np.asarray(a, dtype=np.float64) for a in (counts, x0, x2, alpha)]
    train, val = np.asarray(idx_train), np.asarray(idx_val)
    m = len(counts)
    if (counts.ndim != 2 or x0.ndim != 2 or len(x0) != m or x2.ndim != 4 or
            x2.shape[0] != m or x2.shape[2:] != (3, 3) or alpha.shape != (m, 3, 3)):
        raise ValueError("Expected counts[M,S], x0[M,D], x2[M,K,3,3] and alpha[M,3,3]")
    used = np.concatenate([train, val])
    if (train.ndim != 1 or val.ndim != 1 or min(len(train), len(val)) == 0 or
            len(np.unique(used)) != len(used) or used.min() < 0 or used.max() >= m):
        raise ValueError("Train and validation must be nonempty distinct molecular indices")

    # Simultaneously project the scalar target and all h columns off the
    # unpenalized intercept and composition, using the training molecules only.
    composition = np.column_stack((np.ones(m), counts))
    iso_train = np.trace(alpha[train], axis1=-2, axis2=-1) / 3
    iso_val = np.trace(alpha[val], axis1=-2, axis2=-1) / 3
    coefficients, _, composition_rank, _ = np.linalg.lstsq(
        composition[train], np.column_stack((iso_train, x0[train])), rcond=None)
    residual_x = x0 - composition @ coefficients[:, 1:]
    base_iso = composition @ coefficients[:, 0]
    w0, scalar = _ridge(residual_x[train], iso_train - base_iso[train], residual_x[val],
                        iso_val - base_iso[val], len(train), 1)
    raw_base = coefficients[:, 0] - coefficients[:, 1:] @ w0
    scalar.update(intercept=float(raw_base[0]), count_weights=raw_base[1:].tolist(),
                  composition_rank=int(composition_rank))
    pred_iso = composition @ raw_base + x0 @ w0

    tensors = traceless(x2)
    design = tensors.transpose(0, 2, 3, 1).reshape(m, 9, x2.shape[1])
    w2, anis = _ridge(design[train].reshape(-1, x2.shape[1]), traceless(alpha[train]).ravel(),
                      design[val].reshape(-1, x2.shape[1]), traceless(alpha[val]).ravel(), len(train), 9)
    pred = pred_iso[:, None, None] * EYE + (design @ w2).reshape(m, 3, 3)
    return pred, dict(ridge_grid=RIDGES.tolist(), isotropic=scalar, anisotropic=anis,
                      selection="Validation MAE for trace/3 and mean Frobenius norm for traceless tensors.",
                      training="Per-molecule mean squared scalar or squared Frobenius loss plus ridge penalty.")


def check():
    """Exercise raw coefficient reconstruction, independent rotations, and test-label isolation."""
    rng = np.random.default_rng(18)
    n, channels = 70, 12
    train, val, test = np.split(rng.permutation(n), [40, 58])
    counts = rng.integers(0, 6, size=(n, 3))
    x0 = rng.normal(size=(n, channels)) + counts @ rng.normal(size=(3, channels))
    x2 = traceless(rng.normal(size=(n, channels, 3, 3)))
    iso = (5 + counts @ rng.normal(size=3) + x0 @ rng.normal(size=channels))
    alpha = iso[:, None, None] * EYE + np.einsum("bcij,c->bij", x2, rng.normal(size=channels))
    pred, fit = fit_frozen(counts, x0, x2, alpha, train, val)
    scalar = fit["isotropic"]
    iso_from_weights = scalar["intercept"] + counts @ scalar["count_weights"] + x0 @ scalar["weights"]
    from_weights = iso_from_weights[:, None, None] * EYE + np.einsum("bcij,c->bij", x2, fit["anisotropic"]["weights"])
    np.testing.assert_allclose(pred, from_weights, atol=1e-12)
    np.testing.assert_allclose(pred, alpha, atol=1e-4)
    rotations = np.linalg.qr(rng.normal(size=(n, 3, 3)))[0]
    rotations[:, :, 0] *= np.linalg.det(rotations)[:, None]
    rot = rotations[:, None]
    pred_rot, fit_rot = fit_frozen(counts, x0, rot @ x2 @ rot.swapaxes(-1,-2),
                                  rotations @ alpha @ rotations.swapaxes(-1,-2), train, val)
    np.testing.assert_allclose(pred_rot, rotations @ pred @ rotations.swapaxes(-1,-2), atol=1e-11)
    for part in ("isotropic", "anisotropic"):
        np.testing.assert_allclose(fit[part]["weights"], fit_rot[part]["weights"], atol=1e-11)
    alpha[test] = np.nan
    pred_blind, blind_fit = fit_frozen(counts, x0, x2, alpha, train, val)
    np.testing.assert_array_equal(pred, pred_blind)
    assert fit == blind_fit


if __name__ == "__main__":
    check()
    print("Verified tensor covariance, unscaled coefficients, and held-out label isolation.")
