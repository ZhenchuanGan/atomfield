"""Molecular polarizability errors in a0^3 and sign-independent principal-axis angles."""
import numpy as np


def _symmetric_tensors(values):
    values = np.asarray(values, dtype=np.float64)
    if values.ndim != 3 or values.shape[1:] != (3, 3) or not len(values):
        raise ValueError("Expected a nonempty [molecules, 3, 3] tensor array")
    if not np.isfinite(values).all():
        raise ValueError("Non-finite tensor entries")
    transposed = values.swapaxes(-1, -2)
    if not np.allclose(values, transposed, atol=1.e-6, rtol=1.e-6):
        raise ValueError("Static polarizability tensors must be symmetric")
    return (values + transposed) / 2


def training_gap_threshold(alpha_train):
    eigvals = np.linalg.eigvalsh(_symmetric_tensors(alpha_train))
    return float(np.median(eigvals[:, -1] - eigvals[:, -2]))


def score(alpha_pred, alpha_ref, *, gap_threshold):
    pred, ref = _symmetric_tensors(alpha_pred), _symmetric_tensors(alpha_ref)
    if pred.shape != ref.shape:
        raise ValueError("Predictions and references have different shapes")
    if not np.isfinite(gap_threshold) or gap_threshold < 0:
        raise ValueError("The training eigengap threshold must be finite and nonnegative")
    pred_iso, ref_iso = (a.trace(axis1=1, axis2=2)/3 for a in (pred, ref))
    pred_dev = pred - pred_iso[:, None, None]*np.eye(3)
    ref_dev = ref - ref_iso[:, None, None]*np.eye(3)
    pred_size, ref_size = (np.linalg.norm(a, axis=(1, 2)) for a in (pred_dev, ref_dev))
    pred_e, pred_v = np.linalg.eigh(pred)
    ref_e, ref_v = np.linalg.eigh(ref)
    selected = (ref_e[:, -1] - ref_e[:, -2]) > gap_threshold
    valid = selected & (pred_size >= 1.e-8) & ((pred_e[:, -1] - pred_e[:, -2]) >= 1.e-8)
    angle = None
    if valid.any():
        dots = np.sum(pred_v[valid, :, -1]*ref_v[valid, :, -1], axis=1)
        angle = float(np.median(np.rad2deg(np.arccos(np.clip(np.abs(dots), 0, 1)))))
    return dict(
        iso_mae=float(np.abs(pred_iso - ref_iso).mean()),
        aniso_frob_mae=float(np.linalg.norm(pred_dev - ref_dev, axis=(1, 2)).mean()),
        full_frob_mae=float(np.linalg.norm(pred - ref, axis=(1, 2)).mean()),
        aniso_magnitude_mae=float(np.sqrt(1.5)*np.abs(pred_size - ref_size).mean()),
        axis_median_deg=angle, axis_valid_count=int(valid.sum()),
        axis_selected_count=int(selected.sum()), gap_threshold=float(gap_threshold),
    )
