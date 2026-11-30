"""CPU FP64 variable projection for the paired aspirin field experiment.

Set OPENBLAS_NUM_THREADS=1, OMP_NUM_THREADS=1 and MKL_NUM_THREADS=1 before
starting Python when using multiple extraction workers. Workers inherit the
read-only analytic field and write disjoint frames in shared NumPy arrays.
"""
import ctypes
from copy import deepcopy
import multiprocessing as mp

import numpy as np
from scipy.linalg import svd
import torch

from .aspirin_scaled_fit_readout import pooled_columns
from .aspirin_scaled_weak_ridge import group_factor
from .frozen_scaled_features import FrozenInputs


def _worker_init(engine, xyz, x, j):
    global _engine, _xyz, _x, _j
    _engine, _xyz, _x, _j = engine, xyz, x, j


def _extract_frame(index):
    values, derivatives = _engine(_xyz[index])
    row, jacobian = pooled_columns(values[None], derivatives[None], _engine.z, mixed=True)
    _x[index] = row[0]
    _j[index] = jacobian[0]


def _check_rows(model, z, xyz, x, j):
    # A fresh nonzero probe exercises every column even when the installed
    # energy head is zero or a single coefficient dominates the fitted head.
    rng = np.random.default_rng(3821)
    weights = rng.standard_normal(model.coeff.shape) / np.sqrt(model.coeff.numel())
    with torch.no_grad():
        model.coeff.copy_(torch.from_numpy(weights))
        model.intercept.fill_(0.375)
    for i in sorted({0, len(xyz) - 1}):
        pos = torch.tensor(xyz[i:i+1], dtype=torch.float64, requires_grad=True)
        with torch.enable_grad():
            energy = model(torch.from_numpy(z), pos).sum()
            force, = torch.autograd.grad(-energy, pos)
        np.testing.assert_allclose(x[i] @ weights.ravel() + .375, energy.item(), atol=1e-8, rtol=1e-8)
        np.testing.assert_allclose(j[i] @ weights.ravel(), force.flatten().numpy(), atol=2e-8, rtol=2e-8)


def extract(model, z, xyz, workers):
    """Return element-pooled features and their negative coordinate Jacobian."""
    if workers < 1:
        raise ValueError("workers must be positive")
    model = deepcopy(model).cpu().double().requires_grad_(False)
    z = torch.as_tensor(z).detach().cpu().numpy().astype(np.int64, copy=False)
    xyz = torch.as_tensor(xyz).detach().cpu().numpy().astype(np.float64, copy=False)
    if xyz.ndim != 3 or xyz.shape[1:] != (len(z), 3) or not len(xyz):
        raise ValueError("Expected nonempty coordinates [frames, atoms, 3]")
    np.testing.assert_array_equal(np.unique(z), np.arange(len(model.coeff)))
    channels = np.arange(model.field.embedding.weight.shape[1])
    with torch.no_grad():
        engine = FrozenInputs(model, z, channels)
    ctx = mp.get_context("fork")
    rows, cols = len(xyz), model.coeff.numel()
    x = np.frombuffer(ctx.RawArray(ctypes.c_double, rows * cols)).reshape(rows, cols)
    j = np.frombuffer(ctx.RawArray(ctypes.c_double, rows * 3 * len(z) * cols)).reshape(rows, 3*len(z), cols)
    if workers == 1:
        _worker_init(engine, xyz, x, j)
        try:
            for i in range(rows):
                _extract_frame(i)
        finally:
            _worker_init(None, None, None, None)
    else:
        with ctx.Pool(min(workers, rows), initializer=_worker_init, initargs=(engine, xyz, x, j)) as pool:
            for _ in pool.imap_unordered(_extract_frame, range(rows), chunksize=2):
                pass
    _check_rows(model, z, xyz, x, j)
    return x, j


def profiles(x, j, energy, force, se, sf, ridges, fixed_penalty=None):
    """Fit the energy offset and ridge heads, using 10× normalized force MSE.

    Returns a list of (flat weights, offset) in input ridge order and the
    diagonal of the initial regularization metric (without the ridge factor).
    Supply this diagonal for later field updates to keep the penalty fixed.
    """
    x, j = np.asarray(x, dtype=np.float64), np.asarray(j, dtype=np.float64)
    energy = np.asarray(energy, dtype=np.float64).reshape(-1)
    force = np.asarray(force, dtype=np.float64).reshape(len(x), -1)
    ridges = np.asarray(ridges, dtype=np.float64)
    if (x.ndim != 2 or not len(x) or j.shape != (*force.shape, x.shape[1])
            or len(energy) != len(x) or not np.isfinite([se, sf]).all() or min(se, sf) <= 0):
        raise ValueError("Invalid design, observations, or training scales")
    if ridges.ndim != 1 or not len(ridges) or not np.isfinite(ridges).all() or np.min(ridges) < 1e-14:
        raise ValueError("Expected one or more finite relative ridges of at least 1e-14")
    force_factor = np.sqrt(10.0 / j.shape[1]) / sf
    r, mean = group_factor(x, j, energy, force, np.arange(len(x)), se, force_factor)
    design, target = r[:, :-1], r[:, -1]
    if fixed_penalty is None:
        scale = np.linalg.norm(design, axis=0)
        scale[scale == 0] = 1
    else:
        penalty = np.asarray(fixed_penalty, dtype=np.float64)
        if penalty.shape != (x.shape[1],) or not np.isfinite(penalty).all() or np.any(penalty <= 0):
            raise ValueError("Expected a positive fixed penalty diagonal for this readout")
        scale = np.sqrt(penalty)
    u, s, vt = svd(design / scale, full_matrices=False, check_finite=True)
    multiplier = s[0]**2 if fixed_penalty is None else 1.
    if multiplier == 0:
        raise ValueError("All coordinate and centered energy features are zero")
    projected = s * (u.T @ target)
    filters = projected[:, None] / (s[:, None]**2 + multiplier * ridges)
    weights = (vt.T @ filters) / scale[:, None]
    offsets = mean[-1] - mean[:-1] @ weights
    penalty = scale**2 * multiplier if fixed_penalty is None else penalty
    return [(w.copy(), float(b)) for w, b in zip(weights.T, offsets)], penalty
