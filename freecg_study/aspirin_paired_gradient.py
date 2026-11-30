"""Full-batch field gradient with a fixed energy head on rMD17 aspirin."""
from copy import deepcopy
import math
import multiprocessing as mp

import numpy as np
import torch


def _gradient_sum(model, z, xyz, energy, force, se, sf, interval):
    params = tuple(model.field.parameters())
    accum = [torch.zeros_like(param) for param in params]
    with torch.enable_grad(), torch.autograd.set_multithreading_enabled(False):
        for frame in range(*interval):
            pos = xyz[frame:frame + 1].detach().requires_grad_()
            prediction = model(z, pos).squeeze(0)
            pred_force, = torch.autograd.grad(-prediction, pos, create_graph=True)
            e_res = (prediction - energy[frame]) / se
            f_res = (pred_force[0] - force[frame]) / sf
            loss = e_res.square() + 10 * f_res.square().mean()
            for total, part in zip(accum, torch.autograd.grad(loss, params)):
                total.add_(part.detach())
    return torch.cat([total.ravel() for total in accum]).numpy()


def _init_worker(*state):
    global _worker_state
    _worker_state = state
    torch.set_num_threads(1)


def _run_worker(interval):
    return _gradient_sum(*_worker_state, interval)


def field_gradient(model, z, xyz, energy, force, se, sf, workers):
    """Return CPU FP64 gradients in model.field.parameters() order.

    The fixed head predicts molecular energy in eV. Both squared residuals
    are normalized using training scales. Each frame contributes equally and
    the force term averages over all atoms and three Cartesian components.
    """
    if any(p.device.type != "cpu" or p.dtype != torch.float64 for p in model.parameters()):
        raise ValueError("The fitted energy model must use CPU FP64 parameters")
    z = torch.as_tensor(z, dtype=torch.long, device="cpu")
    xyz, energy, force = [
        torch.as_tensor(value, dtype=torch.float64, device="cpu").detach()
        for value in (xyz, energy, force)
    ]
    energy = energy.reshape(-1)
    frames = len(energy)
    if (z.ndim != 1 or frames < 1 or xyz.shape != (frames, len(z), 3)
            or force.shape != xyz.shape):
        raise ValueError("Expected one fixed species array and matched per-frame energies and forces")
    if workers < 1 or not all(math.isfinite(scale) and scale > 0 for scale in (se, sf)):
        raise ValueError("Expected positive workers and finite positive training scales")

    fitted = deepcopy(model).requires_grad_(False)
    fitted.field.requires_grad_(True)
    state = (fitted, z, xyz, energy, force, float(se), float(sf))
    count = min(workers, frames)
    previous_threads = torch.get_num_threads()
    try:
        torch.set_num_threads(1)
        if count == 1:
            result = _gradient_sum(*state, (0, frames))
        else:
            intervals = [(i * frames // count, (i + 1) * frames // count) for i in range(count)]
            with mp.get_context("fork").Pool(count, initializer=_init_worker, initargs=state) as pool:
                result = np.sum(pool.map(_run_worker, intervals), axis=0)
    finally:
        torch.set_num_threads(previous_threads)

    if not np.isfinite(result).all():
        raise FloatingPointError("Nonfinite full-training field gradient")
    params = tuple(model.field.parameters())
    vector = torch.from_numpy(result / frames)
    return tuple(g.reshape_as(p) for g, p in zip(vector.split([p.numel() for p in params]), params))
