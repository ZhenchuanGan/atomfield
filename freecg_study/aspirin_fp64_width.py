"""Fit an exact FP64 frozen aspirin field and mixed readout using CPU workers."""
import argparse
import fcntl
import itertools
import json
import multiprocessing
import tempfile
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

from benchmark_large_training import build_joint_quadratic, file_sha, save_json
from compare_md22_multiscale_probe import feature_row
from extract_large_readout import radius_edges
from init_field_provenance import state_fingerprint
from md22_varpro_fit import force_columns_by_coordinate
from .aspirin_fp64_cutoff import ARM, evaluate, sample, solve
from .aspirin_varpro import AspirinPanel, OUT_VARPRO
from .fp64_field_pairs import frozen_coordinate_pairs


# Linux fork workers inherit read-only field tensors, positions, and integer neighborhood plans.
# The two scratch arrays have disjoint rows for every worker item.
_WORK = {}


def extract_frame(task):
    row_index, i = task
    model = _WORK["model"]
    panel = _WORK["panel"]
    p = panel.pos[i].detach().requires_grad_()
    feature = feature_row(model, panel, p, _WORK["plans"][i], _WORK["center"], ARM)
    _WORK["values"][row_index] = feature.detach().numpy()
    _WORK["jacobians"][row_index] = force_columns_by_coordinate(feature, p).numpy()
    return row_index


def fit(channels, seed, pilot, workers, folder):
    start = perf_counter()
    panel = AspirinPanel("cpu", load_test=False)
    panel.pos = panel.pos.double()
    train, val, held = sample(panel, pilot)
    train_val = np.r_[train, val]
    model, initial = build_joint_quadratic(len(panel.elements), seed, channels=channels)
    model.double().requires_grad_(False)
    model.base.field.cutoff = 4.0
    model.backend = frozen_coordinate_pairs
    ref = OUT_VARPRO / f"channels16/frozen/seed{seed}/best.pt"
    # At C16 the archived initialization should exactly reproduce all field parameters.
    initial_hash = state_fingerprint(initial.state_dict())
    if channels == 16 and ref.is_file():
        reference = torch.load(ref, map_location="cpu", weights_only=True)
        if initial_hash != reference["initial_state_sha256"]:
            raise ValueError("C16 field differs from archived initialization")
    metadata = dict(seed=seed, channels=channels, cutoff_A=4., initial_state_sha256=initial_hash,
                    source_sha256=panel.source_sha256, split_sha256=panel.split_sha256, readout=ARM,
                    backend="dense_fp64_cached_coordinate_jacobian", dtype="float64",
                    coordinate_input="FP32 aspirin coordinates promoted to FP64",
                    train_rows=panel.ids[train].tolist(), val_rows=panel.ids[val].tolist(),
                    held_rows=panel.ids[held].tolist(), train_energy_mean_eV=panel.reference,
                    energy_scale_eV=panel.se, force_scale_eV_A=panel.sf)
    result_path = folder / "fit.json"
    lock = folder / "locked.pt"
    if result_path.is_file():
        previous = json.loads(result_path.read_text())
        if previous["provenance"] != metadata or file_sha(lock) != previous["checkpoint_sha256"]:
            raise ValueError("Existing result differs from requested run")
        print(f"Loaded completed fit: {result_path}")
        return

    plans = {i: model.prepare_topology(panel.z, radius_edges(panel.xyz[i], 4., "cpu"))
             for i in itertools.chain(train_val, held)}
    center = panel.pos.new_zeros((len(panel.elements), channels))
    with torch.no_grad():
        for i in train:
            center.index_add_(0, panel.z, model.atomic_channels(panel.z, panel.pos[i], plans[i]))
        center /= len(train)*torch.bincount(panel.z)[:,None]
    ncoef = len(panel.elements) * (4*channels + channels*(channels+1)//2 + channels**2)
    print(f"C{channels}: extracting {len(train_val)} rows with {workers} CPU workers, {ncoef} coefficients", flush=True)
    with tempfile.TemporaryDirectory(prefix=f"atomfield_f64_c{channels}_") as tmp:
        values = np.memmap(Path(tmp)/"rows", dtype="float64", mode="w+", shape=(len(train_val),ncoef))
        jac = np.memmap(Path(tmp)/"derivatives", dtype="float64", mode="w+",
                        shape=(len(train_val), len(panel.z), 3, ncoef))
        _WORK.update(panel=panel, plans=plans, center=center, model=model, values=values, jacobians=jac)
        ctx = multiprocessing.get_context("fork")
        try:
            with ctx.Pool(workers) as pool:
                for count, _ in enumerate(pool.imap_unordered(extract_frame, enumerate(train_val)), start=1):
                    if count % 25 == 0 or count == len(train_val):
                        print(f"{count}/{len(train_val)} rows, {perf_counter()-start:.1f}s elapsed", flush=True)
        finally:
            _WORK.clear()
        heads, independent = {}, {}
        extraction_seconds = perf_counter()-start
        # Replay through the standard dense pair contraction with no cached custom gradients.
        model.backend = "dense"
        for mult in (1,10):
            t = perf_counter()
            head = solve(panel, train, val, (values[:len(train)],jac[:len(train)]),
                         (values[len(train):],jac[len(train):]), mult)
            head["val"] = evaluate(panel, model, plans, val, center, head)
            if not np.isfinite(head["val"]["joint_loss"]):
                raise FloatingPointError("Nonfinite direct energy/force prediction")
            heads[str(mult)] = head
            if len(held):
                independent[str(mult)] = evaluate(panel, model, plans, held, center, head)
            print(f"C{channels} W{mult} val {head['val']['force_mae_eV_A']:.6g}, "
                  f"held {independent.get(str(mult),{}).get('force_mae_eV_A')}, "
                  f"solve and replay {perf_counter()-t:.1f}s", flush=True)
    selected = min(heads, key=lambda h:heads[h]["val"]["selection_score"])
    field = dict(model="field_shared", readout="element", elements=panel.elements.tolist(), state_dict=model.state_dict(),
                 epoch=0, seed=seed, cutoff_A=4., train_mean_eV=panel.reference, initial_state_sha256=initial_hash,
                 source_sha256=panel.source_sha256, split_sha256=panel.split_sha256)
    tmp = lock.with_suffix(".tmp")
    torch.save(dict(provenance=metadata, field=field, center=center, heads=heads,
                    selected_force_weight=selected),tmp)
    tmp.replace(lock)
    save_json(result_path, dict(provenance=metadata, heads=heads, held=independent, selected_force_weight=selected,
                               checkpoint_sha256=file_sha(lock), elapsed_seconds=perf_counter()-start,
                               feature_seconds=extraction_seconds, workers=workers))
    print(f"Saved {result_path}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--channels", type=int, default=32, choices=(16,32))
    parser.add_argument("--full", action="store_true", help="Fit all 950 training frames; default uses 64.")
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--seed", type=int, default=43, choices=(43,44,45))
    args = parser.parse_args()
    if args.workers < 1:
        parser.error("workers must be positive")
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    folder = OUT_VARPRO / f"channels{args.channels}/cached_fp64_cpu/seed{args.seed}/cutoff4"
    folder /= "full950" if args.full else "pilot64"
    folder.mkdir(parents=True, exist_ok=True)
    with (folder/"job.lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX|fcntl.LOCK_NB)
        except BlockingIOError:
            parser.exit(1, "Another process is fitting this width on the same split and seed.\n")
        fit(args.channels, args.seed, not args.full, args.workers, folder)
