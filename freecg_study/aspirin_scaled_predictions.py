"""Replay a locked energy/force readout on the shared aspirin training and validation rows."""
import argparse
import fcntl
import hashlib
import json
import multiprocessing as mp
from pathlib import Path
from time import monotonic

import numpy as np
import torch

from prepare_large_benchmark import EV_PER_KCAL_MOL
from .aspirin_scaled_model import ScaledAtomField
from .aspirin_scaled_readout import load_snapshot
from .train import Data


def _initialize():
    torch.set_num_threads(1)


def _predict(i):
    pos = torch.from_numpy(_POS[i:i+1]).requires_grad_()
    energy = _MODEL(_TYPES, pos) * _SCALE
    force, = torch.autograd.grad(-energy.sum(), pos)
    return i, energy.item(), force[0].numpy()


def run(checkpoint, out, workers, expected_hash=None):
    global _MODEL, _POS, _TYPES, _SCALE
    start = monotonic()
    torch.set_num_threads(1)
    state, sha = load_snapshot(checkpoint)
    if expected_hash and sha != expected_hash:
        raise ValueError("Checkpoint SHA-256 mismatch")
    cfg = state["config"]
    data = Data("rMD17", "aspirin")
    split_sha = hashlib.sha256(np.r_[data.train,data.val,data.test].astype("<i8").tobytes()).hexdigest()
    np.testing.assert_array_equal(data.train, cfg["train_rows"])
    np.testing.assert_array_equal(data.val, cfg["val_rows"])
    elements, types = np.unique(data.z, return_inverse=True)
    np.testing.assert_array_equal(elements, cfg["elements"])
    if (cfg["source_sha256"] != data.sha or cfg["split_sha256"] != split_sha
            or float(data.center+data.y[data.train].mean()) != cfg["energy_center_kcal_mol"]):
        raise ValueError("Checkpoint source, split or energy reference mismatch")
    ids = np.r_[data.train,data.val]
    if out.exists():
        with np.load(out, allow_pickle=False) as old:
            np.testing.assert_array_equal(old["ids"],ids)
            if old["checkpoint_sha256"].item()!=sha or old["data_sha256"].item()!=data.sha:
                raise ValueError("Existing replay has different provenance")
        print("Already complete", out)
        return
    _MODEL = ScaledAtomField(len(elements),cfg["channels"],cfg["cutoff_A"])
    _MODEL.load_state_dict(state["weights"])
    _MODEL.requires_grad_(False).eval()
    _POS = np.ascontiguousarray(data.pos[ids], dtype=np.float32)
    _TYPES = torch.from_numpy(types.astype(np.int64))
    _SCALE = cfg["energy_scale_eV"]
    xyz_sha = hashlib.sha256(_POS.astype("<f4", copy=False).tobytes()).hexdigest()
    energy = np.empty(len(ids),dtype=np.float64)
    force = np.empty(_POS.shape,dtype=np.float64)
    nt = len(data.train)
    # The validation rows lead to an early check of precision against the original training device.
    order = np.r_[np.arange(nt,len(ids)),np.arange(nt)]
    with mp.get_context("fork").Pool(workers, initializer=_initialize) as pool:
        for n,(i,e,f) in enumerate(pool.imap_unordered(_predict,order,chunksize=1),start=1):
            energy[i] = e
            force[i] = f
            if n in (1,8,50) or n % 100==0:
                print(f"CPU original {n}/{len(ids)} in {monotonic()-start:.1f}s",flush=True)
    ref_energy = (data.y[ids]-data.y[data.train].mean())*EV_PER_KCAL_MOL
    ref_force = data.force[ids].astype(float)*EV_PER_KCAL_MOL
    if not np.isfinite(energy).all() or not np.isfinite(force).all():
        raise FloatingPointError("Non-finite locked predictions")
    metrics = {}
    for name,s in (("train",slice(0,nt)),("val",slice(nt,None))):
        metrics[name]=dict(energy_mae_eV=float(np.abs(energy[s]-ref_energy[s]).mean()),
                           force_mae_eV_A=float(np.abs(force[s]-ref_force[s]).mean()))
    if "metrics" in state:
        for key, v in metrics["val"].items():
            np.testing.assert_allclose(v, state["metrics"]["val"][key], atol=1e-4,rtol=1e-4)
    print("CPU direct MAE", metrics, flush=True)
    tmp = out.with_name(out.name+".tmp.npz")
    np.savez(tmp, ids=ids,energy=energy,forces=force, checkpoint_sha256=sha, data_sha256=data.sha,
             split_sha256=split_sha,coordinates_sha256=xyz_sha, epoch=state["epoch"], train_count=nt,
             energy_center_kcal_mol=cfg["energy_center_kcal_mol"], metrics_json=json.dumps(metrics),
             elapsed_seconds=monotonic()-start, dtype="float32 model evaluated on CPU, arrays stored as float64")
    tmp.replace(out)


if __name__ == "__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("checkpoint", type=Path)
    p.add_argument("out",type=Path)
    p.add_argument("--workers",type=int,default=4)
    p.add_argument("--expect-sha")
    a=p.parse_args()
    if a.workers < 1:
        p.error("workers must be positive")
    with a.out.with_suffix(".lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        run(a.checkpoint,a.out,a.workers,a.expect_sha)
