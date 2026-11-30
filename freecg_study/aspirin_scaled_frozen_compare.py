"""Refit the same 32-channel aspirin head at a specified C512 training snapshot."""
import argparse
import fcntl
from pathlib import Path

import numpy as np
import torch

from .aspirin_contrasts_select_fp32 import run as select_fp32
from .aspirin_scaled_contrast_fit import run as fit_candidates
from .aspirin_scaled_train import ROOT
from .train import digest


ARCHIVE = ROOT / "atomfield_scaled/c512_seed43/full500/initial_vs_epoch88"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("features", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--epoch", type=int, choices=(0, 180, 500), required=True)
    parser.add_argument("--device", default="cuda:1")
    args = parser.parse_args()
    torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    device = torch.device(args.device)
    baseline = ARCHIVE / "epoch180"
    probe_dir = args.output / "recentered"
    probe_dir.mkdir(parents=True, exist_ok=True)
    with (args.output / "run.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        candidates = probe_dir / "fp32_candidates.npz"
        if candidates.exists():
            with np.load(candidates, allow_pickle=False) as cached:
                if cached["checkpoint_sha256"].item() != digest(args.checkpoint):
                    raise ValueError("Cached candidate heads belong to another field")
        else:
            fit_candidates(args.checkpoint, args.features, baseline, probe_dir, "recentered",
                           epoch=args.epoch, baseline_checkpoint_sha=digest(ARCHIVE / "epoch180.pt"))
        select_fp32(args.checkpoint, args.output, device, 2, epoch=args.epoch,
                    locked_rows_path=baseline / "mixed.npz", recentered_only=True)


if __name__ == "__main__":
    main()
