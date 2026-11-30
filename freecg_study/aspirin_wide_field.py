"""Fit and validate the frozen 32-channel field with the 4 Å aspirin protocol."""
import argparse
import json

import torch

from benchmark_large_training import file_sha
from compare_md22_multiscale_probe import VARIANCES
from .aspirin_frozen16 import fit_frozen
from .aspirin_varpro import OUT_VARPRO, SEEDS, AspirinPanel


def run(panel, seed, folder):
    settings = dict(seed=seed, channels=32, steps=0, cutoff_A=4.,
                    widths_A=[float(v**.5) for v in VARIANCES],
                    source_sha256=panel.source_sha256, split_sha256=panel.split_sha256,
                    n_train=len(panel.splits["train"]), n_val=len(panel.splits["val"]),
                    column_method="coordinate_directions")
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / "fit.json"
    fit = json.loads(path.read_text()) if path.exists() else fit_frozen(panel, folder, seed, settings)
    if fit["provenance"] != settings or fit["checkpoint_sha256"] != file_sha(folder/"best.pt"):
        raise ValueError("Archived fit differs from requested experiment")
    metric = fit["heads"]["multiscale_mixed"]["val"]
    print(f"Seed {seed}, frozen 32 channels, 4 Å: validation force {metric['force_mae_eV_A']:.6f} eV/Å, "
          f"energy {metric['energy_mae_eV']:.6f} eV", flush=True)
    return metric


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, choices=SEEDS, default=43)
    args = parser.parse_args()
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.cuda.set_device(0)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.use_deterministic_algorithms(True)
    run(AspirinPanel("cuda:0", load_test=False), args.seed,
        OUT_VARPRO / "channels32" / "frozen_fast" / f"seed{args.seed}" / "cutoff4")
