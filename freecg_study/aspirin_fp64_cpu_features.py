"""Cache the exact frozen C16 4 Å energy features and their Cartesian force columns on CPUs."""
import argparse
import fcntl
import json
import multiprocessing as mp
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

from benchmark_large_training import file_sha, save_json
from compare_md22_multiscale_probe import feature_row
from extract_large_readout import radius_edges
from md22_varpro_fit import force_columns_by_coordinate
from .aspirin_varpro import AspirinPanel, OUT_VARPRO, load_model
from .fp64_field_pairs import frozen_coordinate_pairs


def init_worker(panel, model, center):
    # Each forked worker gets a read-only view of these runtime inputs.
    global PANEL, MODEL, CENTER
    PANEL, MODEL, CENTER = panel, model, center


def topology(i):
    return MODEL.prepare_topology(PANEL.z, radius_edges(PANEL.xyz[i], MODEL.base.field.cutoff, "cpu"))


def species_sum(i):
    with torch.no_grad():
        features = MODEL.atomic_channels(PANEL.z, PANEL.pos[i], topology(i))
        result = features.new_zeros((len(PANEL.counts), features.shape[1]))
        return result.index_add_(0, PANEL.z, features).numpy()


def feature_force(i):
    pos = PANEL.pos[i].detach().requires_grad_()
    row = feature_row(MODEL, PANEL, pos, topology(i), CENTER, "multiscale_mixed")
    cols = force_columns_by_coordinate(row, pos)
    return row.detach().numpy(), cols.detach().numpy()


def run(folder, workers):
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    panel = AspirinPanel("cpu", load_test=False)
    panel.pos = panel.pos.double()
    ck = OUT_VARPRO/"channels16/frozen/seed43/best.pt"
    state = torch.load(ck, map_location="cpu", weights_only=True)
    if state["epoch"] != 0 or state["split_sha256"] != panel.split_sha256 or state["source_sha256"] != panel.source_sha256:
        raise ValueError("Aspirin split or initialization differs from the requested experiment")
    model = load_model(state,"cpu").double().requires_grad_(False)
    model.backend = frozen_coordinate_pairs
    model.base.field.cutoff = 4.
    metadata = dict(checkpoint_sha256=file_sha(ck), source_sha256=panel.source_sha256,
                    split_sha256=panel.split_sha256, cutoff_A=4., channels=16, seed=43,
                    readout="multiscale_mixed", dtype="FP64", coordinate_promotion="FP32 to FP64")
    manifest = folder/"manifest.json"
    if manifest.exists():
        if json.loads(manifest.read_text()) != metadata:
            raise ValueError("Different source or field in feature cache")
    else:
        if any((folder/name).exists() for name in ("center.npy","val.npz","train.npz")):
            raise ValueError("Existing feature files have no matching manifest. Choose a new cache directory.")
        save_json(manifest,metadata)
    tr = panel.splits["train"]
    ctx = mp.get_context("fork")
    center_file=folder/"center.npy"
    if not center_file.is_file():
        with ctx.Pool(workers, initializer=init_worker, initargs=(panel,model,None)) as pool:
            sums = np.sum(list(pool.imap(species_sum, tr, chunksize=8)),axis=0)
        center = sums / len(tr) / torch.bincount(panel.z).numpy()[:,None]
        tmp = folder/"center.tmp.npy"
        np.save(tmp,center)
        tmp.replace(center_file)
    center=torch.from_numpy(np.load(center_file,allow_pickle=False))
    with ctx.Pool(workers, initializer=init_worker, initargs=(panel,model,center)) as pool:
        for split in ("val","train"):
            dest=folder/f"{split}.npz"
            ids=panel.splits[split]
            if dest.is_file():
                with np.load(dest,allow_pickle=False) as cached:
                    np.testing.assert_array_equal(cached["ids"],panel.ids[ids])
                    if cached["source_sha"].item()!=panel.source_sha256 or cached["split_sha"].item()!=panel.split_sha256:
                        raise ValueError(f"Different data in {dest}")
                continue
            rows,cols=[],[]
            start=perf_counter()
            for row,jac in pool.imap(feature_force,ids,chunksize=1):
                rows.append(row)
                cols.append(jac)
                if len(rows)%50==0 or len(rows)==len(ids):
                    print(f"{split} {len(rows)}/{len(ids)} in {perf_counter()-start:.1f}s",flush=True)
            temp=folder/f"{split}.tmp.npz"
            np.savez(temp,x=np.stack(rows),j=np.stack(cols),ids=panel.ids[ids],source_sha=panel.source_sha256,
                     split_sha=panel.split_sha256)
            temp.replace(dest)


if __name__ == "__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder",type=Path)
    parser.add_argument("--workers",type=int,default=6)
    args=parser.parse_args()
    if args.workers<1:
        parser.error("workers must be positive")
    args.folder.mkdir(exist_ok=True,parents=True)
    with (args.folder/"extract.lock").open("a") as lock:
        try:
            fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        except BlockingIOError:
            parser.exit(1,"This CPU cache is already being extracted.\n")
        run(args.folder,args.workers)
