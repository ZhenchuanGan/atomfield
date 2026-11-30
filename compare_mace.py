"""Run and verify MACE on the archived MD22 and rMD17 splits."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import fcntl
import hashlib
from pathlib import Path
from queue import Empty, Queue
import subprocess
import sys

import numpy as np

from benchmark_large_training import CUTOFF, save_json
from summarize_md22_painn import RMD17_SYSTEMS, SYSTEMS, audit_pair, labels, predict_errors, run_paths
from summarize_md22_varpro import frame_interval
from summarize_quadratic_replication import DATA, ROOT, SEEDS, digest, read
from summarize_field_training_ablation import write_csv


OUT = ROOT / "results/mace_comparison"
BENCHMARKS = {"md22": SYSTEMS, "rmd17": RMD17_SYSTEMS}


def train_on_gpu(device, cpu, queue):
    while True:
        try:
            panel, seed = queue.get_nowait()
        except Empty:
            return
        folder = OUT / panel / f"seed{seed}"
        if (folder / "timing.json").is_file():
            continue
        print("Start", panel, seed, device, flush=True)
        command = ["taskset", "-c", str(cpu), sys.executable, "benchmark_large_training.py",
                   "--model", "mace", "--data", str(DATA / f"{panel}.npz"), "--output", str(folder),
                   "--device", device, "--seed", str(seed)]
        subprocess.run(command, cwd=ROOT, check=True)


def audit_mace(panel, seed, data):
    from mace_baseline import BATCH_SIZE, CORRELATION, EPOCHS, HIDDEN, LEARNING_RATE, MAX_ELL

    folder = OUT / panel / f"seed{seed}"
    record, history, timing = (read(folder / name) for name in ("metrics.json", "history.json", "timing.json"))
    assert record["model"] == "mace" and record["seed"] == seed
    assert record["atoms"] == data["atoms"] and record["species"] == data["species"].tolist()
    assert record["data_sha256"] == data["sha"] and record["cutoff_A"] == CUTOFF
    assert record["split_size"] == dict(train=256, val=32, test=64)
    assert len(history) == record["epochs"] == EPOCHS and record["batch_size"] == BATCH_SIZE
    assert record["adam_lr"] == LEARNING_RATE and record["updates"] == (256 // BATCH_SIZE) * EPOCHS
    assert record["fp32_tf32"] is False
    settings = record["settings"]
    assert (settings["layers"], settings["hidden_irreps"], settings["max_ell"], settings["correlation"]) == (
        2, HIDDEN, MAX_ELL, CORRELATION)
    assert settings["mace"] == "0.3.15" and not settings["pretrained"]
    assert record["selected_epoch"] == min(history, key=lambda row: row["val"]["selection_score"])["epoch"]
    assert record["checkpoint_sha256"] == digest(folder / "best.pt")
    order = hashlib.sha256()
    rng = np.random.default_rng(seed)
    for _ in history:
        order.update(data["frame"][rng.permutation(data["tr"])].astype("<i8").tobytes())
    assert order.hexdigest() == record["train_order_sha256"]
    scores, frames = predict_errors(folder, data, record["test"])
    wall = timing["wall_seconds"]
    assert np.isfinite([wall, *scores.values()]).all() and wall >= record["fit_wall_s"] > 0
    metrics = {f"mace_{key}": value for key, value in scores.items()}
    return dict(**metrics, mace_wall_seconds=wall, mace_best_epoch=record["selected_epoch"],
                mace_params=record["params"], mace_device=record["device"],
                mace_peak_tensor_MiB=record["peak_tensor_MiB"],
                mace_checkpoint_sha256=record["checkpoint_sha256"],
                mace_predictions_sha256=digest(folder / "test_predictions.npz")), frames


def summarize(available=False, output=OUT):
    rows, results = [], []
    for dataset, systems in BENCHMARKS.items():
        for panel, system in systems.items():
            data = labels(panel)
            first = len(rows)
            diffs = []
            for seed in SEEDS:
                folder = OUT / panel / f"seed{seed}"
                if available and not (folder / "timing.json").is_file():
                    continue
                pair, _ = audit_pair(panel, seed, data, *run_paths(panel, seed), system=system)
                mace, mace_frames = audit_mace(panel, seed, data)
                rows.append(dict(dataset=dataset, **pair, **mace))
                _, field_frames = predict_errors(run_paths(panel, seed)[0], data, {
                    key: pair[f"atomfield_{key}"] for key in ("energy_mae_eV", "force_mae_eV_A", "force_rmse_eV_A")
                })
                diffs.append(field_frames-mace_frames)
            sample = rows[first:]
            if len(sample) != len(SEEDS):
                continue
            methods = ("atomfield", "painn", "mace")
            means = {f"{m}_{metric}": float(np.mean([row[f"{m}_{metric}"] for row in sample]))
                     for m in methods for metric in ("force_mae_eV_A", "energy_mae_eV", "wall_seconds")}
            low, high = frame_interval(diffs)
            results.append(dict(dataset=dataset, system=system, panel=panel, atoms=data["atoms"], **means,
                                force_best=min(methods, key=lambda m: means[f"{m}_force_mae_eV_A"]),
                                mace_seed_wins_over_atomfield=sum(float(df.mean()) > 0 for df in diffs),
                                atomfield_minus_mace_ci_low_eV_A=low, atomfield_minus_mace_ci_high_eV_A=high))
    if not rows:
        raise ValueError("No completed MACE runs")
    output.mkdir(parents=True, exist_ok=True)
    write_csv(output / "paired.csv", rows)
    if results:
        write_csv(output / "summary.csv", results)
    save_json(output / "summary.json", dict(systems=results, verified_pairs=len(rows),
              complete=len(rows) == 51 and len(results) == 17, seeds=list(SEEDS),
              force_metric="Test MAE over all Cartesian components. System means weight the three seeds equally.",
              interval="95% paired circular-block bootstrap with blocks of four consecutive test frames."))
    print(f"Verified {len(rows)} MACE runs with matched AtomField and PaiNN predictions.", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train", action="store_true", help="Train missing MACE runs before verifying.")
    parser.add_argument("--available", action="store_true", help="Summarize only completed runs.")
    parser.add_argument("--out", type=Path, default=OUT)
    args = parser.parse_args()
    if not args.train:
        summarize(args.available, args.out)
        return
    OUT.mkdir(parents=True, exist_ok=True)
    with (OUT / ".run.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        queue = Queue()
        for seed in SEEDS:
            for systems in BENCHMARKS.values():
                for panel in systems:
                    queue.put((panel, seed))
        with ThreadPoolExecutor(max_workers=2) as training:
            workers = [training.submit(train_on_gpu, device, cpu, queue)
                       for device, cpu in (("cuda:0", 10), ("cuda:1", 8))]
            for worker in workers:
                worker.result()
        summarize(output=args.out)


if __name__ == "__main__":
    main()
