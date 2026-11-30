"""Train and verify the matched FreeCG pilot on five molecular systems."""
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
from compare_mace import OUT as MACE
from freecg_baseline import BATCH_SIZE, CHANNELS, EPOCHS, LAYERS, LEARNING_RATE, UPSTREAM
from summarize_field_training_ablation import labels, predict_errors, write_csv
from summarize_md22_painn import RMD17_SYSTEMS, SYSTEMS, audit_pair, run_paths
from summarize_quadratic_replication import DATA, ROOT, SEEDS, digest, read


OUT = ROOT / "results/freecg_comparison"
PANELS = ("rmd17_benzene_256", "rmd17_azobenzene_256", "buckyball_256", "ala3_256", "nanotube_256")
MODELS = ("atomfield", "painn", "mace", "freecg")
METRICS = ("force_mae_eV_A", "energy_mae_eV", "wall_seconds")


def train_gpu(gpu, cpu, jobs):
    while True:
        try:
            panel, seed = jobs.get_nowait()
        except Empty:
            return
        folder = OUT / panel / f"seed{seed}"
        if (folder / "timing.json").exists():
            continue
        print(f"Running {panel}, seed {seed}, {gpu}", flush=True)
        subprocess.run(["taskset", "-c", str(cpu), sys.executable, "benchmark_large_training.py",
                        "--model", "freecg", "--device", gpu, "--seed", str(seed),
                        "--data", str(DATA / f"{panel}.npz"), "--output", str(folder)],
                       cwd=ROOT, check=True)


def audit(panel, seed, data, model, directory):
    path = directory / panel / f"seed{seed}"
    meta, history, time = (read(path / name) for name in ("metrics.json", "history.json", "timing.json"))
    assert meta["model"] == model and meta["seed"] == seed
    assert meta["data_sha256"] == data["sha"] and meta["cutoff_A"] == CUTOFF
    assert meta["atoms"] == data["atoms"] and meta["species"] == data["species"].tolist()
    assert meta["split_size"] == dict(train=256, val=32, test=64)
    assert meta["checkpoint_sha256"] == digest(path / "best.pt")
    assert meta["selected_epoch"] == min(history, key=lambda row: row["val"]["selection_score"])["epoch"]
    if model == "freecg":
        config = meta["settings"]
        assert (meta["epochs"], meta["batch_size"], meta["adam_lr"]) == (EPOCHS, BATCH_SIZE, LEARNING_RATE)
        assert len(history) == EPOCHS and meta["updates"] == EPOCHS * 256 // BATCH_SIZE
        assert config["upstream_commit"] == UPSTREAM and not config["pretrained"]
        assert (config["layers"], config["features"]) == (LAYERS, CHANNELS)
    order = hashlib.sha256()
    rng = np.random.default_rng(seed)
    for _ in history:
        order.update(data["frame"][rng.permutation(data["tr"])].astype("<i8").tobytes())
    assert order.hexdigest() == meta["train_order_sha256"]
    scores, _ = predict_errors(path, data, meta["test"])
    seconds = time["wall_seconds"]
    assert np.isfinite([*scores.values(), seconds]).all() and seconds >= meta["fit_wall_s"] > 0
    record = dict(**scores, wall_seconds=seconds, params=meta["params"],
                  best_epoch=meta["selected_epoch"], device=meta["device"],
                  peak_tensor_MiB=meta["peak_tensor_MiB"],
                  predictions_sha256=digest(path / "test_predictions.npz"))
    return {f"{model}_{key}": value for key, value in record.items()}


def summarize(available, output):
    paired, systems = [], []
    for panel in PANELS:
        name = (SYSTEMS | RMD17_SYSTEMS)[panel]
        data = labels(panel)
        rows = []
        for seed in SEEDS:
            if available and not (OUT / panel / f"seed{seed}" / "timing.json").exists():
                continue
            pair, _ = audit_pair(panel, seed, data, *run_paths(panel, seed), system=name)
            rows.append(dict(**pair, **audit(panel, seed, data, "mace", MACE),
                             **audit(panel, seed, data, "freecg", OUT)))
        paired.extend(rows)
        if len(rows) == len(SEEDS):
            means = {f"{model}_{metric}": float(np.mean([row[f"{model}_{metric}"] for row in rows]))
                     for model in MODELS for metric in METRICS}
            winner = min(MODELS, key=lambda model: means[f"{model}_force_mae_eV_A"])
            systems.append(dict(system=name, panel=panel, atoms=data["atoms"], **means, force_best=winner))
    if not paired:
        raise ValueError("No completed FreeCG runs")
    output.mkdir(exist_ok=True, parents=True)
    write_csv(output / "paired.csv", paired)
    if systems:
        write_csv(output / "summary.csv", systems)
    save_json(output / "summary.json", dict(systems=systems, paired_runs=len(paired),
              complete=len(systems) == len(PANELS), seeds=list(SEEDS), upstream=UPSTREAM))
    print(f"Verified {len(paired)} four-model seed pairs on {len(systems)} complete systems.", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train", action="store_true")
    parser.add_argument("--available", action="store_true")
    parser.add_argument("--out", type=Path, default=OUT)
    parser.add_argument("--gpus", nargs="+", choices=(0, 1), type=int, default=(0, 1))
    args = parser.parse_args()
    if args.train:
        OUT.mkdir(exist_ok=True, parents=True)
        with (OUT / ".lock").open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            jobs = Queue()
            for seed in SEEDS:
                for panel in PANELS:
                    jobs.put((panel, seed))
            devices = dict(enumerate((10, 8)))
            with ThreadPoolExecutor(max_workers=len(args.gpus)) as pool:
                workers = [pool.submit(train_gpu, f"cuda:{gpu}", devices[gpu], jobs)
                           for gpu in dict.fromkeys(args.gpus)]
                for worker in workers:
                    worker.result()
    summarize(args.available, args.out)


if __name__ == "__main__":
    main()
