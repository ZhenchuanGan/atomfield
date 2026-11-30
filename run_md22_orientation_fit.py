"""Independently train one of the two MD22 interlayer bridges on a reserved trajectory window."""
import argparse
import fcntl
import json
import os
from pathlib import Path
import subprocess
import sys
from time import perf_counter

from benchmark_large_training import file_sha, save_json
from benchmark_md22_varpro import DATA, ROOT, worker


OUT = ROOT / "results/md22_orientation_confirmation"
PROTOCOL = OUT / "protocol.json"
ARTIFACTS = ("metrics.json", "history.json", "step0.pt", "best.pt", "test_predictions.npz")
MATCHED_KEYS = ("initial_model_sha256", "initial_field_sha256", "initial_state_sha256",
                "radius_graph_sha256", "data_sha256", "split_frame_sha256", "protocol_sha256",
                "manifest_sha256")


def read_json(path):
    return json.loads(path.read_text())


def verify_run(folder, args, protocol):
    """Check the stopping point, selected model, inputs and paired run before marking complete."""
    metrics = read_json(folder / "metrics.json")
    history = read_json(folder / "history.json")
    if (metrics["panel"], metrics["variant"], metrics["seed"]) != (args.panel, args.variant, args.seed):
        raise ValueError(f"Run identity differs from requested run at {folder}")
    if [row["step"] for row in history] != list(range(metrics["steps"]+1)):
        raise ValueError(f"Incomplete training history at {folder}")
    if metrics["inner_solves"] != len(history) or not history:
        raise ValueError(f"Missing train-only readout fits at {folder}")
    best = 0
    for i, row in enumerate(history):
        if row["val"]["selection_score"] < history[best]["val"]["selection_score"]:
            best = i
        stopped = i == protocol["outer_updates"] or (
            i >= protocol["min_updates"] and i-best >= protocol["patience"])
        if stopped != (i == len(history)-1):
            raise ValueError(f"Training history does not follow the stopping rule at step {i}")
    if best != metrics["best_step"] or metrics["checkpoint_sha256"] != file_sha(folder/"best.pt"):
        raise ValueError(f"Selected checkpoint or step differs at {folder}")
    data_path = DATA / f"{args.panel}.npz"
    manifest_path = data_path.with_suffix(".json")
    manifest = read_json(manifest_path)
    if (metrics["data_sha256"] != file_sha(data_path) or metrics["data_sha256"] != manifest["subset_sha256"]
            or metrics["manifest_sha256"] != file_sha(manifest_path)
            or metrics["split_frame_sha256"] != manifest["split_frame_sha256"]
            or metrics["protocol_sha256"] != file_sha(PROTOCOL)):
        raise ValueError(f"Dataset, manifest, or protocol changed for {folder}")
    if set(metrics["splits"]) != {"train", "val", "test"}:
        raise ValueError(f"Missing final split evaluation at {folder}")
    if args.variant == "spherical" and "validation_quadrature_check" not in metrics:
        raise ValueError(f"Missing diagnostic on the selected spherical weights at {folder}")
    opposite = "spherical" if args.variant == "full" else "full"
    peer = OUT / args.panel / opposite / folder.name
    if (peer/"timing.json").is_file():
        other = read_json(peer/"metrics.json")
        for key in MATCHED_KEYS:
            if metrics[key] != other[key]:
                raise ValueError(f"Paired runs have different {key} for {args.panel}, seed {args.seed}")
    return {name:file_sha(folder/name) for name in ARTIFACTS}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--panel", required=True)
    parser.add_argument("--variant", required=True, choices=("full", "spherical"))
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--worker", action="store_true", help=argparse.SUPPRESS)
    args = parser.parse_args()
    protocol = read_json(PROTOCOL)
    if (args.panel not in protocol["panels"].values() or args.variant not in protocol["variants"]
            or args.seed not in protocol["seeds"]):
        parser.error("panel, seed or variant is absent from the registered protocol")
    folder = OUT / args.panel / args.variant / f"seed{args.seed}"
    folder.mkdir(parents=True, exist_ok=True)
    if args.worker:
        import gc
        import torch
        worker(args, folder, confirmation_protocol=PROTOCOL)
        if args.variant == "spherical":
            from md22_spherical_field import quadrature
            quadrature.cache_clear()
        gc.collect()
        torch.cuda.synchronize(args.device)
        with torch.cuda.device(args.device):
            torch.cuda.empty_cache()
        return

    # Each variant has its own run lock. Only the final paired check needs a shared lock.
    with (folder/".run.lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            parser.exit(1, f"Run already active at {folder}\n")
        timing_path = folder/"timing.json"
        if timing_path.is_file():
            timing = read_json(timing_path)
            complete = all((folder/name).is_file() and file_sha(folder/name) == timing["artifacts_sha256"][name]
                           for name in ARTIFACTS)
            if complete:
                verify_run(folder, args, protocol)
                print(f"Already complete: {folder}", flush=True)
                return
            # Withdraw an incomplete publication before regenerating it from the paired seed.
            timing_path.replace(folder/"incomplete-timing.json")
        env = dict(os.environ, OMP_NUM_THREADS="1", MKL_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1")
        with (folder/"run.log").open("w") as log:
            start = perf_counter()
            subprocess.run([sys.executable, str(Path(__file__).resolve()), *sys.argv[1:], "--worker"],
                           env=env, stdout=log, stderr=subprocess.STDOUT, check=True, pass_fds=(lock.fileno(),))
            elapsed = perf_counter()-start
        with (folder.parents[1]/f".seed{args.seed}.pair.lock").open("a") as pair_lock:
            fcntl.flock(pair_lock, fcntl.LOCK_EX)
            digests = verify_run(folder, args, protocol)
            save_json(timing_path, dict(wall_seconds=elapsed, artifacts_sha256=digests,
                      scope="Fresh worker through exit including graph preparation, all training, validation,"
                            " selected-model evaluation and spherical validation quadrature diagnostic."))
        print(f"{args.panel} {args.variant} seed {args.seed} completed in {elapsed:.1f}s", flush=True)


if __name__ == "__main__":
    main()
