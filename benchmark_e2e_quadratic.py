"""Measure fresh joint field/quadratic-head training, followed by a frozen-field least-squares fit."""

import argparse
import fcntl
import json
import os
from pathlib import Path
import subprocess
import sys
from time import perf_counter

from benchmark_large_training import file_sha, save_json
from run_quadratic_replication import DATA, PANELS, ROOT


def run(args):
    out = args.output
    direct = out / "direct"
    manifest = out / "experiment.json"
    specification = dict(experiment="field_quadratic_then_train_only_element_refit", panel=args.panel,
                         seed=args.seed, data_sha256=file_sha(args.data), device=args.device,
                         host_topology=args.host_topology, cpu_affinity=sorted(os.sched_getaffinity(0)))
    if manifest.exists():
        if json.loads(manifest.read_text()) != specification:
            raise ValueError(f"Another experiment owns {out}. Choose a separate --output directory.")
        if (out / "timing.json").is_file():
            final = json.loads((out / "metrics.json").read_text())
            parent = json.loads((direct / "metrics.json").read_text())
            if (parent["model"] != "field_quadratic" or parent["seed"] != args.seed
                    or parent["data_sha256"] != specification["data_sha256"]
                    or final["training_model"] != "field_quadratic" or final["seed"] != args.seed
                    or final["data_sha256"] != specification["data_sha256"]
                    or parent["checkpoint_sha256"] != final["parent_sha256"]
                    or parent["checkpoint_sha256"] != file_sha(direct / "best.pt")
                    or final["checkpoint_sha256"] != file_sha(out / "refit.pt")
                    or not all(p.is_file() for p in (direct / "timing.json", direct / "test_predictions.npz",
                                                      out / "test_predictions.npz"))):
                raise ValueError(f"Completed run at {out} failed its provenance check")
            print(f"Already complete: {out}", flush=True)
            return
    else:
        if any(p.name != ".lock" for p in out.iterdir()):
            raise ValueError(f"Unidentified experiment files at {out}. Choose a separate --output directory.")
        save_json(manifest, specification)

    env = dict(os.environ, OMP_NUM_THREADS="1", MKL_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1")
    common = ["--data", str(args.data), "--seed", str(args.seed), "--device", args.device]
    if args.host_topology:
        common.append("--host-topology")
    direct_command = [sys.executable, str(ROOT / "benchmark_large_training.py"), "--model", "field_quadratic",
                      "--output", str(direct), *common]
    refit_command = [sys.executable, str(Path(__file__).resolve()), "--refit", "--panel", args.panel,
                     "--output", str(out), *common]
    with (out / "run.log").open("w") as log:
        start = perf_counter()
        subprocess.run(direct_command, env=env, stdout=log, stderr=subprocess.STDOUT, check=True)
        mid = perf_counter()
        subprocess.run(refit_command, env=env, stdout=log, stderr=subprocess.STDOUT, check=True)
        end = perf_counter()
    direct_time = json.loads((direct / "timing.json").read_text())
    direct_result = json.loads((direct / "metrics.json").read_text())
    timing = dict(wall_seconds=end-start, direct_seconds=mid-start, refit_seconds=end-mid,
                  direct_worker_wall_seconds=direct_time["wall_seconds"],
                  fit_plus_validation_seconds=direct_result["fit_wall_s"],
                  direct_command=direct_command, refit_command=refit_command,
                  scope="Two fresh processes including direct training, validation, checkpoint selection/reload "
                        "and evaluation, then topology, train-only force Jacobians and least squares, "
                        "checkpoint save/reload, evaluation of all splits and test-prediction output.")
    save_json(out / "timing.json", timing)
    print(args.panel, args.seed, timing, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--panel", choices=PANELS, required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--data", type=Path, help="Override the panel's MD22 split file.")
    parser.add_argument("--output", type=Path, help="Override the directory for this panel and seed.")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--host-topology", action="store_true")
    parser.add_argument("--refit", action="store_true", help=argparse.SUPPRESS)
    args = parser.parse_args()
    args.data = (args.data or DATA / f"{args.panel}.npz").resolve()
    args.output = (args.output or ROOT / "results/quadratic_end_to_end" / args.panel / f"seed{args.seed}").resolve()
    if args.refit:
        from benchmark_quadratic_pipeline import refit
        refit(args, end_to_end=True)
        return
    args.output.mkdir(parents=True, exist_ok=True)
    with (args.output / ".lock").open("a") as lock:
        fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        run(args)


if __name__ == "__main__":
    main()
