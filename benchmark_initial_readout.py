"""Fresh complete fit/evaluation of a linear or quadratic readout on the original random field.

    taskset -c 10 /tmp/atom-field-nequip/bin/python benchmark_initial_readout.py \
        --panel nanotube_256 --seed 43 --head quadratic
"""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
from time import perf_counter

from run_quadratic_replication import DATA, PANELS, ROOT, SEEDS


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--panel", choices=PANELS, required=True)
    p.add_argument("--seed", type=int, choices=SEEDS, required=True)
    p.add_argument("--head", choices=("linear", "quadratic"), required=True)
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--worker", action="store_true", help=argparse.SUPPRESS)
    args = p.parse_args()
    folder = ROOT / "results/initial_readout" / args.panel / f"seed{args.seed}" / args.head
    folder.mkdir(exist_ok=True, parents=True)
    if args.worker:
        from benchmark_quadratic_pipeline import refit
        args.data, args.output = DATA / f"{args.panel}.npz", folder
        args.host_topology = False
        refit(args, initial_field=True, readout="element" if args.head=="quadratic" else "linear")
    else:
        env = dict(os.environ, OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1")
        command = [sys.executable, str(Path(__file__).resolve()), *sys.argv[1:], "--worker"]
        with (folder/"run.log").open("w") as log:
            start = perf_counter()
            subprocess.run(command, cwd=ROOT, env=env, stdout=log, stderr=subprocess.STDOUT, check=True)
            wall = perf_counter() - start
        timing = dict(wall_seconds=wall, command=command,
            scope="Fresh worker process through exit: imports, dataset, exact original initialization, topology, "
                  "training feature/force gradients, least squares, checkpoint save/reload, all three split "
                  "evaluations, test-prediction output. One head per job.")
        (folder/"timing.tmp").write_text(json.dumps(timing, indent=2) + "\n")
        (folder/"timing.tmp").replace(folder/"timing.json")
        print(args.panel, args.seed, args.head, wall, flush=True)


if __name__ == "__main__":
    main()
