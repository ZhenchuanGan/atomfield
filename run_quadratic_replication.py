"""Run matched AtomField and PaiNN MD22 jobs serially on the same GPU.

Inherit CPU affinity from the launcher, e.g. taskset -c 10. Reuse the
original complete peptide trial at seed 43. Each other trial has its own
directory; an interrupted job can be rerun by invoking this entry point.
"""
import argparse
import json
import subprocess
from pathlib import Path


ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data/large_benchmark"
OUT = ROOT / "results/quadratic_replication"
OLD = ROOT / "results/large_quadratic/full_cost"
SEEDS = (43, 44, 45)
PANELS = ("ala3_256", "stachyose_256", "nanotube_256")


def completed(folder, method, seed, data_sha):
    metrics = folder / "metrics.json" if method == "painn" else folder / "backbone/metrics.json"
    if not all((folder / key).exists() for key in ("timing.json", "metrics.json", "test_predictions.npz")):
        return False
    metadata = json.loads(metrics.read_text())
    if metadata["seed"] != seed or metadata["data_sha256"] != data_sha:
        raise ValueError(f"Completed run at {folder} uses another seed or dataset")
    return True


def run(field_python, painn_python):
    failures = []
    for seed in SEEDS:
        for panel in PANELS:
            data = DATA / f"{panel}.npz"
            data_sha = json.loads(data.with_suffix(".json").read_text())["subset_sha256"]
            original = seed == 43 and panel == "ala3_256"
            # Alternate which method goes first across seeds.
            methods = ("painn", "field_shared") if seed % 2 else ("field_shared", "painn")
            for method in methods:
                folder = OLD / method if original else OUT / panel / f"seed{seed}" / method
                if completed(folder, method, seed, data_sha):
                    continue
                if original:
                    raise RuntimeError(f"Missing original seed-43 trial at {folder}")
                if method == "painn":
                    command = [painn_python, ROOT/"benchmark_large_training.py", "--model", "painn"]
                else:
                    command = [field_python, ROOT/"benchmark_quadratic_pipeline.py"]
                print(f"Starting {panel} seed {seed} {method}", flush=True)
                result = subprocess.run([*command, "--data", data, "--output", folder, "--seed", str(seed)], cwd=ROOT)
                if result.returncode:
                    failures.append((panel, seed, method, result.returncode))
    if failures:
        raise RuntimeError(f"Incomplete jobs: {failures}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--field-python", type=Path, required=True)
    parser.add_argument("--painn-python", type=Path, required=True)
    args = parser.parse_args()
    run(args.field_python, args.painn_python)
