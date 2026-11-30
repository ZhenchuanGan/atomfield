"""Run missing matched QM9 jobs across two GPUs, then audit the held-out predictions."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import fcntl
import json
import os
from pathlib import Path
from queue import Empty, Queue
import subprocess
import sys

from benchmark_large_training import file_sha
from benchmark_qm9_properties import DEFAULT_SPLIT, MODELS, OUT, SEEDS
from prepare_qm9_properties import QM9


ROOT = Path(__file__).resolve().parent
ENVS = dict(atomfield_multiscale="atomfield-mace",painn="atomfield-painn",
            mace="atomfield-mace",freecg="atomfield-freecg")


def work(gpu, queue, env):
    while True:
        try:
            model,seed = queue.get_nowait()
        except Empty:
            return
        folder = ROOT/OUT/model/f"seed{seed}"
        folder.mkdir(parents=True,exist_ok=True)
        affinity = 10 if gpu == 0 else 8
        cmd = ["taskset","-c",str(affinity),f"/tmp/{ENVS[model]}/bin/python","-u",
               "benchmark_qm9_properties.py","--model",model,"--seed",str(seed),"--device",f"cuda:{gpu}"]
        print("Start",model,seed,f"cuda:{gpu}",flush=True)
        with (folder/"process.log").open("w") as log:
            result = subprocess.run(cmd,env=env,cwd=ROOT,stdout=log,stderr=subprocess.STDOUT)
        if result.returncode or not (folder/"metrics.json").is_file():
            print("Failed",model,seed,folder/"process.log",flush=True)
            continue
        print("Done",model,seed,flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gpus",type=int,choices=(0,1),nargs="+",default=(0,1))
    gpus = tuple(dict.fromkeys(parser.parse_args().gpus))
    (ROOT/OUT).mkdir(parents=True,exist_ok=True)
    digest = file_sha(ROOT/QM9)
    jobs = Queue()
    # Start with each family so issues surface before replicating seeds.
    for seed in SEEDS:
        for model in MODELS:
            folder = ROOT/OUT/model/f"seed{seed}"
            done = all((folder/name).is_file() for name in ("metrics.json","test_predictions.npz","best.pt"))
            if done:
                previous = json.loads((folder/"metrics.json").read_text())
                if previous["data_sha256"] != digest or previous["split_size"] != list(DEFAULT_SPLIT):
                    raise ValueError(f"Existing run uses a different QM9 protocol: {folder}")
            else:
                jobs.put((model,seed))
    env = dict(os.environ,OMP_NUM_THREADS="1",MKL_NUM_THREADS="1",OPENBLAS_NUM_THREADS="1",
               ATOMFIELD_FREECG_SOURCE="/tmp/atomfield-freecg-source",PYTHONPATH="/tmp/atomfield-freecg-source")
    with (ROOT/OUT/".run.lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        with ThreadPoolExecutor(max_workers=len(gpus)) as pool:
            workers = [pool.submit(work,gpu,jobs,env) for gpu in gpus]
            for worker in workers:
                worker.result()
    subprocess.run([sys.executable,"benchmark_qm9_properties.py"],env=env,cwd=ROOT,check=True)


if __name__ == "__main__":
    main()
