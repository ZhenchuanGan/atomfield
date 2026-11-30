"""Complete missing AtomField and FreeCG runs for the existing MD22 and rMD17 splits."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import fcntl
from pathlib import Path
from queue import Empty, Queue
import os
import subprocess

from benchmark_md22_field_probe import OUT as FIELD_PROBES
from summarize_md22_painn import RMD17_SYSTEMS, SYSTEMS
from summarize_quadratic_replication import DATA, ROOT, SEEDS


FREECG = ROOT / "results/freecg_comparison"
OUT = ROOT / "results/multiscale_four_way"


def done(model, panel, seed):
    folder = (FIELD_PROBES/"multiscale" if model=="atomfield" else FREECG)/panel/f"seed{seed}"
    marker = "metrics.json" if model=="atomfield" else "timing.json"
    return (folder/marker).is_file() and (folder/"test_predictions.npz").is_file()


def work(gpu, queues, args):
    affinity = 10 if gpu == 0 else 8
    env = dict(os.environ, OMP_NUM_THREADS="1", MKL_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1")
    freecg_env = dict(env, ATOMFIELD_FREECG_SOURCE=str(args.freecg_source),
                      PYTHONPATH=os.pathsep.join([str(args.freecg_source), str(ROOT)]))
    ordered = queues if gpu == 0 else queues[::-1]
    while True:
        for jobs in ordered:
            try:
                model, panel, seed = jobs.get_nowait()
                break
            except Empty:
                continue
        else:
            return
        if done(model,panel,seed):
            continue
        options = ["--seed",str(seed),"--device",f"cuda:{gpu}"]
        if model == "atomfield":
            invocation = [args.field_python,"compare_md22_multiscale_probe.py","--panel",panel,*options]
            job_env = env
        else:
            output = FREECG/panel/f"seed{seed}"
            invocation = [args.freecg_python,"benchmark_large_training.py","--model","freecg",
                          "--data",str(DATA/f"{panel}.npz"),"--output",str(output),*options]
            job_env = freecg_env
        command = ["taskset","-c",str(affinity),*map(str,invocation)]
        print(f"Start {model} {panel} seed {seed} on cuda:{gpu}",flush=True)
        try:
            subprocess.run(command, env=job_env,cwd=ROOT,check=True)
        except subprocess.CalledProcessError:
            print(f"Retry {model} {panel} seed {seed} on cuda:{gpu}",flush=True)
            subprocess.run(command,env=job_env,cwd=ROOT,check=True)
        if not done(model,panel,seed):
            raise RuntimeError(f"Incomplete result for {model} {panel} {seed}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--field-python",type=Path,default=Path("/tmp/atomfield-mace/bin/python"))
    parser.add_argument("--freecg-python",type=Path,default=Path("/tmp/atomfield-freecg/bin/python"))
    parser.add_argument("--freecg-source",type=Path,default=Path("/tmp/atomfield-freecg-source"))
    args = parser.parse_args()
    OUT.mkdir(parents=True,exist_ok=True)
    freecg,field = Queue(),Queue()
    # The largest pending FreeCG system runs first on the cooler card.
    freecg_order = ("atat_cgcg_256", *(p for p in (*SYSTEMS,*RMD17_SYSTEMS) if p!="atat_cgcg_256"))
    for panel in freecg_order:
        for seed in SEEDS:
            if not done("freecg",panel,seed):
                freecg.put(("freecg",panel,seed))
    for panel in (*RMD17_SYSTEMS,*SYSTEMS):
        for seed in SEEDS:
            if not done("atomfield",panel,seed):
                field.put(("atomfield",panel,seed))
    print(f"Pending {field.qsize()} new AtomField heads and {freecg.qsize()} FreeCG runs.",flush=True)
    with (OUT/".run.lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        with ThreadPoolExecutor(max_workers=2) as pool:
            futures = [pool.submit(work,gpu,(freecg,field),args) for gpu in (0,1)]
            for result in futures:
                result.result()
    env = dict(os.environ,ATOMFIELD_FREECG_SOURCE=str(args.freecg_source),
               PYTHONPATH=os.pathsep.join([str(args.freecg_source),str(ROOT)]))
    subprocess.run([str(args.freecg_python),"summarize_multiscale_four_way.py"],cwd=ROOT,env=env,check=True)


if __name__ == "__main__":
    main()
