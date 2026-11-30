"""Persistent two-GPU queue. Advisory locks allow another worker to resume after interruption."""
import argparse
import fcntl
import json
import os
import signal
from pathlib import Path
import subprocess
from time import sleep, time

from .data import MODELS, OUT, ROOT, TASKS, file_for
from .status import publish

RUNTIME = ROOT / "data/freecg_paper/runtime"
ENVS = {"atomfield": Path.home()/"miniconda3/envs/yolov5/bin/python", "mace":RUNTIME/"mace/bin/python",
        "freecg":RUNTIME/"freecg/bin/python", "painn":RUNTIME/"painn/bin/python"}


def jobs(gpu=1):
    # Verify all four architectures first on the public default rMD17 system.
    # Interleave dataset families thereafter, so every family receives compute.
    families = [(ds, iter(tasks)) for ds,tasks in TASKS.items()]
    while families:
        remaining=[]
        for ds, targets in families:
            target=next(targets,None)
            if target is not None:
                for model in (("freecg","atomfield","mace","painn") if gpu==0 else MODELS):
                    yield ds,target,model
                remaining.append((ds,targets))
        families=remaining


def worker(gpu):
    env=dict(os.environ,CUDA_VISIBLE_DEVICES=str(gpu),OMP_NUM_THREADS="1",OPENBLAS_NUM_THREADS="1",MKL_NUM_THREADS="1",
             ATOMFIELD_FREECG_SOURCE=str(RUNTIME/"freecg-source"))
    env["PYTHONPATH"]=str(ROOT)+os.pathsep+env["ATOMFIELD_FREECG_SOURCE"]
    guard=(OUT/f"gpu{gpu}.lock").open("a")
    fcntl.flock(guard,fcntl.LOCK_EX)
    while True:
        publish()
        outstanding=0
        for ds,target,model in jobs(gpu):
            folder=OUT/ds/target/model
            if (folder/"test.json").exists() or (folder/"failure.json").exists():
                continue
            outstanding+=1
            if not file_for(ds,target).exists():
                continue
            folder.mkdir(parents=True,exist_ok=True)
            with (folder/"job.lock").open("a") as lock:
                try:
                    fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
                except BlockingIOError:
                    continue
                if (folder/"test.json").exists() or (folder/"failure.json").exists():
                    continue
                print("start",ds,target,model,"gpu",gpu,flush=True)
                with (folder/"run.log").open("a",buffering=1) as log:
                    proc=subprocess.Popen([str(ENVS[model]),"-u","-m","freecg_study.train",ds,target,model],
                                          env=env,cwd=ROOT,stdout=log,stderr=subprocess.STDOUT,pass_fds=(lock.fileno(),guard.fileno()))
                    paused=False
                    refreshed=0.
                    while proc.poll() is None:
                        if gpu==1:
                            try:
                                temperature=int(subprocess.check_output(["nvidia-smi","-i",str(gpu),
                                    "--query-gpu=temperature.gpu","--format=csv,noheader,nounits"],text=True,timeout=4).strip())
                                if not paused and temperature>=80:
                                    proc.send_signal(signal.SIGSTOP)
                                    paused=True
                                elif paused and temperature<=70:
                                    proc.send_signal(signal.SIGCONT)
                                    paused=False
                            except (ValueError,subprocess.SubprocessError):
                                pass
                        if time()-refreshed>45:
                            publish()
                            refreshed=time()
                        sleep(2 if gpu==1 else 5)
                    code=proc.returncode
                if code:
                    if code in (-signal.SIGINT, -signal.SIGTERM):
                        return
                    (folder/"failure.json").write_text(json.dumps(dict(returncode=code,at=time())))
                break
        else:
            if not outstanding:
                return
            sleep(30)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("gpu",type=int)
    worker(parser.parse_args().gpu)
