"""Prepare the official rMD17 trajectories and run the MD22 E/F protocol on them."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import fcntl
import hashlib
import json
from pathlib import Path
from queue import Empty, Queue
from shutil import copyfile
import subprocess
import sys
from time import time_ns
from urllib.request import urlopen

from benchmark_md22_varpro import RMD17_PANELS
from prepare_large_benchmark import RMD17_FILES, prepare, sha256
from run_quadratic_replication import DATA, ROOT, SEEDS
from summarize_md22_painn import RMD17_COMPARISON, run_paths


def matches(path, info):
    if not path.is_file() or path.stat().st_size != info["size"]:
        return False
    checksum = hashlib.md5(usedforsecurity=False)
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(2**20), b""):
            checksum.update(chunk)
    return checksum.hexdigest() == info["computed_md5"]


def prepare_series(name, info, cache):
    filename = info["name"]
    raw = cache / filename
    if not matches(raw, info):
        part = raw.with_suffix(".part")
        # Figshare redirects to a short-lived signed URL. Avoid a cached redirect.
        link = f'{info["download_url"]}?download=1&request={time_ns()}'
        subprocess.run(["curl", "--fail", "--silent", "--show-error", "--location",
                        "--retry", "3", "--connect-timeout", "20", "--max-time", "300",
                        "--output", str(part), link], check=True)
        if not matches(part, info):
            raise ValueError(f"File does not match the Figshare fingerprint: {filename}")
        part.replace(raw)
    source_hash = sha256(raw)
    for panel in (name, f"{name}_256"):
        data = DATA / f"{panel}.npz"
        manifest = data.with_suffix(".json")
        if data.is_file() and manifest.is_file():
            record = json.loads(manifest.read_text())
            if record["raw_sha256"] == source_hash and record["subset_sha256"] == sha256(data):
                continue
        prepare(panel, raw, DATA)
    print("Prepared", name, flush=True)


def run_gpu(gpu, core, jobs):
    launch = ["taskset", "-c", str(core), sys.executable]
    common = ["--device", f"cuda:{gpu}"]
    while True:
        try:
            model, panel, seed = jobs.get_nowait()
        except Empty:
            return
        field_path, painn_path = run_paths(panel, seed)
        if model == "atomfield":
            path = field_path
            command = ["benchmark_md22_varpro.py", "--panel", panel]
        else:
            path = painn_path
            command = ["benchmark_large_training.py", "--model", "painn",
                       "--data", str(DATA / f"{panel}.npz"), "--output", str(path)]
        if (path / "timing.json").is_file():
            continue
        print("Start", model, panel, seed, "GPU", gpu, flush=True)
        invocation = [*launch, *command, *common, "--seed", str(seed)]
        try:
            subprocess.run(invocation, cwd=ROOT, check=True)
        except subprocess.CalledProcessError:
            if (path / "run.log").is_file():
                copyfile(path / "run.log", path / "first_attempt.log")
            print("Retry", model, panel, seed, "GPU", gpu, flush=True)
            subprocess.run(invocation, cwd=ROOT, check=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, default=Path("/tmp/atomfield_rmd17_sources"))
    args = parser.parse_args()
    args.cache.mkdir(parents=True, exist_ok=True)
    RMD17_COMPARISON.mkdir(parents=True, exist_ok=True)
    with (RMD17_COMPARISON / ".run.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        api = "https://api.figshare.com/v2/articles/12672038/versions/4"
        with urlopen(api, timeout=30) as response:
            files = {info["id"]: info for info in json.load(response)["files"]}
        with ThreadPoolExecutor(max_workers=4) as downloads:
            for result in [downloads.submit(prepare_series, name, files[file_id], args.cache)
                           for name, file_id in RMD17_FILES.items()]:
                result.result()
        jobs = Queue()
        for seed in SEEDS:
            for panel in RMD17_PANELS:
                for model in ("atomfield", "painn"):
                    jobs.put((model, panel, seed))
        with ThreadPoolExecutor(max_workers=2) as training:
            devices = [training.submit(run_gpu, gpu, affinity, jobs) for gpu, affinity in ((0, 10), (1, 8))]
            for device in devices:
                device.result()
        subprocess.run([sys.executable, "summarize_md22_painn.py", "--dataset", "rmd17"], cwd=ROOT, check=True)


if __name__ == "__main__":
    main()
