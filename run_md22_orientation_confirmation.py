"""Run the prespecified MD22 field-orientation comparison one GPU job at a time."""
import argparse
import fcntl
import json
from pathlib import Path
import shlex
import subprocess
import sys


ROOT = Path(__file__).resolve().parent
OUT = ROOT / "results/md22_orientation_confirmation"
DATA = ROOT / "data/large_benchmark"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="cuda:1", help="Visible CUDA device for both models")
    parser.add_argument("--pilot", action="store_true", help="Run only the first prespecified pair, DHA seed 43")
    parser.add_argument("--dry-run", action="store_true", help="Print the scheduled commands")
    args = parser.parse_args()
    protocol = json.loads((OUT / "protocol.json").read_text())
    seeds = protocol["seeds"][:1] if args.pilot else protocol["seeds"]
    molecules = list(protocol["panels"])[:1] if args.pilot else list(protocol["panels"])
    commands = []
    for seed in seeds:
        for molecule in molecules:
            variants = protocol["variants"] if seed % 2 else reversed(protocol["variants"])
            for variant in variants:
                commands.append([sys.executable, str(ROOT / "run_md22_orientation_fit.py"),
                                 "--panel", protocol["panels"][molecule], "--variant", variant,
                                 "--seed", str(seed), "--device", args.device])
    if args.dry_run:
        for command in commands:
            print(shlex.join(command))
        return

    with (OUT / "queue.lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            parser.exit(1, "Another MD22 orientation queue is running. Its active fit writes run.log.\n")
        panels = [DATA / protocol["panels"][molecule] for molecule in molecules]
        if any(not path.with_suffix(ext).is_file() for path in panels for ext in (".npz", ".json")):
            subprocess.run([sys.executable, str(ROOT / "prepare_md22_orientation_confirmation.py")],
                           check=True, cwd=ROOT)
        for ordinal, command in enumerate(commands, 1):
            print(f"[{ordinal}/{len(commands)}] {shlex.join(command)}", flush=True)
            subprocess.run(command, check=True, cwd=ROOT)
            if ordinal % len(protocol["variants"]) == 0:
                report = [sys.executable, str(ROOT / "benchmark_md22_orientation_report.py")]
                if ordinal == len(commands) and not args.pilot:
                    report.append("--require-complete")
                subprocess.run(report, check=True, cwd=ROOT)
        print(OUT / "REPORT.md", flush=True)


if __name__ == "__main__":
    main()
