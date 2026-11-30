"""Synchronized single-geometry end-to-end E/F latency on one GPU.

Load the actual validation-selected checkpoints and replay all archived test
outputs before timing. Model parameters, species and graph topology remain
resident. No coordinate-dependent features or neighbor displacements are
cached. Only one architecture is present in the PyTorch allocator at a time.
"""
import argparse
import gc
from hashlib import sha256
from itertools import permutations
import json
from time import perf_counter_ns
from weakref import ref

import numpy as np
import torch

from benchmark_ethane_m3 import BUDGETS, MODELS, OUT, SEEDS, STAGES, Potential, Stage, folder, model_for, save_json


def read_case(kind, stage, budget, seed, data):
    path = folder(kind, stage, budget, seed)
    metrics = json.loads((path / "metrics.json").read_text())
    assert (metrics["model"], metrics["stage"], metrics["budget"], metrics["seed"]) == (kind, stage, budget, seed)
    assert metrics["data_sha256"] == data.sha
    with np.load(path / "predictions.npz") as predictions:
        np.testing.assert_array_equal(data.test, predictions["test_ids"])
        expected = (predictions["test_energy"], predictions["test_force"])
    checkpoint = path / "best.pt"
    return checkpoint, expected, dict(test_force_mae_eV_A=metrics["test"]["force"],
                                      best_step=metrics["best_step"],
                                      checkpoint_sha256=sha256(checkpoint.read_bytes()).hexdigest())


def load(kind, checkpoint, data, device):
    model = Potential(model_for(kind), data.z).to(dtype=torch.float64)
    model.load_state_dict(torch.load(checkpoint, map_location="cpu", weights_only=True))
    return model.eval().requires_grad_(False).to(device=device)


def replay(model, frames, expected, device):
    archive_e, archive_f = expected
    energy, force = [], []
    for frame in frames:
        e, f = model.energy_force(frame.to(device))
        energy.append(float(e.detach().cpu()[0]))
        force.append(f.detach().cpu()[0].numpy())
    # Batched training and single-configuration contraction may round differently.
    np.testing.assert_allclose(energy, archive_e, rtol=2.e-6, atol=2.e-6)
    np.testing.assert_allclose(force, archive_f, rtol=2.e-6, atol=2.e-6)
    return dict(energy_eV=float(np.max(abs(energy-archive_e))),
                force_eV_A=float(np.max(abs(force-archive_f))))


def sample(model, cpu_frame, device, transfer):
    # One current sample on the device for the resident-input scope. In the
    # transfer scope the source is contiguous ordinary (pageable) host RAM.
    pos = cpu_frame if transfer else cpu_frame.to(device)
    torch.cuda.synchronize(device)
    torch.cuda.reset_peak_memory_stats(device)
    baseline = torch.cuda.memory_allocated(device)
    begin = perf_counter_ns()
    if transfer:
        pos = pos.to(device)
    e, f = model.energy_force(pos)
    if transfer:
        e, f = e.detach().cpu(), f.detach().cpu()
    torch.cuda.synchronize(device)
    elapsed = (perf_counter_ns()-begin) / 1.e6
    peak = torch.cuda.max_memory_allocated(device)
    return elapsed, baseline, peak


def stats(values):
    ms, baseline, peak = np.array(values).T
    mib = 1024**2
    return dict(samples=len(ms), p50_ms=float(np.median(ms)), p90_ms=float(np.percentile(ms, 90)),
                p50_baseline_MiB=float(np.median(baseline)/mib), max_absolute_peak_MiB=float(peak.max()/mib),
                max_incremental_peak_MiB=float((peak-baseline).max()/mib))


def stage_benchmark(stage, args, device):
    data = Stage(stage, args.budget, "cpu")
    frames = [data.pos[i:i+1].contiguous() for i in data.test]
    cases = {k:read_case(k, stage, args.budget, args.seed, data) for k in MODELS}
    rows = {k:{"resident": [], "host_roundtrip": []} for k in MODELS}
    result = {}
    # Initialize all library contexts and replay every model before the first
    # timed block. CUDA BLAS/solver workspaces can outlive their model.
    for kind, (checkpoint, expected, meta) in cases.items():
        model = load(kind, checkpoint, data, device)
        result[kind] = dict(**meta, replay_max_abs=replay(model, frames, expected, device),
                            idle_allocator_bytes=[])
        del model
    previous = None
    orders = list(permutations(MODELS))
    for round_id in range(args.cycles * len(orders)):
        # All architectures see exactly the same ordered inputs within a round.
        frame_order = np.random.default_rng(731 + round_id).permutation(len(frames))
        for kind in orders[round_id % len(orders)]:
            gc.collect()
            torch.cuda.empty_cache()
            if previous is not None and previous() is not None:
                raise RuntimeError("The previous model is still alive")
            result[kind]["idle_allocator_bytes"].append(torch.cuda.memory_allocated(device))
            model = load(kind, cases[kind][0], data, device)
            previous = ref(model)
            for i in range(args.warmup):
                frame = frames[frame_order[i % len(frames)]]
                sample(model, frame, device, transfer=bool(i % 2))
            for k, index in enumerate(frame_order):
                # Alternate the two scope orders within each model as well.
                for transfer in ((False,True) if (k+round_id)%2==0 else (True,False)):
                    name = "host_roundtrip" if transfer else "resident"
                    ms, baseline, peak = sample(model, frames[index], device, transfer)
                    rows[kind][name].append(dict(round=round_id, frame=int(data.test[index]),
                                                 ms=ms, baseline_bytes=baseline, peak_bytes=peak))
            del model
    for kind, scopes in rows.items():
        for scope, records in scopes.items():
            result[kind][scope] = stats([(r["ms"],r["baseline_bytes"],r["peak_bytes"]) for r in records])
            result[kind][scope]["per_call"] = records
    return dict(data_sha256=data.sha, frame_ids=data.test.tolist(), models=result)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--stage", nargs="+", choices=STAGES, default=["rigid","angle"])
    parser.add_argument("--budget", type=int, choices=BUDGETS, default=24)
    parser.add_argument("--seed", type=int, choices=SEEDS, default=43)
    parser.add_argument("--cycles", type=int, default=1, help="Complete repeats of the six model order permutations")
    parser.add_argument("--warmup", type=int, default=4, help="Untimed calls after each checkpoint load")
    parser.add_argument("--output-name", default="latency.json", help="JSON filename in the experiment folder")
    args = parser.parse_args()
    if args.cycles < 1 or args.warmup < 2 or len(set(args.stage)) != len(args.stage):
        parser.error("Use at least one cycle, at least two warmups, and distinct stages")
    device = torch.device(args.device)
    if device.type != "cuda":
        parser.error("Select one CUDA GPU")
    torch.cuda.set_device(device)
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    result = dict(device=str(device), gpu=torch.cuda.get_device_name(device), torch_version=str(torch.__version__),
                  cuda_version=torch.version.cuda, dtype="float64", batch=1, cpu_threads=1, seed=args.seed,
                  train_budget=args.budget, warmups_per_model_load=args.warmup, cycles=args.cycles,
                  model_orders=[list(v) for v in permutations(MODELS)],
                  scope="Preloaded checkpoint and fixed graph; complete energy and negative coordinate gradient. "
                        "CPU wall clock with CUDA completion synchronization. Resident keeps E/F on GPU; "
                        "host_roundtrip includes pageable CPU input transfer and GPU energy/force copies back. "
                        "Peak is process PyTorch allocated memory, excluding allocator reserve and CUDA context.",
                  stages={})
    for stage in args.stage:
        result["stages"][stage] = stage_benchmark(stage, args, device)
        for name, model in result["stages"][stage]["models"].items():
            print(stage, name, "p50/p90 (ms), peak (MiB)",
                  [(scope, round(model[scope]["p50_ms"],3), round(model[scope]["p90_ms"],3),
                    round(model[scope]["max_absolute_peak_MiB"],3)) for scope in ("resident","host_roundtrip")],
                  flush=True)
    save_json(OUT / args.output_name, result)


if __name__ == "__main__":
    main()
