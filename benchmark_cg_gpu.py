"""Single-RTX-4090 timing of QM9 checkpoint energies and first coordinate derivatives."""
import hashlib
import json
import os
from pathlib import Path
import platform
from statistics import median
from time import perf_counter

import e3nn
import nequip
import numpy as np
import torch
import triton

from atom_field import AtomFieldPotential
from nequip_baseline import build_model
from width_energy import width_energy
from width_pairs_cuda import width_pairs_cuda
from width_train import load_data


def inputs(data):
    batches = []
    for indices in data.train.split(8):
        mask = data.mask[indices]
        xyz = data.pos[indices]
        types = data.z[indices]
        batch = torch.arange(len(indices), device=indices.device)[:, None].expand_as(mask)
        batches.append((types, xyz, mask, types[mask], xyz[mask], batch[mask]))
    return batches


def forward(name, models, batch, with_force):
    z, pos, mask, packed_z, packed_pos, batch_ids = batch
    with torch.set_grad_enabled(with_force):
        if name == "nequip_l1":
            xyz = packed_pos.detach().requires_grad_(with_force)
            energy = models[name](packed_z, xyz, batch_ids)
        else:
            xyz = pos.detach().requires_grad_(with_force)
            pairs = width_pairs_cuda if name == "field_fused" else None
            energy = width_energy(models["field"], z, xyz, mask, pair_fn=pairs)
        forces = -torch.autograd.grad(energy.sum(), xyz)[0] if with_force else None
        return energy.detach(), forces


def timed_sweep(name, models, batches, forces):
    torch.cuda.synchronize()
    start = perf_counter()
    for batch in batches:
        forward(name, models, batch, forces)
    torch.cuda.synchronize()
    return 1000*(perf_counter()-start)/len(batches)


def main():
    torch.set_num_threads(1)
    torch.cuda.set_device(0)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    data = load_data("cuda:0")
    batches = inputs(data)
    models, fingerprints = {}, {}
    for name, dirname in (("field","field"),("nequip_l1","nequip")):
        path = Path("results/tuning") / f"{dirname}_lr0.003" / "best.pt"
        ck = torch.load(path, map_location="cpu", weights_only=True)
        assert ck["atomic_numbers"] == data.species
        model = (AtomFieldPotential(len(data.species)) if name == "field" else
                 build_model(len(data.species), ck["avg_neighbors"], 3.0))
        model.load_state_dict(ck["state_dict"])
        models[name] = model.cuda().eval().requires_grad_(False)
        fingerprints[name] = hashlib.sha256(path.read_bytes()).hexdigest()

    largest_energy_delta, largest_force_delta = 0., 0.
    for batch in batches:
        ref_e, ref_f = forward("field_torch", models, batch, True)
        fast_e, fast_f = forward("field_fused", models, batch, True)
        max_e, max_f = float(abs(ref_e-fast_e).max()), float(abs(ref_f-fast_f).max())
        largest_energy_delta = max(largest_energy_delta, max_e)
        largest_force_delta = max(largest_force_delta, max_f)
        torch.testing.assert_close(fast_e, ref_e, rtol=1e-5, atol=1e-5)
        torch.testing.assert_close(fast_f, ref_f, rtol=1e-5, atol=2e-5)
        en, f = forward("nequip_l1", models, batch, True)
        if not (torch.isfinite(en).all() and torch.isfinite(f).all()):
            raise ArithmeticError("Nonfinite NequIP result")

    methods = ("field_torch", "field_fused", "nequip_l1")
    warmups, repeats = 3, 15
    results = {}
    for mode, compute_force in (("energy", False), ("energy_and_forces", True)):
        for _ in range(warmups):
            for name in methods:
                timed_sweep(name, models, batches, compute_force)
        timing = {name: [] for name in methods}
        for rep in range(repeats):
            for name in methods[rep%3:]+methods[:rep%3]:
                timing[name].append(timed_sweep(name,models,batches,compute_force))
        results[mode] = {key: {"p50_ms_per_batch":median(samples),
                             "p25_p75_ms_per_batch":np.percentile(samples, [25,75]).tolist(),
                             "all_ms_per_batch":samples} for key,samples in timing.items()}
        for name in methods:
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()
            before = torch.cuda.memory_allocated()
            for batch in batches:
                forward(name, models, batch, compute_force)
            torch.cuda.synchronize()
            results[mode][name]["peak_extra_allocated_MiB"] = (torch.cuda.max_memory_allocated()-before) / 2**20

    record = dict(device=torch.cuda.get_device_name(), device_index=0, cpu_affinity=sorted(os.sched_getaffinity(0)),
                  cpu_threads=torch.get_num_threads(), python=platform.python_version(), torch=str(torch.__version__),
                  cuda=torch.version.cuda, e3nn=e3nn.__version__, nequip=nequip.__version__, triton=triton.__version__,
                  dtype="float32", tf32_matmul=torch.backends.cuda.matmul.allow_tf32,
                  tf32_cudnn=torch.backends.cudnn.allow_tf32, checkpoint_sha256=fingerprints,
                  batch_size=8, n_batches=len(batches), n_molecules=64,
                  qm9_ids=data.qm9_id[data.train].tolist(),
                  protocol="On-device inputs in train_idx order. Each stable-walltime replicate sweeps all "
                           "eight batches, synchronized at the sweep boundaries. No geometry, neighbor or angular cache. "
                           "Geometry-independent packing and data transfer are excluded. Field batches padded; "
                           "official NequIP adapter receives flat atomic inputs. No parameter gradients or label losses. "
                           "Fused field kernel supports first coordinate derivatives; force-loss backward is separate.",
                  warmup_replicates=warmups, measured_replicates=repeats, result=results,
                  replay_fused_vs_torch_field_max_abs_energy_eV=largest_energy_delta,
                  replay_fused_vs_torch_field_max_abs_force_eV_A=largest_force_delta)
    out = Path("results/cost_cg/qm9_gpu.json")
    out.parent.mkdir(exist_ok=True, parents=True)
    out.write_text(json.dumps(record, indent=2, allow_nan=False)+"\n")
    for mode, variants in results.items():
        print(mode, {k: round(v["p50_ms_per_batch"],4) for k,v in variants.items()})
    print("fused-vs-torch", largest_energy_delta, largest_force_delta)


if __name__ == "__main__":
    main()
