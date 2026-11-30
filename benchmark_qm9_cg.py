"""CPU forward and force timings for the exact field and NequIP QM9 implementations.

From the project root:
  OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 taskset -c 4 \
    /tmp/atom-field-nequip/bin/python benchmark_qm9_cg.py
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import statistics
from time import perf_counter

import e3nn
import nequip
import numpy as np
import torch

from atom_field import AtomFieldPotential
from nequip_baseline import NequIPEnergy
from training import energy_force_loss
from width_energy import width_energy


def training_batches(path):
    batches = []
    with np.load(path) as data:
        idx = data["train_idx"]
        z, pos = data["z"][idx], data["pos"][idx]
        species = np.unique(z[z > 0])
        for start in range(0, len(idx), 8):
            elements = z[start:start+8]
            xyz = pos[start:start+8]
            mask = elements > 0
            batches.append((torch.from_numpy(np.searchsorted(species, elements[mask])),
                            torch.from_numpy(xyz[mask]).float(),
                            torch.from_numpy(np.nonzero(mask)[0])))
    return batches, species.tolist()


def pad_batches(batches):
    padded = []
    for z, pos, batch in batches:
        sizes = torch.bincount(batch).tolist()
        padded_z = torch.nn.utils.rnn.pad_sequence(z.split(sizes), batch_first=True)
        padded_pos = torch.nn.utils.rnn.pad_sequence(pos.split(sizes), batch_first=True)
        mask = torch.arange(max(sizes))[None, :] < torch.tensor(sizes)[:, None]
        padded.append((padded_z, padded_pos, mask))
    return padded


def evaluate(model, batches, compute_forces):
    energies, forces = [], []
    with torch.set_grad_enabled(compute_forces):
        for z, pos, batch in batches:
            coords = pos.detach().clone().requires_grad_(compute_forces)
            energy = model(z, coords, batch)
            if compute_forces:
                force = -torch.autograd.grad(energy.sum(), coords, create_graph=False)[0]
                forces.append(force)
            energies.append(energy.detach())
    return energies, forces


def time_mode(model, batches, forces):
    for _ in range(3):
        evaluate(model, batches, forces)
    times = []
    for _ in range(7):
        start = perf_counter()
        evaluate(model, batches, forces)
        times.append(perf_counter() - start)
    return {"seconds_per_64":times, "median_seconds":statistics.median(times)}


def load_model(name, species, selection):
    family = "field" if name.startswith("field") else "nequip"
    selected = selection[family + "_selected"]
    path = Path(selected["checkpoint"])
    assert hashlib.sha256(path.read_bytes()).hexdigest() == selected["sha256"]
    ck = torch.load(path, weights_only=True, map_location="cpu")
    assert ck["atomic_numbers"] == species
    torch.manual_seed(43)
    if family == "field":
        model = AtomFieldPotential(len(species))
    else:
        model = NequIPEnergy(len(species), ck["avg_neighbors"], 3.0, l_max=2 if name == "nequip_l2" else 1)
    if name != "nequip_l2":
        model.load_state_dict(ck["state_dict"])
    return model, path


def run(name, batches, species, selection):
    model, path = load_model(name, species, selection)
    parameters = sum(p.numel() for p in model.parameters())
    model.eval().requires_grad_(False)
    operator = model
    equivalence = None
    if name == "field_collected":
        energies_direct, forces_direct = evaluate(model, batches, True)
        batches = pad_batches(batches)
        def operator(z, pos, mask):
            return width_energy(model, z, pos, mask)
        energies, forces = evaluate(operator, batches, True)
        delta_e = torch.cat(energies) - torch.cat(energies_direct)
        delta_f = torch.cat([f[mask] for f,(_,_,mask) in zip(forces,batches)]) - torch.cat(forces_direct)
        equivalence = {"max_abs_energy_eV":float(delta_e.abs().max()),
                       "max_abs_force_eV_A":float(delta_f.abs().max())}
        if max(equivalence.values()) >= 2e-4:
            raise RuntimeError(f"Collected and direct FP32 readouts diverge: {equivalence}")
    e, _ = evaluate(operator, batches, False)
    e_f, f = evaluate(operator, batches, True)
    torch.testing.assert_close(torch.cat(e), torch.cat(e_f))
    assert all(t.isfinite().all() for t in [*e,*f])
    product_paths = [
        {"module":key, "instructions":len(component.instructions),
         "input_irreps":str(component.irreps_in1), "edge_irreps":str(component.irreps_in2),
         "out_irreps":str(component.irreps_out), "weight_numel":component.weight_numel}
        for key,component in model.named_modules() if key.endswith(".tp")
    ]
    return {"parameters":parameters, "checkpoint":None if name == "nequip_l2" else str(path),
            "trained":name != "nequip_l2", "edge_tensor_product_paths":product_paths,
            "equivalence_to_direct_field":equivalence,
            "energy":time_mode(operator, batches, False), "energy_and_force":time_mode(operator, batches, True)}


def time_energy_training(name, batches, species, selection, data_path):
    model, path = load_model(name, species, selection)
    model.train()
    with np.load(data_path) as data:
        train = data["train_idx"]
        z, energies = data["z"][train], data["energy"][train]
    counts = np.stack([(z == element).sum(1) for element in species], axis=1)
    sizes = counts.sum(1)
    reference = np.linalg.lstsq(counts, energies, rcond=None)[0]
    targets = torch.from_numpy(energies - counts @ reference).float().split(8)
    scale = float(np.std(energies / sizes))
    sizes = torch.from_numpy(sizes).split(8)
    if name == "field_collected":
        batches = pad_batches(batches)
        def operator(z, pos, mask):
            return width_energy(model, z, pos, mask)
    else:
        operator = model
    optimizer = torch.optim.Adam(model.parameters(), lr=0.003)

    def epoch():
        for (z, xyz, batch), n, target in zip(batches, sizes, targets):
            optimizer.zero_grad(set_to_none=True)
            energy = operator(z, xyz.clone(), batch)
            loss = energy_force_loss(energy, target, n, scale)
            loss.backward()
            optimizer.step()

    for _ in range(3):
        epoch()
    elapsed = []
    for _ in range(7):
        start = perf_counter()
        epoch()
        elapsed.append(perf_counter() - start)
    assert all(p.detach().isfinite().all() for p in model.parameters())
    return {"checkpoint":None if name == "nequip_l2" else str(path),
            "parameters":sum(p.numel() for p in model.parameters()),
            "seconds_per_64":elapsed, "median_seconds":statistics.median(elapsed)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    names = ["field","field_collected","nequip_l1","nequip_l2"]
    parser.add_argument("--model", nargs="+", choices=names)
    parser.add_argument("--training", action="store_true", help="Time energy-only Adam updates")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    data = Path("data/qm9_small.npz")
    batches, species = training_batches(data)
    selection = json.loads(Path("results/tuning/selection.json").read_text())
    assert len(batches) == 8
    result = dict(data_sha256=hashlib.sha256(data.read_bytes()).hexdigest(),
                  torch=str(torch.__version__), nequip=nequip.__version__, e3nn=e3nn.__version__,
                  dtype="float32", device="cpu", logical_cpu=sorted(os.sched_getaffinity(0)),
                  cpu_model=next(line.split(":",1)[1].strip() for line in Path("/proc/cpuinfo").read_text().splitlines()
                                 if line.startswith("model name")),
                  threads=torch.get_num_threads(),interop_threads=torch.get_num_interop_threads(),
                  molecules=64, atoms=sum(len(b[0]) for b in batches), batch_size=8,
                  warmup_passes=3, timed_passes=7,
                  timing="Full model including graph rebuild, fresh cloned positions each call, no geometry caching. "
                         "Eight prepacked batches per pass. Frozen weights, energy in no_grad; "
                         "energy+forces via -dE/dR in one call, create_graph=False. "
                         "No file I/O, optimizer, initial model construction, or JIT warmup in timings.",
                  models={})
    if args.training:
        result["timing"] = ("Energy-only Adam, lr 0.003, original normalized residual energy loss. "
                            "Eight optimizer updates per pass, fixed 64 molecules in stored training order. "
                            "Trainable parameters and optimizer state evolve throughout warmup and timed passes; "
                            "fresh coordinates and graphs, no validation, logging or checkpoint writing in timing.")
        models = args.model or ["field_collected","nequip_l1"]
        for name in models:
            result["models"][name] = time_energy_training(name,batches,species,selection,data)
            print(name, result["models"][name]["median_seconds"], flush=True)
        default_output = Path("results/cost_cg/qm9_train_step.json")
    else:
        for name in args.model or names:
            result["models"][name] = run(name,batches,species,selection)
            print(name, {measure:result["models"][name][measure]["median_seconds"]
                         for measure in ("energy","energy_and_force")}, flush=True)
        default_output = Path("results/cost_cg/qm9_cpu.json")
    output = args.output or default_output
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(result,indent=2,allow_nan=False)+"\n")


if __name__ == "__main__":
    main()
