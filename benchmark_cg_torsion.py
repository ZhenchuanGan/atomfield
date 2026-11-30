"""Time two frozen AtomField readouts and NequIP on the same fixed three-bond graphs."""
import argparse
import hashlib
import json
import os
import platform
from pathlib import Path
from time import perf_counter

import e3nn
import nequip
import numpy as np
import torch
from nequip.data import AtomicDataDict as Keys

from atom_field import AtomFieldPotential
from nequip_baseline import build_model
from torsion_energy import torsion_center_channels
from torsion_multiscale import multiscale_channels
from torsion_train import Scan


DATA = Path("data/torsion_scan.npz")
LOCKED = Path("results/torsion_element_baseline/locked.json")


def field_energy(name, scan):
    head = json.loads(LOCKED.read_text())["models"][name]["45"]
    path = Path(head["path"])
    if hashlib.sha256(path.read_bytes()).hexdigest() != head["sha256"]:
        raise ValueError(f"Checkpoint hash mismatch: {path}")
    ck = torch.load(path, map_location="cpu", weights_only=True)
    model = AtomFieldPotential(len(scan.species)).to(scan.pos).eval().requires_grad_(False)
    model.load_state_dict(ck["state_dict"])
    coeff = scan.pos.new_tensor(head["weights"])
    weights = coeff[:4] + (scan.z == scan.species.index(1)).unsqueeze(1) * coeff[4:]
    widths = ck.get("model_settings", {}).get("input_widths_A")
    def energy(pos):
        if widths is None:
            value = torsion_center_channels(model, scan.z, pos, "full", edge_mask=scan.edge_mask)
        else:
            value = multiscale_channels(model, scan.z, pos, widths, scan.edge_mask)
        return ((value * weights).sum(-1) + model.element_bias(scan.z).squeeze(-1)).sum(1)
    return energy


def cg_energy(scan, batch_size):
    torch.manual_seed(45)
    n = len(scan.z)
    net = build_model(len(scan.species), scan.edge_mask.sum().item()/n).network
    net.to(scan.pos).eval().requires_grad_(False)
    systems = torch.arange(batch_size, device=scan.pos.device)
    edges = scan.edge_mask.nonzero().T
    edges = (edges[:, None, :] + n*systems[None,:,None]).reshape(2,-1).contiguous()
    static = {Keys.ATOM_TYPE_KEY:scan.z.repeat(batch_size)[:,None], Keys.EDGE_INDEX_KEY:edges,
              Keys.BATCH_KEY:systems.repeat_interleave(n), Keys.BATCH_PTR_KEY:n*torch.arange(
                  batch_size+1, device=scan.pos.device)}
    def energy(pos):
        # Provide a fresh mapping each time so all geometric features are recomputed.
        return net({**static, Keys.POSITIONS_KEY:pos.reshape(-1,3)})[Keys.TOTAL_ENERGY_KEY].reshape(-1)
    return energy


def measure(energy, pos, with_forces, warmup, rounds, repeats):
    def call():
        if with_forces:
            coords = pos.detach().requires_grad_()
            pred = energy(coords)
            force = -torch.autograd.grad(pred.sum(), coords)[0]
            return pred.detach(), force.detach()
        with torch.no_grad():
            return (energy(pos),)
    def sync():
        if pos.is_cuda:
            torch.cuda.synchronize(pos.device)
    for _ in range(warmup):
        output = call()
    assert all(torch.isfinite(x).all().item() for x in output)
    assert output[0].shape == (len(pos),)
    if with_forces:
        assert output[1].shape == pos.shape
        if output[1].sum(1).abs().max().item() > 1e-6:
            raise ValueError("Net force check failed")
    sync()
    samples = []
    for _ in range(rounds):
        start = perf_counter()
        for _ in range(repeats):
            call()
        sync()
        samples.append((perf_counter()-start)*1000/repeats)
    extra = {}
    if pos.is_cuda:
        before = torch.cuda.memory_allocated(pos.device)
        torch.cuda.reset_peak_memory_stats(pos.device)
        call()
        sync()
        extra["peak_extra_allocated_MiB"] = (torch.cuda.max_memory_allocated(pos.device)-before)/2**20
    return dict(median_ms=float(np.median(samples)), rounds_ms=samples, **extra), tuple(x.cpu().numpy() for x in output)


def main(args):
    torch.set_default_dtype(torch.float64)
    torch.set_num_threads(1)
    result = dict(readout_seed=45, weights="AtomField locked rigid fits; NequIP random seed 45 for timing only",
                  environment=dict(torch=str(torch.__version__), e3nn=e3nn.__version__, nequip=nequip.__version__,
                                   cpu_affinity=sorted(os.sched_getaffinity(0)), cpu_threads=torch.get_num_threads(),
                                   platform=platform.platform()),
                  batch_size=args.batch_size,
                  regime="Fixed H–O–O–H chain, 3 bidirectional bonds, 4 atoms per molecule, FP64. "
                         "Topology, species and weights are preloaded. Every call rebuilds coordinate-dependent "
                         "features; E under no_grad, E+F first coordinate derivative only. Excludes warmup and I/O.",
                  warmup=args.warmup, rounds=args.rounds, repeats=args.repeats, results={})
    previous = {}
    for device in args.devices:
        scan = Scan(DATA, device, bond_only=True)
        if not 1 <= args.batch_size <= len(scan.pos):
            raise ValueError(f"Expected 1 to {len(scan.pos)} separate conformations")
        ids = scan.indices("train")[::5][:8] if args.batch_size == 8 else np.arange(args.batch_size)
        pos = scan.pos[ids].contiguous()
        result["angles_deg"] = scan.degrees[ids].tolist()
        if pos.is_cuda:
            result["environment"][device] = torch.cuda.get_device_name(pos.device)
        models = {"atomfield_shared":field_energy("shared",scan),"atomfield_distinct":field_energy("distinct",scan),
                  "nequip_l1":cg_energy(scan,len(pos))}
        scores = {}
        for name, energy in models.items():
            measures = {}
            for mode in ("E","E+F"):
                stats, out = measure(energy,pos,mode=="E+F",args.warmup,args.rounds,args.repeats)
                key = (name,mode)
                if key in previous:
                    for values,reference in zip(out,previous[key]):
                        np.testing.assert_allclose(values,reference,rtol=1e-7,atol=1e-7)
                else:
                    previous[key] = out
                measures[mode] = stats
                print(device,name,mode,round(stats["median_ms"],4),flush=True)
            scores[name] = measures
        result["results"][device] = scores
    name = "torsion" if args.batch_size == 8 else f"torsion_b{args.batch_size}"
    path = Path("results/cost_cg") / (name + ".json")
    path.parent.mkdir(exist_ok=True, parents=True)
    path.write_text(json.dumps(result,indent=2,allow_nan=False)+"\n")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--devices", nargs="+", default=["cpu","cuda:1"])
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--warmup", type=int, default=12)
    ap.add_argument("--rounds", type=int, default=7)
    ap.add_argument("--repeats", type=int, default=6)
    main(ap.parse_args())
