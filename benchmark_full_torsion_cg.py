"""Complete NequIP HOOH training, validation selection, persistence and held-out evaluation.

Example: OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 taskset -c 10 \
    /tmp/atom-field-nequip/bin/python benchmark_full_torsion_cg.py --lmax 1 2 3
"""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
from time import perf_counter


BASE = Path("results/cost_cg/full_torsion")
DATA = Path("data/torsion_scan.npz")
SEED = 45
EPOCHS = 200


def write_json(path, payload):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(payload, indent=2, allow_nan=False) + "\n")
    tmp.replace(path)


def worker(lmax, depth, folder, device):
    import csv
    import hashlib

    import e3nn
    import nequip
    import numpy as np
    import torch
    from nequip.data import AtomicDataDict as Keys

    from nequip_baseline import NequIPEnergy
    from torsion_train import Scan, evaluate, fit, score

    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.set_default_dtype(torch.float64)
    torch.cuda.set_device(device)
    scan = Scan(DATA, device, bond_only=True)
    assert np.array_equal([len(scan.indices(s)) for s in ("train","val","test","guard")], [43,15,25,8])
    assert scan.edge_mask.nonzero().tolist() == [[0,1],[1,0],[1,2],[2,1],[2,3],[3,2]]
    n = len(scan.z)
    static_batches = {}
    edges = scan.edge_mask.nonzero().T
    def predict(model, scan, ids, mode, order, train):
        coords = scan.pos[np.append(ids, scan.anchor)].detach().requires_grad_()
        size = len(coords)
        if size not in static_batches:
            b = torch.arange(size, device=coords.device)
            static_batches[size] = {
                Keys.ATOM_TYPE_KEY:scan.z.repeat(size)[:,None],
                Keys.EDGE_INDEX_KEY:(edges[:,None,:] + n*b[None,:,None]).reshape(2,-1).contiguous(),
                Keys.BATCH_KEY:b.repeat_interleave(n),
                Keys.BATCH_PTR_KEY:n*torch.arange(size+1, device=coords.device),
            }
        inputs = {**static_batches[size], Keys.POSITIONS_KEY:coords.reshape(-1,3)}
        energy = model(inputs)[Keys.TOTAL_ENERGY_KEY].reshape(-1)
        force = -torch.autograd.grad(energy.sum(), coords, create_graph=train)[0][:-1]
        return energy[:-1] - energy[-1], force, (force*scan.tangent[ids]).sum((1,2))

    def build(num_elements):
        return NequIPEnergy(num_elements, len(edges.T)/n, 3.0, l_max=lmax, num_layers=depth).network

    args = argparse.Namespace(seed=SEED, lr=.003, root=folder, mode="fit", device=device,
                              batch=8, epochs=EPOCHS, order=None, bond_only=True)
    settings = dict(lmax=lmax, edge_sh_components=(lmax+1)**2, num_layers=depth,
                    num_features=4, parity=True, num_basis=8, invariant_layers=1,
                    invariant_neurons=8, average_neighbors=1.5)
    torch.cuda.synchronize()
    start = perf_counter()
    fit(args, scan, predict_fn=predict, model_settings=settings, model_factory=build)
    torch.cuda.synchronize()
    fit_seconds = perf_counter() - start
    run = folder/f"fit_seed{SEED}"
    h = json.loads((run/"history.json").read_text())
    chosen = torch.load(run/"best.pt", map_location=device, weights_only=True)
    assert h["complete"] and h["epochs_run"] == EPOCHS
    assert h["seed"] == chosen["seed"] == SEED and h["best_epoch"] == chosen["epoch"]
    assert min(h["history"],key=lambda v:v["selection_score"])["epoch"] == chosen["epoch"]
    model = build(len(scan.species)).to(scan.pos).eval()
    model.load_state_dict(chosen["state_dict"])
    ids = np.arange(len(scan.pos))
    guess = evaluate(model, scan, ids, "fit", None, args.batch, predict_fn=predict)
    scores = {s:score(scan, ix, tuple(v[ix] for v in guess))
              for s in ("train","val","test") for ix in [scan.indices(s)]}
    assert abs(scores["val"]["selection_score"]-h["best_val"]["selection_score"]) < 1e-7
    e, force, torque = guess
    assert all(np.isfinite(x).all() for x in guess)
    assert abs(force.sum(axis=1)).max() < 1e-8
    q = {float(a): j for j,a in enumerate(scan.degrees)}
    with (folder/"predictions.csv").open("w",newline="") as out:
        writer = csv.writer(out)
        writer.writerow(["angle_deg","split","relative_energy_eV","torque_eV_rad","force_component_mae_eV_A"])
        ferr = np.abs(force - scan.force.cpu().numpy()).mean(axis=(1,2))
        writer.writerows(zip(scan.degrees,scan.split,e,torque,ferr))
    cg = [dict(module=key, instructions=len(block.instructions), node_input=str(block.irreps_in1),
               edge_sh=str(block.irreps_in2), coupled_output=str(block.irreps_out))
          for key,block in model.named_modules() if key.endswith(".tp")]
    stats = dict(data_sha256=scan.fingerprint, seed=SEED, settings=settings, best_epoch=chosen["epoch"],
                 torch_version=str(torch.__version__), nequip=nequip.__version__, e3nn=e3nn.__version__,
                 device=device, gpu_name=torch.cuda.get_device_name(), cpu_affinity=sorted(os.sched_getaffinity(0)),
                 parameters=h["parameter_count"], edge_coupling=cg, batch_order_sha256=h["batch_order_sha256"],
                 checkpoint_sha256=hashlib.sha256((run/"best.pt").read_bytes()).hexdigest(),
                 fit_seconds=fit_seconds, epochs=EPOCHS, score=scores,
                 peak_torch_allocated_MiB=torch.cuda.max_memory_allocated()/2**20,
                 min_angle_deg=float(scan.degrees[e.argmin()]),
                 torque136_eV_rad=float(torque[q[136]]),
                 energy180_minus128_meV=1000*float(e[q[180]]-e[q[128]]),
                 own_grid_barrier_meV=1000*float(e[q[180]]-e.min()))
    write_json(folder/"metrics.json",stats)
    print("test",scores["test"], flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--lmax", type=int, nargs="+", default=[1,2,3])
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--depth", type=int, default=2)
    parser.add_argument("--output", type=Path, default=BASE)
    parser.add_argument("--worker", action="store_true")
    args = parser.parse_args()
    if args.worker and len(args.lmax) != 1:
        parser.error("one child process per cutoff")
    for lmax in args.lmax:
        name = f"nequip_l{lmax}" if args.depth == 2 else f"nequip_d{args.depth}_l{lmax}"
        folder = args.output/name
        folder.mkdir(exist_ok=True, parents=True)
        if args.worker:
            worker(lmax, args.depth, folder, args.device)
            # Release scripted graphs before Python starts finalizing shared CUDA libraries.
            import gc
            import torch
            gc.collect()
            torch.cuda.synchronize()
        else:
            command = [sys.executable, str(Path(__file__).resolve()), "--worker", "--lmax", str(lmax),
                       "--device", args.device, "--depth", str(args.depth), "--output", str(args.output)]
            with (folder/"run.log").open("w") as log:
                start = perf_counter()
                subprocess.run(command, check=True, stdout=log, stderr=subprocess.STDOUT)
                elapsed = perf_counter()-start
            write_json(folder/"timing.json",dict(wall_seconds=elapsed,command=command,
                       scope="Whole fresh child process startup to exit including imports, training, "
                             "validation selection, checkpoint reload, all-angle replay and output writes."))
            print(f"lmax={lmax} wall={elapsed:.3f}s", flush=True)


if __name__ == "__main__":
    main()
