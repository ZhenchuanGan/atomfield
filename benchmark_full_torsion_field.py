"""Fresh-process end-to-end benchmark of the H₂O₂ fixed four-width element-readout baseline.

Run from the project root, for example:
    OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 taskset -c 10 \
        /tmp/atom-field-nequip/bin/python benchmark_full_torsion_field.py --device cuda:0
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
from time import perf_counter


def worker(args):
    import numpy as np
    import torch
    from atom_field import AtomFieldPotential
    from diagnose_element_readout import direct_readout, element_features
    from refit_bond_readout import design, inspect
    from torsion_train import fit
    from train_bond_multiscale import MODE, SETTINGS, WIDTHS, paired_scan, predict

    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.cuda.set_device(args.device)
    scan = paired_scan(args.device)
    args.mode, args.order, args.root, args.bond_only = MODE, None, args.output, True
    args.epochs, args.lr, args.batch = 200, 0.003, 8
    train_begin = perf_counter()
    fit(args, scan, predict_fn=predict, model_settings=SETTINGS)
    torch.cuda.synchronize()
    refit_begin = perf_counter()

    # Refit the H/O readout using the identical FP64 CPU least-squares workflow.
    folder = args.root / f"{MODE}_seed{args.seed}"
    history = json.loads((folder / "history.json").read_text())
    ck = torch.load(folder / "best.pt", weights_only=True, map_location="cpu")
    if not history["complete"] or ck["epoch"] != history["best_epoch"]:
        raise RuntimeError("Selected checkpoint or training history incomplete.")
    scan = paired_scan("cpu")
    model = AtomFieldPotential(len(scan.species)).double().eval().requires_grad_(False)
    model.load_state_dict(ck["state_dict"])
    hydrogen = scan.z == scan.species.index(1)
    basis = element_features(model, scan, WIDTHS, hydrogen)
    x, y = design(scan, basis)
    coeff, _, rank, _ = np.linalg.lstsq(x, y, rcond=None)
    if rank != 7:
        raise RuntimeError(f"Unexpected training design rank {rank}")
    with_head = {**ck, "element_readout": torch.from_numpy(coeff),
                 "element_head_basis": "four pooled channels followed by four additional H channels"}
    torch.save(with_head, args.root / "selected_element.pt")
    stored = torch.load(args.root / "selected_element.pt", weights_only=True, map_location="cpu")
    model.load_state_dict(stored["state_dict"])
    weights = stored["element_readout"].numpy()
    energy, force, torque = direct_readout(model, scan, WIDTHS, hydrogen, weights)
    for terms, seen in zip(basis, (energy, force, torque)):
        np.testing.assert_allclose(terms @ weights, seen, rtol=0, atol=1e-7)
    parts = {name: scan.indices(name) for name in ("train", "val", "test")}
    metrics = inspect(scan, (energy, force, torque), parts, x, y, weights)
    np.savez_compressed(args.root / "predictions.npz", angle_deg=scan.degrees,
                        energy_eV=energy, forces_eV_A=force, torque_eV_rad=torque, split=scan.split)
    result = dict(device=args.device, gpu=torch.cuda.get_device_name(args.device),
                  torch=str(torch.__version__), dtype="float64", cpu_affinity=sorted(os.sched_getaffinity(0)),
                  data_sha256=scan.fingerprint, seed=args.seed, n_epochs=args.epochs, batch_size=args.batch,
                  parameters=92, selection_epoch=ck["epoch"], selection_validation=history["best_val"],
                  init_sha256=history["initialization_sha256"], batch_order_sha256=history["batch_order_sha256"],
                  rank=int(rank), end_to_end_parameters_before_refit=history["parameter_count"],
                  wall_during_fit_s=refit_begin - train_begin,
                  wall_refit_save_and_full_scan_s=perf_counter() - refit_begin,
                  peak_allocated_gpu_MiB=torch.cuda.max_memory_allocated(args.device)/(1024**2),
                  checkpoint_sha256=hashlib.sha256((args.root / "selected_element.pt").read_bytes()).hexdigest(),
                  metrics=metrics)
    (args.root / "metrics.json").write_text(json.dumps(result, indent=2, allow_nan=False)+"\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--seed", type=int, default=45)
    parser.add_argument("--output", type=Path, default=Path("results/cost_cg/full_torsion/field"))
    parser.add_argument("--worker", action="store_true", help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.worker:
        worker(args)
    else:
        args.output.mkdir(parents=True, exist_ok=True)
        cmd = [sys.executable, __file__, "--worker", "--device", args.device,
               "--output", str(args.output), "--seed", str(args.seed)]
        with (args.output / "run.log").open("w") as log:
            start = perf_counter()
            subprocess.run(cmd, stdout=log, stderr=subprocess.STDOUT, check=True)
            wall = perf_counter() - start
        item = dict(elapsed_wall_s=wall, command=cmd,
                    timing_scope="Fresh Python process launch through exit after loading existing DFT "
                                 "scan, new random initialization, 200 optimizer epochs, per-epoch "
                                 "validation and checkpoint/history saves, best-checkpoint reload, "
                                 "element-readout refit on 43 training geometries, save and reload, "
                                 "91-geometry energy/force/torque evaluation and result writes.")
        (args.output / "wall.json").write_text(json.dumps(item, indent=2)+"\n")
        print(f"{args.device} elapsed {wall:.3f} s", flush=True)
