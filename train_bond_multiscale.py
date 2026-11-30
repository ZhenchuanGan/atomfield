"""Match the three-bond AtomField run, changing only fixed input Gaussian widths."""
import argparse
import csv
import hashlib
import json
from functools import partial
from tempfile import TemporaryDirectory
from pathlib import Path

import numpy as np
import torch

from atom_field import AtomFieldPotential
from torsion_multiscale import multiscale_channels, multiscale_energy
from torsion_train import SEEDS, Scan, evaluate, fit, score


WIDTHS = (0.36, 0.50, 0.72, 1.00)
SETTINGS = {"model": "multiscale_energy", "input_widths_A": list(WIDTHS), "learnable_widths": False,
            "channels": 4, "layers": 2, "graph": "three consecutive H–O–O–H bonds", "cutoff_A": 3.0}
MODE = "fixed_distinct"
ROOT = Path("results/torsion_multiscale")
BASE = Path("results/torsion_bond")


def paired_scan(device):
    # Preserve the CPU reference's normalization even for a GPU training run.
    scan = Scan(Path("data/torsion_scan.npz"), "cpu", bond_only=True)
    for key in ("pos", "tangent", "force", "torque", "energy", "z", "edge_mask"):
        setattr(scan, key, getattr(scan, key).to(device))
    return scan


def predict(model, scan, ids, mode, order, train, *, widths=WIDTHS):
    pos = scan.pos[np.append(ids, scan.anchor)].detach().requires_grad_(True)
    total = multiscale_energy(model, scan.z, pos, widths, scan.edge_mask)
    force = -torch.autograd.grad(total.sum(), pos, create_graph=train)[0][:-1]
    return total[:-1] - total[-1], force, (force * scan.tangent[ids]).sum(dim=(1, 2))


def select_checkpoints():
    chosen = {}
    for seed in SEEDS:
        folder = ROOT / f"{MODE}_seed{seed}"
        hist = json.loads((folder / "history.json").read_text())
        baseline = json.loads((BASE / f"full_seed{seed}" / "history.json").read_text())
        if not hist["complete"] or len(hist["history"]) != 200 or hist["model_settings"] != SETTINGS:
            raise ValueError(f"Incomplete or mismatched run for seed {seed}")
        for key in ("seed", "data_sha256", "species", "split", "scales", "bond_only",
                    "initialization_sha256", "batch_order_sha256", "parameter_count"):
            if hist[key] != baseline[key]:
                raise ValueError(f"Pairing failed for seed {seed} on {key}")
        for key in ("epochs", "lr", "batch_size", "train_loss", "selection", "dtype"):
            if hist["protocol"][key] != baseline["protocol"][key]:
                raise ValueError(f"Protocol mismatch for {seed}: {key}")
        best = min(hist["history"], key=lambda row: row["selection_score"])
        if best["epoch"] != hist["best_epoch"]:
            raise ValueError(f"Epoch mismatch for seed {seed}")
        checkpoint = folder / "best.pt"
        chosen[seed] = dict(path=str(checkpoint), sha256=hashlib.sha256(checkpoint.read_bytes()).hexdigest(),
                            best_epoch=best["epoch"], validation_score=best["selection_score"],
                            initialization_sha256=hist["initialization_sha256"],
                            batch_order_sha256=hist["batch_order_sha256"])
    (ROOT / "selection.json").write_text(json.dumps(chosen, indent=2) + "\n")
    return chosen


def capture_channels(model, scan, ids):
    positions = scan.pos[ids].detach().requires_grad_(True)
    pooled = multiscale_channels(model, scan.z, positions, WIDTHS, scan.edge_mask).sum(dim=1)
    slopes = []
    for c in range(pooled.shape[-1]):
        gradient = torch.autograd.grad(pooled[:, c].sum(), positions, retain_graph=c+1<pooled.shape[-1])[0]
        slopes.append((gradient * scan.tangent[ids]).sum(dim=(1, 2)))
    return pooled.detach().cpu().numpy(), torch.stack(slopes, dim=1).cpu().numpy()


def replay(scan, device):
    chosen = select_checkpoints()
    rows = []
    ids = np.arange(len(scan.degrees))
    for seed, selection in chosen.items():
        checkpoint = torch.load(selection["path"], map_location=device, weights_only=True)
        if (checkpoint["model_settings"] != SETTINGS or checkpoint["epoch"] != selection["best_epoch"]
                or checkpoint["seed"] != seed):
            raise ValueError("Checkpoint metadata do not match the selection")
        model = AtomFieldPotential(len(scan.species)).double().to(device)
        model.load_state_dict(checkpoint["state_dict"])
        model.eval().requires_grad_(False)
        energy, force, torque = evaluate(model, scan, ids, MODE, None, 8, predict)
        val = scan.indices("val")
        val_metric = score(scan, val, [v[val] for v in (energy, force, torque)])["selection_score"]
        if abs(val_metric-selection["validation_score"]) > 1e-8:
            raise ValueError(f"Validation replay differs for seed {seed}")
        batches = [capture_channels(model, scan, ids[start:start+8]) for start in range(0,len(ids),8)]
        features, slopes = (np.concatenate(blocks) for blocks in zip(*batches))
        weights = model.readout.weight.detach().cpu().numpy().ravel()
        np.testing.assert_allclose((features - features[scan.anchor]) @ weights, energy, rtol=0, atol=1e-10)
        np.testing.assert_allclose(-slopes @ weights, torque, rtol=0, atol=1e-10)
        for i, angle in enumerate(scan.degrees):
            row = dict(seed=seed, angle_deg=angle, split=scan.split[i],
                       ref_energy_eV=scan.energy[i].item(), pred_energy_eV=energy[i],
                       ref_torque_eV_rad=scan.torque[i].item(), pred_torque_eV_rad=torque[i],
                       cartesian_force_mae_eV_A=np.abs(force[i]-scan.force[i].cpu().numpy()).mean())
            for c in range(len(WIDTHS)):
                row[f"Z{c+1}"] = features[i,c]
                row[f"dZ{c+1}_dphi_rad"] = slopes[i,c]
            rows.append(row)
    output = ROOT / "predictions.csv"
    temp = output.with_suffix(".tmp")
    with temp.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    temp.replace(output)


def repeat_shared_control(args, scan):
    # The original control was trained on CPU. Repeat on the new compute path.
    shared = (0.6,) * 4
    predictor = partial(predict, widths=shared)
    baseline = json.loads((BASE / f"full_seed{args.seed}" / "history.json").read_text())
    with TemporaryDirectory() as tmp:
        args.root = Path(tmp)
        fit(args, scan, predict_fn=predictor, model_settings={**SETTINGS, "input_widths_A": list(shared)})
        folder = args.root / f"{args.mode}_seed{args.seed}"
        hist = json.loads((folder / "history.json").read_text())
        for key in ("seed", "initialization_sha256", "batch_order_sha256", "split", "scales", "data_sha256"):
            if hist[key] != baseline[key]:
                raise ValueError(f"Control pairing failed for {key}")
        model = AtomFieldPotential(len(scan.species)).double().to(args.device)
        chosen = torch.load(folder / "best.pt", map_location=args.device, weights_only=True)
        model.load_state_dict(chosen["state_dict"])
        ids = np.arange(len(scan.degrees))
        energies, forces, torques = evaluate(model, scan, ids, args.mode, None, 8, predictor)
    with (BASE / "predictions.csv").open() as f:
        rows = sorted((row for row in csv.DictReader(f) if int(row["seed"]) == args.seed),
                      key=lambda row: float(row["angle_deg"]))
    np.testing.assert_array_equal(scan.degrees, [float(r["angle_deg"]) for r in rows])
    report = dict(seed=args.seed, widths_A=shared, device=args.device,
                  original_epoch=baseline["best_epoch"], repeated_epoch=hist["best_epoch"],
                  max_validation_score_difference=max(abs(a["selection_score"]-b["selection_score"])
                      for a, b in zip(hist["history"], baseline["history"])),
                  max_abs_rel_energy_difference_eV=float(np.max(np.abs(
                      energies - [float(r["pred_energy_eV"]) for r in rows]))),
                  max_abs_torque_difference_eV_rad=float(np.max(np.abs(
                      torques - [float(r["pred_torque_eV_rad"]) for r in rows]))),
                  repeated_test=score(scan, scan.indices("test"),
                      [v[scan.indices("test")] for v in (energies, forces, torques)]))
    output = ROOT / f"shared_control_seed{args.seed}.json"
    output.write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", choices=SEEDS, type=int, default=43)
    parser.add_argument("--device", default="cuda:0")
    action = parser.add_mutually_exclusive_group()
    action.add_argument("--evaluate", action="store_true")
    action.add_argument("--audit-shared", action="store_true", help="Repeat the old 0.6 Å control on this backend")
    args = parser.parse_args()
    torch.set_num_threads(1)
    scan = paired_scan(args.device)
    if args.evaluate:
        replay(scan, args.device)
    else:
        args.mode, args.order, args.root, args.bond_only = MODE, None, ROOT, True
        args.epochs, args.lr, args.batch = 200, 0.003, 8
        if args.audit_shared:
            repeat_shared_control(args, scan)
        else:
            fit(args, scan, predict_fn=predict, model_settings=SETTINGS)
