"""Repeat each original bond-graph trajectory with an uninterrupted 1000-epoch Adam run."""
import argparse
import csv
import hashlib
import json
from pathlib import Path

import numpy as np
import torch

from atom_field import AtomFieldPotential
from torsion_train import SEEDS, evaluate, fit, predictions, score
from train_bond_multiscale import SETTINGS, paired_scan, predict

OUTPUT = Path("results/torsion_changes/long")
N_EPOCHS = 1000
BASE = {
    "shared": Path("results/torsion_bond"),
    "distinct": Path("results/torsion_multiscale"),
}
MODE = {"shared": "full", "distinct": "fixed_distinct"}


def training(args):
    scan = paired_scan(args.device)
    args.root = OUTPUT
    args.bond_only = True
    args.epochs = N_EPOCHS
    args.lr, args.batch = .003, 8
    args.mode = MODE[args.width]
    args.order = 6 if args.width == "shared" else None
    if args.width == "shared":
        fit(args, scan)
    else:
        fit(args, scan, predict_fn=predict, model_settings=SETTINGS)


def lock_runs():
    locked = {}
    for width, mode in MODE.items():
        for seed in SEEDS:
            key = f"{mode}_seed{seed}"
            old = json.loads((BASE[width]/key/"history.json").read_text())
            new = json.loads((OUTPUT/key/"history.json").read_text())
            assert new["complete"] and len(new["history"]) == N_EPOCHS
            for field in ("mode", "seed", "data_sha256", "initialization_sha256", "species",
                          "split", "scales", "model_settings", "order", "parameter_count", "bond_only"):
                assert old.get(field) == new.get(field), (key, field)
            for field, value in old["protocol"].items():
                if field != "epochs":
                    assert new["protocol"][field] == value, (key, field)
            prefix = new["history"][:len(old["history"])]
            first_best = min(prefix, key=lambda r: r["selection_score"])
            err = {field: max(abs(a[field] - b[field]) for a, b in zip(prefix, old["history"]))
                   for field in ("selection_score", "energy_mae_eV", "torque_mae_eV_rad", "cartesian_force_mae_eV_A")}
            assert max(err.values()) < 1e-8 and first_best["epoch"] == old["best_epoch"]
            # The fitter uses this seeded train-only permutation generator. Validate
            # the observed old and new cumulative digests against its prefix and full sequence.
            orders = np.random.default_rng(seed)
            train_ids = np.array(old["split"]["train"], dtype=int) // 2
            digest = hashlib.sha256()
            prefix_digest = None
            for epoch in range(1, N_EPOCHS+1):
                digest.update(orders.permutation(train_ids).astype("<i8").tobytes())
                if epoch == 200:
                    prefix_digest = digest.hexdigest()
            assert prefix_digest == old["batch_order_sha256"]
            assert digest.hexdigest() == new["batch_order_sha256"]
            best = min(new["history"], key=lambda r: r["selection_score"])
            assert best["epoch"] == new["best_epoch"]
            path = OUTPUT/key/"best.pt"
            locked[key] = {
                "width_mode": width, "seed": seed, "path": str(path), "best_epoch": best["epoch"],
                "best_val": new["best_val"], "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
                "original_best_epoch": old["best_epoch"], "max_validation_metric_diffs_first_200": err,
                "first_200_batch_order_sha256": prefix_digest, "full_batch_order_sha256": digest.hexdigest(),
            }
    (OUTPUT/"selection.json").write_text(json.dumps(locked, indent=2)+"\n")
    return locked


def compute_metrics(scan, predicted):
    energy, force, torque = predicted
    split = {}
    for name in ("train", "val", "test"):
        ids = scan.indices(name)
        split[name] = score(scan, ids, [a[ids] for a in predicted])
    train_ids = scan.indices("train")
    normalized = []
    for pred, target, scale in zip(predicted, (scan.energy, scan.force, scan.torque),
                                   (scan.E_scale, scan.F_scale, scan.T_scale)):
        residual = pred[train_ids] - target[train_ids].cpu().numpy()
        normalized.append(float(np.square(residual/scale).mean()))
    i128, i136, i180 = [scan.degrees.tolist().index(a) for a in (128., 136., 180.)]
    return dict(**split, train_normalized_mse_energy_force_torque=normalized, train_objective=sum(normalized),
                min_angle_deg=float(scan.degrees[energy.argmin()]),
                delta_180_128_meV=float(1000*(energy[i180]-energy[i128])),
                end_minus_own_min_meV=float(1000*(energy[i180]-energy.min())),
                torque_136_eV_rad=float(torque[i136]))


def assess():
    locked = lock_runs()
    scan = paired_scan("cpu")
    ids = np.arange(len(scan.degrees))
    metrics, rows = {}, []
    for key, choice in locked.items():
        width, seed = choice["width_mode"], choice["seed"]
        ck = torch.load(choice["path"], map_location="cpu", weights_only=True)
        assert ck["epoch"] == choice["best_epoch"]
        fn = predictions if width == "shared" else predict
        model = AtomFieldPotential(len(scan.species)).double().eval().requires_grad_(False)
        model.load_state_dict(ck["state_dict"])
        predicted = evaluate(model, scan, ids, MODE[width], ck["order"], 8, fn)
        scores = compute_metrics(scan, predicted)
        assert abs(scores["val"]["selection_score"]-choice["best_val"]["selection_score"]) < 1e-8
        metrics.setdefault(width, {})[seed] = dict(best_epoch=choice["best_epoch"], **scores)
        energy, force, torque = predicted
        for i, angle in enumerate(scan.degrees):
            rows.append(dict(width_mode=width, seed=seed, angle_deg=angle, split=scan.split[i],
                             ref_energy_eV=scan.energy[i].item(), pred_energy_eV=energy[i],
                             ref_torque_eV_rad=scan.torque[i].item(), pred_torque_eV_rad=torque[i],
                             cartesian_force_mae_eV_A=float(np.abs(force[i]-scan.force[i].numpy()).mean())))
        ck = torch.load(BASE[width]/key/"best.pt", map_location="cpu", weights_only=True)
        assert ck["epoch"] == choice["original_best_epoch"]
        model.load_state_dict(ck["state_dict"])
        old = evaluate(model, scan, ids, MODE[width], ck["order"], 8, fn)
        metrics[width][seed]["baseline_200"] = dict(best_epoch=ck["epoch"], **compute_metrics(scan, old))
    with (OUTPUT/"predictions.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    (OUTPUT/"metrics.json").write_text(json.dumps(metrics, indent=2)+"\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--width", choices=MODE)
    parser.add_argument("--seed", type=int, choices=SEEDS)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--evaluate", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(1)
    if args.evaluate:
        assess()
    elif args.width is not None and args.seed is not None:
        training(args)
    else:
        parser.error("--width and --seed required for training")


if __name__ == "__main__":
    main()
