"""Evaluate validation-selected models on a previously inspected test set and a fresh holdout.

Pass each locked candidate's best.pt checkpoint. Results cover the two splits separately
and describe isomer pairs among all held-out molecules as a supplementary analysis.
"""

import argparse
from collections import Counter
import csv
import hashlib
import itertools
import json
from pathlib import Path

import numpy as np
import torch

from benchmark import metrics
from prepare_qm9 import NUMBERS
from tuning import build_candidate


def take_records(dataset, indices):
    return {key: dataset[key][indices] for key in ("z", "pos", "energy", "qm9_id")}


def formula_and_size(row):
    symbols = {z: element for element, z in NUMBERS.items()}
    counts = Counter(symbols[z] for z in row if z)
    # Conventional Hill formula, e.g. H2O, CH2O.
    names = sorted(counts)
    if "C" in names:
        names = [s for s in ("C", "H") if s in counts] + [s for s in names if s not in ("C", "H")]
    return "".join(s + (str(counts[s]) if counts[s] > 1 else "") for s in names), sum(counts.values())


def isomer_pairs(records, pred):
    rows = []
    for i, j in itertools.combinations(np.argsort(records["qm9_id"]), 2):
        fi, _ = formula_and_size(records["z"][i])
        fj, _ = formula_and_size(records["z"][j])
        if fi != fj:
            continue
        observed = float(records["energy"][j] - records["energy"][i])
        predicted = float(pred[j] - pred[i])
        rows.append(dict(formula=fi, id_i=int(records["qm9_id"][i]), id_j=int(records["qm9_id"][j]),
                         true_j_minus_i_eV=observed, pred_j_minus_i_eV=predicted,
                         abs_error_eV=abs(predicted - observed)))
    return {"n_pairs": len(rows), "n_formulas": len({r["formula"] for r in rows}),
            "gap_mae_eV": float(np.mean([r["abs_error_eV"] for r in rows])) if rows else None,
            "pairs": rows}


@torch.no_grad()
def predict(model, species, records):
    values = []
    for start in range(0, len(records["z"]), 8):
        zs, xyzs = [], []
        for row, points in zip(records["z"][start:start + 8], records["pos"][start:start + 8]):
            valid = row > 0
            mapped = np.searchsorted(species, row[valid])
            zs.append(torch.as_tensor(mapped, dtype=torch.long))
            xyzs.append(torch.as_tensor(points[valid], dtype=torch.float32))
        batch = torch.arange(len(zs)).repeat_interleave(torch.tensor([len(z) for z in zs]))
        residual = model(torch.cat(zs), torch.cat(xyzs), batch)
        values.append(residual.reshape(len(zs)).double().numpy())
    return np.concatenate(values)


def evaluate(paths, original, fresh_path, output, selection=None):
    torch.set_num_threads(2)
    with np.load(original) as data, np.load(fresh_path) as fresh:
        if set(data["qm9_id"]) & set(fresh["qm9_id"]):
            raise ValueError("Fresh IDs overlap the original data")
        train = take_records(data, data["train_idx"])
        splits = {"old_test": take_records(data, data["test_idx"]),
                  "fresh": take_records(fresh, slice(None))}
    species = np.unique(train["z"][train["z"] > 0])
    def counts(z):
        counts_by_species = np.stack([(z == s).sum(-1) for s in species], axis=1)
        if not np.array_equal(counts_by_species.sum(-1), (z > 0).sum(-1)):
            raise ValueError("evaluation includes a species absent from training")
        return counts_by_species

    reference = np.linalg.lstsq(counts(train["z"]), train["energy"], rcond=None)[0]
    ref_energy = {k: counts(v["z"]) @ reference for k, v in splits.items()}
    predictions = {"composition": ref_energy}
    checkpoints = {}
    for path in dict.fromkeys(paths):
        name = path.parent.name
        if name in predictions:
            raise ValueError(f"Duplicate candidate name {name}")
        ckpt = torch.load(path, map_location="cpu", weights_only=True)
        np.testing.assert_array_equal(species, ckpt["atomic_numbers"])
        np.testing.assert_allclose(reference, ckpt["reference_eV"], rtol=0, atol=1e-12)
        config = ckpt["config"]
        model = build_candidate(config, len(species), ckpt["avg_neighbors"])
        model.load_state_dict(ckpt["state_dict"])
        model.eval()
        predictions[name] = {k: v + predict(model, species, splits[k]) for k, v in ref_energy.items()}
        checkpoints[name] = {"path": str(path), "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
                             "config": config}
    pooled = {k: np.concatenate([s[k] for s in splits.values()]) for k in train}
    results = {}
    rows = []
    for name, by_split in predictions.items():
        scores = {}
        for split, pred in by_split.items():
            records = splits[split]
            error = pred - records["energy"]
            sizes = (records["z"] > 0).sum(axis=1)
            scores[split] = dict(n=len(pred), **metrics(error, sizes), isomers=isomer_pairs(records, pred))
            for r, y, err, target in zip(range(len(pred)), pred, error, records["energy"]):
                formula, size = formula_and_size(records["z"][r])
                rows.append(dict(model=name, split=split, qm9_id=int(records["qm9_id"][r]),
                                 formula=formula, n_atoms=size, true_eV=float(target),
                                 pred_eV=float(y), error_eV=float(err)))
        scores["pooled_isomers"] = isomer_pairs(pooled, np.concatenate([by_split[k] for k in splits]))
        results[name] = scores
    output.mkdir(parents=True, exist_ok=True)
    with (output / "predictions.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)
    report = {"data_sha256": {str(p): hashlib.sha256(p.read_bytes()).hexdigest() for p in (original, fresh_path)},
              "checkpoints": checkpoints, "reference_eV": reference.tolist(), "species": species.tolist(),
              "split_ids": {k: r["qm9_id"].tolist() for k, r in splits.items()}, "scores": results}
    if selection is not None:
        report["selected_runs"] = {k: Path(v["checkpoint"]).parent.name for k, v in selection.items()}
    (output / "metrics.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    for name, res in results.items():
        print(f"{name}: old {res['old_test']['mae_eV']:.4f}, fresh {res['fresh']['mae_eV']:.4f} eV/molecule")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoints", type=Path, nargs="*")
    parser.add_argument("--selection", type=Path, help="Evaluate the frozen validation-selection manifest")
    parser.add_argument("--original", type=Path, default=Path("data/qm9_small.npz"))
    parser.add_argument("--fresh", type=Path, default=Path("data/qm9_fresh.npz"))
    parser.add_argument("--output", type=Path, default=Path("results/tuning/holdout"))
    args = parser.parse_args()
    selection = None
    if args.selection:
        if args.checkpoints:
            parser.error("use checkpoints or --selection")
        selection = json.loads(args.selection.read_text())
        for row in selection.values():
            checkpoint = Path(row["checkpoint"])
            if hashlib.sha256(checkpoint.read_bytes()).hexdigest() != row["sha256"]:
                raise ValueError(f"selected checkpoint changed: {checkpoint}")
            args.checkpoints.append(checkpoint)
    if not args.checkpoints:
        parser.error("supply checkpoints or --selection")
    evaluate(args.checkpoints, args.original, args.fresh, args.output, selection)
