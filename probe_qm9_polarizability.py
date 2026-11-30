"""Fit scalar QM9 isotropic polarizability on the existing small-molecule split."""
import argparse
import csv
import hashlib
import io
import json
from pathlib import Path
import zipfile

import numpy as np
import torch

from init_field_provenance import reconstruct_initial_field, state_fingerprint
from prepare_qm9 import KCAL_MOL_TO_EV
from qm9_polar_painn import painn_atom_channels


ROOT = Path(__file__).resolve().parent
RIDGES = np.logspace(-6, 2, 9)


def load_data(archive):
    with np.load(ROOT / "data/qm9_small.npz") as main, np.load(ROOT / "data/qm9_fresh.npz") as extra:
        z, pos, ids, energies = [np.concatenate((main[key], extra[key])) for key in ("z", "pos", "qm9_id", "energy")]
        splits = {name: main[key] for name, key in (("train","train_idx"), ("val","val_idx"), ("original16","test_idx"))}
        splits["extra12"] = np.arange(len(main["z"]), len(z))
    if len(np.unique(ids)) != len(ids) or sorted(np.concatenate(list(splits.values()))) != list(range(len(z))):
        raise ValueError("QM9 IDs or partitions do not match the original pilot")
    expected = json.loads((ROOT / "data/qm9_small.json").read_text())["archive_sha256"]
    if hashlib.sha256(archive.read_bytes()).hexdigest() != expected:
        raise ValueError("Archive differs from the pilot source")
    wanted = set(ids.tolist())
    labels = {}
    with zipfile.ZipFile(archive) as source, source.open("gdb9.sdf.csv") as stream:
        for row in csv.DictReader(io.TextIOWrapper(stream)):
            idx = int(row["mol_id"].removeprefix("gdb_"))
            if idx in wanted:
                if idx in labels:
                    raise ValueError("Duplicate source molecule")
                labels[idx] = float(row["alpha"]), float(row["u0_atom"]) * KCAL_MOL_TO_EV
    alpha, source_e = np.array([labels[i] for i in ids]).T
    np.testing.assert_allclose(source_e, energies, rtol=0, atol=1.e-10)
    return z, pos, ids, alpha, splits, expected


def field_atom_channels(seed, z, pos, species):
    model = reconstruct_initial_field(len(species), seed)
    fingerprint = state_fingerprint(model.base.field.state_dict())
    field = model.base.field.double().eval()
    types, features = [], []
    with torch.no_grad():
        for atoms, positions in zip(z, pos):
            keep = atoms != 0
            kind = np.searchsorted(species, atoms[keep])
            h = field.center_values(torch.from_numpy(positions[keep]), torch.from_numpy(kind)).numpy()
            types.append(kind)
            features.append(h)
    return types, features, fingerprint


def readout_features(types, features, species, train):
    h_train = np.concatenate([features[i] for i in train])
    t_train = np.concatenate([types[i] for i in train])
    centers = np.stack([h_train[t_train==k].mean(0) for k in range(len(species))])
    left, right = np.triu_indices(4)
    rows = []
    for kind, h in zip(types, features):
        centered = h - centers[kind]
        per_species = np.zeros((len(species), 14))
        np.add.at(per_species, kind, np.column_stack((centered, centered[:,left]*centered[:,right])))
        rows.append(per_species)
    x = np.stack(rows)
    return {"linear": x[:,:,:4].reshape(len(x), -1), "quadratic": x.reshape(len(x), -1)}


def fit_head(x, counts, y, base_pred, split):
    tr, val = split["train"], split["val"]
    # Project off unpenalized counts and intercept using training molecules only.
    orthogonal = x - counts @ np.linalg.lstsq(counts[tr], x[tr], rcond=None)[0]
    scale = orthogonal[tr].std(0)
    use = scale > 1.e-10
    design = orthogonal[:,use] / scale[use]
    u, s, vt = np.linalg.svd(design[tr], full_matrices=False)
    residual = y[tr] - base_pred[tr]
    validation = []
    for ridge in RIDGES:
        coef = vt.T @ ((s/(s*s+len(tr)*ridge)) * (u.T @ residual))
        validation.append(np.abs((base_pred[val] + design[val] @ coef) - y[val]).mean())
    best = int(np.argmin(validation))
    ridge = RIDGES[best]
    coef = vt.T @ ((s/(s*s+len(tr)*ridge)) * (u.T @ residual))
    pred = base_pred + design @ coef
    # Independent augmented-system solve includes the unpenalized columns explicitly.
    aug = np.column_stack((counts, design))
    penalty = np.zeros((design.shape[1], aug.shape[1]))
    penalty[:,counts.shape[1]:] = np.eye(design.shape[1]) * np.sqrt(ridge*len(tr))
    alt = np.linalg.lstsq(np.vstack((aug[tr],penalty)), np.r_[y[tr],np.zeros(len(penalty))], rcond=None)[0]
    np.testing.assert_allclose(pred, aug @ alt, atol=2.e-7, rtol=0)
    return pred, {"ridge":float(ridge), "validation_mae_grid":np.asarray(validation).tolist(),
                  "active_columns":int(use.sum())}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, default=Path.home()/".cache/codex-molecular-samples/full_stats/qm9.zip")
    parser.add_argument("--out", type=Path, default=ROOT/"results/qm9_polarizability")
    args = parser.parse_args()
    torch.set_num_threads(1)
    z, pos, ids, y, split, source = load_data(args.archive)
    tr = split["train"]
    species = np.unique(z[tr][z[tr]>0])
    counts = np.column_stack([np.ones(len(z))]+[(z==k).sum(1) for k in species])
    assert np.array_equal(counts[:,1:].sum(1), (z>0).sum(1))
    base_pred = counts @ np.linalg.lstsq(counts[tr], y[tr], rcond=None)[0]
    report = dict(target="QM9 alpha, isotropic polarizability", unit="a0^3", source_sha256=source,
                  split_qm9_ids={k:ids[ix].tolist() for k,ix in split.items()}, ridge_grid=RIDGES.tolist(),
                  fit="64 training molecules, validation MAE selects ridge. Same unpenalized element counts and "
                      "intercept in every model. Frozen 4-channel 2-layer fields. Train-centered atomwise "
                      "features, count-residualized and standardized using train only. MSE + ridge*||w||^2.",
                  by_seed={})
    rows = []
    for seed in (43,44,45):
        fits = {"composition": (base_pred, {})}
        fingerprints = {}
        for family, features_fn in (("field",field_atom_channels), ("painn",painn_atom_channels)):
            types, features, fingerprints[family] = features_fn(seed, z, pos, species)
            for head, x in readout_features(types, features, species, tr).items():
                label = head if family == "field" else "painn_" + head
                fits[label] = fit_head(x, counts, y, base_pred, split)
        results = {}
        for head,(pred,fit) in fits.items():
            metrics = {k:float(np.abs(pred[ix]-y[ix]).mean()) for k,ix in split.items()}
            holdout = np.r_[split["original16"],split["extra12"]]
            metrics["combined28"] = float(np.abs(pred[holdout]-y[holdout]).mean())
            results[head] = dict(mae=metrics, **fit)
            for k,ix in split.items():
                rows.extend((k,int(ids[i]),seed,head,y[i],pred[i]) for i in ix)
        report["by_seed"][str(seed)] = dict(initial_field_sha256=fingerprints["field"],
                                            initial_painn_sha256=fingerprints["painn"], heads=results)
    args.out.mkdir(parents=True, exist_ok=True)
    with (args.out/"predictions.csv").open("w", newline="") as stream:
        writer=csv.writer(stream)
        writer.writerow(("split","qm9_id","seed","head","target_a0_3","prediction_a0_3"))
        writer.writerows(rows)
    (args.out/"metrics.json").write_text(json.dumps(report, indent=2, allow_nan=False)+"\n")
    print({s:{h:v["mae"] for h,v in d["heads"].items()} for s,d in report["by_seed"].items()})


if __name__=="__main__":
    main()
