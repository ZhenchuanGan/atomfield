"""Compare unpenalized and ridge-stabilized heads on identical frozen MD22 fields."""
import argparse
from pathlib import Path

import numpy as np
import torch
from scipy.linalg import svd

from benchmark_large_training import file_sha, save_json
from benchmark_md22_varpro import OUT, Panel
from export_large_quadratic import load_model
from fit_large_quadratic import train_matrix
from fit_large_readout import scores
from md22_varpro_fit import _fixed_field, feature_columns


RIDGES = (0., 1e-12, 1e-10, 1e-8, 1e-6, 1e-4, 1e-2)


def run(panel, seed, device):
    d = Panel(panel, device)
    root = OUT / panel / f"seed{seed}"
    path = root / "best.pt"
    checkpoint = torch.load(path, map_location=device, weights_only=True)
    model = load_model(checkpoint, device)
    plans = d.topology(model)
    train, val, test = d.splits.values()
    center = torch.zeros((len(d.elements), 4), device=device, dtype=torch.float64)
    with torch.no_grad(), _fixed_field(model, True):
        for i in train:
            center.index_add_(0, d.z, model.atomic_channels(d.z, d.pos[i], plans[i]).double())
    center /= len(train) * torch.bincount(d.z)[:, None]
    values, forces = [], []
    with _fixed_field(model, True):
        for pos, plan in zip(d.pos, plans):
            e, f = feature_columns(model, d.z, pos.detach().requires_grad_(), plan, center, 7)
            values.append(e.cpu().numpy())
            forces.append(f.cpu().numpy())
    features, jacobians = np.stack(values), np.stack(forces)
    x, y = train_matrix(features[train], jacobians[train], d.e[train], d.force[train], d.se, d.sf)
    columns = np.linalg.norm(x, axis=0)
    u, s, vt = svd(x / columns, full_matrices=False)
    rhs = u.T @ y
    archive, trial = {}, []
    with np.load(root / "test_predictions.npz") as prediction:
        np.testing.assert_array_equal(d.ids[test], prediction["frame_idx"])
        archive["test"] = scores(prediction["energy_eV"]-d.reference, prediction["force_eV_A"],
                                  d.e[test], d.force[test], d.se, d.sf)
    for penalty in RIDGES:
        coefficients = (vt.T @ (s * rhs / (s*s + penalty*s[0]**2))) / columns
        intercept = (d.e[train] - features[train] @ coefficients).mean()
        def score(ids):
            return scores(features[ids] @ coefficients + intercept, jacobians[ids] @ coefficients,
                          d.e[ids], d.force[ids], d.se, d.sf)
        trial.append(dict(relative_ridge=penalty, val=score(val),
                          test=score(test), coefficient_norm=float(np.linalg.norm(coefficients))))
    baseline = trial[0]
    np.testing.assert_allclose(baseline["test"]["force_mae_eV_A"], archive["test"]["force_mae_eV_A"],
                               rtol=.003, atol=.001)
    selected = min(trial, key=lambda row: row["val"]["selection_score"])
    selected_force_only = min(trial, key=lambda row: row["val"]["force_mae_eV_A"])
    print(panel, seed, 'cond', s[0]/s[-1],
          'archived', archive["test"]["force_mae_eV_A"],
          'joint', selected["relative_ridge"], selected["test"]["force_mae_eV_A"],
          'force only', selected_force_only["relative_ridge"], selected_force_only["test"]["force_mae_eV_A"],
          flush=True)
    return dict(panel=panel, seed=seed, checkpoint_sha256=file_sha(path), condition=float(s[0]/s[-1]),
                archive=archive, baseline=baseline, selected=selected, selected_force_only=selected_force_only, trials=trial)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--panel", required=True, choices=("ala3_256", "buckyball_256"))
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.cuda.set_device(args.device)
    result = [run(args.panel, seed, args.device) for seed in (43,44,45)]
    save_json(args.output, result)


if __name__ == "__main__":
    main()
