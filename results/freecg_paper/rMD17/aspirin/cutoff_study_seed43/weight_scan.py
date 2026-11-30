"""Refit the 4 Å mixed head with different force weights using cached full-data features."""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch
from scipy.linalg import svd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[4]))
from benchmark_large_training import file_sha, save_json
from diagnose_md22_readout_ridge import RIDGES
from fit_large_quadratic import train_matrix
from fit_large_readout import scores
from freecg_study.aspirin_varpro import AspirinPanel, OUT_VARPRO, deployed, load_model


def fit(panel, values, jac, weight):
    train = panel.splits["train"]
    val = panel.splits["val"]
    x, y = train_matrix(values[train], jac[train], panel.e[train], panel.force[train], panel.se, panel.sf)
    if weight == "force_only":
        x, y = x[len(train):], y[len(train):]
    else:
        x[len(train):] *= np.sqrt(weight)
        y[len(train):] *= np.sqrt(weight)
    scale = np.linalg.norm(x, axis=0)
    u, s, vt = svd(x/scale, full_matrices=False)
    rhs = u.T @ y
    best = None
    for ridge in RIDGES:
        weights = (vt.T @ ((s / (s*s + ridge*s[0]**2))*rhs))/scale
        intercept = float(np.mean(panel.e[train]-values[train]@weights))
        metric = scores(values[val]@weights + intercept, jac[val]@weights,
                        panel.e[val], panel.force[val], panel.se, panel.sf)
        if best is None or metric["selection_score"] < best["val_basis"]["selection_score"]:
            best = dict(weights=weights.tolist(), intercept=intercept, ridge=ridge, val_basis=metric)
    return best


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("features", type=Path, help="Full 4 Å features archive from reproduce.py --cache")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    device = "cuda:0"
    torch.cuda.set_device(device)
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    panel = AspirinPanel(device, load_test=False)
    previous = json.loads((HERE/"full_4A.json").read_text())
    field = OUT_VARPRO/"channels16/frozen/seed43/best.pt"
    if previous["source_checkpoint_sha256"] != file_sha(field):
        raise ValueError("Unexpected originating field")
    model = load_model(torch.load(field, map_location=device, weights_only=True), device)
    model.base.field.cutoff = 4.0
    with np.load(args.features) as cache:
        np.testing.assert_array_equal(cache["ids"], panel.ids)
        np.testing.assert_allclose(cache["center"], previous["center"], rtol=0, atol=1e-10)
        values, jac = cache["values"], cache["jac"]
    center = torch.tensor(previous["center"], device=device, dtype=torch.float64)
    val = panel.splits["val"]
    result = {}
    for weight in (1, 10, "force_only"):
        head = previous["head"].copy() if weight == 1 else fit(panel, values, jac, weight)
        pred = deployed(model, panel, panel.xyz[val], None, center, "multiscale_mixed", head)
        metric = scores(*pred, panel.e[val], panel.force[val], panel.se, panel.sf)
        print(weight, head["ridge"], metric["energy_mae_eV"], metric["force_mae_eV_A"], flush=True)
        result[str(weight)] = dict(ridge=head["ridge"], weights=head["weights"],
                                   intercept=head["intercept"], val=metric)
    save_json(args.out, dict(base_fit_sha256=file_sha(HERE/"full_4A.json"),
                            feature_cache_sha256=file_sha(args.features), candidates=result))


if __name__ == "__main__":
    main()
