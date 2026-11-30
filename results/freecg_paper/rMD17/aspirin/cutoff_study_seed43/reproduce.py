"""Refit the seed-43 cutoff study with the same archived field and fixed data split."""
import argparse
from pathlib import Path
import sys
from time import perf_counter

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[4]))
from benchmark_large_training import file_sha, save_json
from benchmark_md22_field_probe import fit_head
from compare_md22_multiscale_probe import VARIANCES, feature_row
from extract_large_readout import radius_edges
from fit_large_readout import scores
from freecg_study.aspirin_varpro import AspirinPanel, OUT_VARPRO, deployed, load_model
from md22_varpro_fit import _fixed_field, force_columns_by_coordinate, pool_quadratic_channels


def subset(panel):
    rng = np.random.default_rng(671)
    train = rng.choice(panel.splits["train"], 64, replace=False)
    val = rng.permutation(panel.splits["val"])
    ids = np.r_[train, val]
    for key in ("xyz", "pos", "ids", "e", "force"):
        setattr(panel, key, getattr(panel, key)[ids])
    panel.splits = dict(train=np.arange(64), val=np.arange(64, 89), held=np.arange(89, 114))
    panel.se = float(panel.e[:64].std())
    panel.sf = float(np.sqrt(np.mean(panel.force[:64]**2)))


def design(panel, model, plans, pilot):
    train = panel.splits["train"]
    with torch.no_grad():
        if pilot:
            local = torch.stack([model.atomic_channels(panel.z, panel.pos[i], plans[i]).double() for i in train])
            center = torch.stack([local[:, panel.z == z].mean((0, 1)) for z in range(len(panel.elements))])
        else:
            center = torch.zeros((len(panel.elements), 16), dtype=torch.float64, device=panel.device)
            for i in train:
                center.index_add_(0, panel.z, model.atomic_channels(panel.z, panel.pos[i], plans[i]).double())
            center /= len(train)*torch.bincount(panel.z)[:, None]
    values, jacobians = [], []
    with _fixed_field(model, True):
        for pos, plan in zip(panel.pos, plans):
            x = pos.detach().requires_grad_()
            if pilot:
                row = feature_row(model, panel, x, plan, center, "multiscale_mixed")
                force = force_columns_by_coordinate(row, x)
            else:
                # The original full-data extraction returned local features and molecular
                # features in one pass. Retain this evaluation order for replay.
                h, *smooth = model.atomic_channels(panel.z, x, plan, probe_variance=VARIANCES)
                h = h.double()
                differences = [s.double()-h for s in smooth]
                hc = h-center[panel.z]
                base = pool_quadratic_channels(hc, panel.z, model.quadratic_pairs, len(center))
                mixed = (hc[:, :, None]*differences[1][:, None, :]).flatten(1)
                pooled = [v.new_zeros((len(center), v.shape[1])).index_add(0, panel.z, v).flatten()
                          for v in (*differences, mixed)]
                row = torch.cat((base, *pooled))
                local = torch.cat((h, *differences), dim=-1).flatten()
                combined = torch.cat((local, row))
                force = force_columns_by_coordinate(combined, x)[..., local.numel():]
            values.append(row.detach().cpu().numpy())
            jacobians.append(force.cpu().numpy())
    return np.stack(values), np.stack(jacobians), center


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cutoff", type=int, choices=(3,4,5), required=True)
    parser.add_argument("--pilot", action="store_true")
    parser.add_argument("--sigma", type=float, choices=(0.35, 0.6, 0.85), default=0.6,
                        help="Shared initial Gaussian width in Angstrom")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--cache", type=Path, help="Optionally save the features for weight_scan.py")
    parser.add_argument("--device", default="cuda:0")
    args = parser.parse_args()
    torch.cuda.set_device(args.device)
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    panel = AspirinPanel(args.device, load_test=False)
    if args.pilot:
        subset(panel)
    field_path = OUT_VARPRO / "channels16/frozen/seed43/best.pt"
    model = load_model(torch.load(field_path, map_location=args.device, weights_only=True), args.device)
    model.base.field.cutoff = float(args.cutoff)
    model.widths = (args.sigma,)
    model.base.field.sigma = args.sigma
    start = perf_counter()
    plans = [model.prepare_topology(panel.z, radius_edges(x, args.cutoff, "cpu")) for x in panel.xyz]
    values, jac, center = design(panel, model, plans, args.pilot)
    if args.cache:
        np.savez(args.cache, ids=panel.ids, values=values, jac=jac, center=center.cpu().numpy())
    head = fit_head(panel, values, jac, values.shape[1])
    result = dict(cutoff=args.cutoff, sigma_A=args.sigma, source_sha=panel.source_sha256, split_sha=panel.split_sha256,
                  source_checkpoint_sha256=file_sha(field_path), center=center.cpu().tolist(), head=head,
                  source_ids=panel.ids.tolist(), splits={k:v.tolist() for k,v in panel.splits.items()})
    for split, ids in panel.splits.items():
        energy, force = deployed(model, panel, panel.xyz[ids], [plans[i] for i in ids], center, "multiscale_mixed", head)
        metric = scores(energy, force, panel.e[ids], panel.force[ids], panel.se, panel.sf)
        metric["force_per_frame"] = np.abs(force-panel.force[ids]).mean((1,2)).tolist()
        result[split] = metric
    result["elapsed"] = perf_counter()-start
    args.out.parent.mkdir(parents=True, exist_ok=True)
    save_json(args.out, result)
    print(f"Stored deployed metrics in {args.out}", flush=True)


if __name__ == "__main__":
    main()
