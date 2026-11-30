"""Project the original HOOH bond-graph training objective onto four frozen features."""
import argparse
import csv
import hashlib
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

from atom_field import AtomFieldPotential
from torsion_energy import torsion_center_channels
from torsion_train import Scan, SEEDS, evaluate, score


def extract(model, scan):
    """Z, minus its Cartesian Jacobian, and dZ/dphi (phi in radians)."""
    points = scan.pos.detach().requires_grad_(True)
    pooled = torsion_center_channels(model, scan.z, points, "full", edge_mask=scan.edge_mask).sum(dim=1)
    n_channels = pooled.shape[-1]
    derivatives = [
        torch.autograd.grad(pooled[:, c].sum(), points, retain_graph=c < n_channels-1)[0]
        for c in range(n_channels)
    ]
    jacobian = torch.stack(derivatives, dim=-1)
    slopes = (jacobian * scan.tangent[..., None]).sum(dim=(1, 2))
    return pooled.detach().numpy(), -jacobian.numpy(), slopes.numpy()


def design(scan, features):
    """Rows encode exactly the sum of three per-supervision mean square errors."""
    train = scan.indices("train")
    targets = (scan.energy.numpy(), scan.force.numpy(), scan.torque.numpy())
    scales = (scan.E_scale, scan.F_scale, scan.T_scale)
    rows, labels = [], []
    for feature, target, scale in zip(features, targets, scales):
        norm = scale * np.sqrt(target[train].size)
        labels.append(target[train].reshape(-1) / norm)
        rows.append(feature[train].reshape(-1, feature.shape[-1]) / norm)
    return np.vstack(rows), np.concatenate(labels)


def normed_slope_spectrum(slopes):
    # Normalize the four columns to distinguish shape from channel amplitude.
    singular = np.linalg.svd(slopes / np.linalg.norm(slopes, axis=0), compute_uv=False)
    return singular / singular[0]


def inspect(scan, values, subset, matrix, target, weights):
    energy, forces, torque = values
    angle = list(scan.degrees)
    i128, i136, i180 = (angle.index(i) for i in (128, 136, 180))
    minimum = np.argmin(energy)
    return dict(
        min_angle_deg=float(scan.degrees[minimum]),
        signed_180_minus_128_meV=float(1000 * (energy[i180] - energy[i128])),
        trans_minus_own_min_meV=float(1000 * (energy[i180] - energy[minimum])),
        torque_136_eV_rad=float(torque[i136]),
        weights=weights.tolist(),
        train_normalized_loss=float(np.linalg.norm(matrix @ weights - target)**2),
        **{name:score(scan, ix, (energy[ix], forces[ix], torque[ix])) for name, ix in subset.items()}
    )


def plot(scan, snapshots, path):
    fig, axes = plt.subplots(2, 3, figsize=(12.4, 6.1), sharex="row", constrained_layout=True)
    colors = ["#0072b2", "#d55e00", "#009e73", "#a4528f"]
    shown = scan.degrees >= 96
    for col, (seed, item) in enumerate(snapshots.items()):
        top, bottom = axes[:,col]
        for channel, curve in enumerate(item["slopes"].T):
            top.plot(scan.degrees[shown], curve[shown], color=colors[channel], label=f"channel {channel+1}")
        for label, curve, color, pattern in (
            ("PBE0", scan.torque.numpy(), "black", "-"),
            ("Original", item["original"], "#2c7e99", "--"),
            ("Refitted", item["refit"], "#c95629", "-."),
        ):
            bottom.plot(scan.degrees[shown], curve[shown], color=color, linestyle=pattern, label=label)
        for ax in (top, bottom):
            ax.axhline(0, color="#777777", linewidth=.7)
            ax.axvspan(112, 136, color="#416fb4", alpha=.10)
            ax.axvline(128, color="#888888", linewidth=.8, linestyle=":")
            ax.set_xlim(96, 180)
            ax.spines[["right","top"]].set_visible(False)
            ax.grid(axis="y", alpha=.2)
        top.set_title(f"Checkpoint {seed}")
        bottom.set_xlabel("Dihedral angle (degrees)")
    axes[0,0].set_ylabel("Channel derivative dZ/dφ (rad⁻¹)")
    axes[1,0].set_ylabel("Torque (eV/rad)")
    axes[0,0].legend(fontsize=8, ncol=2, loc="best")
    axes[1,0].legend(fontsize=8, loc="best")
    fig.savefig(path, dpi=180)
    plt.close(fig)


def run(folder, output, data):
    output.mkdir(exist_ok=True, parents=True)
    scan = Scan(data, "cpu", bond_only=True)
    locked = json.loads((folder/"selection.json").read_text())
    ids = np.arange(len(scan.degrees))
    subsets = {name:scan.indices(name) for name in ("train", "val", "test")}
    records, results, snapshots = [], {}, {}
    for seed in SEEDS:
        ck_file = folder / f"full_seed{seed}" / "best.pt"
        digest = hashlib.sha256(ck_file.read_bytes()).hexdigest()
        selection = locked[str(seed)]
        if digest != selection["sha256"]:
            raise ValueError(f"Checkpoint hash mismatch for seed {seed}")
        ck = torch.load(ck_file, map_location="cpu", weights_only=True)
        history = json.loads((ck_file.parent/"history.json").read_text())
        if (not history["bond_only"] or history["data_sha256"] != scan.fingerprint
                or ck["epoch"] != selection["best_epoch"] or ck["seed"] != seed):
            raise ValueError(f"Wrong scan or checkpoint for seed {seed}")
        model = AtomFieldPotential(len(scan.species)).double()
        model.load_state_dict(ck["state_dict"])
        model.requires_grad_(False)
        pooled, basis_force, slopes = extract(model, scan)
        features = (pooled - pooled[scan.anchor], basis_force, -slopes)
        matrix, target = design(scan, features)
        original = model.readout.weight.flatten().numpy().copy()
        fitted, _, rank, singular = np.linalg.lstsq(matrix, target, rcond=None)
        if rank != len(original):
            raise ValueError(f"Rank-deficient training design for seed {seed}")
        result = dict(epoch=ck["epoch"], sha256=digest, rank=int(rank), singular_values=singular.tolist(),
                      condition_number=float(singular[0]/singular[-1]),
                      normalized_train_slope_spectrum=normed_slope_spectrum(slopes[subsets["train"]]).tolist(),
                      normalized_well_slope_spectrum=normed_slope_spectrum(
                          slopes[(scan.degrees >= 112) & (scan.degrees <= 136)]).tolist())
        snapshot = {"slopes":slopes}
        guesses = {}
        for label, weights in (("original", original), ("refit", fitted)):
            model.readout.weight.copy_(torch.tensor(weights).reshape(1,-1))
            expected = [feature @ weights for feature in features]
            replay = evaluate(model, scan, ids, "full", ck["order"], 8)
            deltas = [float(np.max(np.abs(a-b))) for a,b in zip(expected,replay)]
            if max(deltas)>1e-9:
                raise RuntimeError(f"Forward/gradient replay failed for {seed}: {deltas}")
            result[label] = inspect(scan, expected, subsets, matrix, target, weights)
            result[label]["max_replay_diff_E_F_T"] = deltas
            guesses[label] = expected
            snapshot[label] = expected[-1]
        for i, angle in enumerate(scan.degrees):
            row = dict(seed=seed, angle_deg=angle, split=scan.split[i],
                       ref_energy_eV=scan.energy[i].item(), ref_torque_eV_rad=scan.torque[i].item(),
                       pred_energy_eV=guesses["refit"][0][i], pred_torque_eV_rad=guesses["refit"][2][i])
            row.update(original_rel_eV=guesses["original"][0][i], original_torque_eV_rad=guesses["original"][2][i])
            for c in range(pooled.shape[-1]):
                row[f"Z{c+1}"] = pooled[i,c]
                row[f"dZ{c+1}_dphi_rad"] = slopes[i,c]
            records.append(row)
        results[seed] = result
        snapshots[seed] = snapshot
    with (output/"predictions.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=records[0])
        writer.writeheader()
        writer.writerows(records)
    (output/"metrics.json").write_text(json.dumps(dict(scan_sha256=scan.fingerprint, models=results),indent=2)+"\n")
    plot(scan, snapshots, output/"slopes.png")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoints", type=Path, default=Path("results/torsion_bond"))
    parser.add_argument("--output", type=Path, default=Path("results/readout_bond"))
    parser.add_argument("--data", type=Path, default=Path("data/torsion_scan.npz"))
    args = parser.parse_args()
    torch.set_num_threads(1)
    run(args.checkpoints, args.output, args.data)
