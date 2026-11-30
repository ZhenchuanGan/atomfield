"""Fit linear and quadratic atomwise readouts on frozen H2O2 fields."""
import argparse
import csv
import hashlib
import json
from pathlib import Path

import numpy as np
import torch

from atom_field import AtomFieldPotential
from audit_torsion_projection import center_values
from compare_bond_models import diagnostics
from refit_bond_readout import design
from torsion_train import SEEDS, Scan, score


SOURCES = {"shared": Path("results/torsion_bond"), "distinct": Path("results/torsion_multiscale")}
OUTPUT = Path("results/torsion_changes/head")


def features(model, scan, widths):
    pooled_blocks, force_blocks = [], []
    for positions in scan.pos.split(4):
        pos = positions.detach().requires_grad_()
        fields = center_values(model, scan, pos, widths)
        p, q = torch.triu_indices(fields.shape[-1], fields.shape[-1])
        terms = torch.cat((fields, fields[:, :, p] * fields[:, :, q]), dim=-1).sum(dim=1)
        n_terms = terms.shape[-1]
        force_terms = [
            -torch.autograd.grad(terms[:, c].sum(), pos, retain_graph=c+1 < n_terms)[0]
            for c in range(n_terms)
        ]
        pooled_blocks.append(terms.detach().numpy())
        force_blocks.append(torch.stack(force_terms, dim=-1).numpy())
    pooled, forces = np.concatenate(pooled_blocks), np.concatenate(force_blocks)
    torque = np.einsum("nijk,nij->nk", forces, scan.tangent.numpy())
    return pooled - pooled[scan.anchor], forces, torque


def atomic_readout(fields, weights):
    """One scalar energy per atom, before the constant element bias.

    The parameter order is 4 linear weights, followed optionally by the
    upper triangular quadratic coefficients in row-major order.
    """
    weights = torch.as_tensor(weights, dtype=fields.dtype, device=fields.device)
    if fields.shape[-1] != 4 or weights.shape not in ((4,), (14,)):
        raise ValueError("Expected four input channels and either 4 or 14 weights")
    energy = fields @ weights[:4]
    if len(weights) == 14:
        # Off-diagonal monomials occur twice in a symmetric quadratic form.
        p, q = torch.triu_indices(4, 4, device=fields.device)
        upper = fields.new_zeros(4, 4)
        upper[p, q] = weights[4:] / 2
        energy = energy + ((fields @ (upper + upper.T)) * fields).sum(-1)
    return energy


def direct_observables(model, scan, widths, weights):
    energies, forces = [], []
    for positions in scan.pos.split(4):
        pos = positions.detach().requires_grad_()
        v = center_values(model, scan, pos, widths)
        atomic = model.element_bias(scan.z).squeeze(-1) + atomic_readout(v, weights)
        energy = atomic.sum(1)
        force = -torch.autograd.grad(energy.sum(), pos)[0]
        energies.append(energy.detach().numpy())
        forces.append(force.numpy())
    energy, force = np.concatenate(energies), np.concatenate(forces)
    return energy - energy[scan.anchor], force, (force * scan.tangent.numpy()).sum(axis=(1, 2))


def evaluate_head(scan, model, widths, basis, matrix, target, weights, n_scan):
    reconstructed = tuple(block[..., :len(weights)] @ weights for block in basis)
    values = direct_observables(model, scan, widths, weights)
    deviations = [float(np.max(np.abs(ref-pred))) for ref,pred in zip(reconstructed, values)]
    if max(deviations) > 1e-6:
        raise ArithmeticError(f"Direct readout disagrees with frozen features: {deviations}")
    energy, force, torque = values
    metrics = diagnostics(scan.degrees[:n_scan], np.column_stack((energy, torque))[:n_scan],
                          np.column_stack((scan.energy.numpy(), scan.torque.numpy()))[:n_scan],
                          scan.split[:n_scan] == "test")
    metrics.update(weights=weights.tolist(), weights_l2=float(np.linalg.norm(weights)),
                   train_objective=float(np.linalg.norm(matrix[:, :len(weights)] @ weights - target)**2),
                   replay_max_abs_E_F_T=deviations)
    for subset in ("train","val","test"):
        ix = scan.indices(subset)
        metrics[subset] = score(scan, ix, tuple(v[ix] for v in values))
    if n_scan < len(scan.degrees):
        extra = np.arange(n_scan, len(scan.degrees))
        metrics["stretch_train"] = score(scan, extra, tuple(v[extra] for v in values))
    return values, metrics


def fit_checkpoint(scan, width, seed, directory, n_scan):
    selection = json.loads((directory / "selection.json").read_text())[str(seed)]
    ck_path = Path(selection["path"])
    if hashlib.sha256(ck_path.read_bytes()).hexdigest() != selection["sha256"]:
        raise RuntimeError(f"Unexpected checkpoint contents: {ck_path}")
    checkpoint = torch.load(ck_path, weights_only=True, map_location="cpu")
    model = AtomFieldPotential(len(scan.species)).double().eval().requires_grad_(False)
    model.load_state_dict(checkpoint["state_dict"])
    widths = checkpoint.get("model_settings", {}).get("input_widths_A")
    if (widths is None) != (width == "shared") or selection["best_epoch"] != checkpoint["epoch"]:
        raise ValueError("Width configuration or checkpoint epoch differs from selection manifest")
    basis = features(model, scan, widths)
    matrix, target = design(scan, basis)
    assert matrix.shape == (len(scan.indices("train")) * 14, 14)
    original_weights = model.readout.weight.detach().numpy().ravel().copy()
    metrics = dict(checkpoint_path=str(ck_path), checkpoint_sha256=selection["sha256"],
                   checkpoint_epoch=checkpoint["epoch"], heads={})
    records = []
    for head, size in (("original", 4), ("linear", 4), ("quadratic", 14)):
        block = matrix[:, :size]
        fitted, _, rank, singular = np.linalg.lstsq(block, target, rcond=None)
        weights = original_weights if head == "original" else fitted
        values, result = evaluate_head(scan, model, widths, basis, matrix, target, weights, n_scan)
        result.update(rank=int(rank), singular_values=singular.tolist(),
                      condition_number=float(singular[0]/singular[-1]))
        metrics["heads"][head] = result
        energy, force, torque = values
        for i, deg in enumerate(scan.degrees):
            records.append(dict(width=width, seed=seed, head=head, angle_deg=deg, split=scan.split[i],
                                ref_energy_eV=scan.energy[i].item(), pred_energy_eV=energy[i],
                                ref_torque_eV_rad=scan.torque[i].item(), pred_torque_eV_rad=torque[i],
                                cartesian_force_mae_eV_A=np.abs(force[i]-scan.force[i].numpy()).mean()))
            if n_scan < len(scan.pos):
                records[-1]["oo_length_A"] = torch.linalg.vector_norm(scan.pos[i,2]-scan.pos[i,1]).item()
        print(width,seed,head,"rank",rank,"condition",result["condition_number"],
              "minimum",result["scan_min_deg"],"barrier",result["delta_180_128_meV"],
              "torque136",result["torque_136_eV_rad"],"test",result["test"],flush=True)
    return metrics, records


def append_stretch_training(scan, data_path, stretch_path):
    """Append ten training examples while preserving the anchor, split and loss scales."""
    with np.load(stretch_path) as extra, np.load(data_path) as original:
        angles, lengths = extra["angle_deg"], extra["length_A"]
        original_length = np.linalg.norm(scan.pos[scan.anchor, 2] - scan.pos[scan.anchor, 1])
        offsets = np.round(lengths - original_length, 6)
        expected = {(a, delta) for a in (24, 68, 100, 144, 172) for delta in (-0.015, 0.015)}
        if len(angles) != 10 or set(zip(angles, offsets)) != expected:
            raise ValueError("Unexpected stretch training geometries")
        if not set(angles).issubset(scan.degrees[scan.indices("train")]):
            raise ValueError("A stretch training geometry uses a held-out dihedral")
        pos = torch.from_numpy(extra["pos"])
        force = torch.from_numpy(extra["force_eV_A"])
        tangent = torch.from_numpy(extra["tangent"])
        rel_energy = torch.from_numpy(extra["energy_eV"] - original["energy"][scan.anchor])
        np.testing.assert_allclose(torch.linalg.vector_norm(pos[:,2]-pos[:,1], dim=1), lengths, atol=1e-12)
    scan.degrees = np.concatenate((scan.degrees, angles))
    scan.split = np.concatenate((scan.split, np.repeat("train", len(angles))))
    scan.pos = torch.cat((scan.pos, pos))
    scan.energy = torch.cat((scan.energy, rel_energy))
    scan.force = torch.cat((scan.force, force))
    scan.tangent = torch.cat((scan.tangent, tangent))
    scan.torque = torch.cat((scan.torque, (force * tangent).sum((1,2))))


def run(output, stretch_path=None):
    data_path = Path("data/torsion_scan.npz")
    scan = Scan(data_path, "cpu", bond_only=True)
    n_scan = len(scan.pos)
    if stretch_path is not None:
        append_stretch_training(scan, data_path, stretch_path)
    all_metrics = dict(data_sha256=scan.fingerprint, input_convention="Å, eV, radians",
                       readout_feature_order=["v1", "v2", "v3", "v4"] +
                         [f"v{i}*v{j}" for i in range(1,5) for j in range(i,5)],
                       fit="Atomwise monomials summed over atoms. Both refits use original 43 training "
                           "angles with sum of standardized E/F/T MSE; FP64 SVD, no regularization. "
                           "Element biases retained and cancel in 0° anchor.",
                       models={})
    if stretch_path is not None:
        all_metrics["fit"] = ("Both refits use the 43 original training angles plus 10 separate DFT stretch "
                              "geometries with equal sample weights and the original loss normalization "
                              "and 0° energy anchor. Test, validation and grid extrema use the rigid scan.")
        all_metrics["extra_training_sha256"] = hashlib.sha256(stretch_path.read_bytes()).hexdigest()
        all_metrics["training_count"] = len(scan.indices("train"))
        all_metrics["E_F_T_scales"] = [scan.E_scale, scan.F_scale, scan.T_scale]
    records = []
    for width, directory in SOURCES.items():
        target = all_metrics["models"][width] = {}
        for seed in SEEDS:
            metrics, rows = fit_checkpoint(scan, width, seed, directory, n_scan)
            target[seed] = metrics
            records.extend(rows)
    output.mkdir(exist_ok=True, parents=True)
    (output / "metrics.json").write_text(json.dumps(all_metrics, indent=2, allow_nan=False)+"\n")
    with (output / "predictions.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=records[0])
        writer.writeheader()
        writer.writerows(records)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stretch-training", type=Path, help="Optional ten additional DFT training geometries")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    torch.set_num_threads(1)
    default_output = OUTPUT if args.stretch_training is None else OUTPUT.parent / "augmented"
    run(args.output or default_output, args.stretch_training)
