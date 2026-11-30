"""Check the energies, conservative forces and torsional projections of the selected PaiNNs."""
import csv
import json
import math
from pathlib import Path

import numpy as np
import torch

from painn_torsion import BondPaiNN
from torsion_train import SEEDS, Scan


def rotate_terminal_hydrogen(pos, step):
    # Only the terminal H moves about the O–O x axis of the input scan.
    moved = pos.clone()
    y, z = pos[:, -1, 1:].unbind(dim=1)
    moved[:, -1, 1] = math.cos(step) * y - math.sin(step) * z
    moved[:, -1, 2] = math.sin(step) * y + math.cos(step) * z
    return moved


def energy_and_forces(model, coords, species, edges):
    pos = coords.detach().requires_grad_(True)
    energy = model(pos, species, edges)
    return energy.detach(), -torch.autograd.grad(energy.sum(), pos)[0]


def validate():
    torch.set_default_dtype(torch.float64)
    torch.set_num_threads(1)
    directory = Path("results/painn_bond")
    scan = Scan(Path("data/torsion_scan.npz"), "cpu", bond_only=True)
    with (directory / "predictions.csv").open() as f:
        records = list(csv.DictReader(f))
    rotation = torch.tensor([[0.36, -0.48, 0.80],
                             [0.80, 0.60, 0.00],
                             [-0.48, 0.64, 0.60]])
    translation = torch.tensor([1.4, -0.75, 0.3])
    edges = scan.edge_mask.nonzero()
    by_seed = {}
    for seed in SEEDS:
        model = BondPaiNN(scan.species).double().eval()
        checkpoint = torch.load(directory / f"seed{seed}" / "best.pt", weights_only=True)
        model.load_state_dict(checkpoint["state_dict"])
        energy, forces = energy_and_forces(model, scan.pos, scan.z, edges)
        projected = (forces * scan.tangent).sum(dim=(1, 2))
        transformed_e, transformed_f = energy_and_forces(
            model, scan.pos @ rotation.T + translation, scan.z, edges)
        step = 1e-4
        with torch.no_grad():
            shift_e = [model(rotate_terminal_hydrogen(scan.pos, n * step), scan.z, edges)
                       for n in (-2, -1, 1, 2)]
        finite_diff = -(shift_e[0] - 8 * shift_e[1] + 8 * shift_e[2] - shift_e[3]) / (12 * step)
        exported = sorted((row for row in records if int(row["seed"]) == seed),
                          key=lambda row: float(row["angle_deg"]))
        np.testing.assert_array_equal([float(row["angle_deg"]) for row in exported], scan.degrees)
        torques = torch.tensor([float(row["pred_torque_eV_rad"]) for row in exported])
        errors = {
            "rigid_energy_eV": (energy - transformed_e).abs().max().item(),
            "rotated_forces_eV_A": (forces @ rotation.T - transformed_f).abs().max().item(),
            "finite_difference_torque_eV_rad": (projected - finite_diff).abs().max().item(),
            "torque_csv_eV_rad": (torques - projected).abs().max().item(),
        }
        if max(errors.values()) > 1e-8:
            raise RuntimeError(f"Seed {seed}: {errors}")
        by_seed[seed] = errors
    out = dict(angles_per_seed=len(scan.degrees), radians_step=step, max_abs_errors=by_seed)
    (directory / "validation.json").write_text(json.dumps(out, indent=2) + "\n")


if __name__ == "__main__":
    validate()
