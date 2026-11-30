"""Replay locked energy models on two previously unseen O–O distances; no fitting."""
import argparse
import csv
import hashlib
import json
from pathlib import Path

import numpy as np
import torch

from atom_field import AtomFieldPotential
from audit_torsion_projection import center_values
from fit_torsion_quadratic import SOURCES, atomic_readout
from painn_torsion import BondPaiNN
from torsion_train import Scan, SEEDS


OUT = Path("results/torsion_changes")
LONG_MODES = {"shared": "full", "distinct": "fixed_distinct"}


def load_model(selection, cls):
    path = Path(selection["path"])
    if hashlib.sha256(path.read_bytes()).hexdigest() != selection["sha256"]:
        raise ValueError(f"Checkpoint hash mismatch: {path}")
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    model = cls.double().eval().requires_grad_(False)
    model.load_state_dict(checkpoint["state_dict"])
    return model, checkpoint


def output_function(model, scan, widths, readout):
    def energy(pos):
        h = center_values(model, scan, pos, widths)
        return (atomic_readout(h, readout) + model.element_bias(scan.z).squeeze(-1)).sum(dim=1)
    return energy


def models(scan, augmented):
    heads = json.loads((OUT/"head/metrics.json").read_text())["models"]
    extra = json.loads((OUT/"augmented/metrics.json").read_text())["models"] if augmented else {}
    longer = json.loads((OUT/"long/selection.json").read_text())
    for width, directory in SOURCES.items():
        selected = json.loads((directory/"selection.json").read_text())
        for seed in SEEDS:
            model, checkpoint = load_model(selected[str(seed)], AtomFieldPotential(len(scan.species)))
            widths = checkpoint.get("model_settings", {}).get("input_widths_A")
            frozen = heads[width][str(seed)]
            assert frozen["checkpoint_sha256"] == selected[str(seed)]["sha256"]
            for method, head in frozen["heads"].items():
                yield width, seed, method, output_function(model, scan, widths, head["weights"])
            if augmented:
                trained = extra[width][str(seed)]
                assert trained["checkpoint_sha256"] == selected[str(seed)]["sha256"]
                for method in ("linear", "quadratic"):
                    yield width, seed, f"augmented_{method}", output_function(
                        model, scan, widths, trained["heads"][method]["weights"])
            new, checkpoint = load_model(longer[f"{LONG_MODES[width]}_seed{seed}"], AtomFieldPotential(len(scan.species)))
            yield width, seed, "long", output_function(new, scan, widths, new.readout.weight.flatten())
    painn_dir = Path("results/painn_bond")
    selected = json.loads((painn_dir/"selection.json").read_text())
    for seed in SEEDS:
        selection = dict(path=str(painn_dir/f"seed{seed}/best.pt"), sha256=selected[str(seed)]["sha256"])
        model, _ = load_model(selection, BondPaiNN(scan.species))
        yield "painn", seed, "painn_200", lambda pos: model(pos, scan.z, scan.edge_mask.nonzero())


def main(subset):
    torch.set_num_threads(1)
    torch.set_default_dtype(torch.float64)
    scan = Scan(Path("data/torsion_scan.npz"), "cpu", bond_only=True)
    file = OUT/f"stretch_{subset}.npz"
    stem = "blind" if subset == "blind" else "stretch"
    meta = json.loads(file.with_suffix(".json").read_text())
    assert meta["scan_sha256"] == scan.fingerprint
    assert hashlib.sha256(file.read_bytes()).hexdigest() == meta["holdout_sha256"]
    with np.load(file) as d:
        pos = torch.from_numpy(d["pos"])
        degrees, lengths = d["angle_deg"], d["length_A"]
        ref_stretch, ref_force, reference_tangent = d["stretch_energy_eV"], d["force_eV_A"], d["tangent"]
        with np.load("data/torsion_scan.npz") as original:
            ref_relative = d["energy_eV"] - original["energy"][scan.anchor]
    ids = np.searchsorted(scan.degrees, degrees)
    ref_torque = (ref_force * reference_tangent).sum(axis=(1, 2))
    ref_axial = ref_force[:, 2:, 0].sum(axis=1)
    rows, by_model = [], {}
    for width, seed, method, energy in models(scan, augmented=subset == "blind"):
        coords = pos.detach().requires_grad_()
        evaluated = energy(coords)
        force = -torch.autograd.grad(evaluated.sum(), coords)[0].numpy()
        with torch.no_grad():
            fixed = energy(scan.pos[ids]).numpy()
            anchor = energy(scan.pos[[scan.anchor]]).item()
        estimate = evaluated.detach().numpy()
        torques = (force * reference_tangent).sum(axis=(1, 2))
        axial = force[:, 2:, 0].sum(axis=1)
        ref_stretch_error = estimate - fixed - ref_stretch
        fmae = np.abs(force - ref_force).mean(axis=(1, 2))
        stats = dict(stretch_energy_mae_meV=float(1000*np.abs(ref_stretch_error).mean()),
                     relative_energy_mae_meV=float(1000*np.abs(estimate-anchor-ref_relative).mean()),
                     force_mae_eV_A=float(fmae.mean()), torque_mae_eV_rad=float(np.abs(torques-ref_torque).mean()),
                     axial_force_mae_eV_A=float(np.abs(axial-ref_axial).mean()))
        by_model.setdefault(width, {}).setdefault(method, {})[seed] = stats
        for i, (deg, length) in enumerate(zip(degrees, lengths)):
            rows.append(dict(width=width, method=method, seed=seed, angle_deg=deg, length_A=length,
                             ref_stretch_eV=ref_stretch[i], pred_stretch_eV=estimate[i]-fixed[i],
                             ref_relative_eV=ref_relative[i], pred_relative_eV=estimate[i]-anchor,
                             ref_axial_eV_A=ref_axial[i], pred_axial_eV_A=axial[i],
                             ref_torque_eV_rad=ref_torque[i], pred_torque_eV_rad=torques[i],
                             force_mae_eV_A=fmae[i]))
    (OUT/f"{stem}_metrics.json").write_text(json.dumps(by_model, indent=2, allow_nan=False)+"\n")
    with (OUT/f"{stem}_predictions.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=rows[0])
        w.writeheader()
        w.writerows(rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--set", choices=("reference", "blind"), dest="subset", default="reference")
    main(parser.parse_args().subset)
