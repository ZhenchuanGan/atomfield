"""Small out-of-scan O–O stretches for the frozen-head and training-budget experiments."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import hashlib
import json

import numpy as np

from make_torsion_scan import calculate


CONFIGS = {
    "reference": ((1.450, 1.500), (0, 48, 112, 128, 136, 180)),
    "training": ((1.460, 1.490), (24, 68, 100, 144, 172)),
    "blind": ((1.455, 1.495), (44, 54, 120, 134)),
}


def main(subset):
    bond_lengths, angles = CONFIGS[subset]
    geometry = [(length, angle) for length in bond_lengths for angle in angles]
    lengths, degrees = zip(*geometry)
    with ProcessPoolExecutor(max_workers=4) as pool:
        rows = list(pool.map(calculate, degrees, lengths))
    pos, tangent, energy, force = (np.stack(part) for part in zip(*rows))
    if not all(np.isfinite(part).all() for part in (energy, force)):
        raise ValueError("Nonfinite electronic energy/force")
    with np.load("data/torsion_scan.npz") as original:
        ids = np.searchsorted(original["angle_deg"], degrees)
        np.testing.assert_array_equal(original["angle_deg"][ids], degrees)
        np.testing.assert_allclose(pos[:, 2, 0] - pos[:, 1, 0], lengths)
        # The second oxygen and its bonded H translate together along the O–O axis.
        expected = original["pos"][ids].copy()
        expected[:, 2:, 0] += (np.array(lengths) - 1.475)[:, None]
        np.testing.assert_allclose(pos, expected, atol=1e-12)
        np.testing.assert_allclose(tangent, original["tangent"][ids], atol=1e-12)
        stretch_energy = energy - original["energy"][ids]
    path = Path(f"results/torsion_changes/stretch_{subset}.npz")
    path.parent.mkdir(exist_ok=True, parents=True)
    np.savez_compressed(path, length_A=lengths, angle_deg=degrees, pos=pos, tangent=tangent,
                        energy_eV=energy, force_eV_A=force, stretch_energy_eV=stretch_energy)
    meta = dict(method="PySCF RKS PBE0/6-31G*, same settings as data/torsion_scan.json",
                axes_order="H,O,O,H", all_converged=True, n=len(rows), changes="O-O distance only",
                max_abs_net_force_eV_A=float(np.abs(force.sum(axis=1)).max()),
                scan_sha256=hashlib.sha256(Path("data/torsion_scan.npz").read_bytes()).hexdigest(),
                holdout_sha256=hashlib.sha256(path.read_bytes()).hexdigest())
    path.with_suffix(".json").write_text(json.dumps(meta, indent=2)+"\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--set", choices=CONFIGS, dest="subset", default="reference")
    main(parser.parse_args().subset)
