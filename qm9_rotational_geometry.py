"""Compute the two finite rotational constants B and C directly from QM9 geometry."""
import numpy as np
from scipy.constants import atomic_mass, h

from prepare_qm9_properties import QM9
from qm9_frozen_readout import OUT, write_csv


def rotational_bc(z, positions):
    isotope_mass = np.zeros(10)
    isotope_mass[[1, 6, 7, 8, 9]] = [1.00782503223, 12., 14.00307400443, 15.99491461957, 18.99840316273]
    mass = isotope_mass[z]
    center_of_mass = np.einsum("mn,mni->mi", mass, positions) / mass.sum(axis=1)[:, None]
    relative = positions - center_of_mass[:, None, :]
    second_moment = np.einsum("mn,mni,mnj->mij", mass, relative, relative)
    inertia = np.trace(second_moment, axis1=1, axis2=2)[:, None, None] * np.eye(3) - second_moment
    principal_bc = np.linalg.eigvalsh(inertia)[:, 1:]
    assert np.all(principal_bc > 0)
    return h / (8 * np.pi**2 * atomic_mass * 1.e-20 * 1.e9 * principal_bc)


def main():
    with np.load(QM9) as data:
        ids, z, positions, targets = (data[k] for k in ("qm9_id", "z", "pos", "y"))
    rows = []
    for cohort, folder in (("test", OUT), ("confirmation", OUT / "confirmation")):
        with np.load(folder / "seed43" / "test_predictions.npz") as saved:
            ix = np.searchsorted(ids, saved["qm9_id"])
            np.testing.assert_array_equal(ids[ix], saved["qm9_id"])
        error = np.abs(rotational_bc(z[ix], positions[ix].astype(float)) - targets[ix, 1:3])
        for label, values in zip(("B", "C"), error.T):
            rows.append(dict(cohort=cohort, label=label, n=len(ix), mae_GHz=values.mean(),
                             median_abs_GHz=np.median(values)))
    write_csv(OUT / "rotational_geometry.csv", rows)


if __name__ == "__main__":
    main()
