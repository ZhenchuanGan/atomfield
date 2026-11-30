"""Compare paired test-force component MAEs by element for each MD22 replication."""
import csv
import json

import numpy as np

from run_quadratic_replication import DATA, OLD, OUT, PANELS, SEEDS, completed


SYMBOLS = {1: "H", 6: "C", 7: "N", 8: "O"}
METHODS = ("field_shared", "painn")


def read_pair(panel, seed, labels, ids, data_sha):
    base = OLD if (panel, seed) == ("ala3_256", 43) else OUT / panel / f"seed{seed}"
    errors = {}
    for method in METHODS:
        folder = base / method
        if not completed(folder, method, seed, data_sha):
            raise FileNotFoundError(f"Run incomplete: {folder}")
        with np.load(folder / "test_predictions.npz") as pred:
            np.testing.assert_array_equal(pred["frame_idx"], ids)
            assert pred["force_eV_A"].shape == labels.shape
            absolute = np.abs(pred["force_eV_A"] - labels)
        metrics = json.loads((folder / "metrics.json").read_text())
        expected = metrics.get("splits", metrics)["test"]["force_mae_eV_A"]
        np.testing.assert_allclose(absolute.mean(), expected, rtol=1e-7, atol=1e-9)
        errors[method] = absolute.mean(axis=2)   # frame × atom, average over Cartesian components
    return errors


def rows_for_seed(panel, seed, z, errors):
    species, counts = np.unique(z, return_counts=True)
    # Each cell is a per-frame MAE of all atoms of one element.
    by_species = np.array([
        np.column_stack([errors[m][:, z == e].mean(axis=1) for e in species]) for m in METHODS
    ])
    weights = counts / len(z)
    micro = by_species @ weights
    macro = by_species.mean(axis=2)
    for m, v in zip(METHODS, micro):
        np.testing.assert_allclose(v, errors[m].mean(axis=1))
    rows = []
    def append(key, atom_count, fraction, by_frame):
        field, painn = by_frame
        delta = field - painn
        rows.append(dict(panel=panel, seed=seed, group=key, n_atoms=atom_count,
                         atom_fraction=fraction, test_frames=len(delta),
                         field_force_mae_eV_A=field.mean(), painn_force_mae_eV_A=painn.mean(),
                         field_minus_painn_eV_A=delta.mean(),
                         contribution_to_atom_weighted_gap_eV_A=delta.mean()*fraction if fraction != "" else "",
                         frames_lower_field_error=int((delta < 0).sum())))
    for k, (e, count) in enumerate(zip(species, counts)):
        append(SYMBOLS[int(e)], int(count), weights[k], by_species[:, :, k])
    np.testing.assert_allclose(sum(r["contribution_to_atom_weighted_gap_eV_A"] for r in rows),
                               (micro[0] - micro[1]).mean(), atol=1e-10)
    append("all_atoms", len(z), "", micro)
    append("equal_elements", len(z), "", macro)
    return rows


def main():
    rows = []
    for panel in PANELS:
        path = DATA / f"{panel}.npz"
        data_sha = json.loads(path.with_suffix(".json").read_text())["subset_sha256"]
        with np.load(path) as data:
            z = data["z"]
            test = data["test_idx"]
            labels, ids = data["force"][test], data["frame_idx"][test]
        for seed in SEEDS:
            errors = read_pair(panel, seed, labels, ids, data_sha)
            rows.extend(rows_for_seed(panel, seed, z, errors))
    target = OUT / "by_element.csv"
    temp = target.with_suffix(".tmp")
    with temp.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    temp.replace(target)
    print(f"{len(rows)} rows written to {target}")


if __name__ == "__main__":
    main()
