"""Evaluate each fitted conservative force field on the same peptide stretch and bend probes."""
import csv
import json

import numpy as np

from diagnose_large_readout_geometry import (
    DATA, ROOT, probes_from_train, projections, score, unit_directions, verify_directions,
)


LINEAR = ROOT / "results/large_readout"
QUAD = ROOT / "results/large_quadratic"
PAINN = ROOT / "results/large_benchmark/ala3_256/painn/test_predictions.npz"
WIDTHS = ("field_shared", "field_distinct")
HEADS = ("linear", "tied", "element")


def paired(before, after):
    """Summarize paired frame-level directional MAE reductions; positive is better."""
    delta = before - after
    return dict(frames=len(delta), lower=int((delta > 0).sum()),
                mean_reduction_eV_A=float(delta.mean()), median_reduction_eV_A=float(np.median(delta)))


def checked_ids(archive, data):
    for key in ("frame_idx", "val_idx", "test_idx", "train_idx"):
        np.testing.assert_array_equal(archive[key], data[key])


def load_model(name, data, ids):
    fit_dir = QUAD / "fits" / name
    fitted = json.loads((fit_dir / "fit.json").read_text())
    with np.load(fit_dir / "predictions.npz") as pred, np.load(
        LINEAR / "fits" / name / "predictions.npz"
    ) as old, np.load(LINEAR / name / "features.npz") as lin, np.load(
        QUAD / name / "quadratic_features.npz"
    ) as quad:
        for archive in (pred, old, lin, quad):
            checked_ids(archive, data)
        np.testing.assert_array_equal(quad["species"], lin["species"])
        np.testing.assert_array_equal(quad["pairs"], np.column_stack(np.triu_indices(4)))
        forces = {head: pred[f"{head}_force_eV_A"][ids] for head in HEADS}
        np.testing.assert_allclose(forces["linear"], old["joint_force_eV_A"][ids], rtol=2e-6, atol=2e-6)
        linear_jac = lin["force_basis"][ids]
        jac = np.concatenate((linear_jac, quad["force_basis"][ids]), axis=-1)
        centered_jac = np.concatenate((linear_jac, quad["centered_force_basis"][ids]), axis=-1)
    coefficients = {}
    for head in HEADS:
        params = fitted["models"][head]
        for key in ("weights", "centered_weights"):
            w = np.asarray(params[key])
            if head == "linear":
                w = np.r_[w, np.zeros(40)]
            elif head == "tied":
                w = np.r_[w[:16], np.tile(w[16:], 4)]
            assert w.shape == (56,)
            coefficients[head,key] = w
    return forces, jac, centered_jac, coefficients


def evaluate_split(data, split, probes):
    ids = data[f"{split}_idx"]
    pos, target, frame = data["pos"][ids], data["force"][ids], data["frame_idx"][ids]
    models = {width: load_model(width, data, ids) for width in WIDTHS}
    painn_force = None
    if split == "test":
        with np.load(PAINN) as saved:
            np.testing.assert_array_equal(saved["frame_idx"], frame)
            painn_force = saved["force_eV_A"]
    by_family = {}
    per_frame = {}
    for family, (atoms, _) in probes.items():
        u, norm = unit_directions(pos, atoms)
        verify = verify_directions(pos, atoms, u, norm)
        rank = np.linalg.matrix_rank(u.reshape(len(ids), len(atoms), -1), tol=1e-10)
        ref = projections(u, target)
        predicted = {"zero": np.zeros_like(ref)}
        if painn_force is not None:
            predicted["painn"] = projections(u, painn_force)
        discrepancies, centered_discrepancies = {}, {}
        for width, (forces, jac, centered_jac, weights) in models.items():
            # Along unit u, -dE/ds = sum_k w_k (-d feature_k/dR) dot u.
            # Contract coordinate displacements first, as an independent check.
            rows = np.einsum("fpac,facw->fpw", u, jac, optimize=True)
            centered_rows = np.einsum("fpac,facw->fpw", u, centered_jac, optimize=True)
            for head in HEADS:
                label = f"{width}/{head}"
                pred = projections(u, forces[head])
                response = rows @ weights[head,"weights"]
                discrepancies[label] = float(np.abs(response - pred).max())
                centered_response = centered_rows @ weights[head,"centered_weights"]
                centered_discrepancies[label] = float(np.abs(centered_response - pred).max())
                np.testing.assert_allclose(centered_response, pred, rtol=1e-7, atol=1e-7)
                np.testing.assert_allclose(response, pred, rtol=1e-7, atol=1e-7)
                predicted[label] = pred
        mae = {k: np.abs(v - ref).mean(axis=1) for k, v in predicted.items()}
        per_frame[family] = mae
        by_family[family] = dict(probes=len(atoms), rank_min=int(rank.min()), rank_max=int(rank.max()),
                                 direction_checks=verify, metrics={k:score(v, ref) for k,v in predicted.items()},
                                 raw_basis_vs_prediction_max_abs_eV_A=discrepancies,
                                 centered_basis_vs_prediction_max_abs_eV_A=centered_discrepancies,
                                 paired_against_linear={
                                     f"{w}/{h}": paired(mae[f"{w}/linear"], mae[f"{w}/{h}"])
                                     for w in WIDTHS for h in ("tied", "element")})
        if painn_force is not None:
            by_family[family]["paired_element_head_against_painn"] = {
                w: paired(mae["painn"], mae[f"{w}/element"]) for w in WIDTHS
            }
    joint_improvements = {}
    for w in WIDTHS:
        for head in ("tied", "element"):
            better = [errors[f"{w}/{head}"] < errors[f"{w}/linear"] for errors in per_frame.values()]
            joint_improvements[f"{w}/{head}"] = int(np.logical_and.reduce(better).sum())
    rows = [dict(split=split, frame=int(frame[i]), family=family, predictor=k, MAE_eV_A=float(v))
            for family, values in per_frame.items() for k, errors in values.items() for i, v in enumerate(errors)]
    return dict(frames=len(frame), families=by_family, lower_in_both_families_than_linear=joint_improvements), rows


def main():
    out = QUAD / "geometry"
    out.mkdir(parents=True, exist_ok=True)
    rows = []
    with np.load(DATA) as data:
        probes, gap = probes_from_train(data["z"], data["pos"][data["train_idx"]])
        report = dict(panel="ala3_256", train_median_distance_gap_A=gap,
                      units="eV/Angstrom; F dot normalized Cartesian gradient of bond length or angle",
                      probes={f: a.tolist() for f, (a, _) in probes.items()},
                      description="Each model uses the same globally fitted energy and force readout for both probe families. Probe directions can overlap.",
                      splits={})
        for split in ("val", "test"):
            result, frame_rows = evaluate_split(data, split, probes)
            report["splits"][split] = result
            rows.extend(frame_rows)
    with (out / "per_frame.tmp").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)
    (out / "per_frame.tmp").replace(out / "per_frame.csv")
    tmp = out / "scores.tmp"
    tmp.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    tmp.replace(out / "scores.json")
    print(f"Checked {len(rows)} frame/family/model errors")


if __name__ == "__main__":
    main()
