"""Resolve frozen AtomField force responses along peptide bond and angle gradients."""
from itertools import combinations
import json
from pathlib import Path

import numpy as np


ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data/large_benchmark/ala3_256.npz"
RUN = ROOT / "results/large_readout"
SPECIES = {1: "H", 6: "C", 7: "N", 8: "O"}
MEDIAN_BOND_CUTOFF = 1.65


def probes_from_train(z, pos):
    i, j = np.triu_indices(len(z), 1)
    med = np.median(np.linalg.norm(pos[:, i] - pos[:, j], axis=-1), axis=0)
    bonded = med < MEDIAN_BOND_CUTOFF
    edges = np.stack((i[bonded], j[bonded]), axis=-1)
    neighbors = [[] for _ in z]
    for a, b in edges:
        neighbors[a].append(b)
        neighbors[b].append(a)
    angles = np.asarray([(i, j, k) for j, nn in enumerate(neighbors) for i, k in combinations(nn, 2)])
    bond_types = ["–".join(sorted([SPECIES[z[i]], SPECIES[z[j]]])) for i, j in edges]
    angle_types = []
    for i, j, k in angles:
        lo, hi = sorted([SPECIES[z[i]], SPECIES[z[k]]])
        angle_types.append(f"{lo}–{SPECIES[z[j]]}–{hi}")
    return {"stretch": (edges, np.array(bond_types)), "bend": (angles, np.array(angle_types))}, {
        "largest_bond_median_A": float(med[bonded].max()), "smallest_nonbond_median_A": float(med[~bonded].min()),
    }


def coordinate_values(pos, atoms):
    if atoms.shape[1] == 2:
        i, j = atoms.T
        return np.linalg.norm(pos[:, i] - pos[:, j], axis=-1)
    i, j, k = atoms.T
    a, b = pos[:, i] - pos[:, j], pos[:, k] - pos[:, j]
    return np.arctan2(np.linalg.norm(np.cross(a, b), axis=-1), (a * b).sum(-1))


def unit_directions(pos, atoms):
    count = len(atoms)
    g = np.zeros((len(pos), count, pos.shape[1], 3))
    rows = np.arange(count)
    if atoms.shape[1] == 2:
        i, j = atoms.T
        rij = pos[:, i] - pos[:, j]
        gi = rij / np.linalg.norm(rij, axis=-1, keepdims=True)
        g[:, rows, i], g[:, rows, j] = gi, -gi
    else:
        i, j, k = atoms.T
        ri, rk = pos[:, i] - pos[:, j], pos[:, k] - pos[:, j]
        li, lk = np.linalg.norm(ri, axis=-1, keepdims=True), np.linalg.norm(rk, axis=-1, keepdims=True)
        ui, uk = ri / li, rk / lk
        cos = (ui * uk).sum(-1, keepdims=True)
        sin = np.linalg.norm(np.cross(ui, uk), axis=-1, keepdims=True)
        gi, gk = (cos * ui - uk) / (li * sin), (cos * uk - ui) / (lk * sin)
        g[:, rows, i], g[:, rows, j], g[:, rows, k] = gi, -gi-gk, gk
    norm = np.sqrt((g * g).sum(axis=(-2,-1), keepdims=True))
    return g / norm, norm[..., 0, 0]


def verify_directions(pos, atoms, u, norm):
    # Each query's own unit gradient gives the positive directional derivative ||grad q||.
    h = 1e-5
    slopes = []
    for n, ids in enumerate(atoms):
        x, d = pos[:1], u[:1,n]
        slopes.append(float((coordinate_values(x+h*d, ids[None]) - coordinate_values(x-h*d, ids[None])).item()/(2*h)))
    fd_error = float(np.max(np.abs(np.asarray(slopes) - norm[0])))
    trans_error = float(np.abs(u.sum(axis=-2)).max())
    rot_error = float(np.abs(np.cross(pos[:, None, :, :] - pos.mean(axis=1)[:, None, None, :], u).sum(axis=-2)).max())
    assert fd_error < 1e-7 and trans_error < 1e-12 and rot_error < 1e-12
    return dict(first_frame_max_centered_fd_error=fd_error, max_net_translation=trans_error,
                max_net_rotation=rot_error)


def score(pred, ref):
    p, t = pred.ravel(), ref.ravel()
    tn, pn = np.linalg.norm(t), np.linalg.norm(p)
    return dict(MAE_eV_A=float(np.abs(p-t).mean()), RMSE_eV_A=float(np.sqrt(np.mean((p-t)**2))),
                zero_MAE_eV_A=float(np.abs(t).mean()), norm_ratio=float(pn/tn),
                cosine=float(p@t/(pn*tn)) if pn else None,
                sign_agreement=float(np.mean(np.sign(p)==np.sign(t))))


def projections(u, force):
    return np.einsum("fpac,fac->fp", u, force, optimize=True)


def analyze_family(data, atoms, classes):
    tr, va = data["train_idx"], data["val_idx"]
    ids = np.r_[tr, va]
    pos, ref_f = data["pos"][ids], data["force"][ids]
    u, norm = unit_directions(pos, atoms)
    ref = projections(u, ref_f)
    val_u = u[len(tr):].reshape(len(va), len(atoms), -1)
    val_ranks = np.linalg.matrix_rank(val_u, tol=1e-10)
    meta = dict(atoms_zero_based=atoms.tolist(), labels=classes.tolist(), probes=len(atoms),
                val_rank_min_max=[int(val_ranks.min()), int(val_ranks.max())],
                geometry_checks=verify_directions(pos, atoms, u, norm))
    groups = {"all": np.arange(len(atoms))}
    groups.update({c: np.flatnonzero(classes==c) for c in sorted(set(classes))})
    models = {}
    for name in ("field_shared", "field_distinct"):
        with np.load(RUN/name/"features.npz") as basis, np.load(RUN/"fits"/name/"predictions.npz") as fitted:
            for file in (basis, fitted):
                for key in ("frame_idx", "train_idx", "val_idx"):
                    np.testing.assert_array_equal(file[key], data[key])
            np.testing.assert_array_equal(basis["species"], [1,6,7,8])
            b = basis["force_basis"][ids].astype(np.float64)
            d = np.einsum("fpac,facw->fpw", u, b, optimize=True)
            p = {method: projections(u[len(tr):], fitted[f"{method}_force_eV_A"][va])
                 for method in ("original", "joint", "force_only")}
            np.testing.assert_allclose(d[len(tr):] @ basis["original_weights"].reshape(16),
                                       p["original"], rtol=1e-5, atol=1e-5)
        # Separate feature diagnostic fitted to projected training forces.
        # One vector of 16 weights is shared across all structures/probes in each family.
        train_design, val_design = d[:len(tr)].reshape(-1,d.shape[-1]), d[len(tr):]
        w, _, rank, singular = np.linalg.lstsq(train_design, ref[:len(tr)].ravel(), rcond=None)
        p["train_family_fit"] = val_design @ w
        subgroups = {}
        for label, idx in groups.items():
            subgroups[label] = dict(count_per_frame=len(idx),
                                    val={key:score(f[:,idx],ref[len(tr):,idx]) for key,f in p.items()},
                                    val_channel_derivative_rms=np.sqrt((val_design[:,idx]**2).mean(axis=(0,1))).tolist())
        models[name] = dict(val=subgroups, train_family_rank=int(rank),
                            train_family_fit_train=score(train_design@w,ref[:len(tr)].ravel()),
                            train_family_singular_values=singular.tolist(), train_family_weights=w.tolist())
    return dict(definition=meta, models=models)


def main():
    with np.load(DATA) as data:
        probes, gap = probes_from_train(data["z"], data["pos"][data["train_idx"]])
        report = dict(
            panel="ala3_256", units="eV/Angstrom for force along a unit Cartesian displacement",
            topology=f"Fixed pairs with median training distance < {MEDIAN_BOND_CUTOFF} Angstrom; all incident angles.",
            directional_force="F dot grad(q)/||grad(q)|| in unweighted Cartesian coordinates, q in Angstrom or radians. Positive force favors increasing q. Neighboring probe directions overlap.",
            val_scores="Projected original, joint and force_only readouts, plus one training-only fit per probe family to projected reference forces. Sign agreement and cosine are pooled across frames and probes.",
            directional_fit="Unregularized float64 linear least squares with NumPy default SVD rank tolerance; energy does not enter this diagnostic.",
            channel_order="Element-major H,C,N,O; four channels per element. RMS of directional channel derivatives per Angstrom.",
            validation_frame_ids=data["frame_idx"][data["val_idx"]].tolist(), median_distance_gap_A=gap,
            families={family:analyze_family(data, atoms, labels) for family,(atoms, labels) in probes.items()},
        )
    output = RUN / "geometry"
    output.mkdir(parents=True, exist_ok=True)
    tmp = output / "val_geometry.tmp"
    tmp.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    tmp.replace(output / "val_geometry.json")
    print(output / "val_geometry.json")


if __name__ == "__main__":
    main()
