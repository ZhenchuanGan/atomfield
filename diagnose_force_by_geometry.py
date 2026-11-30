"""Project paired test force errors onto local changes in molecular geometry."""
import hashlib
import numpy as np
from scipy.linalg import svd
from scipy.sparse.csgraph import connected_components
from scipy.spatial.distance import cdist
from scipy.stats import spearmanr
from scipy.spatial.transform import Rotation

from benchmark_large_training import save_json
from compare_mace import OUT as MACE
from summarize_md22_painn import run_paths
from summarize_quadratic_replication import DATA, ROOT, SEEDS


PANELS = ("buckyball_256", "rmd17_benzene_256", "rmd17_azobenzene_256")
OUT = ROOT / "results/freecg_comparison/force_geometry.json"
ANGLE_RANK_TOLERANCES = (0.01, 0.03, 0.10)


def orthogonal_columns(matrix, *remove, rank_tol=1.e-9):
    for basis in remove:
        matrix = matrix - basis @ (basis.T @ matrix)
    u, s, _ = svd(matrix, full_matrices=False)
    return u[:, s > max(rank_tol, rank_tol*s[0])]


def directions(pos, bonds, angles):
    """Cartesian derivatives of lengths and cosines of neighboring bond angles."""
    length_grad = np.zeros((3*len(pos), len(bonds)))
    bend_grad = np.zeros((3*len(pos), len(angles)))
    xyz = np.arange(3)
    i, j = bonds.T
    delta = pos[i] - pos[j]
    length = np.linalg.norm(delta, axis=1)
    bond_unit = delta / length[:, None]
    ids = np.arange(len(bonds))
    length_grad[3*i[:, None]+xyz, ids[:, None]] = bond_unit
    length_grad[3*j[:, None]+xyz, ids[:, None]] = -bond_unit
    i, j, k = angles.T
    first, second = pos[i]-pos[j], pos[k]-pos[j]
    first_norm, second_norm = np.linalg.norm(first, axis=1), np.linalg.norm(second, axis=1)
    a, b = first/first_norm[:, None], second/second_norm[:, None]
    cos = np.sum(a*b, axis=1)
    da = (b-cos[:, None]*a)/first_norm[:, None]
    db = (a-cos[:, None]*b)/second_norm[:, None]
    ids = np.arange(len(angles))
    for atoms, values in ((i, da), (j, -da-db), (k, db)):
        bend_grad[3*atoms[:, None]+xyz, ids[:, None]] = values
    return length_grad, bend_grad, length, np.rad2deg(np.arccos(np.clip(cos, -1., 1.)))


def rigid_modes(pos):
    centered = pos-pos.mean(axis=0)
    translation = np.tile(np.eye(3), (len(pos), 1))
    rotation = np.cross(np.eye(3)[None], centered[:, None]).transpose(0, 2, 1).reshape(-1, 3)
    return orthogonal_columns(np.column_stack((translation, rotation)))


def force_errors(panel, data, test, baseline, baseline_path):
    z, positions = data["z"], data["pos"]
    assert (data["frame_idx"][test] == np.sort(data["frame_idx"][test])).all()
    # This infers the covalent graph for decomposition. The model graph remains 3 Å.
    cutoff = np.where((z[:, None] == 1) | (z[None, :] == 1), 1.3, 1.75)
    distances = np.linalg.norm(positions[:, :, None]-positions[:, None, :], axis=-1)
    covalent = (distances < cutoff) & (distances > 0.)
    assert np.all(covalent == covalent[0])
    fragments, labels = connected_components(covalent[0], directed=False)
    result = dict(methods=["atomfield", baseline],
                  data_sha256=hashlib.sha256((DATA/f"{panel}.npz").read_bytes()).hexdigest(),
                  seeds=list(SEEDS), test_frame_ids=data["frame_idx"][test].tolist(), fragments=[])
    predictions = []
    for seed in SEEDS:
        field, _ = run_paths(panel, seed)
        pair = []
        for folder in (field, baseline_path / panel / f"seed{seed}"):
            with np.load(folder/"test_predictions.npz") as p:
                np.testing.assert_array_equal(p["frame_idx"], data["frame_idx"][test])
                pair.append(p["force_eV_A"].astype(np.float64))
        predictions.append(pair)
    pred = np.asarray(predictions).transpose(1, 0, 2, 3, 4)
    ref = data["force"][test]
    err = pred-ref
    frame_gain = np.abs(err[1]).mean((0, 2, 3))-np.abs(err[0]).mean((0, 2, 3))
    result["overall_mae"] = np.abs(err).mean((1, 2, 3, 4)).tolist()
    result["frames_with_lower_mae_field_by_seed"] = np.sum(
        np.abs(err[0]).mean((2, 3)) < np.abs(err[1]).mean((2, 3)), axis=1).tolist()
    for fragment in range(fragments):
        ids = np.flatnonzero(labels == fragment)
        r = positions[:, ids]
        graph = covalent[0][np.ix_(ids, ids)]
        bonds = np.argwhere(np.triu(graph, k=1))
        angles = np.array([(int(i), j, int(k)) for j, row in enumerate(graph)
                           for left, i in enumerate(np.flatnonzero(row))
                           for k in np.flatnonzero(row)[left+1:]])
        feats = [directions(p, bonds, angles) for p in r]
        train = data["train_idx"]
        lengths, bend = (np.stack([f[k] for f in feats]) for k in (2, 3))
        strain = {"bond_stretch_A": np.sqrt(np.mean((lengths-np.median(lengths[train], axis=0))**2, axis=1)),
                  "bond_angle_deg": np.sqrt(np.mean((bend-np.median(bend[train], axis=0))**2, axis=1))}
        fragment_error = err[:, :, :, ids]
        sums = np.empty((len(test), 2, len(SEEDS), 4))
        stable_angles = np.zeros((len(ANGLE_RANK_TOLERANCES), 2, len(SEEDS)))
        angle_ranks = np.empty((len(test), len(ANGLE_RANK_TOLERANCES)), dtype=int)
        contains_h = np.any(z[ids][angles] == 1, axis=1)
        angle_types = {"heavy_atoms": ~contains_h, "involves_hydrogen": contains_h}
        angle_type_errors = {key: np.zeros((2, len(SEEDS))) for key, mask in angle_types.items() if mask.any()}
        for t, row in enumerate(test):
            rigid = rigid_modes(r[row])
            stretch = orthogonal_columns(feats[row][0], rigid)
            angle = orthogonal_columns(feats[row][1], rigid, stretch)
            flat = fragment_error[:, :, t].reshape(2, len(SEEDS), -1)
            for m, basis in enumerate((rigid, stretch, angle)):
                sums[t, :, :, m] = ((flat@basis)**2).sum(axis=-1)
            sums[t, :, :, -1] = np.maximum(0., (flat**2).sum(axis=-1)-sums[t, :, :, :3].sum(axis=-1))
            for col, threshold in enumerate(ANGLE_RANK_TOLERANCES):
                stable = orthogonal_columns(feats[row][1], rigid, stretch, rank_tol=threshold)
                stable_angles[col] += ((flat @ stable)**2).sum(axis=-1) / len(test)
                angle_ranks[t, col] = stable.shape[1]
            for key in angle_type_errors:
                sub = orthogonal_columns(feats[row][1][:, angle_types[key]], rigid, stretch, rank_tol=.03)
                angle_type_errors[key] += ((flat @ sub)**2).sum(axis=-1) / len(test)
        np.testing.assert_allclose(sums.sum(), np.sum(fragment_error**2), rtol=1.e-10)
        elem_mae = {str(k): np.abs(fragment_error[:, :, :, z[ids] == k]).mean((1, 2, 3, 4)).tolist()
                    for k in np.unique(z[ids])}
        frag_gain = np.abs(fragment_error[1]).mean((0, 2, 3))-np.abs(fragment_error[0]).mean((0, 2, 3))
        result["fragments"].append(dict(atom_counts={str(k): int(sum(z[ids] == k)) for k in np.unique(z[ids])},
               force_mae=np.abs(fragment_error).mean((1, 2, 3, 4)).tolist(),
               element_force_mae=elem_mae,
               reference_net_force_norm_rms=float(np.sqrt(np.mean(np.sum(ref[:, ids].sum(1)**2, axis=-1)))),
               sum_squared_error_by_mode=sums.mean(0).mean(1).tolist(),
               mode_error_by_seed=sums.mean(0).tolist(),
               stable_angle_error_by_seed=stable_angles.tolist(),
               stable_angle_median_rank=np.median(angle_ranks,axis=0).tolist(),
               angle_type_projected_error_by_seed={key: val.tolist() for key, val in angle_type_errors.items()},
               geometry_spearman={key: float(spearmanr(values[test], frag_gain).statistic)
                                  for key, values in strain.items()},
               geometry_test_range={key: np.quantile(values[test], [.1,.5,.9]).tolist()
                                    for key, values in strain.items()}))
    if fragments == 2:
        host, guest = (positions[test][:, labels == f] for f in range(2))
        cross = np.array([cdist(h, g) for h,g in zip(host, guest)])
        contact_count = (cross < 3.).sum((1, 2))
        guest_pred_net = np.linalg.norm(pred[:, :, :, labels == 1].sum(3), axis=-1)
        host_centered = host-host.mean(axis=1, keepdims=True)
        guest_centered = guest-guest.mean(axis=1, keepdims=True)
        offset = np.linalg.norm(host.mean(1)-guest.mean(1),axis=1)
        # Align the host first, then measure how much the indexed guest has reoriented.
        align = np.array([Rotation.align_vectors(host_centered[0], h)[0].as_matrix() for h in host_centered])
        guest_aligned = guest_centered @ align.transpose(0,2,1)
        reorient = np.array([np.rad2deg(Rotation.align_vectors(guest_aligned[0], g)[0].magnitude())
                             for g in guest_aligned])
        result.update(contact_groups={}, spearman_frame_gain={k: float(spearmanr(v, frame_gain).statistic)
                      for k,v in dict(min_contact_distance=cross.min((1,2)), center_separation=offset,
                                      relative_guest_rotation=reorient).items()})
        for name, subset in (("disconnected", contact_count == 0), ("connected", contact_count > 0)):
            result["contact_groups"][name] = dict(n_frames=int(sum(subset)),
                force_mae=np.abs(err[:, :, subset]).mean((1, 2, 3, 4)).tolist(),
                force_mae_by_seed=np.abs(err[:, :, subset]).mean((2, 3, 4)).tolist(),
                guest_force_mae=np.abs(err[:, :, subset][:, :, :, labels==1]).mean((1, 2, 3, 4)).tolist(),
                max_predicted_guest_net_force=guest_pred_net[:, :, subset].max((1, 2)).tolist(),
                reference_guest_net_force_rms=float(np.sqrt(np.mean(np.sum(
                    ref[subset][:, labels==1].sum(1)**2, axis=-1)))))
    elif panel == "rmd17_benzene_256":
        carbon = positions[test][:, z==6]
        normal = np.linalg.svd(carbon-carbon.mean(1,keepdims=True), full_matrices=False)[2][:, -1]
        normal_err = np.einsum("msfni,fi->msfn", err, normal)
        value = np.mean(err**2,axis=(1,2,3,4))
        normal_mse = np.mean(normal_err**2, axis=(1,2,3))/3
        result["plane_rmse"] = dict(normal=np.sqrt(3*normal_mse).tolist(),
                                   in_plane=np.sqrt(1.5*(value-normal_mse)).tolist(),
                                   in_plane_mse_gain_share=float(np.diff(value-normal_mse)[0]/np.diff(value)[0]))
    return result


def main():
    results = {}
    for panel in PANELS:
        with np.load(DATA/f"{panel}.npz") as d:
            results[panel] = force_errors(panel, d, d["test_idx"], "mace", MACE)
    with np.load(DATA/"ala3_256.npz") as d:
        results["ala3_256"] = force_errors("ala3_256", d, d["test_idx"], "freecg", OUT.parent)
    save_json(OUT, dict(angle_rank_tolerances=list(ANGLE_RANK_TOLERANCES),
              mode_order=["fragment_rigid", "bond_stretch",
              "bond_angle_after_stretch", "remaining"], panels=results))
    print(OUT)


if __name__ == "__main__":
    main()
