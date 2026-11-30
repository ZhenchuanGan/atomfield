"""Fixed-shape ethane scans to evaluate angular barriers after deformation."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
import json

import numpy as np
import pyscf

from prepare_ethane_m3 import OUT, STAGES, SURFACE, Z, deformed_positions, energy_force, geometry, save_archive
from make_torsion_scan import BASIS, CONV_TOL, GRID_LEVEL, XC


SEED = 137107
LENGTHS = (1.510, 1.550)


def periodicity_limits(record):
    """MAE floor imposed by an exact 120-degree period on a 360-degree scan."""
    angles = record["angle_deg"]
    np.testing.assert_array_equal(angles, np.arange(0., 361., 15.))
    # Rows differ by one 120-degree turn; omit the exactly duplicated 360°.
    def lower_bound(values):
        triples = values[:-1].reshape(3, 8)
        center = np.median(triples, axis=0)
        squared = (triples - triples.mean(axis=0))**2
        return float(np.abs(triples-center).mean()), float(np.ptp(triples, axis=0).max()), float(np.sqrt(squared.mean()))
    floor_energy, max_energy, rms_energy = lower_bound((record["energy"]-record["energy"][0]) * 1000.)
    floor_torque, max_torque, rms_torque = lower_bound(record["torque"])
    return dict(energy_MAE_floor_meV=floor_energy, torque_MAE_floor_eV_rad=floor_torque,
                max_energy_range_meV=max_energy, max_torque_range_eV_rad=max_torque,
                nonperiodic_energy_rms_meV=rms_energy, nonperiodic_torque_rms_eV_rad=rms_torque,
                triples=8, unique_angles=24)


def build(workers):
    main = OUT / "data.npz"
    main_hash = sha256(main.read_bytes()).hexdigest()
    manifest = json.loads((OUT / "protocol.json").read_text())
    if manifest["data_sha256"] != main_hash:
        raise ValueError("Primary dataset hash mismatch")
    with np.load(main) as f:
        for stage in STAGES[1:]:
            assert not np.isin(np.array(LENGTHS), f["cc_A"][f["stage"] == stage]).any()
    with np.load(SURFACE) as f:
        ids = (f["length_A"] == 1.53)
        native = {k: f[k][ids] for k in ("angle_deg", "pos", "tangent", "energy", "force")}
    source = sha256(SURFACE.read_bytes()).hexdigest()
    if source != manifest["original_surface_sha256"]:
        raise ValueError("Rigid surface differs from primary dataset")
    rng = np.random.default_rng(SEED)
    ch = 1.09 + rng.uniform(-.06, .06, (2, 6))
    tilt = rng.uniform(-5., 5., (2, 6))
    az = rng.uniform(-5., 5., (2, 2, 3))
    az -= az.mean(axis=-1, keepdims=True)
    az = az.reshape(2, 6)
    records, descriptions = [], []
    zeros = np.zeros(6)
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for stage in STAGES:
            for j, length in enumerate([1.530] if stage == "rigid" else LENGTHS):
                ch_ = ch[j] if stage in ("ch", "angle") else np.full(6, 1.09)
                tilt_ = tilt[j] if stage == "angle" else zeros
                az_ = az[j] if stage == "angle" else zeros
                if stage == "rigid":
                    angle, pos, tan, e, f = (native[k] for k in ("angle_deg", "pos", "tangent", "energy", "force"))
                else:
                    end, step = (120, 4) if stage == "cc" else (360, 15)
                    angle = np.arange(0., end+.1, step)
                    pos = np.stack([deformed_positions(a, length, ch_, tilt_, az_) for a in angle])
                    if end == 360:
                        pos[-1] = pos[0]
                        new_e, new_f = map(np.stack, zip(*pool.map(energy_force, pos[:-1])))
                        e = np.r_[new_e, new_e[:1]]
                        f = np.concatenate((new_f, new_f[:1]))
                    else:
                        e, f = map(np.stack, zip(*pool.map(energy_force, pos)))
                    tan = np.zeros_like(pos)
                    tan[:, 5:, 1] = -pos[:, 5:, 2]
                    tan[:, 5:, 2] = pos[:, 5:, 1]
                tau = np.einsum("bij,bij->b", f, tan)
                if abs(e[0]-e[-1]) > 1.e-5 or not np.isfinite(tau).all():
                    raise ValueError(f"Invalid endpoint at {stage} curve {j}")
                key = f"{stage}_{j}"
                rec = dict(stage=np.full(len(e), stage), curve_id=np.full(len(e), key), pos=pos,
                           tangent=tan, torque=tau, force=f, energy=e, angle_deg=angle,
                           cc_A=np.full(len(e), length))
                records.append(rec)
                descriptions.append(dict(curve_id=key, cc_A=float(length), ch_A=ch_.tolist(),
                    polar_offsets_deg=tilt_.tolist(), azimuth_offsets_deg=az_.tolist(),
                    degrees=angle.tolist(), min_deg=float(angle[e.argmin()]), max_deg=float(angle[e.argmax()]),
                    grid_barrier_meV=float(1000*np.ptp(e)), endpoint_energy_gap_eV=float(e[-1]-e[0])))
                if stage in ("ch", "angle"):
                    descriptions[-1]["period120_lower_bound"] = periodicity_limits(rec)
                print(key, descriptions[-1]["grid_barrier_meV"], flush=True)
    combined = {k: np.concatenate([r[k] for r in records]) for k in records[0]}
    combined["z"] = Z
    dest = OUT / "barriers.npz"
    save_archive(dest, combined)
    protocol = dict(reference=f"PySCF {pyscf.__version__} RKS {XC}/{BASIS}", grid_level=GRID_LEVEL,
                    scf_tol_hartree=CONV_TOL, grid_response=True, new_shape_seed=SEED,
                    main_sha256=main_hash, original_surface_sha256=source,
                    canonical_curve_id="unique stage and curve labels; only pairs of deformed stages (0 or 1) share C-C length and C-H distortions",
                    primary_barrier="rigid E(0)-E(60) from 2 strictly held-out endpoints",
                    secondary_metric="max(E)-min(E) over the sampled angles of a single fixed internal shape, no interpolation. E in eV; F in eV/Angstrom; torque in eV/rad",
                    rigid_scope="Originally archived 1.53 Angstrom scan; includes primary-training angles. Its full-grid MAE is descriptive only.",
                    deformed_scope="Both C-C lengths are strictly unseen by every primary split, within its length range. Two deformations are paired between the ch and angle stages. No deformed curve is used for training, normalization, validation or cost/accuracy cutoffs.",
                    endpoints="0 and 120 degrees symmetry-equivalent only when both methyl groups individually have C3 symmetry. With asymmetric lengths or angles, the interval is 0..360 degrees and 360 is the exact duplicate of 0. For means over angular frames, omit the duplicate equivalent endpoint.",
                    period120_diagnostic="On the unique 0..345 grid, group angles modulo 120 degrees. An unrestricted function with a 120-degree period minimizes energy or torque MAE at each triple's median. Each averaged absolute residual is a model-independent lower bound under that invariance.",
                    curves=descriptions, reference_sha256=sha256(dest.read_bytes()).hexdigest())
    temp = OUT / "barriers_protocol.tmp.json"
    temp.write_text(json.dumps(protocol, indent=2, ensure_ascii=False)+"\n")
    temp.replace(OUT/"barriers_protocol.json")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=8)
    build(parser.parse_args().workers)
