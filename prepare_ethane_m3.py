"""Matched ethane torsions with successively more internal degrees of freedom.

Run from the project's PySCF environment with OPENBLAS_NUM_THREADS=1 and
OMP_NUM_THREADS=1. Stage archives are written as soon as their labels are ready.
"""
import argparse
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
import json
from pathlib import Path

import numpy as np
import pyscf

from prepare_ethane_torsion import energy_force, geometry
from make_torsion_scan import BASIS, CONV_TOL, GRID_LEVEL, XC


ROOT = Path(__file__).resolve().parent
OUT = ROOT / "results/ethane_m3"
SURFACE = ROOT / "results/ethane_torsion/surface.npz"
STAGES = ("rigid", "cc", "ch", "angle")
Z = np.array([6, 1, 1, 1, 6, 1, 1, 1])
DRAWS_SEED = 66183
ROLES = np.array(["test", "train", "val", "train", "train", "test"])
CC_LENGTHS = np.array([1.505, 1.515, 1.545, 1.555])
H_IDS = np.array([1, 2, 3, 5, 6, 7])
C_IDS = np.array([0, 0, 0, 4, 4, 4])


def design():
    # Keep all 4-degree angles for exact geometry and label reuse. Drop 13
    # evenly spaced odd degrees to obtain 48 distinct irreducible angles.
    omitted = 2 * np.rint(np.linspace(0, 29, 13)).astype(int) + 1
    angles = np.setdiff1d(np.arange(61), omitted)
    roles = np.tile(ROLES, 8)
    small = np.tile(np.arange(6) == 3, 8)
    rng = np.random.default_rng(DRAWS_SEED)
    lengths = np.empty(48)
    for mask in (small, (roles == "train") & ~small, roles == "val", roles == "test"):
        lengths[mask] = rng.permutation(np.tile(CC_LENGTHS, mask.sum() // len(CC_LENGTHS)))
    new_ch = 1.09 + rng.uniform(-.06, .06, (48, 6))
    polar = rng.uniform(-5., 5., (48, 6))
    azimuth = rng.uniform(-5., 5., (48, 2, 3))
    azimuth -= azimuth.mean(axis=-1, keepdims=True)
    return angles, roles, small, lengths, new_ch, polar, azimuth.reshape(48, 6)


def deformed_positions(angle, cc, ch, polar, azimuth):
    """Deform in the local polar/azimuth coordinates before global torsion."""
    pos, _ = geometry(angle, cc)
    unit = (pos[H_IDS] - pos[C_IDS]) / 1.09
    theta = np.arccos(unit[:, 0]) + np.deg2rad(polar)
    psi = np.arctan2(unit[:, 2], unit[:, 1]) + np.deg2rad(azimuth)
    directions = np.stack([np.cos(theta), np.sin(theta)*np.cos(psi),
                           np.sin(theta)*np.sin(psi)], axis=1)
    pos[H_IDS] = pos[C_IDS] + ch[:, None]*directions
    return pos


def save_archive(path, data):
    tmp = path.with_suffix(".tmp.npz")
    np.savez_compressed(tmp, **data)
    tmp.replace(path)


def energy_only(pos):
    # Use the same analytic-gradient reference to retain the exact SCF settings.
    return energy_force(pos)[0]


def build(workers):
    OUT.mkdir(parents=True, exist_ok=True)
    with np.load(SURFACE) as f:
        coords = f["pos"]
        ee, ff = f["energy"], f["force"]
        existing = {(a, c): j for j, (a, c) in enumerate(zip(f["angle_deg"], f["length_A"]))}
    native_metadata = json.loads(SURFACE.with_suffix(".json").read_text())
    digest = sha256(SURFACE.read_bytes()).hexdigest()
    if digest != native_metadata["data_sha256"]:
        raise ValueError("Hash mismatch in the rigid reference surface")
    angles, roles, small, lengths, new_ch, polar, azimuth = design()
    design_hash = sha256(Path(__file__).read_bytes() + bytes.fromhex(digest)).hexdigest()
    provenance = dict(stages=STAGES, design_sha256=design_hash, original_surface_sha256=digest,
                      seed=DRAWS_SEED, reference=f"PySCF {pyscf.__version__} RKS {XC}/{BASIS}",
                      grid_level=GRID_LEVEL, grid_response=True, scf_tol_hartree=CONV_TOL,
                      atom_numbers=Z.tolist(), energy_units="absolute eV", force_units="eV/Angstrom",
                      tangent_units="Angstrom/rad", torque_units="eV/rad",
                      tangent="rotate positions 5..7 rigidly about C0->C4; sum_i Fi dot tangent_i",
                      nominal_phi="mean azimuth of right minus left methyl group about central axis, modulo symmetry for rigid methyls only",
                      angles_by_split={s: angles[roles == s].tolist() for s in ("train", "val", "test")},
                      eight_training_angles=angles[small].tolist(), test_barrier="rigid E(0)-E(60) from two test geometries",
                      deformation="Match CC per angle across cc/ch/angle. Match CH lengths per atom between ch/angle. All CH length offsets independent uniform ±0.06 Angstrom. All polar angle offsets uniform ±5 degrees. Six azimuth offsets uniform ±5 degrees then centered within each methyl (actual individual max exceeds 5 degrees).",
                      cc_values_A=CC_LENGTHS.tolist(), rigidity_bounds="rigid & cc CH=1.09 Angstrom with tetrahedral HCC and HCH angles",
                      topology="same seven covalent bonds for all stages", checks={})
    records = []
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for stage in STAGES:
            path = OUT / (stage + ".npz")
            if path.is_file():
                with np.load(path) as f:
                    arr = {k: f[k] for k in f.files}
                if arr["design_sha256"].item() != design_hash:
                    raise ValueError(f"Existing {path.name} was generated with a different protocol")
                records.append(arr)
                continue
            n = len(angles)
            cc = np.full(n, 1.53) if stage == "rigid" else lengths
            ch = new_ch if stage in ("ch", "angle") else np.full((n, 6), 1.09)
            tilt = polar if stage == "angle" else np.zeros((n, 6))
            azi = azimuth if stage == "angle" else np.zeros((n, 6))
            if stage in ("rigid", "cc"):
                pos = np.stack([geometry(a,c)[0] for a,c in zip(angles,cc)])
            else:
                pos = np.stack([deformed_positions(*row) for row in zip(angles,cc,ch,tilt,azi)])
            t = np.zeros_like(pos)
            t[:, 5:, 1] = -pos[:, 5:, 2]
            t[:, 5:, 2] = pos[:, 5:, 1]
            source = np.array(["pyscf_new"]*n, dtype="U16")
            energy = np.empty(n)
            force = np.empty_like(pos)
            fresh = []
            for i, (a, c) in enumerate(zip(angles, cc)):
                ix = existing.get((a, c))
                if ix is not None and np.array_equal(pos[i], coords[ix]):
                    energy[i], force[i] = ee[ix], ff[ix]
                    source[i] = "rigid_archive"
                else:
                    fresh.append(i)
            for i, (e, f) in zip(fresh, pool.map(energy_force, pos[fresh])):
                energy[i], force[i] = e, f
            arr = dict(stage=np.array([stage]*n), split=roles, train8=small, angle_deg=angles, z=Z,
                       pos=pos, tangent=t, energy=energy, force=force,
                       torque=np.einsum("bij,bij->b", force, t), cc_A=cc, ch_A=ch,
                       polar_offsets_deg=tilt, azimuth_offsets_deg=azi, label_source=source,
                       design_sha256=np.array(design_hash))
            if not (np.isfinite(force).all() and np.isfinite(energy).all()):
                raise ValueError(f"Nonfinite reference in {stage}")
            np.testing.assert_allclose(np.linalg.norm(pos[:, H_IDS]-pos[:, C_IDS], axis=-1), ch, atol=2.e-14, rtol=0)
            save_archive(path, arr)
            records.append(arr)
            print(f"{stage}: {n} geometries, {len(fresh)} new labels, {path.name}", flush=True)
        # Central energy differences for the full physical torsion of a deformed
        # methyl; independently check random Cartesian forces on the same frames.
        positions, checks = [], []
        rng = np.random.default_rng(21617)
        for rec in records:
            local = 20
            p = rec["pos"][local]
            phi_step = 2.e-4
            plus, minus = p.copy(), p.copy()
            for sample, step in ((plus, phi_step), (minus, -phi_step)):
                y, z = p[5:, 1], p[5:, 2]
                sample[5:, 1] = np.cos(step)*y - np.sin(step)*z
                sample[5:, 2] = np.sin(step)*y + np.cos(step)*z
            positions.extend([plus, minus])
            checks.append((rec["stage"][0], "torque_fd_error_eV_rad", rec["torque"][local], phi_step))
            delta = rng.normal(size=p.shape)
            delta /= np.linalg.norm(delta)
            step = 1.e-4
            positions.extend([p+step*delta, p-step*delta])
            checks.append((rec["stage"][0], "cartesian_fd_error_eV_A", (delta*rec["force"][local]).sum(), step))
        e_fd = list(pool.map(energy_only, positions))
    for j, (stage, key, expected, step) in enumerate(checks):
        err = abs((e_fd[2*j+1]-e_fd[2*j])/(2*step)-expected)
        if err > 1.e-4:
            raise ValueError(f"{stage} {key}={err}")
        provenance["checks"].setdefault(stage, {})[key] = float(err)
    combined = {k: np.concatenate([r[k] for r in records]) for k in records[0]
                if k not in ("z", "design_sha256")}
    combined.update(z=Z, design_sha256=np.array(design_hash))
    out = OUT / "data.npz"
    save_archive(out, combined)
    provenance["data_sha256"] = sha256(out.read_bytes()).hexdigest()
    provenance["stage_sha256"] = {s: sha256((OUT/(s+".npz")).read_bytes()).hexdigest() for s in STAGES}
    provenance["label_counts"] = {r["stage"][0]: {v: int((r["label_source"] == v).sum())
                                  for v in np.unique(r["label_source"])} for r in records}
    temp = OUT / "protocol.tmp.json"
    temp.write_text(json.dumps(provenance, indent=2, ensure_ascii=False)+"\n")
    temp.replace(OUT/"protocol.json")
    print("All checks passed", provenance["checks"], flush=True)


if __name__ == "__main__":
    arg = argparse.ArgumentParser(description=__doc__)
    arg.add_argument("--workers", type=int, default=8)
    build(arg.parse_args().workers)
