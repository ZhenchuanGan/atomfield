"""Prospective, matched 24-label torsion sampling on deformed ethane.

This follow-up was designed after examining the initial angle-stage curves.
Both arms use identical templates and evaluation labels. coverage/design.json
is written before reference computation and must match for subsequent runs.
"""
import argparse
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
import json

import numpy as np
import pyscf

from prepare_ethane_m3 import CC_LENGTHS, OUT, Z, deformed_positions, energy_force, save_archive
from prepare_ethane_m3_barriers import periodicity_limits
from make_torsion_scan import BASIS, CONV_TOL, GRID_LEVEL, XC


DEST = OUT / "coverage"
SEED = 296011
ARMS = ("sector", "orbit")


def file_digest(path):
    return sha256(path.read_bytes()).hexdigest()


def locked_design():
    rng = np.random.default_rng(SEED)
    shapes = {}
    for split, count in (("train", 8), ("val", 8), ("test", 16), ("confirm", 4)):
        cc = [1.509, 1.522, 1.538, 1.551] if split == "confirm" else rng.permutation(np.tile(CC_LENGTHS, count//4))
        for j in range(count):
            ch = 1.09 + rng.uniform(-.06, .06, 6)
            pol = rng.uniform(-5., 5., 6)
            azi = rng.uniform(-5., 5., (2, 3))
            azi -= azi.mean(axis=-1, keepdims=True)
            shapes[f"{split}_{j}"] = dict(split=split, cc_A=float(cc[j]), ch_A=ch.tolist(),
                                           polar_offsets_deg=pol.tolist(), azimuth_offsets_deg=azi.ravel().tolist())
    arms = {}
    for arm in ARMS:
        assignments = []
        for j in range(8):
            phi = 2.+7.5*j
            tail = [(phi+20.)%60., (phi+40.)%60.] if arm == "sector" else [phi+120., phi+240.]
            assignments.extend((f"train_{j}", angle) for angle in [phi]+tail)
        assignments.extend((f"val_{j}", 22.75+45.*j) for j in range(8))
        assignments.extend((f"test_{j}", 11.375+22.5*j) for j in range(16))
        arms[arm] = assignments
        angles = {s: set(a for k,a in assignments if shapes[k]["split"]==s) for s in ("train","val","test")}
        assert not (angles["train"] & angles["val"] or angles["train"] & angles["test"] or angles["val"] & angles["test"])
    assert len(set(arms["sector"]) & set(arms["orbit"])) == 8+8+16
    scans = [(f"confirm_{j}", float(a)) for j in range(4) for a in range(0,361,15)]
    return dict(seed=SEED, shapes=shapes, arms=arms, scans=scans,
                split="Shapes are held out as independent templates. Both arms share exactly eight base training conformers, all eight validation and all sixteen test conformers. Four additional entirely new templates have full-circle quantum scans.",
                objective="Compare single-sector and full-orbit sampling with matched labels, at equal 24 points distributed across the same eight deformed internal shapes; angle-phase coverage per template also changes.",
                protocol="Post-hoc design following the initial angle experiment. This design is locked before the new SCF labels, and confirmation curves are excluded from any model or budget selection.",
                unit_convention="pos/ch/cc Angstrom; energy absolute eV; Cartesian force eV/Angstrom; right methyl tangent Angstrom/rad; torque -dE/dphi eV/rad")


def coord(shape, angle):
    return deformed_positions(angle, shape["cc_A"], *(np.array(shape[k]) for k in ("ch_A","polar_offsets_deg","azimuth_offsets_deg")))


def archive(rows, design, labels, lock_hash):
    ids, angles = zip(*rows)
    center = lambda k: k.split("_",1)[0]
    positions, ee, ff = zip(*(labels[(k, a%360.)] for k, a in rows))
    p = np.stack(positions)
    tangent = np.zeros_like(p)
    tangent[:, 5:, 1] = -p[:, 5:, 2]
    tangent[:, 5:, 2] = p[:, 5:, 1]
    force = np.stack(ff)
    arrays = dict(shape_id=np.array(ids), angle_deg=np.array(angles), split=np.array([center(k) for k in ids]),
                  train8=np.array([center(k) == "train" and j%3 == 0 for j,k in enumerate(ids)]),
                  stage=np.full(len(rows),"angle"), z=Z, pos=p, energy=np.array(ee), force=force,
                  tangent=tangent, torque=np.einsum("nij,nij->n",force,tangent),
                  design_sha256=np.array(lock_hash))
    for prop in ("cc_A","ch_A","polar_offsets_deg","azimuth_offsets_deg"):
        arrays[prop] = np.array([design["shapes"][k][prop] for k in ids])
    return arrays


def build(workers):
    DEST.mkdir(exist_ok=True, parents=True)
    plan = locked_design()
    lock = DEST / "design.json"
    contents = json.dumps(plan, indent=2, ensure_ascii=False, allow_nan=False)+"\n"
    if lock.is_file() and lock.read_text() != contents:
        raise ValueError("Locked shape/angle assignments differ")
    if not lock.is_file():
        tmp = lock.with_suffix(".tmp")
        tmp.write_text(contents)
        tmp.replace(lock)
    lock_hash = file_digest(lock)
    inputs = plan["arms"]
    labels = {}
    for filename in ("sector.npz","orbit.npz","new_barriers.npz"):
        if not (DEST/filename).is_file():
            continue
        with np.load(DEST/filename) as f:
            if f["design_sha256"].item() != lock_hash:
                raise ValueError(f"Stale labels in {filename}")
            for k,a,p,e,force in zip(f["shape_id"],f["angle_deg"],f["pos"],f["energy"],f["force"]):
                labels[(k, a%360.)] = p,e,force
    def fill(rows, pool):
        fresh = list(dict.fromkeys((k,a%360.) for k,a in rows if (k,a%360.) not in labels))
        pts = [coord(plan["shapes"][k],a) for k,a in fresh]
        for ident,p,(e,f) in zip(fresh,pts,pool.map(energy_force,pts)):
            if not (np.isfinite(e) and np.isfinite(f).all()):
                raise ValueError(f"Nonfinite reference for {ident}")
            labels[ident] = p,e,f
    with ProcessPoolExecutor(max_workers=workers) as pool:
        fill(inputs["sector"]+inputs["orbit"], pool)
        for arm in ARMS:
            save_archive(DEST / f"{arm}.npz", archive(inputs[arm], plan, labels, lock_hash))
        print("Training, validation, test sets ready: 64 unique quantum references",flush=True)
        fill(plan["scans"], pool)
        rec = archive(plan["scans"], plan, labels, lock_hash)
        rec["curve_id"] = rec["shape_id"]
        dest = DEST/"new_barriers.npz"
        save_archive(dest, rec)
        # One independent directional check of a deformed geometry for this new sample.
        p = rec["pos"][5]; rng = np.random.default_rng(SEED)
        delta = rng.normal(size=p.shape); delta /= np.linalg.norm(delta)
        h = 1.e-4
        e1,e2 = [x[0] for x in pool.map(energy_force,[p+h*delta,p-h*delta])]
        err = float(abs((e2-e1)/(2*h)-(delta*rec["force"][5]).sum()))
        if err > 1.e-4:
            raise ValueError(f"Reference directional derivative disagreement: {err}")
    curves = []
    for k in np.unique(rec["curve_id"]):
        ids = rec["curve_id"]==k
        r = {col:rec[col][ids] for col in ("angle_deg","energy","torque")}
        curves.append(dict(curve_id=k, cc_A=float(rec["cc_A"][ids][0]),
                           grid_barrier_meV=float(1.e3*np.ptp(r["energy"])),
                           min_deg=float(r["angle_deg"][np.argmin(r["energy"])]),
                           period120_lower_bound=periodicity_limits(r)))
    meta = dict(reference=f"PySCF {pyscf.__version__} RKS {XC}/{BASIS}", grid_level=GRID_LEVEL,
                grid_response=True, scf_tolerance_hartree=CONV_TOL, design_sha256=lock_hash,
                datasets_sha256={arm:file_digest(DEST/f"{arm}.npz") for arm in ARMS},
                reference_sha256=file_digest(dest), curves=curves, seed=SEED,
                directional_FD_error_eV_A=err, n_primary_unique=64, n_scan_unique=96,
                force_units="eV/Angstrom", torque_units="eV/rad",
                independent_curves="Each has 24 distinct phases 0..345 in steps of 15 degrees plus a duplicate endpoint at 360 degrees. For averages and 120-degree orbit residuals omit the duplicate endpoint.")
    tmp = DEST/"new_barriers_protocol.tmp.json"
    tmp.write_text(json.dumps(meta, indent=2, allow_nan=False)+"\n");tmp.replace(DEST/"new_barriers_protocol.json")
    print("Four confirmation scans ready",[(c["curve_id"],c["grid_barrier_meV"]) for c in curves],flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=8)
    build(parser.parse_args().workers)
