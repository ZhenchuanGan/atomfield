"""Build matched H2O2 torsion curves at five O–O bond lengths."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import hashlib
import json
from pathlib import Path

import numpy as np

from make_torsion_scan import calculate, geometry, R_OO


def main(workers, output, verify_existing):
    lengths = np.array([1.45,1.46,R_OO,1.49,1.50])
    angles = np.unique(np.r_[np.arange(0,181,4),126,128,130,134,136,138,180])
    r,phi = np.meshgrid(lengths,angles,indexing="ij")
    original = Path("data/torsion_scan.npz")
    with np.load(original) as archived:
        picked = np.searchsorted(archived["angle_deg"],angles)
        np.testing.assert_array_equal(archived["angle_deg"][picked],angles)
        central = {key:archived[key][picked] for key in ("pos","tangent","energy","force")}
    if not verify_existing:
        output.parent.mkdir(parents=True, exist_ok=True)
        with ProcessPoolExecutor(max_workers=workers) as pool:
            off_center = pool.map(calculate,phi[r!=R_OO],r[r!=R_OO])
            rows = [tuple(central[key][j] for key in central) if length==R_OO else next(off_center)
                    for length in lengths for j in range(len(angles))]
        pos,tangent,energy,force = map(np.stack,zip(*rows))
        np.savez_compressed(output,length_A=r.ravel(),angle_deg=phi.ravel(),pos=pos,tangent=tangent,
                            energy=energy,force=force,z=[1,8,8,1])
    with np.load(output) as src:
        np.testing.assert_array_equal(src["length_A"],r.ravel())
        np.testing.assert_array_equal(src["angle_deg"],phi.ravel())
        for i,(length,angle) in enumerate(zip(r.ravel(),phi.ravel())):
            pos,tangent = geometry(angle,length)
            np.testing.assert_allclose(src["pos"][i],pos,atol=1e-12)
            np.testing.assert_allclose(src["tangent"][i],tangent,atol=1e-12)
        for key,values in central.items():
            np.testing.assert_array_equal(src[key][src["length_A"]==R_OO],values)
        assert np.isfinite(src["force"]).all() and np.isfinite(src["energy"]).all()
        # Four-degree central difference at 104°, outside the extra diagnostic angles.
        errors = []
        for length in lengths:
            mask = src["length_A"]==length
            by_angle = dict(zip(src["angle_deg"][mask],src["energy"][mask]))
            fd = -(by_angle[96]-8*by_angle[100]+8*by_angle[108]-by_angle[112])/(12*np.deg2rad(4.))
            i = np.flatnonzero(mask & (src["angle_deg"]==104))[0]
            errors.append(abs(fd-(src["force"][i]*src["tangent"][i]).sum()))
        assert max(errors) < 2.e-4
    digest = lambda path:hashlib.sha256(path.read_bytes()).hexdigest()
    metadata = dict(method="PySCF 2.10.0, RKS PBE0/6-31G*, same grid and force settings as torsion_scan",
                    length_A=lengths.tolist(),angles_deg=angles.tolist(),counts=int(r.size),
                    old_data_sha256=digest(original),data_sha256=digest(output),
                    torque_finite_difference_error_at_104deg_eV_rad=errors)
    output.with_suffix(".json").write_text(json.dumps(metadata,indent=2)+"\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers",type=int,default=6)
    parser.add_argument("--output",type=Path,default=Path("results/torsion_depth/surface.npz"))
    parser.add_argument("--verify-existing",action="store_true")
    args = parser.parse_args()
    main(args.workers,args.output,args.verify_existing)
