"""Pack the Materials Cloud v3 QM7b coordinates and molecular LR-CCSD polarizabilities."""
import argparse
import hashlib
import io
import json
from pathlib import Path
import re
from urllib.request import urlopen

import numpy as np


RECORD = "https://archive.materialscloud.org/records/rmp9p-1k216"
SOURCE = RECORD + "/files/qm7b_coords.xyz"
EXPECTED_MD5 = "a0d313a486513690bb172da819a3f622"
ELEMENTS = {"H": 1, "C": 6, "N": 7, "O": 8, "S": 16, "Cl": 17}
ROOT = Path(__file__).resolve().parent


def prepare(raw, output):
    if hashlib.md5(raw).hexdigest() != EXPECTED_MD5:
        raise ValueError("Geometry file differs from the published Materials Cloud v3 checksum")
    atom_types, positions, tensors = [], [], []
    stream = io.StringIO(raw.decode("ascii"))
    for size in stream:
        n = int(size)
        header = next(stream)
        xx, yy, zz, xy, xz, yz = map(float, re.search(r'\bccsd_pol="([^"]+)"', header)[1].split())
        tensors.append([[xx, xy, xz], [xy, yy, yz], [xz, yz, zz]])
        rows = [next(stream).split() for _ in range(n)]
        atom_types.append([ELEMENTS[row[0]] for row in rows])
        positions.append(np.array([row[1:] for row in rows], dtype=np.float64))
    count = len(tensors)
    if count != 7211:
        raise ValueError(f"Expected 7,211 QM7b structures, got {count}")
    ids = np.arange(1, count + 1)
    z = np.zeros((count, max(map(len, atom_types))), dtype=np.int64)
    pos = np.zeros((*z.shape, 3))
    for i, (types, coordinates) in enumerate(zip(atom_types, positions)):
        z[i, :len(types)] = types
        pos[i, :len(types)] = coordinates
    alpha = np.asarray(tensors)
    if not np.isfinite(alpha).all() or not np.isfinite(pos).all():
        raise ValueError("Found non-finite coordinates or labels")
    iso = alpha.trace(axis1=1, axis2=2) / 3
    anis = np.sqrt(1.5) * np.linalg.norm(alpha - iso[:, None, None]*np.eye(3), axis=(1, 2))
    # Independent molecular-unit check against the authors' Scientific Data Table 3.
    stats = {name: [float(fn(v)) for fn in (np.mean, np.std, np.min, np.max)]
             for name, v in (("isotropic", iso), ("anisotropy_magnitude", anis))}
    np.testing.assert_allclose(stats["isotropic"], [74.07, 8.47, 16.80, 106.50], atol=.0051, rtol=0)
    np.testing.assert_allclose(stats["anisotropy_magnitude"], [29.09, 16.18, .000216, 147.49], atol=.0051, rtol=0)
    # Methane in row 1 independently checks the coordinate unit (Angstrom).
    np.testing.assert_array_equal(z[0, :5], [6, 1, 1, 1, 1])
    np.testing.assert_allclose(np.linalg.norm(pos[0, 1:5]-pos[0, 0], axis=1), 1.0963, atol=.001)
    output.parent.mkdir(exist_ok=True, parents=True)
    np.savez_compressed(output, z=z, pos=pos, alpha=alpha, id=ids)
    metadata = dict(source=SOURCE, record=RECORD, doi="10.24435/materialscloud:2019.0002/v3",
                    readme=RECORD+"/files/README.txt", article="https://doi.org/10.1038/s41597-019-0157-8",
                    published_md5=EXPECTED_MD5, source_sha256=hashlib.sha256(raw).hexdigest(),
                    output_sha256=hashlib.sha256(output.read_bytes()).hexdigest(), molecules=count,
                    id="One-based XYZ record number in the authors' farthest-point order.",
                    coordinate_units="angstrom; Cartesian atom coordinates as supplied; padding has z=0",
                    target="molecular static dipole polarizability, LR-CCSD/d-aug-cc-pVDZ",
                    target_units="a0^3", source_tensor_order=["xx","yy","zz","xy","xz","yz"],
                    axes="Geometry and tensor from the same XYZ record and Cartesian frame.",
                    statistic_order=["mean","population_standard_deviation","min","max"], label_statistics=stats)
    output.with_suffix(".json").write_text(json.dumps(metadata, indent=2)+"\n")
    return metadata


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--xyz", type=Path, help="Local copy of the author's qm7b_coords.xyz")
    parser.add_argument("--output", type=Path, default=ROOT/"data/qm7b_polarizability.npz")
    args = parser.parse_args()
    if args.xyz is None:
        with urlopen(SOURCE, timeout=60) as response:
            raw = response.read()
    else:
        raw = args.xyz.read_bytes()
    print(json.dumps(prepare(raw, args.output), indent=2))
