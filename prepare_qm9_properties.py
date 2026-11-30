"""Pack all 15 molecular properties from the original QM9 XYZ release."""
import argparse
import hashlib
import tarfile
from pathlib import Path

import numpy as np

from benchmark_large_training import save_json
from prepare_qm9 import NUMBERS


QM9 = Path("data/qm9_properties.npz")
SPECIES = np.array(sorted(NUMBERS.values()))
KEYS = ("A", "B", "C", "mu", "alpha", "HOMO", "LUMO", "gap", "r2", "ZPVE", "U0", "U", "H", "G", "Cv")
UNITS = ("GHz", "GHz", "GHz", "D", "a0^3", "eV", "eV", "eV", "a0^2", "eV", "eV", "eV", "eV", "eV", "cal/(mol K)")
THERMO = slice(10,14)
HARTREE_TO_EV = 27.211386245988
CONVERSION = np.array([HARTREE_TO_EV if u=="eV" else 1. for u in UNITS])
FILES = {
    "dsgdb9nsd.xyz.tar.bz2": "ad1ebd51ee7f5b3a6e32e974e5d54012",
    "uncharacterized.txt": "a361887bacb427b8a0ce7903d92a53b4",
    "atomref.txt": "2d30b2df8329d8fd805c0a4d158a0a0f",
}


def atomic_reference(path):
    refs = {}
    for line in path.read_text().splitlines():
        tokens = line.split()
        if tokens and tokens[0] in NUMBERS:
            refs[NUMBERS[tokens[0]]] = np.array(tokens[2:6],dtype=np.float64)*HARTREE_TO_EV
    return np.stack([refs[z] for z in SPECIES])


def prepare(raw, output):
    for name, digest in FILES.items():
        with (raw/name).open("rb") as source:
            actual = hashlib.md5()
            for chunk in iter(lambda:source.read(1024*1024),b""):
                actual.update(chunk)
        if actual.hexdigest() != digest:
            raise ValueError(f"QM9 release checksum mismatch for {name}")
    excluded = {int(row[0]) for line in (raw/"uncharacterized.txt").read_text().splitlines()
                if (row := line.split()) and row[0].isdigit()}
    assert len(excluded) == 3054
    n_all, max_atoms = 133885, 29
    labels = np.empty((n_all,len(KEYS)),dtype=np.float64)
    zz = np.zeros((n_all,max_atoms),dtype=np.uint8)
    xyz = np.zeros((n_all,max_atoms,3),dtype=np.float32)
    seen = np.zeros(n_all,dtype=bool)
    with tarfile.open(raw/"dsgdb9nsd.xyz.tar.bz2",mode="r|bz2") as archive:
        for member in archive:
            if not member.isfile():
                continue
            lines = archive.extractfile(member).read().decode().splitlines()
            size = int(lines[0])
            tag, name, *props = lines[1].split()
            i = int(name)-1
            assert tag == "gdb" and 0 <= i < n_all and not seen[i] and 1 <= size <= max_atoms
            seen[i] = True
            labels[i] = np.array(props,dtype=np.float64)*CONVERSION
            for j,row in enumerate(lines[2:2+size]):
                sym,*coord,_ = row.split()
                zz[i,j] = NUMBERS[sym]
                xyz[i,j] = [float(v.replace("*^","e")) for v in coord]
    assert seen.all() and np.isfinite(labels).all() and np.isfinite(xyz).all()
    ids = np.setdiff1d(np.arange(1,n_all+1),np.array(sorted(excluded)))
    output.parent.mkdir(parents=True,exist_ok=True)
    np.savez_compressed(output,qm9_id=ids,z=zz[ids-1],pos=xyz[ids-1],y=labels[ids-1],
                        ref_eV=atomic_reference(raw/"atomref.txt"))
    save_json(output.with_suffix(".json"),dict(source="https://doi.org/10.6084/m9.figshare.978904",
              n_molecules=len(ids),labels=dict(zip(KEYS,UNITS)),raw_checksums_md5=FILES,
              atomization_convention="E_molecule minus the sum of isolated-atom reference energies."))
    print(f"Packed {len(ids)} valid QM9 molecules with {len(KEYS)} original properties.",flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("raw",type=Path)
    parser.add_argument("--output",type=Path,default=QM9)
    args = parser.parse_args()
    prepare(args.raw,args.output)
