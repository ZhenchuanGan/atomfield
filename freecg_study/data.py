"""Data layout and official default split generator for the FreeCG comparison."""
import argparse
import csv
from io import TextIOWrapper
from pathlib import Path
import shutil
import subprocess
from zipfile import ZipFile

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data/freecg_paper"
OUT = ROOT / "results/freecg_paper"
RMD17 = ("aspirin", "azobenzene", "benzene", "ethanol", "malonaldehyde", "naphthalene",
         "paracetamol", "salicylic", "toluene", "uracil")
MD17 = ("aspirin", "ethanol", "malonaldehyde", "naphthalene", "salicylic", "toluene", "uracil")
MD22 = {"Ac-Ala3-NHMe": 6000, "DHA": 8000, "stachyose": 8000, "AT-AT": 3000,
        "AT-AT-CG-CG": 2000, "buckyball-catcher": 600, "dw_nanotube": 800}
QM9 = ("mu", "alpha", "homo", "lumo", "gap", "r2", "zpve", "u0", "u298", "h298", "g298", "cv")
TASKS = {"rMD17": RMD17, "MD22": tuple(MD22), "QM9": QM9, "MD17": MD17}
MODELS = ("atomfield", "freecg", "mace", "painn")


def splits(dataset, target, n):
    if dataset == "QM9":
        train, val = 110000, 10000
    elif dataset == "MD22":
        train = round(.95 * MD22[target])
        val = MD22[target] - train
    else:
        train, val = 950, 50
    if n <= train + val:
        raise ValueError("Expected the full trajectory, including the test population")
    return np.split(np.random.default_rng(1).permutation(n), [train, train + val])


def file_for(dataset, target):
    return DATA / ("qm9_pyg.npz" if dataset == "QM9" else f"{dataset.lower()}_{target}.npz")


def fetch(url, dest):
    if not dest.is_file():
        tmp = dest.with_suffix(dest.suffix + ".partial")
        subprocess.run(["curl", "-fLsS", "--retry", "4", "--max-time", "1800", "-o", str(tmp), url], check=True)
        tmp.replace(dest)


def prepare_qm9():
    dest = file_for("QM9", "mu")
    if dest.exists():
        return
    archive = DATA / "qm9.zip"
    fetch("https://deepchemdata.s3-us-west-1.amazonaws.com/datasets/molnet_publish/qm9.zip", archive)
    excluded = DATA / "uncharacterized.txt"
    fetch("https://ndownloader.figshare.com/files/3195404", excluded)
    skip = {int(x.split()[0]) for x in excluded.read_text().splitlines() if x.split() and x.split()[0].isdigit()}
    assert len(skip) == 3054
    with ZipFile(archive) as zf:
        table = csv.DictReader(TextIOWrapper(zf.open("gdb9.sdf.csv")))
        entries = [(int(r["mol_id"].split("_")[1]), [float(r[k]) for k in QM9]) for r in table]
        symbols = {"H": 1, "C": 6, "N": 7, "O": 8, "F": 9}
        ids, charges, xyz, labels = [], [], [], []
        with zf.open("gdb9.sdf") as sdf:
            for i, (mid, values) in enumerate(entries, start=1):
                assert mid == i and sdf.readline().strip() == f"gdb_{i}".encode()
                sdf.readline()
                sdf.readline()
                n = int(sdf.readline()[:3])
                atoms = [sdf.readline().split() for _ in range(n)]
                for line in sdf:
                    if line.startswith(b"$$$$"):
                        break
                if i in skip:
                    continue
                types = np.zeros(29, np.int64)
                coords = np.zeros((29, 3), np.float32)
                types[:n] = [symbols[x[3].decode()] for x in atoms]
                coords[:n] = [x[:3] for x in atoms]
                ids.append(i)
                charges.append(types)
                xyz.append(coords)
                labels.append(values)
    assert len(ids) == 130831
    # Match PyG conversion order (float32 input Hartrees, multiply in float32).
    y = np.array(labels, np.float32)
    y[:, [2,3,4,6,7,8,9,10]] *= np.float32(27.211386246)
    tmp = dest.with_suffix(".tmp.npz")
    np.savez(tmp, ids=ids, z=charges, pos=xyz, y=y)
    tmp.replace(dest)


def prepare():
    DATA.mkdir(parents=True, exist_ok=True)
    existing = {"DHA": "dha", "AT-AT": "atat", "AT-AT-CG-CG": "atat_cgcg", "buckyball-catcher": "buckyball"}
    for dataset, names in TASKS.items():
        for name in names:
            if dataset == "QM9":
                prepare_qm9()
                break
            dest = file_for(dataset, name)
            if not dest.exists():
                if dataset == "rMD17":
                    from prepare_large_benchmark import RMD17_FILES
                    cache = Path("/tmp/atomfield_rmd17_sources") / dest.name
                    url = f"https://ndownloader.figshare.com/files/{RMD17_FILES['rmd17_'+name]}"
                else:
                    cache = Path(f"/tmp/af-md22-original-{existing.get(name, '')}.npz") if dataset == "MD22" else None
                    url = f"https://www.quantum-machine.org/gdml/data/npz/{dest.name}"
                if cache and cache.is_file():
                    tmp = dest.with_suffix(".copying")
                    shutil.copyfile(cache, tmp)
                    tmp.replace(dest)
                else:
                    fetch(url, dest)
            with np.load(dest) as d:
                n = len(d["energies" if dataset == "rMD17" else "E"])
                print(dataset, name, n, [len(p) for p in splits(dataset, name, n)], flush=True)


if __name__ == "__main__":
    prepare()
