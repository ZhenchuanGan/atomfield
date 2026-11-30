"""Build a deterministic small-molecule split from the DeepChem QM9 SDF/CSV archive.

Sources: https://deepchemdata.s3-us-west-1.amazonaws.com/datasets/molnet_publish/qm9.zip
         https://ndownloader.figshare.com/files/3195404 (uncharacterized.txt)
All atoms including hydrogen are retained. This is a size-filtered pilot dataset.
"""
import argparse
import csv
import hashlib
import io
import json
from pathlib import Path
import zipfile

import numpy as np

NUMBERS = {"H": 1, "C": 6, "N": 7, "O": 8, "F": 9}
KCAL_MOL_TO_EV = 4184 / (1.602176634e-19 * 6.02214076e23)
MAX_ATOMS = 8


def eligible_records(archive, exclusions):
    excluded = {int(tokens[0]) for line in exclusions.read_text().splitlines()
                if (tokens := line.split()) and tokens[0].isdigit()}
    if len(excluded) != 3054:
        raise ValueError('Expected 3054 uncharacterized QM9 IDs')
    records = []
    with zipfile.ZipFile(archive) as source:
        labels = csv.DictReader(io.StringIO(source.read('gdb9.sdf.csv').decode()))
        energies = {row['mol_id']: float(row['u0_atom']) * KCAL_MOL_TO_EV for row in labels}
        with source.open('gdb9.sdf') as sdf:
            lines = []
            for line in sdf:
                if line.strip() != b'$$$$':
                    lines.append(line)
                    continue
                name = lines[0].decode().strip()
                mol_id = int(name.removeprefix('gdb_'))
                size = int(lines[3][:3])
                if size <= MAX_ATOMS and mol_id not in excluded:
                    atoms = [row.decode().split() for row in lines[4:4 + size]]
                    z = [NUMBERS[a[3]] for a in atoms]
                    pos = [[float(v) for v in a[:3]] for a in atoms]
                    records.append((mol_id, z, pos, energies[name]))
                lines.clear()
    return records


def pack(records):
    z = np.zeros((len(records), MAX_ATOMS), dtype=np.int64)
    pos = np.zeros((len(records), MAX_ATOMS, 3), dtype=np.float64)
    energy = np.zeros(len(records))
    ids = np.zeros(len(records), dtype=np.int64)
    for i, (mol_id, atoms, coords, label) in enumerate(records):
        ids[i], energy[i] = mol_id, label
        z[i, :len(atoms)] = atoms
        pos[i, :len(atoms)] = coords
    return dict(z=z, pos=pos, energy=energy, qm9_id=ids)


def prepare(archive, exclusions, output, seed):
    records = eligible_records(archive, exclusions)
    selected = np.random.default_rng(seed).permutation(len(records))[:96]
    if len(selected) != 96:
        raise ValueError('Fewer than 96 eligible molecules')
    arrays = pack([records[i] for i in selected])
    z = arrays['z']
    train, val, test = np.split(np.arange(96), [64, 80])
    if not set(np.unique(z)) <= set(np.unique(z[train])):
        raise ValueError('An evaluation element is absent from training')
    output.parent.mkdir(exist_ok=True, parents=True)
    np.savez_compressed(output, **arrays,
                        train_idx=train, val_idx=val, test_idx=test)
    metadata = {'seed': seed, 'eligible': len(records), 'max_atoms_including_H': MAX_ATOMS,
                'source': 'DeepChem QM9 gdb9.sdf and gdb9.sdf.csv',
                'archive_sha256': hashlib.sha256(archive.read_bytes()).hexdigest(),
                'exclusions_sha256': hashlib.sha256(exclusions.read_bytes()).hexdigest(),
                'target': 'signed u0_atom in eV', 'kcal_mol_to_eV': KCAL_MOL_TO_EV,
                'position_units': 'angstrom', 'source_id': 'one-based QM9 ID'}
    output.with_suffix('.json').write_text(json.dumps(metadata, indent=2) + '\n')
    print(f'{len(records)} eligible; wrote {output} with 64/16/16 molecules')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('archive', type=Path)
    parser.add_argument('exclusions', type=Path)
    parser.add_argument('--output', type=Path, default=Path('data/qm9_small.npz'))
    parser.add_argument('--seed', type=int, default=42)
    args = parser.parse_args()
    prepare(args.archive, args.exclusions, args.output, args.seed)
