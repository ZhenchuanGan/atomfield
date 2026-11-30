"""Build a 32/8/16 pilot or 256/32/64 extension from a molecular dynamics trajectory.

Use an official rMD17 NPZ or the ColabFit MD22 co_0.parquet file
(pyarrow required). Download URLs, units, hashes and frame spans are written
beside each generated NPZ. For example:
    python prepare_large_benchmark.py ala3 /tmp/af-ala3.parquet
"""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np


# Thermochemical kilocalorie in J, Avogadro constant, and elementary charge.
EV_PER_KCAL_MOL = 4184 / (6.02214076e23 * 1.602176634e-19)
BLOCKS = [("train", 32, 0.00, 0.55), ("val", 8, 0.65, 0.75), ("test", 16, 0.85, 1.00)]
EXTENDED_BLOCKS = [("train", 256, 0.00, 0.55), ("val", 32, 0.65, 0.75), ("test", 64, 0.85, 1.00)]
COLABFIT = {
    "ala3": "MD22_Ac_Ala3_NHMe",
    "dha": "MD22_DHA",
    "stachyose": "MD22_stachyose",
    "atat": "MD22_AT_AT",
    "atat_cgcg": "MD22_AT_AT_CG_CG",
    "buckyball": "MD22_buckyball_catcher",
    "nanotube": "MD22_double_walled_nanotube",
}
RMD17_FILES = {
    "rmd17_aspirin": 62265757,
    "rmd17_azobenzene": 62265754,
    "rmd17_benzene": 62265739,
    "rmd17_ethanol": 62265733,
    "rmd17_malonaldehyde": 62265736,
    "rmd17_naphthalene": 62265751,
    "rmd17_paracetamol": 62265760,
    "rmd17_salicylic": 62265748,
    "rmd17_toluene": 62265742,
    "rmd17_uracil": 62265745,
}
EV_UNITS = {"pos": "Angstrom", "energy": "eV/molecule", "force": "eV/Angstrom"}


def sha256(path):
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(2**20), b""):
            h.update(chunk)
    return h.hexdigest()


def select_rows(frame_ids, blocks=BLOCKS, excluded=()):
    ordered = np.argsort(frame_ids)
    n = len(ordered)
    if n != len(np.unique(frame_ids)):
        raise ValueError("Trajectory frame IDs must be unique")
    labels, rows = [], []
    for label, count, lo, hi in blocks:
        left, right = int(n * lo), int(n * hi)
        midpoint = left + (np.arange(count) + 0.5) * (right - left) / count
        selected = ordered[midpoint.astype(int)]
        if len(excluded):
            first, stop = int(frame_ids.min()), int(frame_ids.max()) + 1
            bin_edges = first + np.linspace(lo, hi, count + 1) * (stop-first)
            selected = []
            for a,b in zip(bin_edges[:-1],bin_edges[1:]):
                candidates = ordered[(frame_ids[ordered]>=a) & (frame_ids[ordered]<b) &
                                     ~np.isin(frame_ids[ordered], excluded)]
                if not len(candidates):
                    raise ValueError("No available frame in a predeclared time bin")
                selected.append(candidates[np.argmin(np.abs(frame_ids[candidates]-(a+b)/2))])
        rows.extend(selected)
        labels.extend([label] * count)
    return np.array(rows), np.array(labels)


def read_rmd17(raw, name="rmd17_aspirin", blocks=BLOCKS, excluded=()):
    with np.load(raw, allow_pickle=False) as data:
        frame_ids = data["old_indices"].astype(np.int64)
        rows, split = select_rows(frame_ids, blocks, excluded)
        z = data["nuclear_charges"].astype(np.int64)
        pos = data["coords"][rows].astype(np.float64)
        energy = data["energies"][rows].astype(np.float64).reshape(-1) * EV_PER_KCAL_MOL
        force = data["forces"][rows].astype(np.float64) * EV_PER_KCAL_MOL
    provenance = dict(primary_source=f"https://ndownloader.figshare.com/files/{RMD17_FILES[name]}",
                      source_units_reference="https://doi.org/10.6084/m9.figshare.12672038.v4",
                      method="Revised MD17 PBE/def2-SVP",
                      input_units={"pos":"Angstrom","energy":"kcal/mol","force":"kcal/mol/Angstrom"},
                      kcal_per_mol_to_eV=EV_PER_KCAL_MOL,
                      frame_id_source="old_indices column, original MD17 frame IDs",
                      source_frame_min=int(frame_ids.min()), source_frame_max=int(frame_ids.max()),
                      absent_frame_ids_within_source_span=int(np.ptp(frame_ids) + 1 - len(frame_ids)))
    return z, pos, energy, force, frame_ids, rows, split, provenance


def read_md22(raw, name, blocks=BLOCKS, excluded=()):
    import pyarrow.parquet as pq
    dataset = COLABFIT[name]
    table = pq.read_table(raw, columns=["names","atomic_numbers","positions","energy","atomic_forces"])
    names = table["names"].to_pylist()
    if any(len(value) != 1 for value in names):
        raise ValueError("A unique original MD22 frame name is required")
    frame_ids = np.array([int(value[0].rsplit("_", 1)[1]) for value in names])
    rows, split = select_rows(frame_ids, blocks, excluded)
    batch = table.take(rows)
    atom_types = batch["atomic_numbers"].to_pylist()
    z = np.array(atom_types[0], dtype=np.int64)
    if any(not np.array_equal(z, values) for values in atom_types):
        raise ValueError("Composition or atom ordering differs between sampled frames")
    pos = np.array(batch["positions"].to_pylist(), dtype=np.float64)
    energy = np.array(batch["energy"].to_pylist(), dtype=np.float64)
    force = np.array(batch["atomic_forces"].to_pylist(), dtype=np.float64)
    provenance = dict(primary_source=f"https://huggingface.co/datasets/colabfit/{dataset}/resolve/main/co/co_0.parquet",
                      mirror_repository=f"https://huggingface.co/datasets/colabfit/{dataset}",
                      original_dataset="https://www.sgdml.org/",
                      primary_paper="https://doi.org/10.1126/sciadv.adf0873",
                      source_units_reference="https://materials.colabfit.org/docs/units",
                      method="MD22 PBE+MBD; ColabFit curated MD22 data",
                      input_units=EV_UNITS, energy_force_multiplier=1.,
                      frame_id_source="numeric suffix of original MD22 frame name in ColabFit names column",
                      source_frame_min=int(frame_ids.min()),source_frame_max=int(frame_ids.max()),
                      absent_frame_ids_within_source_span=int(np.ptp(frame_ids) + 1 - len(frame_ids)))
    return z, pos, energy, force, frame_ids, rows, split, provenance


def prepare(name, raw, out):
    blocks, excluded, parent_sha = BLOCKS, (), None
    source_name = name.removesuffix("_256")
    if name != source_name:
        previous = out / f"{source_name}.npz"
        with np.load(previous, allow_pickle=False) as smoke:
            excluded = smoke["frame_idx"]
        if len(excluded) != 56:
            raise ValueError("Expected 56 original pilot frames")
        blocks, parent_sha = EXTENDED_BLOCKS, sha256(previous)
    if source_name == "aspirin" or source_name in RMD17_FILES:
        bundle = read_rmd17(raw, "rmd17_aspirin" if source_name == "aspirin" else source_name, blocks, excluded)
    else:
        bundle = read_md22(raw, source_name, blocks, excluded)
    z, pos, energy, force, frame_ids, rows, split, provenance = bundle
    if pos.shape != force.shape or pos.shape != (len(rows), len(z), 3) or energy.shape != (len(rows),):
        raise ValueError("Unexpected geometry, energy or force shape")
    if not all(np.isfinite(x).all() for x in (pos, energy, force)):
        raise ValueError("Nonfinite input value")
    if not (np.diff(frame_ids[rows]) > 0).all():
        raise ValueError("Selected frames are out of trajectory order")
    out.mkdir(parents=True, exist_ok=True)
    target = out / f"{name}.npz"
    arrays = dict(z=z, pos=pos, energy=energy, force=force, split=split, source_row=rows, frame_idx=frame_ids[rows])
    arrays.update({f"{label}_idx": np.flatnonzero(split == label) for label, *_ in blocks})
    temp = target.with_suffix(".tmp.npz")
    np.savez_compressed(temp, **arrays)
    temp.replace(target)
    metadata = dict(name=name, atoms=len(z), source_rows=len(frame_ids), source_filename=raw.name,
                    raw_sha256=sha256(raw), subset_sha256=sha256(target), output_units=EV_UNITS,
                    layout=f"pos/force [{len(rows)},atoms,3]", **provenance,
                    split_method="Sort by original MD trajectory frame ID. Within each fractional block, "
                                 "select the midpoint available frame by rank from each equally sized bin. "
                                 "Geometry and label values do not participate in selection.",
                    blocks=[dict(split=k, samples=c, fraction_range=[lo,hi]) for k,c,lo,hi in blocks],
                    frame_spans={k:frame_ids[rows][split == k][[0,-1]].tolist() for k, *_ in blocks})
    if parent_sha is not None:
        if np.intersect1d(frame_ids[rows], excluded).size:
            raise ValueError("The extended pilot contains a previously used geometry")
        metadata.update(excluded_subset_sha256=parent_sha, excluded_frame_ids=excluded.tolist(),
                        split_method="Keep the same fractional train/validation/test blocks in native "
                                     "trajectory time, exclude all 56 earlier pilot frame IDs, and take "
                                     "the valid original frame nearest the midpoint of each equal-duration bin. "
                                     "An exact tie uses the earlier frame. No labels involved.")
    target.with_suffix(".json").write_text(json.dumps(metadata, indent=2) + "\n")
    return metadata


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    series = [*COLABFIT, *RMD17_FILES]
    parser.add_argument("name", choices=["aspirin", *series, *(f"{name}_256" for name in series)])
    parser.add_argument("raw", type=Path)
    parser.add_argument("--out", type=Path, default=Path("data/large_benchmark"))
    args = parser.parse_args()
    print(json.dumps(prepare(args.name, args.raw, args.out), indent=2))
