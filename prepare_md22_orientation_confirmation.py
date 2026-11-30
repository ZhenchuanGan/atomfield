"""Prepare the locked 256/32/64 MD22 orientation comparison from official trajectories."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from prepare_large_benchmark import EV_UNITS, select_rows, sha256


ROOT = Path(__file__).resolve().parent
MOLECULES = {
    "ala3": "Ac-Ala3-NHMe", "dha": "DHA", "stachyose": "stachyose",
    "atat": "AT-AT", "atat_cgcg": "AT-AT-CG-CG",
    "buckyball": "buckyball-catcher", "nanotube": "dw_nanotube",
}
WINDOWS = (("train", 256, .56, .64), ("val", 32, .76, .78), ("test", 64, .80, .84))
ALA3_WINDOWS = (*WINDOWS[:2], ("test", 64, .842, .848))
# Use the CODATA 2014 constants used for the eV convention of the archived ColabFit panels.
KCAL_MOL_TO_EV = 4184 / (6.022140857e23 * 1.6021766208e-19)


def compare_archive(path, z, pos, energy, force):
    info = json.loads(path.with_suffix(".json").read_text())
    if sha256(path) != info["subset_sha256"]:
        raise ValueError(f"Archived panel checksum mismatch: {path}")
    with np.load(path, allow_pickle=False) as old:
        ids = old["frame_idx"]
        if not np.array_equal(z, old["z"]):
            raise ValueError(f"Atom order mismatch: {path}")
        delta = {
            "position_A": float(np.max(np.abs(pos[ids] - old["pos"]))),
            "energy_eV": float(np.max(np.abs(energy[ids] * KCAL_MOL_TO_EV - old["energy"]))),
            "force_eV_A": float(np.max(np.abs(force[ids] * KCAL_MOL_TO_EV - old["force"]))),
        }
        split_ids = {k: ids[old[k + "_idx"]] for k, *_ in WINDOWS}
    # The archived mirror has rounded some Cartesian coordinates, energies and forces.
    for quantity, tolerance in (("position_A", 5.1e-5), ("energy_eV", 1e-6), ("force_eV_A", 2.3e-5)):
        if not np.isfinite(delta[quantity]) or delta[quantity] > tolerance:
            raise ValueError(f"{quantity} disagrees on archived frames in {path}: {delta[quantity]}")
    manifest = {k: info[k] for k in ("subset_sha256", "blocks", "frame_spans")}
    manifest["source_agreement_max_abs"] = delta
    return manifest, split_ids


def prepare(molecule, raw_dir, history_dir, out):
    raw_path = raw_dir / f"md22_{MOLECULES[molecule]}.npz"
    with np.load(raw_path, allow_pickle=False) as raw:
        if str(raw["r_unit"]) != "Ang" or str(raw["e_unit"]) != "kcal/mol":
            raise ValueError(f"Unexpected source units in {raw_path}")
        z, pos, force = raw["z"], raw["R"], raw["F"]
        energy = raw["E"].reshape(-1)
    n = len(energy)
    if pos.shape != (n, len(z), 3) or force.shape != pos.shape:
        raise ValueError(f"Geometry/label shape mismatch: {raw_path}")

    repeat = molecule == "ala3"
    windows = ALA3_WINDOWS if repeat else WINDOWS
    panel_names = [molecule, molecule + "_256"]
    if repeat:
        panel_names.append("ala3_temporal_256")
    panels, frame_ids = {}, {}
    for name in panel_names:
        panels[name], frame_ids[name] = compare_archive(history_dir / (name + ".npz"), z, pos, energy, force)
    historical = np.unique(np.concatenate([ids for p in frame_ids.values() for ids in p.values()]))

    split_frames, overlap, distances = {}, {}, {}
    for label, size, low, high in windows:
        reused = repeat and label in ("train", "val")
        if reused:
            chosen = frame_ids["ala3_temporal_256"][label]
        else:
            for name, panel in panels.items():
                for block in panel["blocks"]:
                    left, right = block["fraction_range"]
                    if max(left, low) < min(right, high):
                        raise ValueError(f"{label} window intersects {name}/{block['split']}")
            chosen, _ = select_rows(np.arange(n), [(label, size, low, high)], historical)
        if len(chosen) != size or chosen[0] < n * low or chosen[-1] >= n * high:
            raise ValueError(f"Frame count or window mismatch for {molecule}/{label}")
        split_frames[label] = chosen
        overlap[label] = int(np.intersect1d(chosen, historical).size)
        if overlap[label] != (size if reused else 0):
            raise ValueError(f"Unexpected historical frame overlap for {molecule}/{label}")
        distances[label] = int(np.abs(chosen[:, None] - historical).min())
    ids = np.concatenate(list(split_frames.values()))
    split = np.concatenate([np.repeat(k, len(v)) for k, v in split_frames.items()])
    if not np.all(np.diff(ids) > 0):
        raise ValueError(f"Expected distinct frames in chronological order: {molecule}")
    arrays = dict(z=z.astype(np.int64), pos=pos[ids], energy=energy[ids] * KCAL_MOL_TO_EV,
                  force=force[ids] * KCAL_MOL_TO_EV, split=split, source_row=ids, frame_idx=ids)
    arrays.update({label + "_idx": np.flatnonzero(split == label) for label in split_frames})
    if not all(np.isfinite(arrays[k]).all() for k in ("pos", "energy", "force")):
        raise ValueError(f"Nonfinite selected data for {molecule}")

    name = molecule + "_orientation_256"
    target = out / (name + ".npz")
    out.mkdir(parents=True, exist_ok=True)
    tmp = target.with_suffix(".tmp.npz")
    np.savez_compressed(tmp, **arrays)
    tmp.replace(target)
    manifest = dict(
        name=name, molecule=MOLECULES[molecule], atoms=len(z), source_rows=n,
        source_filename=raw_path.name, raw_sha256=sha256(raw_path), subset_sha256=sha256(target),
        primary_source="https://www.sgdml.org/#datasets", frame_id_source="Zero-based row of official MD22 NPZ",
        input_units=dict(pos="Angstrom", energy="kcal/mol", force="kcal/mol/Angstrom"),
        output_units=EV_UNITS, energy_force_multiplier=KCAL_MOL_TO_EV,
        confirmation_role="secondary_repeat" if repeat else "primary",
        reused_splits={"train": "ala3_temporal_256", "val": "ala3_temporal_256"} if repeat else {},
        sampling_note=("Reused training and validation IDs. Test lies in a previously unused, shorter interval."
                       if repeat else "All three intervals are new relative to the archived panels."),
        split_method="Sample the nearest available frame to each equal-duration bin midpoint in raw trajectory "
                     "time, breaking ties by earlier frame. Selection uses only time and prior frame IDs.",
        blocks=[dict(split=k, samples=count, fraction_range=[lo, hi]) for k, count, lo, hi in windows],
        frame_spans={k: v[[0, -1]].tolist() for k, v in split_frames.items()},
        split_frame_sha256={k: hashlib.sha256(v.astype("<i8").tobytes()).hexdigest()
                           for k, v in split_frames.items()},
        historical_panels=panels, unique_previously_selected_frames=len(historical),
        historical_frame_overlap=overlap, minimum_frame_distance_from_any_historical_example=distances,
    )
    mtmp = target.with_suffix(".tmp.json")
    mtmp.write_text(json.dumps(manifest, indent=2) + "\n")
    mtmp.replace(target.with_suffix(".json"))
    return manifest


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw-dir", type=Path, default=ROOT / "data/freecg_paper")
    parser.add_argument("--history-dir", type=Path, default=ROOT / "data/large_benchmark")
    parser.add_argument("--out", type=Path, default=ROOT / "data/large_benchmark")
    parser.add_argument("--molecules", nargs="+", choices=MOLECULES, default=list(MOLECULES))
    args = parser.parse_args()
    for molecule in args.molecules:
        result = prepare(molecule, args.raw_dir, args.history_dir, args.out)
        print(result["name"], result["confirmation_role"], result["frame_spans"], flush=True)
