"""Select fresh Ala3 training, validation and test panels in previously unused MD time windows."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from prepare_large_benchmark import EV_UNITS, read_md22, sha256


NAME = "ala3_temporal_256"
WINDOWS = (("train", 256, .56, .64), ("val", 32, .76, .78), ("test", 64, .80, .84))
PREVIOUS = ("ala3", "ala3_256")


def prepare(raw, out):
    raw_hash = sha256(raw)
    historical = {}
    previous_ids = []
    for name in PREVIOUS:
        old_path = out / (name + ".npz")
        info = json.loads(old_path.with_suffix(".json").read_text())
        if sha256(old_path) != info["subset_sha256"] or raw_hash != info["raw_sha256"]:
            raise ValueError(f"Source or previous subset checksum mismatch for {name}")
        historical[name] = {k: info[k] for k in ("subset_sha256", "frame_spans", "blocks")}
        for new, _, low, high in WINDOWS:
            for prior in info["blocks"]:
                prior_lo, prior_hi = prior["fraction_range"]
                if max(low, prior_lo) < min(high, prior_hi):
                    raise ValueError(f"New {new} interval overlaps historical {name}/{prior['split']}")
        with np.load(old_path, allow_pickle=False) as old:
            previous_ids.append(old["frame_idx"])
    previous = np.unique(np.concatenate(previous_ids))
    z, pos, energy, force, source_ids, rows, split, provenance = read_md22(raw, "ala3", WINDOWS, previous)
    ids = source_ids[rows]
    if np.intersect1d(ids, previous).size or not np.all(np.diff(ids)>0):
        raise ValueError("Selected frames must follow trajectory time and exclude every historical frame")
    if pos.shape != (352, 42, 3) or force.shape != pos.shape or energy.shape != (352,):
        raise ValueError("Unexpected selection shape")
    if not all(np.isfinite(value).all() for value in (pos, energy, force)):
        raise ValueError("Nonfinite coordinates or labels")

    arrays = dict(z=z, pos=pos, energy=energy, force=force, frame_idx=ids, source_row=rows, split=split)
    spans, digests, distances = {}, {}, {}
    for name, size, low, high in WINDOWS:
        ix = np.flatnonzero(split == name)
        selected = ids[ix]
        first, length = int(source_ids.min()), int(np.ptp(source_ids))+1
        if (len(selected) != size or selected[0] < first+low*length or selected[-1] >= first+high*length):
            raise ValueError(f"Selection outside the predeclared {name} interval")
        arrays[name + "_idx"] = ix
        spans[name] = selected[[0, -1]].tolist()
        for archived in historical.values():
            for start, end in archived["frame_spans"].values():
                if selected[0] <= end and start <= selected[-1]:
                    raise ValueError(f"New {name} interval overlaps previous sampled time span")
        digests[name] = hashlib.sha256(selected.astype("<i8").tobytes()).hexdigest()
        distances[name] = int(np.abs(selected[:, None] - previous).min())
    target = out / (NAME + ".npz")
    temp = target.with_suffix(".tmp.npz")
    np.savez_compressed(temp, **arrays)
    temp.replace(target)
    metadata = dict(name=NAME, atoms=len(z), source_rows=len(source_ids), source_filename=raw.name,
                    raw_sha256=raw_hash, subset_sha256=sha256(target), output_units=EV_UNITS,
                    layout="pos/force [352,42,3]", **provenance,
                    split_method="Divide each predeclared native-trajectory-time interval into equal-duration bins. "
                                 "Select the available unused frame closest to each bin midpoint, resolving ties "
                                 "by earlier time. Only frame identity and time determine selection.",
                    window_rationale="Use the two time gaps in the earlier Ala3 protocols. Retain a one-percentage-point "
                                     "guard at the margins of each gap. Reserve a two-percentage-point guard between "
                                     "validation and test. Test is a single later window on the same trajectory.",
                    blocks=[dict(split=k, samples=n, fraction_range=[a,b]) for k,n,a,b in WINDOWS],
                    frame_spans=spans, split_frame_sha256=digests, historical_panels=historical,
                    unique_previously_selected_frames=len(previous), historical_frame_overlap=0,
                    minimum_frame_distance_from_any_historical_example=distances,
                    unused_frames_between_selected_spans={"train_to_val":spans["val"][0]-spans["train"][1]-1,
                                                         "val_to_test":spans["test"][0]-spans["val"][1]-1})
    with target.with_suffix(".json").open("w") as handle:
        json.dump(metadata, handle, indent=2)
        handle.write("\n")
    return metadata


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("raw", type=Path)
    parser.add_argument("--out", type=Path, default=Path(__file__).resolve().parent/"data/large_benchmark")
    args = parser.parse_args()
    print(json.dumps(prepare(args.raw, args.out), indent=2))
