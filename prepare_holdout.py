"""Extract every remaining eligible QM9 molecule, validating the original subset."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from prepare_qm9 import eligible_records, pack


def prepare(archive, exclusions, original, output):
    manifest = json.loads(original.with_suffix(".json").read_text())
    for source, key in ((archive, "archive_sha256"), (exclusions, "exclusions_sha256")):
        if hashlib.sha256(source.read_bytes()).hexdigest() != manifest[key]:
            raise ValueError(f"source hash mismatch: {source}")
    records = eligible_records(archive, exclusions)
    with np.load(original) as dataset:
        used = dataset["qm9_id"]
        by_id = {r[0]: r for r in records}
        if len(by_id) != len(records) or len(set(used)) != len(used):
            raise ValueError("duplicate molecule ID in source data")
        matched = pack([by_id[i] for i in used])
        for key, values in matched.items():
            np.testing.assert_array_equal(values, dataset[key])
    used_ids = set(used)
    fresh = pack([r for r in records if r[0] not in used_ids])
    if len(fresh["qm9_id"]) + len(used) != manifest["eligible"] or not len(fresh["qm9_id"]):
        raise ValueError("inconsistent eligible count")
    output.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(output, **fresh)
    print(f"Verified all {len(used)} existing QM9 records. Wrote {len(fresh['qm9_id'])} disjoint records to {output}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("exclusions", type=Path)
    parser.add_argument("--original", type=Path, default=Path("data/qm9_small.npz"))
    parser.add_argument("--output", type=Path, default=Path("data/qm9_fresh.npz"))
    args = parser.parse_args()
    prepare(args.archive, args.exclusions, args.original, args.output)
