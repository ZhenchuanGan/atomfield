"""Summarize repeated orientation interventions, weighting each original molecule equally."""

import csv
import json
from pathlib import Path

import numpy as np


def load_csv(path):
    with path.open() as f:
        return list(csv.DictReader(f))


def main():
    root = Path("results/orientation")
    draws = load_csv(root / "draws.csv")
    controls = load_csv(root / "molecules.csv")
    metadata = {(int(r["seed"]), int(r["qm9_id"])): r for r in controls}
    groups = {key: [] for key in metadata}
    for row in draws:
        groups[int(row["seed"]), int(row["qm9_id"])].append(row)
    if len(groups) != 48 or len(draws) != 48*128:
        raise RuntimeError("expected 3 seeds, 16 molecules and 128 realizations")
    molecules = []
    for (seed, mol), rows in sorted(groups.items()):
        banks = sorted({r["bank"] for r in rows})
        if len({(r["bank"], r["draw"]) for r in rows}) != 128 or len(banks) != 2:
            raise RuntimeError("incomplete rotation series")
        offsets = {}
        for mode,key in [("ind","delta_eV"),("common","common_delta_eV")]:
            blocks = [np.array([float(r[key]) for r in rows if r["bank"] == b]) for b in banks]
            assert all(len(v)==64 for v in blocks)
            v = np.concatenate(blocks)
            if not np.isfinite(v).all(): raise ValueError("nonfinite energy")
            abs_v = np.abs(v)
            offsets.update({f"{mode}_signed":v.mean(), f"{mode}_mean_abs":abs_v.mean(),
                            f"{mode}_a":np.abs(blocks[0]).mean(),f"{mode}_b":np.abs(blocks[1]).mean(),
                            f"{mode}_sd":v.std(ddof=1),f"{mode}_mc_se":abs_v.std(ddof=1)/np.sqrt(len(v)),
                            f"{mode}_median_abs":np.median(abs_v),f"{mode}_max_abs":abs_v.max()})
        molecules.append(dict(seed=seed,qm9_id=mol,formula=metadata[seed,mol]["formula"],**offsets))
    with (root/"per_molecule.csv").open("w",newline="") as f:
        w=csv.DictWriter(f,fieldnames=list(molecules[0])); w.writeheader(); w.writerows(molecules)
    results = {}
    for seed in (43,44,45):
        group=[r for r in molecules if r["seed"]==seed]
        assert len(group)==16
        seed_summary={}
        for mode in ("ind","common"):
            def col(k):
                return np.array([r[f"{mode}_{k}"] for r in group])
            seed_summary[mode] = dict(mean_abs_eV=col("mean_abs").mean(),mean_signed_eV=col("signed").mean(),
                                      bank_means_eV=[col("a").mean(),col("b").mean()],
                                      per_molecule_mean_abs_range_eV=[col("mean_abs").min(),col("mean_abs").max()],
                                      min_bank_molecule_mean_abs_eV=min(col("a").min(),col("b").min()),
                                      avg_within_molecule_sd_eV=col("sd").mean(),
                                      mc_se_eV=np.linalg.norm(col("mc_se"))/len(group))
        results[seed]=seed_summary
    (root/"summary.json").write_text(json.dumps(results,indent=2,allow_nan=False)+"\n")
    print(json.dumps(results,indent=2))


if __name__ == "__main__":
    main()
