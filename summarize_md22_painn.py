"""Verify and compare paired AtomField and PaiNN molecular force predictions."""
import argparse
import hashlib
from pathlib import Path

import numpy as np

from benchmark_md22_varpro import OUT as FIELD, LR, RMD17_OUT, RMD17_PANELS, STEPS
from benchmark_large_training import CUTOFF, save_json
from summarize_field_training_ablation import labels, predict_errors, write_csv
from summarize_md22_varpro import frame_interval
from summarize_quadratic_replication import HISTORICAL, OUT as REPLICATION, ROOT, SEEDS, digest, read


SYSTEMS = {
    "ala3_256": "Ac-Ala3-NHMe",
    "dha_256": "DHA",
    "atat_256": "AT–AT",
    "stachyose_256": "Stachyose",
    "atat_cgcg_256": "AT–AT–CG–CG",
    "buckyball_256": "Buckyball catcher",
    "nanotube_256": "Double-walled nanotube",
}
RMD17_SYSTEMS = {panel: panel.removeprefix("rmd17_").removesuffix("_256").capitalize()
                 for panel in RMD17_PANELS}
OUT = ROOT / "results/md22_painn"
RMD17_COMPARISON = ROOT / "results/rmd17_painn"


def run_paths(panel, seed):
    if panel in RMD17_SYSTEMS:
        return RMD17_OUT / panel / f"seed{seed}", RMD17_COMPARISON / panel / f"seed{seed}"
    painn_parent = HISTORICAL if (panel, seed) == ("ala3_256", 43) else REPLICATION / panel / f"seed{seed}"
    return FIELD / panel / f"seed{seed}", painn_parent / "painn"


def audit_pair(panel, seed, data, field_path, painn_path, *, system=None):
    field, painn = (read(path / "metrics.json") for path in (field_path, painn_path))
    field_history, painn_history = (read(path / "history.json") for path in (field_path, painn_path))
    assert field["panel"] == panel and painn["model"] == "painn"
    assert field["seed"] == painn["seed"] == seed
    assert field["data_sha256"] == painn["data_sha256"] == data["sha"]
    assert field["split_frame_sha256"] == data["split_hashes"]
    assert [field[f"n_{split}"] for split in ("train", "val", "test")] == [256, 32, 64]
    assert painn["split_size"] == dict(train=256, val=32, test=64)
    assert painn["atoms"] == data["atoms"] and painn["species"] == data["species"].tolist()
    assert field["steps"] == STEPS and field["inner_solves"] == len(field_history) == STEPS + 1
    assert field["adam_lr"] == painn["adam_lr"] == LR
    assert painn["cutoff_A"] == CUTOFF
    assert painn["epochs"] == len(painn_history) == 16 and painn["updates"] == 4096
    assert painn["batch_size"] == 1 and painn["fp32_tf32"] is False
    assert [painn["settings"][key] for key in ("layers", "features", "radial_bases")] == [2, 4, 20]
    train_order = hashlib.sha256()
    rng = np.random.default_rng(seed)
    for _ in painn_history:
        train_order.update(data["frame"][rng.permutation(data["tr"])].astype("<i8").tobytes())
    assert train_order.hexdigest() == painn["train_order_sha256"]
    assert field["best_step"] == min(field_history, key=lambda row: row["val"]["selection_score"])["step"]
    assert painn["selected_epoch"] == min(painn_history, key=lambda row: row["val"]["selection_score"])["epoch"]
    a, a_frames = predict_errors(field_path, data, field["splits"]["test"])
    p, p_frames = predict_errors(painn_path, data, painn["test"])
    assert np.isfinite([*a.values(), *p.values()]).all()
    row = dict(system=system or SYSTEMS[panel], panel=panel, atoms=data["atoms"], seed=seed,
               data_sha256=data["sha"], test_frames_sha256=data["split_hashes"]["test"],
               field_best_step=field["best_step"], painn_best_epoch=painn["selected_epoch"])
    for name, path, metadata, scores in (("atomfield", field_path, field, a), ("painn", painn_path, painn, p)):
        assert digest(path / "best.pt") == metadata["checkpoint_sha256"]
        wall = read(path / "timing.json")["wall_seconds"]
        assert np.isfinite(wall) and wall > 0
        row.update({f"{name}_{key}": value for key, value in scores.items()})
        row.update({f"{name}_wall_seconds": wall, f"{name}_device": metadata["device"],
                    f"{name}_gpu": metadata["device_name"],
                    f"{name}_cpu_affinity": ",".join(map(str, metadata["cpu_affinity"])),
                    f"{name}_checkpoint_sha256": metadata["checkpoint_sha256"],
                    f"{name}_predictions_sha256": digest(path / "test_predictions.npz")})
    row["force_mae_delta_eV_A"] = float((a_frames-p_frames).mean())
    return row, a_frames-p_frames


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", choices=("md22", "rmd17"), default="md22")
    parser.add_argument("--out", type=Path)
    parser.add_argument("--available", action="store_true", help="Inspect completed systems without requiring every run.")
    args = parser.parse_args()
    systems, default_out = (SYSTEMS, OUT) if args.dataset == "md22" else (RMD17_SYSTEMS, RMD17_COMPARISON)
    out = args.out or default_out
    rows, panels = [], []
    for panel, name in systems.items():
        paths = [run_paths(panel, seed) for seed in SEEDS]
        missing = [path for pair in paths for path in pair if not (path / "timing.json").is_file()]
        if missing:
            if args.available:
                continue
            raise FileNotFoundError(f"Unfinished benchmark paths: {missing}")
        data = labels(panel)
        pairs, differences = zip(*(audit_pair(panel, seed, data, *pair, system=name)
                                   for seed, pair in zip(SEEDS, paths)))
        rows.extend(pairs)
        means = {key: float(np.mean([row[key] for row in pairs]))
                 for key in pairs[0] if key.endswith(("force_mae_eV_A", "energy_mae_eV", "wall_seconds"))}
        change = means["atomfield_force_mae_eV_A"] - means["painn_force_mae_eV_A"]
        low, high = frame_interval(differences)
        panels.append(dict(system=name, panel=panel, atoms=data["atoms"], **means,
                           atomfield_relative_force_reduction_percent=100*(-change)/means["painn_force_mae_eV_A"],
                           force_delta_eV_A=change, force_delta_ci_low_eV_A=low,
                           force_delta_ci_high_eV_A=high,
                           atomfield_seed_wins=sum(row["force_mae_delta_eV_A"] < 0 for row in pairs)))
    if not panels:
        raise ValueError("No complete paired system")
    out.mkdir(parents=True, exist_ok=True)
    write_csv(out / "paired.csv", rows)
    write_csv(out / "summary.csv", panels)
    save_json(out / "summary.json", dict(
        dataset=args.dataset, systems=panels, seeds=list(SEEDS), split_sizes=dict(train=256, val=32, test=64),
        atomfield_system_wins=sum(panel["force_delta_eV_A"] < 0 for panel in panels),
        atomfield_seed_wins=sum(panel["atomfield_seed_wins"] for panel in panels),
        paired_seed_count=len(rows), complete=len(panels) == len(systems),
        force_metric="Mean absolute error over all Cartesian force components in the test split, averaged over seeds.",
        interval="95% paired circular-block bootstrap (four frames per block), conditional on these frame splits and seeds.",
        wall_scope="Full fresh training process through test prediction and exit. Historical and extension timings use RTX 4090 GPUs.",
    ))
    print(f"Verified {len(rows)} seed pairs on {len(panels)} {args.dataset} systems.")


if __name__ == "__main__":
    main()
