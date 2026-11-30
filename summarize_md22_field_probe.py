"""Audit the frozen 0.5 Å field probe across MD22."""
import argparse

import numpy as np

from benchmark_large_training import save_json
from benchmark_md22_field_probe import MODELS, OUT, WIDTH
from benchmark_md22_varpro import OUT as FIELD
from compare_mace import OUT as MACE
from summarize_field_training_ablation import labels, predict_errors, write_csv
from summarize_md22_painn import SYSTEMS
from summarize_md22_varpro import frame_interval
from summarize_quadratic_replication import SEEDS, digest, read


def audit(panel, seed, data):
    root = OUT / panel / f"seed{seed}"
    field = FIELD / panel / f"seed{seed}"
    mace = MACE / panel / f"seed{seed}"
    result = read(root / "metrics.json")
    assert result["panel"] == panel and result["seed"] == seed
    assert result["width_A"] == WIDTH and result["data_sha256"] == data["sha"]
    assert result["checkpoint_sha256"] == digest(field / "best.pt")
    mace_record = read(mace / "metrics.json")
    assert mace_record["data_sha256"] == data["sha"]
    archived, _ = predict_errors(field, data, result["original"])
    mace_scores, _ = predict_errors(mace, data, mace_record["test"])
    methods = {"archive": archived, "mace": mace_scores}
    frames = {}
    row = dict(system=SYSTEMS[panel], panel=panel, atoms=data["atoms"], seed=seed,
               data_sha256=data["sha"], checkpoint_sha256=result["checkpoint_sha256"])
    with np.load(root / "test_predictions.npz") as pred:
        np.testing.assert_array_equal(pred["frame_idx"], data["frame"][data["te"]])
        assert float(pred["reference_eV"]) == data["mean_energy"]
        for name, columns_per_element in zip(MODELS, (14, 18)):
            head = result["heads"][name]
            assert head["count"] == columns_per_element * len(data["species"])
            energy = pred[name + "_centered_energy_eV"] + pred["reference_eV"]
            force = pred[name + "_force_eV_A"]
            assert energy.shape == data["energy"].shape and force.shape == data["force"].shape
            frame_error = np.abs(force-data["force"]).mean((1, 2))
            errors = dict(force_mae_eV_A=float(frame_error.mean()),
                          energy_mae_eV=float(np.abs(energy-data["energy"]).mean()))
            for key,value in errors.items():
                np.testing.assert_allclose(value, head["test"][key], rtol=1.e-8, atol=1.e-10)
            assert result["timing"][name]["n"] == 36
            frames[name] = frame_error
            methods[name] = errors
            row.update({f"{name}_ridge": head["ridge"],
                        f"{name}_latency_p50_ms": result["timing"][name]["p50_ms"],
                        f"{name}_validation_score": head["val"]["selection_score"]})
    for method, metrics in methods.items():
        for key in ("force_mae_eV_A", "energy_mae_eV"):
            row[f"{method}_{key}"] = metrics[key]
    row["force_mae_delta_eV_A"] = float((frames["center_probe"]-frames["center"]).mean())
    return row, frames["center_probe"]-frames["center"]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--available",action="store_true")
    args = parser.parse_args()
    rows, summary = [], []
    for panel in SYSTEMS:
        if args.available and not all((OUT/panel/f"seed{s}"/"metrics.json").is_file() for s in SEEDS):
            continue
        data = labels(panel)
        paired, differences = zip(*(audit(panel,seed,data) for seed in SEEDS))
        rows.extend(paired)
        means = {key: float(np.mean([row[key] for row in paired]))
                 for key in paired[0] if key.endswith(("mae_eV_A", "mae_eV"))}
        times = {key: float(np.median([row[key] for row in paired]))
                 for key in paired[0] if key.endswith("latency_p50_ms")}
        low, high = frame_interval(differences)
        center = means["center_force_mae_eV_A"]
        probe = means["center_probe_force_mae_eV_A"]
        summary.append(dict(system=SYSTEMS[panel], panel=panel, atoms=data["atoms"], **means, **times,
                            force_mae_reduction_percent=100*(1-probe/center),
                            improved_seeds=sum(row["force_mae_delta_eV_A"]<0 for row in paired),
                            force_delta_ci_low_eV_A=low, force_delta_ci_high_eV_A=high))
    if not summary:
        raise ValueError("No complete three-seed panel")
    base = "frozen_available" if args.available else "frozen_all"
    write_csv(OUT / f"{base}.csv", summary)
    if not args.available:
        write_csv(OUT / "frozen_all_pairs.csv", rows)
        save_json(OUT / "frozen_all.json", dict(probe_width_A=WIDTH, systems=summary, seeds=list(SEEDS),
                  interval="Paired circular bootstrap over blocks of four test frames, conditional on these folds and seeds."))
    print(f"Audited {len(rows)} frozen-field pairs on {len(summary)} MD22 systems.", flush=True)


if __name__ == "__main__":
    main()
