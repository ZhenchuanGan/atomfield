"""Audit the same-split four-way MD22 and rMD17 comparison."""
import argparse
from pathlib import Path

import numpy as np

from benchmark_large_training import save_json
from benchmark_md22_field_probe import OUT as FIELD_PROBES
from compare_freecg import OUT as FREECG, audit
from compare_mace import OUT as MACE
from run_multiscale_four_way import OUT
from summarize_field_training_ablation import labels, write_csv
from summarize_md22_painn import RMD17_SYSTEMS, SYSTEMS, audit_pair, run_paths
from summarize_quadratic_replication import SEEDS, digest, read


MODELS = ("atomfield_multiscale", "painn", "mace", "freecg")
DATASETS = {"MD22":SYSTEMS, "rMD17":RMD17_SYSTEMS}


def read_atomfield(panel, seed, data, field):
    path = FIELD_PROBES/"multiscale"/panel/f"seed{seed}"
    result = read(path/"metrics.json")
    assert result["panel"] == panel and result["seed"] == seed
    assert result["data_sha256"] == data["sha"] and result["checkpoint_sha256"] == digest(field/"best.pt")
    assert result["selected"] == min(result["heads"], key=lambda key:result["heads"][key]["val"]["selection_score"])
    chosen = result["selected"]
    assert [result["heads"][arm]["count"] for arm in ("single","multiscale","multiscale_mixed")] == [
        size*len(data["species"]) for size in (18,26,42)]
    for record in result["heads"].values():
        assert "feature_basis_scores" in record
    with np.load(path/"test_predictions.npz") as preds:
        np.testing.assert_array_equal(preds["frame_idx"], data["frame"][data["te"]])
        energy = preds[chosen+"_centered_energy_eV"]+preds["reference_eV"]
        force = preds[chosen+"_force_eV_A"]
    assert energy.shape == data["energy"].shape and force.shape == data["force"].shape
    errors = dict(force_mae_eV_A=float(np.abs(force-data["force"]).mean()),
                  energy_mae_eV=float(np.abs(energy-data["energy"]).mean()))
    np.testing.assert_allclose(list(errors.values()),[result["heads"][chosen]["test"][k] for k in errors],
                               rtol=1.e-8,atol=1.e-10)
    assert result["latency"]["selected"]["n"] == 36
    row = {f"atomfield_multiscale_{key}":value for key,value in errors.items()}
    row.update(atomfield_multiscale_head=chosen, atomfield_multiscale_head_fit_s=result.get("frozen_head_fit_seconds"),
               atomfield_multiscale_latency_ms=result["latency"]["selected"]["p50_ms"],
               atomfield_multiscale_predictions_sha256=digest(path/"test_predictions.npz"))
    return row


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--available",action="store_true")
    parser.add_argument("--require-latency",action="store_true")
    parser.add_argument("--out",type=Path,default=OUT)
    args = parser.parse_args()
    paired, systems = [], []
    for dataset, panels in DATASETS.items():
        for panel, name in panels.items():
            for seed in SEEDS:
                required = (FIELD_PROBES/"multiscale"/panel/f"seed{seed}"/"metrics.json",
                            FREECG/panel/f"seed{seed}"/"timing.json")
                if args.available and not all(path.is_file() for path in required):
                    break
            else:
                data = labels(panel)
                rows = []
                for seed in SEEDS:
                    field, painn = run_paths(panel,seed)
                    shared, _ = audit_pair(panel,seed,data,field,painn,system=name)
                    row = dict(dataset=dataset,**shared,**read_atomfield(panel,seed,data,field),
                               **audit(panel,seed,data,"mace",MACE),**audit(panel,seed,data,"freecg",FREECG))
                    timings = OUT/"latency"/panel/f"seed{seed}"
                    for model in MODELS:
                        path = timings/f"{model}.json"
                        latency = read(path) if path.is_file() else {}
                        if "cached_graph_p50_ms" in latency:
                            assert latency["n"] == 36 and latency["device"] == "cuda:0"
                            assert (latency["model"],latency["panel"],latency["seed"]) == (model,panel,seed)
                            row[f"{model}_matched_single_frame_ms"] = latency["p50_ms"]
                            row[f"{model}_cached_graph_ms"] = latency["cached_graph_p50_ms"]
                        elif args.require_latency:
                            raise FileNotFoundError(path)
                        else:
                            row[f"{model}_matched_single_frame_ms"] = None
                            row[f"{model}_cached_graph_ms"] = None
                    rows.append(row)
                paired.extend(rows)
                report = {}
                for model in (*MODELS, "atomfield"):
                    for metric in ("force_mae_eV_A","energy_mae_eV"):
                        key = f"{model}_{metric}"
                        report[key] = float(np.mean([row[key] for row in rows]))
                winner = min(MODELS, key=lambda model:report[f"{model}_force_mae_eV_A"])
                for model in MODELS:
                    key = f"{model}_matched_single_frame_ms"
                    times = [row[key] for row in rows]
                    report[key] = float(np.median(times)) if all(t is not None for t in times) else None
                systems.append(dict(dataset=dataset, system=name,panel=panel,atoms=data["atoms"],
                                    **report, force_best=winner))
    if not systems:
        raise ValueError("No complete four-way panel")
    args.out.mkdir(parents=True,exist_ok=True)
    write_csv(args.out/"summary.csv",systems)
    write_csv(args.out/"paired.csv",paired)
    save_json(args.out/"summary.json",dict(systems=systems,seeds=list(SEEDS),models=list(MODELS),
              complete=len(systems)==17,paired_runs=len(paired)))
    print(f"Verified {len(paired)} four-model pairs on {len(systems)} complete systems.",flush=True)


if __name__ == "__main__":
    main()
