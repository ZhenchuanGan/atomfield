"""Choose archived native or frozen elementwise ridge heads by original QM9 validation MAE."""
import json
from pathlib import Path

import numpy as np

from benchmark_qm9_properties import DEFAULT_SPLIT, KEYS, MODELS, OUT as NATIVE, SEEDS
from prepare_qm9_properties import QM9, UNITS
from qm9_frozen_readout import OUT, RIDGES, file_sha, write_csv


def validation_choices(seed, original, units):
    folder = OUT / f"seed{seed}"
    assert file_sha(folder/"ridge.npz") == original["ridge_sha256"]
    records = []
    with np.load(folder/"ridge.npz") as archive:
        for model in MODELS:
            area = NATIVE / model / f"seed{seed}"
            metadata = json.loads((area/"metrics.json").read_text())
            history = json.loads((area/"history.json").read_text())
            snapshot = min(history, key=lambda r: r["val_score"])
            assert snapshot["epoch"] == metadata["best_epoch"]
            origin = original if model == MODELS[0] else original["reference_models"][model]
            assert file_sha(area/"best.pt") == metadata["checkpoint_sha256"] == origin["checkpoint_sha256"]
            assert metadata["split_size"] == list(DEFAULT_SPLIT) and set(snapshot["val_mae"]) == set(KEYS)
            native = np.array([snapshot["val_mae"][k] for k in KEYS])
            ridge_arm = "base" if model == MODELS[0] else model+"_ridge"
            native_arm = "native" if model == MODELS[0] else model+"_native"
            np.testing.assert_allclose(archive[ridge_arm+"_y_scale"], metadata["scale"], rtol=1e-11)
            np.testing.assert_allclose((native/metadata["scale"]).mean(), metadata["val_score"], rtol=1e-12)
            path = archive[ridge_arm+"_val_mae"]
            np.testing.assert_array_equal(RIDGES[path.argmin(axis=0)], archive[ridge_arm+"_ridge"])
            assert path.shape == (len(RIDGES),len(KEYS)) and np.isfinite(path).all() and np.isfinite(native).all()
            for i, label in enumerate(KEYS):
                val = path[:,i].min()
                records.append(dict(model=model, seed=seed, label=label, unit=units[label],
                                    native_epoch=snapshot["epoch"], native_val_mae=native[i], ridge_val_mae=val,
                                    selected=ridge_arm if val < native[i] else native_arm))
    return records


def main():
    units = json.loads(QM9.with_suffix(".json").read_text())["labels"]
    assert units == dict(zip(KEYS, UNITS))
    original = json.loads((OUT/"summary.json").read_text())
    confirmation = json.loads((OUT/"confirmation"/"summary.json").read_text())
    assert confirmation["locked_summary_sha256"] == file_sha(OUT/"summary.json")
    assert original["seeds"] == confirmation["seeds"] == list(SEEDS)
    choices = []
    for seed, origin in zip(SEEDS, original["provenance"]):
        assert origin["seed"] == seed
        choices.extend(validation_choices(seed, origin, units))
    # Lock all 180 selections before opening either test prediction archive.
    selected = {(r["model"],r["seed"],r["label"]):r["selected"] for r in choices}
    write_csv(OUT/"matched_selection_choices.csv", choices)
    rows = []
    for cohort, folder, summary in (("test",OUT,original),("confirmation",OUT/"confirmation",confirmation)):
        errors = {}
        for seed, origin in zip(SEEDS, summary["provenance"]):
            source = folder/f"seed{seed}"/"test_predictions.npz"
            assert origin["seed"] == seed and file_sha(source) == origin["predictions_sha256"]
            with np.load(source) as pred:
                assert pred["target"].shape == (2048, len(KEYS))
                for arm in set(v for (_,s,_),v in selected.items() if s==seed):
                    errors[seed,arm] = np.abs(pred["target"]-pred[arm]).mean(0)
        for i, label in enumerate(KEYS):
            mae = {model:np.mean([errors[s,selected[model,s,label]][i] for s in SEEDS]) for model in MODELS}
            rows.append(dict(cohort=cohort,label=label,unit=units[label],**mae,winner=min(mae,key=mae.get)))
        for model in MODELS:
            print(cohort, model, [r["label"] for r in rows if r["cohort"]==cohort and r["winner"]==model])
    write_csv(OUT/"matched_selection.csv",rows)


if __name__ == "__main__":
    main()
