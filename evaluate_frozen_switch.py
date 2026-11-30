"""Intervene at layer two of each frozen, validation-selected full AtomField."""
import csv
import hashlib
import json
from pathlib import Path

import numpy as np
import torch

from evaluate_holdout import formula_and_size, predict, take_records
from tuning import build_candidate


ROOT = Path("results/bridge")
DATA = Path("data/qm9_small.npz")


def load_run(run, selection, records):
    meta = selection[run]
    path = Path(meta["checkpoint"])
    if hashlib.sha256(path.read_bytes()).hexdigest() != meta["sha256"]:
        raise ValueError(f"checkpoint changed: {path}")
    ckpt = torch.load(path, map_location="cpu", weights_only=True)
    species = np.array(ckpt["atomic_numbers"])
    model = build_candidate(ckpt["config"], len(species), ckpt["avg_neighbors"])
    model.load_state_dict(ckpt["state_dict"])
    model.eval()
    counts = np.stack([(records["z"] == elem).sum(1) for elem in species], axis=1)
    reference = counts @ ckpt["reference_eV"]
    total = reference + predict(model, species, records)
    hist = json.loads((ROOT/run/"history.json").read_text())
    assert hist["data_sha256"] == hashlib.sha256(DATA.read_bytes()).hexdigest()
    np.testing.assert_array_equal(hist["val_qm9_ids"], records["qm9_id"])
    np.testing.assert_allclose(total, hist["best_val_predictions_eV"], atol=2e-6, rtol=0)
    return model, total, species, reference


@torch.no_grad()
def main():
    torch.set_num_threads(1)
    with np.load(DATA) as d:
        records = take_records(d, d["val_idx"])
    selection = json.loads((ROOT/"selection.json").read_text())
    rows, scores = [], {}
    target = records["energy"]
    for seed in (43, 44, 45):
        full_name = f"full_seed{seed}"
        net, full, species, ref = load_run(full_name, selection, records)
        assert net.field.interlayer == "full" and len(net.field.layers) == 2
        net.field.interlayer = "center_gaussian"
        switched = ref + predict(net, species, records)
        net.field.interlayer = "full"
        np.testing.assert_array_equal(full, ref + predict(net, species, records))
        _, retrained, _, cref = load_run(f"center_gaussian_seed{seed}", selection, records)
        np.testing.assert_array_equal(ref, cref)
        delta = switched - full
        abs_full, abs_switch, abs_retrained = (np.abs(x-target) for x in (full,switched,retrained))
        change = abs_switch - abs_full
        scores[seed] = dict(n=len(target), full_mae=float(abs_full.mean()),
                            switched_mae=float(abs_switch.mean()), retrained_mae=float(abs_retrained.mean()),
                            mean_delta_energy=float(delta.mean()), mean_abs_delta_energy=float(abs(delta).mean()),
                            median_abs_delta_energy=float(np.median(abs(delta))),
                            sd_delta_energy=float(delta.std()), max_abs_delta_energy=float(abs(delta).max()),
                            delta_mae=float(change.mean()), worse=int((change>0).sum()),
                            better=int((change<0).sum()), equal=int((change==0).sum()),
                            mean_abs_retrained_minus_full=float(abs(retrained-full).mean()))
        for i, mol in enumerate(records["qm9_id"]):
            formula, n = formula_and_size(records["z"][i])
            rows.append(dict(seed=seed, qm9_id=int(mol), formula=formula, n_atoms=n,
                             target_eV=target[i], full_eV=full[i], switched_eV=switched[i],
                             retrained_center_eV=retrained[i], delta_energy_eV=delta[i],
                             full_abs_error_eV=abs_full[i], switched_abs_error_eV=abs_switch[i],
                             delta_abs_error_eV=change[i], error_change="worse" if change[i]>0 else
                             "better" if change[i]<0 else "equal", retrained_abs_error_eV=abs_retrained[i]))
    out = ROOT / "frozen_switch"
    out.mkdir(exist_ok=True)
    with (out/"molecules.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)
    (out/"summary.json").write_text(json.dumps(scores, indent=2)+"\n")
    print(json.dumps(scores, indent=2))


if __name__ == "__main__":
    main()
