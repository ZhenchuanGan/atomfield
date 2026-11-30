"""Audit the frozen initial/trained x linear/quadratic comparison on three MD22 trajectories."""
import csv
import hashlib
import json

import numpy as np
import torch

from init_field_provenance import reconstruct_initial_field, state_fingerprint
from summarize_quadratic_replication import (DATA, HISTORICAL, OUT as TRAINED, PANELS, ROOT, SEEDS,
                                             audit_run, digest, distribution, panel_data, read)


INITIAL = ROOT / "results/initial_readout"
OUT = ROOT / "results/field_training_ablation"
METRICS = ("energy_mae_eV", "energy_rmse_eV", "force_mae_eV_A", "force_rmse_eV_A")


def labels(panel):
    data = panel_data(panel)
    with np.load(DATA / f"{panel}.npz") as source:
        data["e_scale"] = float(source["energy"][data["tr"]].std())
        data["f_scale"] = float(np.sqrt(np.mean(source["force"][data["tr"]] ** 2)))
        data["split_hashes"] = {
            s: hashlib.sha256(data["frame"][source[s + "_idx"]].astype("<i8").tobytes()).hexdigest()
            for s in ("train", "val", "test")
        }
    return data


def predict_errors(folder, data, reference, filename="test_predictions.npz"):
    with np.load(folder / filename) as pred:
        np.testing.assert_array_equal(pred["frame_idx"], data["frame"][data["te"]])
        de = pred["energy_eV"] - data["energy"]
        df = pred["force_eV_A"].astype(float) - data["force"]
        assert pred["energy_eV"].shape == data["energy"].shape and pred["force_eV_A"].shape == data["force"].shape
    per_frame_force = np.abs(df).mean((1, 2))
    values = [np.abs(de).mean(), np.sqrt(np.mean(de ** 2)),
              per_frame_force.mean(), np.sqrt(np.mean(df ** 2))]
    scores = dict(zip(METRICS, map(float, values)))
    for key in ("energy_mae_eV", "force_mae_eV_A", "force_rmse_eV_A"):
        np.testing.assert_allclose(scores[key], reference[key], rtol=1e-8, atol=1e-9)
    if "energy_loss" in reference:
        np.testing.assert_allclose(scores["energy_rmse_eV"], data["e_scale"] * np.sqrt(reference["energy_loss"]))
    return scores, per_frame_force


def initial_metadata(folder, head, seed, data, original_state, fingerprint):
    m = read(folder / "metrics.json")
    ck0 = torch.load(folder / "initial.pt", weights_only=True, map_location="cpu")
    ck = torch.load(folder / "refit.pt", weights_only=True, map_location="cpu")
    assert m["seed"] == ck0["seed"] == seed and ck0["epoch"] == 0
    assert m["device"] == "cuda:0" and m["n_train"] == len(data["tr"])
    assert m["cpu_affinity"] == [10] and m["device_name"] == "NVIDIA GeForce RTX 4090"
    assert m["split_frame_sha256"] == data["split_hashes"]
    assert m["readout"] == ("element" if head == "quadratic" else "linear")
    np.testing.assert_allclose([m["train_scales"]["energy_eV"], m["train_scales"]["force_eV_A"]],
                               [data["e_scale"], data["f_scale"]], rtol=1e-8)
    assert m["data_sha256"] == data["sha"] and m["checkpoint_sha256"] == digest(folder / "refit.pt")
    assert ck["parent_sha256"] == m["parent_sha256"] == digest(folder / "initial.pt")
    assert m["initial_state_sha256"] == ck0["initial_state_sha256"] == fingerprint
    assert state_fingerprint(ck0["state_dict"]) == fingerprint
    assert ck0["elements"] == ck["elements"] == data["species"].tolist()
    assert ck0["cutoff_A"] == 3.0 and ck0["train_mean_eV"] == data["mean_energy"]
    assert set(ck0["state_dict"]) == set(original_state)
    for key in original_state:
        assert torch.equal(ck0["state_dict"][key], original_state[key])
        if key.startswith("base.field."):
            assert torch.equal(ck["state_dict"][key], original_state[key])
    assert m["n_head_weights"] == len(data["species"]) * (14 if head == "quadratic" else 4)
    assert m["affine_constants"] == 1 and 0 < m["head_rank"] <= m["n_head_weights"]
    if head == "quadratic":
        assert ck["state_dict"]["quadratic_weights"].shape == (len(data["species"]), 10)
    wall = read(folder / "timing.json")["wall_seconds"]
    assert wall > 0
    assert 0 < sum(m["phase_seconds"].values()) <= wall
    return m, wall


def audit_seed(panel, seed, data, frame_differences=None):
    directory = TRAINED / panel / f"seed{seed}"
    old = HISTORICAL if (panel, seed) == ("ala3_256", 43) else directory
    trained_quad = old / "field_shared"
    trained_row, _ = audit_run(panel, seed, "field_shared", data)
    painn, _ = audit_run(panel, seed, "painn", data)
    trained_hash = digest(trained_quad / "backbone/best.pt")
    original_state = reconstruct_initial_field(len(data["species"]), seed).state_dict()
    fingerprint = state_fingerprint(original_state)
    evidence = read(OUT / "provenance" / f"{panel}_seed{seed}.json")
    assert evidence["seed"] == seed and evidence["panel"] == panel
    assert evidence["worker_initial_sha256"] == evidence["reconstructed_initial_sha256"] == fingerprint
    assert evidence["data_sha256"] == data["sha"] and evidence["trained_checkpoint_sha256"] == trained_hash
    assert evidence["history_sha256"] == digest(trained_quad / "backbone/history.json")
    assert evidence["train_order_sha256"] == trained_row["train_order_sha256"]
    assert evidence["historical"] == read(trained_quad / "backbone/history.json")[0]
    for key in ("train_objective", *evidence["historical"]["val"]):
        scope = None if key == "train_objective" else "val"
        before = evidence["historical"] if scope is None else evidence["historical"][scope]
        replay = evidence["replay"] if scope is None else evidence["replay"][scope]
        np.testing.assert_allclose(replay[key], before[key], rtol=1e-4, atol=1e-5)

    cells, rows, frames = {}, [], {}
    for state in ("initial", "trained"):
        for head in ("linear", "quadratic"):
            name = f"{state}_{head}"
            if state == "initial":
                folder = INITIAL / panel / f"seed{seed}" / head
                m, wall = initial_metadata(folder, head, seed, data, original_state, fingerprint)
            elif head == "quadratic":
                folder = trained_quad
                m, wall = read(folder / "metrics.json"), trained_row["wall_s"]
            else:
                folder = directory / "linear_control"
                m, wall = read(folder / "metrics.json"), None
                assert m["source_checkpoint_sha256"] == trained_hash
                assert m["train_order_sha256"] == trained_row["train_order_sha256"]
                assert m["test_predictions_sha256"] == digest(folder / "test_predictions.npz")
            assert m["data_sha256"] == data["sha"]
            assert m["n_head_weights"] == len(data["species"]) * (4 if head == "linear" else 14)
            scores, frames[name] = predict_errors(folder, data, m["splits"]["test"])
            cells[name] = scores
            val = m["splits"]["val"]
            rows.append(dict(panel=panel, seed=seed, backbone=state, head=head,
                n_head_weights=m["n_head_weights"], wall_s=wall, data_sha256=data["sha"],
                initial_state_sha256=fingerprint, trained_backbone_sha256=trained_hash,
                source=str(folder.relative_to(ROOT)), **{f"test_{k}": v for k,v in scores.items()},
                val_force_mae_eV_A=val["force_mae_eV_A"], val_energy_mae_eV=val["energy_mae_eV"]))

    pair = dict(panel=panel, seed=seed)
    for key in METRICS:
        il, iq, tl, tq = [cells[name][key] for name in (
            "initial_linear", "initial_quadratic", "trained_linear", "trained_quadratic")]
        pair.update({f"delta_train_linear_{key}":il-tl, f"delta_train_quadratic_{key}":iq-tq,
                     f"gain_quadratic_initial_{key}":il-iq, f"gain_quadratic_trained_{key}":tl-tq,
                     f"interaction_{key}":(iq-tq)-(il-tl)})
        np.testing.assert_allclose(pair[f"interaction_{key}"], (tl-tq)-(il-iq), atol=1e-12)
    for new, prior in (("trained_quadratic", "initial_quadratic"), ("trained_linear", "initial_linear"),
                       ("initial_quadratic", "initial_linear"), ("trained_quadratic","trained_linear")):
        pair[f"frames_{new}_lower_force_mae_than_{prior}"] = int(np.sum(frames[new] < frames[prior]))
    timing = read(trained_quad / "timing.json")
    for row in rows:
        if row["wall_s"] is not None:
            pair[f"{row['backbone']}_{row['head']}_wall_s"] = row["wall_s"]
    pair.update(trained_backbone_s=timing["backbone_seconds"], trained_refit_s=timing["refit_seconds"],
                painn_wall_s=painn["wall_s"])
    initial_timing = read(INITIAL / panel / f"seed{seed}" / "quadratic/metrics.json")["phase_seconds"]
    pair.update({f"initial_quadratic_{phase}_s": seconds for phase, seconds in initial_timing.items()})
    pair["initial_quadratic_other_s"] = pair["initial_quadratic_wall_s"] - sum(initial_timing.values())
    for k in ("energy_mae_eV", "force_mae_eV_A", "force_rmse_eV_A"):
        pair[f"painn_test_{k}"] = painn[f"test_{k}"]
    pair["actual_time_saved_s"] = timing["wall_seconds"] - pair["initial_quadratic_wall_s"]
    pair["initial_quadratic_over_painn_wall_ratio"] = pair["initial_quadratic_wall_s"] / painn["wall_s"]
    if frame_differences is not None:
        frame_differences.append(frames["initial_quadratic"] - frames["trained_quadratic"])
    return rows, pair


def summarize(rows, pairs):
    cells = {}
    for state in ("initial", "trained"):
        for head in ("linear", "quadratic"):
            selected = [r for r in rows if (r["backbone"], r["head"]) == (state, head)]
            keys = [f"test_{k}" for k in METRICS]
            if selected[0]["wall_s"] is not None:
                keys.append("wall_s")
            cells[f"{state}_{head}"] = {k:distribution([r[k] for r in selected]) for k in keys}
    effects = {}
    for key in pairs[0]:
        if key in ("seed", "panel"):
            continue
        values = [r[key] for r in pairs]
        effects[key] = dict(**distribution(values), by_seed=values)
        if key.startswith(("delta_train_", "gain_quadratic_", "interaction_")):
            effects[key]["positive_seeds"] = int(np.count_nonzero(np.asarray(values) > 0))
    return dict(cells=cells, paired=effects)


def paired_frame_intervals(frame_differences, pairs):
    differences = np.asarray(frame_differences)
    assert differences.shape == (len(SEEDS), 64)
    np.testing.assert_allclose(differences.mean(axis=1), [p["delta_train_quadratic_force_mae_eV_A"] for p in pairs])
    n = differences.shape[1]
    block = 4
    rng = np.random.default_rng(20261128)
    starts = rng.integers(n, size=(4096, n // block))
    indices = ((starts[..., None] + np.arange(block)) % n).reshape(len(starts), n)
    # Common time blocks for all seeds preserve their dependence on the same test frames.
    draws = np.take(differences, indices, axis=1).mean(axis=-1)
    bounds = np.quantile(draws, [.025, .975], axis=1).T
    for pair, (lo, hi) in zip(pairs, bounds):
        pair["delta_train_quadratic_force_mae_eV_A_frame_ci_low"] = lo
        pair["delta_train_quadratic_force_mae_eV_A_frame_ci_high"] = hi
    return dict(by_seed=bounds.tolist(), mean_across_fixed_seeds=np.quantile(draws.mean(0), [.025, .975]).tolist())


def write_csv(path, rows):
    tmp = path.with_suffix(".tmp")
    with tmp.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    tmp.replace(path)


def main():
    all_rows, all_paired = [], []
    report = dict(seeds=SEEDS, partitions=dict(train=256, val=32, test=64),
                  deltas="All paired effects use held-out errors. Δtrain = initial minus trained at fixed head. "
                         "Quadratic gain = linear minus quadratic at fixed backbone. Interaction = Δtrain quadratic minus Δtrain linear.",
                  timing="Independent fresh-process wall times for initial heads, the original measured two-stage "
                         "trained quadratic job, and the matched PaiNN job. Trained optimal linear controls were untimed.",
                  intervals="95% paired, circular moving-block bootstrap for Δtrain with quadratic head. "
                            "4096 resamples of four successive test frames, conditional on the three fitted seeds.",
                  panels={})
    for panel in PANELS:
        data = labels(panel)
        rows, pairs, frame_differences = [], [], []
        for seed in SEEDS:
            r, pair = audit_seed(panel, seed, data, frame_differences)
            rows.extend(r)
            pairs.append(pair)
        all_rows.extend(rows)
        all_paired.extend(pairs)
        report["panels"][panel] = dict(**summarize(rows, pairs), split_frame_ids_sha256=data["split_hashes"],
            delta_train_quadratic_force_frame_ci_eV_A=paired_frame_intervals(frame_differences, pairs))
    report["positive_seed_panel_pairs"] = {k:sum(r[k] > 0 for r in all_paired) for k in
        ("delta_train_linear_force_mae_eV_A", "delta_train_quadratic_force_mae_eV_A",
         "gain_quadratic_initial_force_mae_eV_A", "gain_quadratic_trained_force_mae_eV_A")}
    OUT.mkdir(parents=True, exist_ok=True)
    write_csv(OUT / "summary.csv", all_rows)
    write_csv(OUT / "paired.csv", all_paired)
    tmp = OUT / "summary.tmp"
    tmp.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    tmp.replace(OUT / "summary.json")
    print(f"Verified {len(all_rows)} test cells and {len(all_paired)} matched seed comparisons.")


if __name__ == "__main__":
    main()
