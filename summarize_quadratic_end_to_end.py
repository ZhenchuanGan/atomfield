"""Audit the end-to-end quadratic-head experiment against matched historical checkpoints."""
import argparse
import json

import numpy as np
import torch

from init_field_provenance import reconstruct_initial_field, state_fingerprint
from summarize_field_training_ablation import (
    INITIAL, METRICS, OUT as OLD_ABLATION, initial_metadata, labels, predict_errors, write_csv,
)
from summarize_quadratic_replication import (
    HISTORICAL, OUT as TRAINED, ROOT, SEEDS, audit_run, digest, read,
)


OUT = ROOT / "results/quadratic_end_to_end"
PANELS = ("nanotube_256", "ala3_256", "stachyose_256")
METHODS = ("initial_ls", "linear_trained_ls", "joint_adam", "joint_trained_ls", "painn")
# Positive means the second member of the pair has lower error.
CONTRASTS = {
    "effect_of_joint_field_training": ("initial_ls", "joint_trained_ls"),
    "change_of_training_head": ("linear_trained_ls", "joint_trained_ls"),
    "benefit_of_refit": ("joint_adam", "joint_trained_ls"),
    "initial_vs_direct": ("initial_ls", "joint_adam"),
    "painn_vs_refit": ("painn", "joint_trained_ls"),
}


def checkpoint(file):
    return torch.load(file, weights_only=True, map_location="cpu")


def field_state(state):
    return {k: v for k, v in state.items() if k.startswith("base.field.")}


def collect_scores(folder, splits, data):
    test, frames = predict_errors(folder, data, splits["test"])
    if "energy_rmse_eV" in splits["test"]:
        np.testing.assert_allclose(test["energy_rmse_eV"], splits["test"]["energy_rmse_eV"], atol=1e-9)
    out = {f"test_{k}": v for k, v in test.items()}
    with np.load(folder / "test_predictions.npz") as pred:
        f = pred["force_eV_A"].astype(float)
    predicted_norm, reference_norm = np.linalg.norm(f), np.linalg.norm(data["force"])
    out["test_force_norm_ratio"] = float(predicted_norm / reference_norm)
    out["test_force_cosine"] = float(np.vdot(f, data["force"]) / (predicted_norm * reference_norm)) if predicted_norm else None
    for key in ("force_norm_ratio", "force_cosine"):
        if key in splits["test"] and splits["test"][key] is not None:
            np.testing.assert_allclose(out[f"test_{key}"], splits["test"][key], rtol=1e-6)

    for key in METRICS:
        value = splits["val"].get(key)
        if key == "energy_rmse_eV" and value is None and "energy_loss" in splits["val"]:
            value = data["e_scale"] * np.sqrt(splits["val"]["energy_loss"])
        out[f"val_{key}"] = value
    train = splits["train"]
    objective = train.get("joint_loss", train.get("joint_objective"))
    if objective is not None:
        energy_mse = train["energy_loss"] if "energy_loss" in train else (train["energy_rmse_eV"]/data["e_scale"])**2
        force_mse = (train["force_rmse_eV_A"]/data["f_scale"])**2
        np.testing.assert_allclose(objective, energy_mse + force_mse, rtol=1e-6)
    return dict(**out, train_joint_loss=objective), frames


def row(method, folder, m, data, seed, panel, epoch, wall, ck_hash, field_hash=None):
    scores, frames = collect_scores(folder, m.get("splits", m), data)
    return dict(panel=panel, atoms=data["atoms"], seed=seed, method=method, epoch=epoch,
                wall_s=wall, checkpoint_sha256=ck_hash, field_sha256=field_hash,
                test_predictions_sha256=digest(folder / "test_predictions.npz"), data_sha256=data["sha"],
                source=str(folder.relative_to(ROOT)), **scores), frames


def audit_historical(panel, seed, data, initial):
    rows, frames = {}, {}
    old = HISTORICAL if (panel, seed) == ("ala3_256", 43) else TRAINED / panel / f"seed{seed}"
    fingerprint = state_fingerprint(initial)
    folder = INITIAL / panel / f"seed{seed}" / "quadratic"
    m, wall = initial_metadata(folder, "quadratic", seed, data, initial, fingerprint)
    rows["initial_ls"], frames["initial_ls"] = row("initial_ls", folder, m, data, seed, panel, 0, wall,
        m["checkpoint_sha256"], state_fingerprint(field_state(initial)))
    proof = read(OLD_ABLATION / "provenance" / f"{panel}_seed{seed}.json")
    assert proof["reconstructed_initial_sha256"] == proof["worker_initial_sha256"] == fingerprint
    for method, model in (("linear_trained_ls", "field_shared"), ("painn", "painn")):
        audited, _ = audit_run(panel, seed, model, data)
        folder = old / model
        m = read(folder / "metrics.json")
        field_hash = None
        if method == "linear_trained_ls":
            assert proof["data_sha256"] == data["sha"]
            assert proof["train_order_sha256"] == audited["train_order_sha256"]
            assert proof["history_sha256"] == digest(folder / "backbone/history.json")
            assert proof["trained_checkpoint_sha256"] == digest(folder / "backbone/best.pt")
            field_hash = state_fingerprint(field_state(checkpoint(folder / "refit.pt")["state_dict"]))
        rows[method], frames[method] = row(method, folder, m, data, seed, panel, audited["selected_backbone_epoch"],
            audited["wall_s"], audited["checkpoint_sha256"], field_hash)
    return rows, frames, proof["train_order_sha256"]


def audit_joint(panel, seed, data, initial, order_hash):
    folder = OUT / panel / f"seed{seed}"
    direct_dir = folder / "direct"
    m, refit = read(direct_dir / "metrics.json"), read(folder / "metrics.json")
    timing, hist = read(folder / "timing.json"), read(direct_dir / "history.json")
    direct, post = checkpoint(direct_dir / "best.pt"), checkpoint(folder / "refit.pt")
    n_elem, epoch = len(data["species"]), m["selected_epoch"]
    assert m["model"] == direct["training_model"] == refit["training_model"] == "field_quadratic"
    assert m["seed"] == direct["seed"] == refit["seed"] == post["seed"] == seed
    assert m["data_sha256"] == refit["data_sha256"] == data["sha"] and refit["split_frame_sha256"] == data["split_hashes"]
    assert m["split_size"] == dict(train=256, val=32, test=64) and refit["n_train"] == 256
    assert m["train_order_sha256"] == order_hash and m["epochs"] == len(hist) == 16 and m["updates"] == 4096
    assert m["batch_size"] == 1 and m["adam_lr"] == .003 and m["fp32_tf32"] is False
    assert m["cutoff_A"] == direct["cutoff_A"] == 3 and direct["elements"] == post["elements"] == data["species"].tolist()
    assert m["cpu_affinity"] == refit["cpu_affinity"] == [10] and m["device"] == refit["device"] == "cuda:0"
    assert m["device_name"] == refit["device_name"] == "NVIDIA GeForce RTX 4090"
    assert direct["train_mean_eV"] == refit["train_mean_eV"] == data["mean_energy"]
    np.testing.assert_allclose([m["train_energy_std_eV"], m["train_force_rms_eV_A"]],
                               [data["e_scale"], data["f_scale"]], rtol=1e-7)
    assert [entry["epoch"] for entry in hist] == list(range(1, 17))
    val = [entry["val"] for entry in hist]
    selection = [v["energy_mae_eV"]/m["train_energy_std_eV"] + v["force_mae_eV_A"]/m["train_force_rms_eV_A"] for v in val]
    np.testing.assert_allclose(selection, [v["selection_score"] for v in val])
    assert epoch == direct["epoch"] == post["epoch"] == refit["parent_epoch"] == int(np.argmin(selection)) + 1
    for key in METRICS:
        np.testing.assert_allclose(val[epoch-1][key], m["val"][key], rtol=1e-4, atol=1e-5)

    settings, fp = m["settings"], state_fingerprint(initial)
    assert settings["initial_state_sha256"] == direct["initial_state_sha256"] == refit["initial_state_sha256"] == fp
    assert settings["initial_field_sha256"] == state_fingerprint({
        k.removeprefix("base.field."): v for k, v in field_state(initial).items()})
    initial_q = {k: v if k.startswith("base.field.") else v.double() for k, v in initial.items()}
    initial_q["quadratic_weights"] = torch.zeros(n_elem, 10, dtype=torch.float64)
    assert settings["initial_quadratic_model_sha256"] == state_fingerprint(initial_q)
    parity = settings["initial_parity"]
    assert parity["train_frame_id"] == data["frame"][data["tr"][0]]
    np.testing.assert_allclose(parity["linear_energy_eV"], parity["quadratic_energy_eV"], atol=1e-4, rtol=5e-6)
    assert parity["max_abs_force_difference_eV_A"] < 1e-4
    state, post_state = direct["state_dict"], post["state_dict"]
    selected_field = field_state(state)
    fhash = state_fingerprint(selected_field)
    assert refit["initial_field_state_sha256"] == state_fingerprint(field_state(initial)) != fhash
    assert fhash == refit["parent_field_state_sha256"] == refit["field_state_sha256"] == post["field_state_sha256"]
    assert fhash == state_fingerprint(field_state(post_state)) and set(state) == set(post_state) == set(initial_q)
    assert all(torch.equal(v, post_state[k]) for k, v in selected_field.items())
    deltas = settings["selected_parameter_changes"]
    recomputed = {k: (state[f"base.field.{k}"] - initial[f"base.field.{k}"]).double().norm().item()
                  for k in deltas["field_parameter_delta_l2"]}
    for key, value in recomputed.items():
        np.testing.assert_allclose(value, deltas["field_parameter_delta_l2"][key])
    np.testing.assert_allclose(np.linalg.norm(list(recomputed.values())), deltas["field_delta_l2"])
    np.testing.assert_allclose(state["quadratic_weights"].norm().item(), deltas["quadratic_delta_l2"])
    assert min(deltas["quadratic_delta_l2"], deltas["field_delta_l2"]) > 0
    assert m["checkpoint_sha256"] == digest(direct_dir / "best.pt") == refit["parent_sha256"] == post["parent_sha256"]
    assert refit["checkpoint_sha256"] == digest(folder / "refit.pt") and refit["fit_split"] == post["fit_split"] == "train"
    assert refit["n_head_weights"] == 14*n_elem and refit["affine_constants"] == 1 and 0 < refit["head_rank"] <= 14*n_elem
    direct_s = read(direct_dir / "timing.json")["wall_seconds"]
    assert timing["direct_worker_wall_seconds"] == direct_s and timing["direct_seconds"] >= direct_s >= m["fit_wall_s"] > 0
    assert 0 < sum(refit["phase_seconds"].values()) <= timing["refit_seconds"]
    np.testing.assert_allclose(timing["wall_seconds"], timing["direct_seconds"] + timing["refit_seconds"])
    rows, frames = {}, {}
    for method, path, meta, wall in (("joint_adam", direct_dir, m, direct_s),
                                     ("joint_trained_ls", folder, refit, timing["wall_seconds"])):
        rows[method], frames[method] = row(method, path, meta, data, seed, panel, epoch, wall,
                                          meta["checkpoint_sha256"], fhash)
    ls, reloaded = refit["train_objective_least_squares"], refit["splits"]["train"]["joint_loss"]
    assert ls <= m["train"]["joint_objective"] + 1e-4
    audit = dict(initial_state_sha256=fp, initial_quadratic_sha256=state_fingerprint(initial_q), field_sha256=fhash,
        train_order_sha256=order_hash, split_frame_sha256=data["split_hashes"], initial_parity=parity,
        field_delta_l2=deltas["field_delta_l2"], quadratic_delta_l2=deltas["quadratic_delta_l2"], head_rank=refit["head_rank"],
        train_joint_before_refit=m["train"]["joint_objective"], train_joint_lsq=ls, train_joint_after_refit=reloaded,
        train_lsq_reload_gap=reloaded-ls, refit_improvement_train_joint=m["train"]["joint_objective"]-reloaded,
        direct_full_s=direct_s, direct_and_refit_full_s=timing["wall_seconds"], refit_stage_s=timing["refit_seconds"],
        direct_fit_and_validation_s=m["fit_wall_s"])
    return rows, frames, audit


def audit_seed(panel, seed, data):
    initial = reconstruct_initial_field(len(data["species"]), seed).state_dict()
    old, old_frames, order_hash = audit_historical(panel, seed, data, initial)
    new, new_frames, audit = audit_joint(panel, seed, data, initial, order_hash)
    rows, frames = {**old, **new}, {**old_frames, **new_frames}
    paired = dict(panel=panel, seed=seed)
    for label, (before, after) in CONTRASTS.items():
        for key in METRICS:
            paired[f"{label}_{key}"] = rows[before]["test_"+key] - rows[after]["test_"+key]
        frame_diff = frames[before] - frames[after]
        np.testing.assert_allclose(frame_diff.mean(), paired[f"{label}_force_mae_eV_A"])
        paired[f"{label}_frames_improved"] = int(np.count_nonzero(frame_diff > 0))
    paired["train_joint_loss_gain_from_refit"] = audit["refit_improvement_train_joint"]
    paired["refit_wall_over_painn"] = rows["joint_trained_ls"]["wall_s"]/rows["painn"]["wall_s"]
    return [rows[method] for method in METHODS], paired, audit


def mean_std(values):
    return dict(mean=float(np.mean(values)), seed_sd=float(np.std(values, ddof=1)),
                min=float(min(values)), max=float(max(values)))


def summarize(panel_rows, pairs):
    metrics = [f"{split}_{k}" for split in ("test", "val") for k in METRICS] + ["wall_s", "train_joint_loss", "test_force_norm_ratio", "test_force_cosine"]
    methods = {}
    for method in METHODS:
        by_seed = [r for r in panel_rows if r["method"] == method]
        methods[method] = {key:mean_std([r[key] for r in by_seed]) for key in metrics if all(r[key] is not None for r in by_seed)}
    effects = {}
    for key in sorted(pairs[0].keys() - {"panel", "seed"}):
        values = [p[key] for p in pairs]
        effects[key] = dict(**mean_std(values), by_seed=values, positive_seeds=sum(v > 0 for v in values))
    return dict(methods=methods, paired=effects)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", nargs=2, metavar=("PANEL", "SEED"), help="Audit one finished pair without writing summary files.")
    args = parser.parse_args()
    torch.set_num_threads(1)
    if args.check:
        panel, seed = args.check
        print(json.dumps(audit_seed(panel, int(seed), labels(panel)), indent=2))
        return
    rows, pairs = [], []
    report = dict(seeds=SEEDS, methods=METHODS, paired_deltas_before_minus_after=CONTRASTS,
        timing="Measured full processes. joint_adam includes training, validation, reload and evaluation; joint_trained_ls also includes train-only refit and reevaluation.",
        metric_units="E in eV per molecule, F in eV/angstrom per Cartesian component, wall_s in seconds. Seed standard deviations have denominator n-1. Historical PaiNN lacks validation energy RMSE and train joint objective.",
        selection="16 Adam epochs at learning rate 0.003 and batch size one. Checkpoints selected by validation energy MAE / train energy SD + validation force MAE / train force RMS. All LS heads fitted on the 256 training frames only.",
        partitions=dict(train=256, val=32, test=64), panels={})
    for panel in PANELS:
        data = labels(panel)
        cells, paired, audits = [], [], {}
        for seed in SEEDS:
            r, p, a = audit_seed(panel, seed, data)
            cells.extend(r)
            paired.append(p)
            audits[seed] = a
        rows.extend(cells)
        pairs.extend(paired)
        report["panels"][panel] = dict(**summarize(cells, paired), audits_by_seed=audits,
            test_zero_force_mae_eV_A=float(np.abs(data["force"]).mean()))
    write_csv(OUT / "summary.csv", rows)
    write_csv(OUT / "paired.csv", pairs)
    tmp = OUT / "summary.tmp"
    tmp.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    tmp.replace(OUT / "summary.json")
    print(f"Verified {len(rows)} method/seed/system cells and {len(pairs)} paired contrasts.")


if __name__ == "__main__":
    main()
