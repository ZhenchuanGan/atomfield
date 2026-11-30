"""Audit paired independent training of full and spherically averaged fields on one new time split."""
import argparse
import hashlib

import numpy as np
import torch

from benchmark_large_training import file_sha, save_json
from export_large_quadratic import load_model
from extract_large_readout import radius_edges
from init_field_provenance import reconstruct_initial_field, state_fingerprint
from summarize_field_training_ablation import predict_errors, write_csv
from summarize_md22_varpro import frame_interval
from summarize_quadratic_replication import DATA, ROOT, SEEDS, read


PANEL = "ala3_temporal_256"
OUT = ROOT / "results/md22_independent"
METHODS = ("full", "spherical")


def data_for_audit():
    path = DATA / f"{PANEL}.npz"
    manifest = read(path.with_suffix(".json"))
    dataset_hash = file_sha(path)
    assert manifest["subset_sha256"] == dataset_hash
    with np.load(path, allow_pickle=False) as src:
        frame = src["frame_idx"]
        idx = {s: src[s + "_idx"] for s in ("train", "val", "test")}
        by_split = {s: frame[ids] for s, ids in idx.items()}
        np.testing.assert_array_equal(np.sort(np.concatenate(list(idx.values()))), np.arange(len(frame)))
        assert len(np.unique(frame)) == len(frame)
        assert [len(v) for v in by_split.values()] == [256, 32, 64]
        assert np.all(np.diff(np.concatenate(list(by_split.values()))) > 0)
        for previous in ("ala3", "ala3_256"):
            with np.load(DATA / f"{previous}.npz") as old:
                assert not np.intersect1d(frame, old["frame_idx"]).size
                for name in idx:
                    previous_window = old["frame_idx"][old[f"{name}_idx"]]
                    for new_window in by_split.values():
                        assert previous_window[-1] < new_window[0] or new_window[-1] < previous_window[0]
        split_hash = {s: hashlib.sha256(ids.astype("<i8").tobytes()).hexdigest() for s, ids in by_split.items()}
        assert manifest["split_frame_sha256"] == split_hash
        # Reconstruct the radius edges from input coordinates without using either model.
        graph = hashlib.sha256()
        for pos in src["pos"]:
            radius = np.linalg.norm(pos[:,None,:]-pos[None,:,:], axis=-1)
            edges = np.stack(np.nonzero((radius > 0.) & (radius < 3.))).astype("<i8")
            graph.update(edges.tobytes())
            graph.update(np.asarray(edges.shape[1], dtype="<i8").tobytes())
        return dict(sha=dataset_hash, manifest_sha=file_sha(path.with_suffix(".json")),
                    split_hash=split_hash, graph=graph.hexdigest(), frame=frame,
                    tr=idx["train"], te=idx["test"], energy=src["energy"][idx["test"]], force=src["force"][idx["test"]],
                    mean_energy=float(src["energy"][idx["train"]].mean()), e_scale=float(src["energy"][idx["train"]].std()),
                    f_scale=float(np.sqrt((src["force"][idx["train"]]**2).mean())), species=np.unique(src["z"]))


def state_field(ck):
    return {k.removeprefix("base.field."): v for k, v in ck["state_dict"].items() if k.startswith("base.field.")}


def replay_three(ck, method, pred):
    model = load_model(ck, "cpu")
    if method == "full":
        model.backend = "reference"
    else:
        model.cache_force_derivatives = False
    force_error, energy_error = [], []
    with np.load(DATA/f"{PANEL}.npz") as source:
        z = torch.from_numpy(np.unique(source["z"], return_inverse=True)[1])
        for j in (0, 32, 63):
            xyz = source["pos"][source["test_idx"][j]]
            plan = model.prepare_topology(z, radius_edges(xyz,3.,"cpu"))
            pos = torch.as_tensor(xyz, dtype=torch.float32).requires_grad_()
            energy = model(z, pos, plan)
            force = -torch.autograd.grad(energy, pos)[0]
            force_error.append(float(np.abs(force.numpy() - pred["force_eV_A"][j]).mean()))
            energy_error.append(abs(energy.item() + ck["train_mean_eV"] - pred["energy_eV"][j]))
    return max(force_error), max(energy_error)


def audit(method, seed, data):
    folder = OUT / method / f"seed{seed}"
    m = read(folder / "metrics.json")
    hist = read(folder / "history.json")
    timing = read(folder / "timing.json")
    ck = torch.load(folder / "best.pt", weights_only=True, map_location="cpu")
    ck0 = torch.load(folder / "step0.pt", weights_only=True, map_location="cpu")
    init = reconstruct_initial_field(len(data["species"]), seed)
    assert m["panel"] == PANEL and m["variant"] == method and m["seed"] == ck["seed"] == seed
    assert m["protocol_sha256"] == ck["protocol_sha256"] == ck0["protocol_sha256"] == file_sha(OUT/"protocol.json")
    assert m["manifest_sha256"] == data["manifest_sha"]
    assert ck["variant"] == ck0["variant"] == method
    assert ck["bridge"] == ck0["bridge"] == ("shell_average" if method == "spherical" else "full")
    if method == "spherical":
        assert ck["spherical_settings"] == read(OUT/"protocol.json")["spherical_settings"]
    assert m["data_sha256"] == data["sha"] and m["split_frame_sha256"] == data["split_hash"]
    assert m["radius_graph_sha256"] == data["graph"] and m["checkpoint_sha256"] == file_sha(folder / "best.pt")
    assert m["initial_state_sha256"] == state_fingerprint(init.state_dict()) == ck0["initial_state_sha256"]
    for name, value in init.base.field.state_dict().items():
        assert torch.equal(state_field(ck0)[name], value)
    assert ck0["epoch"] == 0 and ck["elements"] == data["species"].tolist() and ck["cutoff_A"] == 3.
    np.testing.assert_allclose(ck["train_mean_eV"], data["mean_energy"], rtol=0., atol=1.e-10)
    assert m["n_field_parameters"] == sum(p.numel() for p in init.base.field.parameters())
    assert m["n_head_weights"] == 14 * len(data["species"])
    assert [m["n_train"], m["n_val"], m["n_test"]] == [256, 32, 64]
    assert m["adam_lr"] == .003 and m["steps"] == 8 and m["inner_solves"] == len(hist) == 9
    assert [h["step"] for h in hist] == list(range(9))
    assert state_fingerprint(state_field(ck0)) == hist[0]["field_sha256"] and hist[0]["field_delta_l2"] == 0.
    assert len({h["field_sha256"] for h in hist}) == len(hist)
    scores, solver_gaps, ranks = [], [], []
    for i, h in enumerate(hist):
        fit = h["inner"]
        assert fit["n_train"] == 256 and fit["n_weights"] == m["n_head_weights"]
        assert 0 < fit["rank"] <= fit["n_weights"] and 0 <= fit["stationarity"] < 1.e-7
        ranks.append(fit["rank"])
        solver_gaps.append(abs(fit["objective"] - h["train"]["joint_loss"]))
        if i:
            assert h["field_delta_l2"] > 0.
        if i < 8:
            assert np.isfinite(h["profiled_gradient_norm"]) and h["profiled_gradient_norm"] > 0.
        val = h["val"]
        score = val["energy_mae_eV"]/data["e_scale"] + val["force_mae_eV_A"]/data["f_scale"]
        np.testing.assert_allclose(score, val["selection_score"])
        scores.append(score)
    best = int(np.argmin(scores))
    assert best == ck["epoch"] == m["best_step"]
    assert state_fingerprint(state_field(ck)) == ck["field_sha256"] == hist[best]["field_sha256"]
    np.testing.assert_allclose(scores[best], m["splits"]["val"]["selection_score"], rtol=.001, atol=1.e-5)
    metrics, frame_force = predict_errors(folder, data, m["splits"]["test"])
    with np.load(folder / "test_predictions.npz") as pred:
        frame_energy = np.abs(pred["energy_eV"] - data["energy"])
        replay_f, replay_e = replay_three(ck, method, pred)
    assert replay_f < .001 and replay_e < .05, (method, seed, replay_f, replay_e)
    assert 0 < sum(h["inner"]["elapsed_seconds"] for h in hist) < timing["wall_seconds"]
    row = dict(seed=seed, method=method, best_step=best, **metrics, wall_seconds=timing["wall_seconds"],
               train_objective_initial=hist[0]["inner"]["objective"], train_objective_selected=hist[best]["inner"]["objective"],
               val_score_initial=scores[0], val_score_selected=scores[best], selected_field_delta_l2=hist[best]["field_delta_l2"],
               max_inner_stationarity=max(h["inner"]["stationarity"] for h in hist), min_head_rank=min(ranks),
               max_abs_inner_vs_deployed_train_loss=max(solver_gaps), field_sha256=ck["field_sha256"],
               initial_field_sha256=hist[0]["field_sha256"], protocol_sha256=m["protocol_sha256"],
               cpu_replay_max_frame_mean_abs_force_difference=replay_f, cpu_replay_max_energy_difference=replay_e,
               best_sha256=m["checkpoint_sha256"], predictions_sha256=file_sha(folder / "test_predictions.npz"))
    return row, frame_force, frame_energy


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", nargs=2, metavar=("method", "seed"))
    args = parser.parse_args()
    torch.set_num_threads(1)
    data = data_for_audit()
    if args.check:
        method, seed = args.check
        print(audit(method, int(seed), data)[0])
        return
    rows, pairs, by_frame = [], [], []
    for seed in SEEDS:
        full, shell = [audit(method, seed, data) for method in METHODS]
        f, s = full[0], shell[0]
        assert f["initial_field_sha256"] == s["initial_field_sha256"]
        assert f["protocol_sha256"] == s["protocol_sha256"]
        if f["best_step"] and s["best_step"]:
            assert f["field_sha256"] != s["field_sha256"]
        rows.extend((f,s))
        delta_f = shell[1]-full[1]
        delta_e = shell[2]-full[2]
        by_frame.append((delta_f, delta_e))
        pairs.append(dict(seed=seed, full_step=f["best_step"], spherical_step=s["best_step"],
                          shell_minus_full_force_mae_eV_A=float(delta_f.mean()), shell_minus_full_energy_mae_eV=float(delta_e.mean()),
                          frames_lower_force_mae_full=int((delta_f>0).sum()), frames_lower_energy_ae_full=int((delta_e>0).sum())))
    methods = {method: {k: float(np.mean([r[k] for r in rows if r["method"]==method])) for k in
               ("force_mae_eV_A","force_rmse_eV_A","energy_mae_eV","energy_rmse_eV","wall_seconds")} for method in METHODS}
    frames = np.asarray(by_frame)
    result = dict(panel=PANEL, seeds=SEEDS, data_sha256=data["sha"], radius_graph_sha256=data["graph"],
                  protocol_sha256=rows[0]["protocol_sha256"], methods=methods, paired=pairs,
                  shell_minus_full_force_mae_eV_A=float(frames[:,0,:].mean()), shell_minus_full_energy_mae_eV=float(frames[:,1,:].mean()),
                  force_interval=frame_interval(frames[:,0,:]), energy_interval=frame_interval(frames[:,1,:]),
                  interval="95% paired circular four-frame bootstrap on chronological test frames, 4096 draws; conditional on these three initializations and this trajectory window.")
    write_csv(OUT/"summary.csv", rows)
    write_csv(OUT/"paired.csv", pairs)
    frame_rows = [dict(seed=seed, frame_idx=int(frame_id), shell_minus_full_force_mae_eV_A=float(frames[j,0,k]),
                       shell_minus_full_energy_ae_eV=float(frames[j,1,k]))
                  for j,seed in enumerate(SEEDS) for k,frame_id in enumerate(data["frame"][data["te"]])]
    write_csv(OUT/"paired_frames.csv", frame_rows)
    save_json(OUT/"summary.json", result)
    print(result)


if __name__ == "__main__":
    main()
