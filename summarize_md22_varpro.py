"""Audit all 9 MD22 profiled field fits and paired frame-level force improvements."""
import argparse
import csv
import json
from pathlib import Path

import numpy as np
import torch

from benchmark_md22_varpro import OUT, INITIAL, LR, STEPS
from init_field_provenance import reconstruct_initial_field, state_fingerprint
from summarize_field_training_ablation import METRICS, labels, predict_errors, write_csv
from summarize_quadratic_replication import PANELS, ROOT, SEEDS, digest, read


def evaluation_row(panel, seed, method, folder, reference, data, wall, filename="test_predictions.npz"):
    values, frame_errors = predict_errors(folder, data, reference, filename)
    return dict(panel=panel, seed=seed, method=method, wall_seconds=None if wall is None else float(wall),
                **{"test_"+k:v for k,v in values.items()},
                prediction_sha256=digest(folder/filename)), frame_errors


def audit(panel, seed, data, archived):
    run = OUT/panel/f"seed{seed}"
    base = INITIAL/panel/f"seed{seed}"/"quadratic"
    metrics, hist = read(run/"metrics.json"), read(run/"history.json")
    ck = torch.load(run/"best.pt", weights_only=True, map_location="cpu")
    ref = read(base/"metrics.json")
    ref_state = reconstruct_initial_field(len(data["species"]),seed)
    fp = state_fingerprint(ref_state.state_dict())
    assert ref["initial_state_sha256"] == fp == metrics["initial_state_sha256"] == ck["initial_state_sha256"]
    assert ref["split_frame_sha256"] == metrics["split_frame_sha256"] == data["split_hashes"]
    assert ref["data_sha256"] == metrics["data_sha256"] == data["sha"]
    assert metrics["baseline_checkpoint_sha256"] == digest(base/"refit.pt")
    assert metrics["checkpoint_sha256"] == digest(run/"best.pt")
    assert metrics["seed"] == ck["seed"] == seed and metrics["panel"] == panel
    assert metrics["steps"] == STEPS and metrics["adam_lr"] == LR and metrics["inner_solves"] == len(hist) == STEPS+1
    assert [metrics["n_train"],metrics["n_val"],metrics["n_test"]] == [256,32,64]
    assert ck["readout"] == "element" and ck["training_model"] == "profiled_quadratic" and ck["cutoff_A"] == 3.
    assert ck["elements"] == data["species"].tolist() and metrics["n_head_weights"] == len(ck["elements"])*14
    np.testing.assert_allclose(ck["train_mean_eV"],data["mean_energy"],rtol=0.,atol=1.e-10)
    nfield = sum(p.numel() for p in ref_state.base.field.parameters())
    assert metrics["n_field_parameters"] == nfield
    assert [step["step"] for step in hist] == list(range(STEPS+1))
    assert hist[0]["field_delta_l2"] == 0 and hist[0]["field_sha256"] == state_fingerprint(ref_state.base.field.state_dict())
    gaps, stationarity, scores = [], [], []
    for i,h in enumerate(hist):
        fit = h["inner"]
        assert fit["n_train"] == 256 and fit["n_weights"] == metrics["n_head_weights"]
        assert 0 < fit["rank"] <= fit["n_weights"]
        assert 0 <= fit["stationarity"] < 1e-7
        assert fit["objective"] > 0.
        gaps.append(abs(fit["objective"]-h["train"]["joint_loss"]))
        stationarity.append(fit["stationarity"])
        if i:
            assert h["field_delta_l2"] > 0 and h["field_sha256"] != hist[i-1]["field_sha256"]
        if i<STEPS:
            assert np.isfinite(h["profiled_gradient_norm"]) and h["profiled_gradient_norm"] > 0
        else:
            assert h["profiled_gradient_norm"] is None
        val = h["val"]
        score=val["energy_mae_eV"]/data["e_scale"]+val["force_mae_eV_A"]/data["f_scale"]
        np.testing.assert_allclose(score,val["selection_score"])
        scores.append(score)
    np.testing.assert_allclose(hist[0]["train"]["joint_loss"],ref["splits"]["train"]["joint_loss"],rtol=.002,atol=.001)
    for k,atol in (("force_mae_eV_A",.001),("energy_mae_eV",.003)):
        np.testing.assert_allclose(hist[0]["val"][k],ref["splits"]["val"][k],rtol=.002,atol=atol)
    chosen=int(np.argmin(scores))
    assert ck["epoch"]==metrics["best_step"]==chosen
    field={k[len("base.field."):]:v for k,v in ck["state_dict"].items() if k.startswith("base.field.")}
    assert state_fingerprint(field) == ck["field_sha256"] == hist[chosen]["field_sha256"]
    np.testing.assert_allclose(metrics["splits"]["val"]["selection_score"],scores[chosen],rtol=.001,atol=1e-5)

    new, new_f = evaluation_row(panel,seed,"profiled",run,metrics["splits"]["test"],data,read(run/"timing.json")["wall_seconds"])
    initial = read(run/"step0_replay.json")
    assert initial["step0_sha256"] == digest(run/"step0.pt")
    assert initial["selected_sha256"] == metrics["checkpoint_sha256"]
    assert initial["data_sha256"] == metrics["data_sha256"] and initial["seed"] == seed
    old, old_f = evaluation_row(panel,seed,"initial_quadratic",run,initial["scores"],data,None,"step0_test_predictions.npz")
    historical,_ = evaluation_row(panel,seed,"historical_initial_quadratic",base,ref["splits"]["test"],data,read(base/"timing.json")["wall_seconds"])
    assert old["prediction_sha256"] == initial["prediction_sha256"]
    assert historical["prediction_sha256"] == initial["original_prediction_sha256"]
    rows = [old, new, historical]
    for name in ("linear_trained_ls","joint_trained_ls","painn"):
        oldrow=archived[panel,seed,name]
        folder=ROOT/oldrow["source"]
        ro={k:float(oldrow["test_"+k]) for k in METRICS}
        verified,_=evaluation_row(panel,seed,name,folder,ro,data,oldrow["wall_s"])
        assert verified["prediction_sha256"] == oldrow["test_predictions_sha256"]
        rows.append(verified)
    raw_improvement=old_f-new_f
    raw_energy_delta=old["test_energy_mae_eV"]-new["test_energy_mae_eV"]
    # A selected initial checkpoint is exactly the same predictor (also verified during replay).
    improvement=np.zeros_like(raw_improvement) if chosen==0 else raw_improvement
    energy_delta=0. if chosen==0 else raw_energy_delta
    pair=dict(panel=panel,seed=seed,best_step=chosen,train_force_delta=hist[0]["train"]["force_mae_eV_A"]-hist[chosen]["train"]["force_mae_eV_A"],
              train_profile_improvement=float(hist[0]["inner"]["objective"]-hist[chosen]["inner"]["objective"]),
              val_score_improvement=float(scores[0]-scores[chosen]), val_force_delta=hist[0]["val"]["force_mae_eV_A"]-hist[chosen]["val"]["force_mae_eV_A"],
              test_force_delta=float(improvement.mean()),test_energy_delta=energy_delta,
              raw_replay_test_force_delta=float(raw_improvement.mean()),raw_replay_test_energy_delta=raw_energy_delta,
              historical_vs_matched_initial_mae_force_delta=historical["test_force_mae_eV_A"]-old["test_force_mae_eV_A"],
              historical_mean_abs_prediction_force_deviation=initial["historical_mean_abs_prediction_force_deviation"],
              historical_mean_abs_prediction_energy_deviation=initial["historical_mean_abs_prediction_energy_deviation"],
              sign_from_field_if_selected=0 if chosen==0 else int(np.sign(improvement.mean())),
              largest_profile_vs_deployed_train_objective_gap=max(gaps),largest_stationarity=max(stationarity),
              minimum_head_rank=min(h["inner"]["rank"] for h in hist),maximum_head_rank=max(h["inner"]["rank"] for h in hist),
              checkpoint_sha256=metrics["checkpoint_sha256"],history_sha256=digest(run/"history.json"))
    return rows,pair,improvement


def frame_interval(values):
    x=np.stack(values)
    assert x.shape==(3,64)
    rng=np.random.default_rng(20261128)
    starts=rng.integers(0,64,size=(4096,16))
    idx=((starts[:,:,None]+np.arange(4))%64).reshape(-1,64)
    draws=x[:,idx].mean(-1)
    return np.quantile(draws.mean(0),[.025,.975]).tolist()


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check",nargs=2,metavar=("panel","seed"))
    args=parser.parse_args()
    with (ROOT/"results/quadratic_end_to_end/summary.csv").open() as stream:
        archived={(r["panel"],int(r["seed"]),r["method"]):r for r in csv.DictReader(stream)}
    if args.check:
        panel,seed=args.check
        rows,p,_=audit(panel,int(seed),labels(panel),archived)
        print(json.dumps(dict(rows=rows,paired=p),indent=2))
        return
    rows,pairs,summary=[],[],{}
    for panel in PANELS:
        data=labels(panel)
        frames=[]
        for seed in SEEDS:
            r,p,d=audit(panel,seed,data,archived)
            rows.extend(r); pairs.append(p); frames.append(d)
        summary[panel]=dict(methods={},initial_minus_profiled_by_seed=[float(f.mean()) for f in frames],
                            initial_minus_profiled_mean=float(np.mean(frames)),
                            frame_bootstrap_interval=frame_interval(frames))
        for method in dict.fromkeys(r["method"] for r in rows):
            sample=[r for r in rows if r["panel"]==panel and r["method"]==method]
            summary[panel]["methods"][method] = {k:(None if sample[0][k] is None else float(np.mean([r[k] for r in sample]))) for k in
                ("test_force_mae_eV_A","test_force_rmse_eV_A","test_energy_mae_eV","wall_seconds")}
    write_csv(OUT/"summary.csv",rows)
    write_csv(OUT/"paired.csv",pairs)
    result=dict(panels=summary,gradient_check=read(OUT/"gradient_check.json"),
                seeds=list(SEEDS),train=256,val=32,test=64,updates=STEPS,lr=LR,
                by_seed_improved=sum(p["sign_from_field_if_selected"]==1 for p in pairs),
                unchanged_field=sum(p["best_step"]==0 for p in pairs),
                comparison="Paired improvement is same-solver step-zero error minus validation-selected error. Selecting step zero contributes zero field gain. Historical frozen-initial timing uses a separate fresh process.",
                interval="95% paired circular block bootstrap (4 successive test frames, 4096 draws), conditional on these seeds/splits.")
    tmp=OUT/"summary.tmp";tmp.write_text(json.dumps(result,indent=2,allow_nan=False)+"\n");tmp.replace(OUT/"summary.json")


if __name__=="__main__":
    main()
