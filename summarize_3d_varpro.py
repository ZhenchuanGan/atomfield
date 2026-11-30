"""Audit profiled ABB checkpoints and compare paired errors on the original held-out frames."""
import csv
import json

import numpy as np
import torch

from benchmark_3d_varpro import LR, STEPS, ProfiledReadout, frame_predictions
from benchmark_ethane_3d import Configurations, errors, make_model
from benchmark_large_training import file_sha, save_json
from benchmark_torsion_depth import state_digest


def read(path):
    return json.loads(path.read_text())


def baseline(data, seed, model):
    folder = data.root/model/f"seed{seed}"
    meta = read(folder/"metrics.json")
    assert meta["data_sha256"] == data.sha
    assert meta["checkpoint_sha256"] == file_sha(folder/"best.pt")
    with np.load(folder/"predictions.npz") as raw:
        ids = data.ids["test"]
        np.testing.assert_array_equal(ids,raw["ids"])
        test = errors(data,ids,raw["quadratic_energy"],raw["quadratic_force"])
    return meta,test,read(folder/"timing.json")["wall_seconds"]


def audit(data, seed, start, reference):
    folder = data.root/"varpro"/start/f"seed{seed}"
    m = read(folder/"metrics.json")
    history = read(folder/"history.json")
    seconds = read(folder/"timing.json")["wall_seconds"]
    assert m["data_sha256"]==data.sha and m["source_sha256"]==reference["checkpoint_sha256"]
    assert m["seed"]==seed and m["start"]==start and m["lr"]==LR[start]
    assert [m["train_n"],m["val_n"],m["test_n"]] == [72,24,48]
    assert m["outer_updates"]==STEPS and [r["step"] for r in history]==list(range(STEPS+1))
    assert len({r["field_sha256"] for r in history})==STEPS+1
    assert m["initial_field_sha256"]==history[0]["field_sha256"]
    assert all(np.isfinite(r["gradient_norm"]) and r["gradient_norm"]>0 for r in history[:-1])
    assert len({r["inner"]["fixed_penalty"] for r in history})==1
    assert all(r["inner"]["ridge"]==reference["head"]["selected"]["ridge"] for r in history)
    best = min(history,key=lambda r:r["val"]["selection"])
    assert best["step"]==m["best_step"]
    assert max(r["inner"]["stationarity"] for r in history)<1.e-6
    if start=="warm":
        np.testing.assert_allclose(m["splits"]["step0"]["train"]["force_mae_eV_A"],
                                   reference["splits"]["train"]["quadratic"]["force_mae_eV_A"],atol=2.e-6)
    ids = data.ids["test"]
    rows=[]
    with np.load(folder/"test_predictions.npz") as raw:
        np.testing.assert_array_equal(ids,raw["ids"])
        for label,step in (("step0",0),("best",m["best_step"])):
            ck = folder/f"{label}.pt"
            assert file_sha(ck)==m[label+"_sha256"]
            model = ProfiledReadout(make_model(data,"abb").double(),len(data.species))
            model.load_state_dict(torch.load(ck,map_location="cpu",weights_only=True))
            assert state_digest(model.field)==history[step]["field_sha256"]
            if label=="step0":
                torch.manual_seed(seed)
                expected = make_model(data,"abb").double()
                if start=="warm":
                    source = data.root/"abb"/f"seed{seed}"/"best.pt"
                    expected.load_state_dict(torch.load(source,map_location="cpu",weights_only=True))
                assert state_digest(expected)==m["initial_field_sha256"]
            e,f = raw[label+"_energy"],raw[label+"_force"]
            ix = np.array([0,16,31,47])
            replay = frame_predictions(model.requires_grad_(False),data,ids[ix])
            for actual,record in zip(replay,(e,f)):
                np.testing.assert_allclose(actual,record[ix],atol=1.e-8,rtol=1.e-7)
            test = errors(data,ids,e,f)
            end = m["splits"][label]
            for key,v in test.items():
                np.testing.assert_allclose(v,end["test"][key],atol=1.e-9)
            rows.append(dict(method=start+"_"+label,seed=seed,step=step,wall_seconds=seconds if label=="best" else None,
                             train_force_mae_eV_A=end["train"]["force_mae_eV_A"],**test))
    return rows


def main():
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    for molecule in ("h2o2","ethane"):
        data = Configurations("cpu",molecule)
        rows = []
        for seed in (43,44,45):
            abb = None
            for model in ("abb","painn"):
                meta,test,seconds = baseline(data,seed,model)
                rows.append(dict(method=model+"_prior",seed=seed,step=None,wall_seconds=seconds,
                                 train_force_mae_eV_A=meta["splits"]["train"]["quadratic"]["force_mae_eV_A"],**test))
                if model=="abb":
                    abb=meta
            for start in LR:
                rows.extend(audit(data,seed,start,abb))
        out = data.root/"varpro"
        with (out/"paired.csv").open("w",newline="") as file:
            writer = csv.DictWriter(file,fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
        summary = {}
        for name in dict.fromkeys(r["method"] for r in rows):
            group = [r for r in rows if r["method"]==name]
            summary[name] = {k:dict(mean=float(np.mean([r[k] for r in group])),by_seed=[r[k] for r in group])
                             for k in ("train_force_mae_eV_A","energy_mae_eV","force_mae_eV_A","force_rmse_eV_A")}
            summary[name]["selected_steps"] = [r["step"] for r in group]
            if group[0]["wall_seconds"] is not None:
                summary[name]["wall_seconds"] = float(np.mean([r["wall_seconds"] for r in group]))
        save_json(out/"summary.json",summary)


if __name__=="__main__":
    main()
