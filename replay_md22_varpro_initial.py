"""After model selection, replay every step-zero profiled head on the held-out MD22 frames."""
import argparse
import csv
import json

import numpy as np
import torch

from benchmark_md22_varpro import INITIAL, OUT, PANELS, SEEDS, Panel
from benchmark_large_training import file_sha, save_json
from export_large_quadratic import load_model
from extract_large_readout import radius_edges
from init_field_provenance import reconstruct_initial_field, state_fingerprint


def replay(name, device):
    panel=Panel(name,device)
    idx=panel.splits["test"]
    plans=None
    for seed in SEEDS:
        folder=OUT/name/f"seed{seed}"
        best=torch.load(folder/"best.pt",map_location="cpu",weights_only=True)
        ck=torch.load(folder/"step0.pt",map_location="cpu",weights_only=True)
        completed=json.loads((folder/"metrics.json").read_text())
        history=json.loads((folder/"history.json").read_text())
        assert completed["best_step"]==best["epoch"]==int(np.argmin([h["val"]["selection_score"] for h in history]))
        assert file_sha(folder/"best.pt")==completed["checkpoint_sha256"]
        assert ck["epoch"]==0 and ck["seed"]==seed and ck["elements"]==panel.elements.tolist()
        orig=reconstruct_initial_field(len(panel.elements),seed)
        if state_fingerprint(orig.state_dict())!=ck["initial_state_sha256"]:
            raise ValueError("Step zero initialization differs from historical seed")
        for name_in_field,value in orig.base.field.state_dict().items():
            assert torch.equal(ck["state_dict"]["base.field."+name_in_field],value)
        model=load_model(ck,device)
        if plans is None:
            plans={i:model.prepare_topology(panel.z,radius_edges(panel.xyz[i],3.,device)) for i in idx}
        metrics, e, f=panel.evaluate(model,plans,"test")
        filename=folder/"step0_test_predictions.npz"
        np.savez_compressed(filename,frame_idx=panel.ids[idx],energy_eV=e+panel.reference,force_eV_A=f)
        historical=INITIAL/name/f"seed{seed}"/"quadratic/test_predictions.npz"
        with np.load(historical) as old:
            np.testing.assert_array_equal(old["frame_idx"],panel.ids[idx])
            de=e+panel.reference-old["energy_eV"]
            df=f.astype(np.float64)-old["force_eV_A"]
        with np.load(folder/"test_predictions.npz") as selected:
            np.testing.assert_array_equal(selected["frame_idx"],panel.ids[idx])
            fm=abs(f.astype(np.float64)-panel.force[idx]).mean((1,2))
            selected_force=abs(selected["force_eV_A"].astype(np.float64)-panel.force[idx]).mean((1,2))
            selected_energy=abs(selected["energy_eV"]-(panel.e[idx]+panel.reference))
        with (folder/"step0_paired_frames.csv").open("w",newline="") as stream:
            writer=csv.writer(stream)
            writer.writerow(("frame_idx","matched_initial_minus_selected_force_mae_eV_A","matched_initial_minus_selected_energy_ae_eV",
                             "matched_initial_minus_historical_energy_prediction_eV","matched_initial_vs_historical_mean_abs_force_prediction_eV_A"))
            writer.writerows(zip(panel.ids[idx],fm-selected_force,abs(e-panel.e[idx])-selected_energy,de,abs(df).mean((1,2))))
        if completed["best_step"]==0:
            for k,w in ck["state_dict"].items():
                assert torch.equal(w,best["state_dict"][k])
        save_json(folder/"step0_replay.json",dict(split="test",data_sha256=file_sha(panel.path),seed=seed,
                  step0_sha256=file_sha(folder/"step0.pt"),selected_sha256=file_sha(folder/"best.pt"),
                  prediction_sha256=file_sha(filename),original_prediction_sha256=file_sha(historical),
                  historical_mean_abs_prediction_energy_deviation=float(np.abs(de).mean()),
                  historical_mean_abs_prediction_force_deviation=float(np.abs(df).mean()),
                  historical_max_abs_prediction_force_deviation=float(np.abs(df).max()),scores=metrics))
        print(name,seed,metrics["force_mae_eV_A"],"historical |Δprediction|",np.abs(df).mean(),flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--panel",choices=PANELS)
    p.add_argument("--device",default="cuda:0")
    args=p.parse_args()
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=False
    torch.cuda.set_device(args.device)
    for panel_name in ((args.panel,) if args.panel else PANELS):
        replay(panel_name,args.device)
