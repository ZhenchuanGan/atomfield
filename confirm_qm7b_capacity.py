"""Replay fixed capacity-study checkpoints on preassigned, previously unused QM7b molecules."""
import argparse

import numpy as np
import torch

from benchmark_qm7b_tensor import BATCH, DATA, ROOT, SEEDS, build, irreps, pack, save_json
from qm7b_tensor_metrics import score, training_gap_threshold
from qm7b_tensor_ridge import traceless
from summarize_qm7b_tensor import digest, molecule_errors, paired_summary, read_json, stats, write_csv


BASE = ROOT / "results/qm7b_tensor"
CAPACITY = ROOT / "results/qm7b_capacity"
OUT = CAPACITY / "confirmation"
VARIANTS = {
    "field4": ("field", 4, 4, BASE / "field"),
    "painn4": ("painn", 4, 4, BASE / "painn"),
    "field12": ("field", 12, 13, CAPACITY / "field_c12_h13"),
}
MODES = ("frozen", "trained", "refit")


def original_validation_selection():
    choices = {}
    for variant, (_, _, _, folder) in VARIANTS.items():
        choices[variant] = {}
        for seed in SEEDS:
            scores = {}
            for mode in ("trained","refit"):
                m = read_json(folder/mode/f"seed{seed}"/"metrics.json")
                val = m["scores"]["val"]
                se, st = m["target_scales"]
                scores[mode] = val["iso_mae"]/se + val["aniso_frob_mae"]/st
            choice = "trained" if scores["trained"] <= scores["refit"] else "refit"
            choices[variant][seed] = dict(selected=choice, original_validation_scores=scores)
    return choices


@torch.inference_mode()
def predict(model, graphs, count_rows, checkpoint, fit):
    predictions = []
    for offset, g in enumerate(graphs):
        counts = count_rows[offset*BATCH:(offset+1)*BATCH]
        if fit is None:
            h, tensor = irreps(model(*g))
            base = checkpoint["composition"][0] + counts @ checkpoint["composition"][1:]
            base = torch.as_tensor(base, device=h.device, dtype=h.dtype)
            scalar = base + checkpoint["iso_target_scale"]*h/checkpoint["scalar_scale"]
            eye = torch.eye(3, device=h.device, dtype=h.dtype)
            alpha = scalar[:,None,None]*eye + checkpoint["aniso_target_scale"]*tensor/checkpoint["tensor_scale"]
            predictions.append(alpha.double().cpu().numpy())
        else:
            z, _, _, batch = g
            h, tensor = model(*g)
            width = h.shape[-1]
            slots = batch*counts.shape[1]+z
            template = h.double()
            x = template.new_zeros((counts.size,width)).index_add_(0,slots,h.double())
            t = template.new_zeros((counts.size,width,3,3)).index_add_(0,slots,tensor.double())
            x = x.reshape(BATCH,-1).cpu().numpy()
            t = traceless(t.reshape(BATCH,-1,3,3).cpu().numpy())
            scalar_fit = fit["isotropic"]
            iso = scalar_fit["intercept"] + counts @ scalar_fit["count_weights"] + x @ scalar_fit["weights"]
            anis = np.einsum("bkij,k->bij",t,fit["anisotropic"]["weights"])
            predictions.append(iso[:,None,None]*np.eye(3) + anis)
    return np.concatenate(predictions)


def main(device):
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    if device.startswith("cuda"):
        torch.cuda.set_device(device)
    OUT.mkdir(parents=True,exist_ok=True)
    choices = original_validation_selection()
    save_json(OUT/"selection.json",dict(rule="Choose smaller original validation iso_mae/se + "
              "aniso_frob_mae/st between trained and refit for each variant and seed. Exact tie prefers trained.",
              choices=choices))
    data_hash = digest(DATA)
    with np.load(DATA) as data:
        ids, z, coords, alpha = (data[k] for k in ("id","z","pos","alpha"))
    permutation = np.random.default_rng(42).permutation(len(ids))
    train, val, test, new = np.split(permutation[:1664], [512,640,1152])
    assert len(np.unique(ids[np.r_[train,val,test,new]])) == 1664
    with np.load(BASE/"split.npz") as original:
        for key, idx in (("train",train),("val",val),("test",test)):
            np.testing.assert_array_equal(ids[idx], original[key])
    species = np.unique(z[train])
    species = species[species>0]
    counts = np.stack([(z==k).sum(1) for k in species],axis=1)
    np.testing.assert_array_equal(counts.sum(1), (z!=0).sum(1))
    gap = training_gap_threshold(alpha[train])
    graphs = []
    for ix in (test,new):
        graphs.append([pack(z[part],coords[part],species,device) for part in ix.reshape(-1,BATCH)])
    rows, errors, prediction_archive = {}, {}, {"id": ids[new], "alpha_ref":alpha[new]}
    for method, (family,width,head_width,folder) in VARIANTS.items():
        for mode in MODES:
            for seed in SEEDS:
                run = folder/mode/f"seed{seed}"
                ck_path = run/("best.pt" if mode == "trained" else "features.pt")
                metrics = read_json(run/"metrics.json")
                if (metrics["data_sha256"] != data_hash or metrics["family"] != family
                        or metrics["seed"] != seed or metrics["species"] != species.tolist()
                        or metrics["mode"] != mode or metrics["gap_threshold"] != gap):
                    raise ValueError(f"Source mismatch for {run}")
                ck = torch.load(ck_path, map_location="cpu", weights_only=True)
                assert ck["species"] == species.tolist()
                if mode == "trained":
                    assert ck["selected_epoch"] == metrics["best_epoch"]
                model = build(family,"trained" if mode=="trained" else "frozen",species,
                              field_channels=width,head_hidden=head_width)
                model.load_state_dict(ck["model"],strict=True)
                model.to(device).eval().requires_grad_(False)
                pred_old = predict(model,graphs[0],counts[test],ck,metrics.get("fit"))
                with np.load(run/"test_predictions.npz") as reference:
                    np.testing.assert_array_equal(reference["id"],ids[test])
                    diff = pred_old - reference["alpha_pred"]
                    relative = np.linalg.norm(diff)/np.linalg.norm(reference["alpha_pred"])
                if relative > 5e-5:
                    raise ValueError(f"Original checkpoint replay mismatch {run} {relative:.3g}")
                old_scores = score(pred_old,alpha[test],gap_threshold=gap)
                for k, v in old_scores.items():
                    np.testing.assert_allclose(v,metrics["scores"]["test"][k],rtol=1e-4,atol=5e-4)
                pred = predict(model,graphs[1],counts[new],ck,metrics.get("fit"))
                observed = score(pred,alpha[new],gap_threshold=gap)
                key = (method,mode,seed)
                errors[key] = molecule_errors(pred,alpha[new])
                rows[key] = dict(model=method,mode=mode,seed=seed,**observed,
                                 checkpoint_sha256=digest(ck_path),source_metrics_sha256=digest(run/"metrics.json"),
                                 source_test_replay_relative_l2=float(relative),
                                 source_test_replay_max_abs=float(np.abs(diff).max()))
                prediction_archive[f"{method}_{mode}_{seed}"] = pred
    np.savez_compressed(OUT/"predictions.npz",**prediction_archive)
    summary = dict(data_sha256=data_hash,source_primary_split_sha256=digest(BASE/"split.npz"),
                   confirmation_ids=ids[new].tolist(),predictions_sha256=digest(OUT/"predictions.npz"),
                   design="Seed 42 permutation of all original rows [1152:1664]. Reuse saved models, "
                          "normalizations, weights and validation choices. No fitting or model selection.",
                   metric_units="Molecular a0^3 for scalar and tensor errors. Axis errors in degrees.",
                   original_validation_selection=choices,groups={},paired={})
    per_seed = list(rows.values())
    for variant in VARIANTS:
        for seed in SEEDS:
            selected = choices[variant][seed]["selected"]
            rows[variant,"selected",seed] = rows[variant,selected,seed]
            errors[variant,"selected",seed] = errors[variant,selected,seed]
    for method in VARIANTS:
        for mode in (*MODES,"selected"):
            summary["groups"][f"{method}/{mode}"] = {
                k: stats([rows[method,mode,s][k] for s in SEEDS])
                for k in ("iso_mae","aniso_frob_mae","full_frob_mae","aniso_magnitude_mae","axis_median_deg",
                          "axis_selected_count","axis_valid_count")}
    resamples = np.random.default_rng(2026).integers(0,len(new),size=(8192,len(new)))
    pairs = []
    for mode in (*MODES,"selected"):
        for reference in ("field4","painn4"):
            detail, effects = paired_summary((reference,mode),("field12",mode),rows,errors,resamples)
            pairs.extend(detail)
            summary["paired"][f"{reference}/{mode} minus field12/{mode}"] = effects
    summary["paired_intervals"] = "Paired molecule bootstrap conditional on this set and three seeds; positive favors field12."
    write_csv(OUT/"per_seed.csv",per_seed)
    write_csv(OUT/"paired.csv",pairs)
    save_json(OUT/"summary.json",summary)
    print(f"Verified {len(per_seed)} original prediction arrays and evaluated 512 disjoint molecules per model.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device",default="cuda:0")
    main(parser.parse_args().device)
