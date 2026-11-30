"""Audit the parameter-matched QM7b comparison on individual held-out molecules."""
import hashlib
import json

import numpy as np
import torch

from qm7b_tensor_metrics import score, training_gap_threshold
from init_field_provenance import state_fingerprint
from qm7b_field_tensor import FieldTensorFeatures
from summarize_qm7b_tensor import (
    DATA, OUT as OLD, ROOT, SEEDS, digest, molecule_errors, paired_summary, read_json,
    stats, verify_refit, write_csv,
)


OUT = ROOT / "results/qm7b_capacity"
WIDE = "field_c12_h13"
RUNS = {
    "field_c4": (OLD/"field", "field", 4, 98, 143),
    "painn_c4": (OLD/"painn", "painn", 4, 944, 1026),
    WIDE: (OUT/WIDE, "field", 12, 674, 1025),
}
MODES = ("frozen", "trained", "refit")


def expected_graph_digest(numbers, positions, rows):
    """Reconstruct the exact directed edges from raw coordinates, independently of the runner."""
    digest_graph = hashlib.sha256()
    for start in range(0, len(rows), 8):
        offset, edges = 0, []
        for i in rows[start:start + 8]:
            xyz = positions[i, numbers[i] != 0]
            delta = xyz[:, None] - xyz[None, :]
            mask = np.einsum("ijk,ijk->ij", delta, delta) < 3.0**2
            np.fill_diagonal(mask, False)
            edges.append(np.stack(np.nonzero(mask)) + offset)
            offset += len(xyz)
        digest_graph.update(np.concatenate(edges, axis=1).astype("<i8").tobytes())
    return digest_graph.hexdigest()


def order_digest(seed):
    rng = np.random.default_rng(seed)
    order = hashlib.sha256()
    for _ in range(24):
        order.update(rng.permutation(64).astype("<i8").tobytes())
    return order.hexdigest()


def references():
    with np.load(DATA) as source:
        target, numbers, positions, ids = [source[k] for k in ("alpha","z","pos","id")]
    assert digest(DATA) == read_json(DATA.with_suffix(".json"))["output_sha256"]
    subset = np.random.default_rng(42).permutation(len(ids))[:1152]
    tr, va, te = np.split(subset, [512,640])
    with np.load(OLD/"split.npz") as stored:
        for split, expected in zip(("train","val","test"), (tr,va,te)):
            np.testing.assert_array_equal(stored[split], ids[expected])
    species = np.unique(numbers[tr])
    species = species[species > 0]
    counts = np.column_stack([np.ones(len(ids))] + [(numbers == z).sum(1) for z in species])
    iso = target.trace(axis1=1,axis2=2)/3
    t = target - iso[:,None,None]*np.eye(3)
    base = counts @ np.linalg.lstsq(counts[tr], iso[tr], rcond=None)[0]
    scale = [np.sqrt(np.mean((base[tr]-iso[tr])**2)), np.sqrt((t[tr]**2).sum((1,2)).mean())]
    threshold = training_gap_threshold(target[tr])
    chlorine = (numbers==17).any(1)
    return dict(target=target[te], ids=ids[te], scale=scale, gap=threshold,
                chlorine=chlorine[te], chlorine_count={name:int(chlorine[idx].sum())
                    for name, idx in (("train",tr),("val",va),("test",te))},
                split_digest=digest(OLD/"split.npz"), data_digest=digest(DATA),
                graph_digest=expected_graph_digest(numbers,positions,subset), species=species.tolist(),
                composition=score(base[te,None,None]*np.eye(3),target[te],gap_threshold=threshold))


def verify_run(label, mode, seed, ref):
    folder, family, width, backbone_params, native_params = RUNS[label]
    run = folder/mode/f"seed{seed}"
    saved, timing = read_json(run/"metrics.json"), read_json(run/"timing.json")
    assert (saved["family"], saved["mode"], saved["seed"]) == (family, mode, seed)
    assert saved["data_sha256"] == ref["data_digest"] and saved["split_sha256"] == ref["split_digest"]
    assert saved["radius_graph_sha256"] == ref["graph_digest"]
    assert saved["species"] == ref["species"] and (saved["cutoff_A"], saved["batch"]) == (3.0, 8)
    np.testing.assert_allclose(saved["target_scales"], ref["scale"], atol=1.e-10, rtol=1.e-10)
    np.testing.assert_allclose(saved["gap_threshold"], ref["gap"], atol=1.e-10)
    assert (saved["device_name"],saved["cpu_affinity"]) == ("NVIDIA GeForce RTX 4090", [10])
    assert saved["n_parameters"] == (native_params if mode == "trained" else backbone_params)
    if label == WIDE:
        assert saved["field_channels"] == width and saved["head_hidden"] == 13
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(seed)
            initial_sha = state_fingerprint(FieldTensorFeatures(len(ref["species"]), channels=width).state_dict())
        assert saved["initial_feature_sha256"] == initial_sha
        if mode == "frozen":
            initial = torch.load(run/"features.pt", map_location="cpu", weights_only=True)["model"]
            assert state_fingerprint(initial) == initial_sha
    for key, value in ref["composition"].items():
        if value is None:
            assert saved["counts_control"][key] is None
        else:
            np.testing.assert_allclose(saved["counts_control"][key], value)

    with np.load(run/"test_predictions.npz") as npz:
        predicted, rotation, rotated = [npz[k] for k in ("alpha_pred","rotation","rotated_pred")]
        np.testing.assert_array_equal(npz["id"],ref["ids"])
    np.testing.assert_allclose(rotation@rotation.swapaxes(1,2),np.broadcast_to(np.eye(3),rotation.shape),atol=5.e-7)
    np.testing.assert_allclose(np.linalg.det(rotation),1,atol=5.e-7)
    reference = rotation @ predicted[:len(rotation)] @ rotation.swapaxes(1,2)
    relative_error = float(np.linalg.norm(rotated-reference)/np.linalg.norm(reference))
    np.testing.assert_allclose(relative_error,saved["relative_rotation_error"],atol=1.e-12)
    assert relative_error < 1.e-4
    metrics = score(predicted, ref["target"], gap_threshold=ref["gap"])
    for key, value in metrics.items():
        np.testing.assert_allclose(saved["scores"]["test"][key],value,rtol=1.e-6,atol=1.e-6)
    errors = molecule_errors(predicted, ref["target"])
    for key,value in errors.items():
        np.testing.assert_allclose(value.mean(),metrics[key],atol=1.e-9)
    fit_slopes, epoch = None, None
    if mode == "trained":
        assert (saved["epochs"],saved["updates"],saved["lr"]) == (24,1536,.003)
        hist = read_json(run/"history.json")
        np.testing.assert_array_equal([rec["epoch"] for rec in hist],np.arange(25))
        for rec in hist:
            selection = rec["iso_mae"]/ref["scale"][0] + rec["aniso_frob_mae"]/ref["scale"][1]
            np.testing.assert_allclose(rec["selection"],selection,atol=1.e-10)
        epoch = min(hist, key=lambda rec:rec["selection"])["epoch"]
        assert saved["best_epoch"] == epoch
        ck_file = run/"best.pt"
        ck = torch.load(ck_file,map_location="cpu",weights_only=True)
        assert ck["selected_epoch"] == epoch and ck["species"] == ref["species"]
        np.testing.assert_allclose([ck["iso_target_scale"],ck["aniso_target_scale"]],ref["scale"])
        assert min(ck["scalar_scale"],ck["tensor_scale"]) > 0
        if label == WIDE:
            assert saved["train_order_sha256"] == order_digest(seed)
            assert sum(t.numel() for t in ck["model"].values()) == native_params
            assert ck["model"]["head.0.weight"].shape == (13,12) and ck["model"]["head.2.weight"].shape == (13,13)
    else:
        fit = saved["fit"]
        slopes = len(ref["species"])*width
        for component in ("isotropic","anisotropic"):
            part = fit[component]
            assert len(part["weights"]) == slopes
            np.testing.assert_allclose(fit["ridge_grid"],np.logspace(-6,2,9))
            best = int(np.argmin(part["validation_errors"]))
            assert fit["ridge_grid"][best] == part["ridge"]
        fit_slopes = 2*slopes + len(ref["species"]) + 1
        ck_file = run/"features.pt"
        if mode == "refit":
            verify_refit(run,saved,timing)
            epoch = saved["parent_epoch"]
    wall = timing["wall_seconds"]
    total = timing.get("cumulative_wall_seconds",wall)
    assert 0 < wall <= total
    chlorine = ref["chlorine"]
    row = dict(model=label, mode=mode, seed=seed, native_parameters=native_params,
               aniso_chlorine=float(errors["aniso_frob_mae"][chlorine].mean()),
               aniso_no_chlorine=float(errors["aniso_frob_mae"][~chlorine].mean()),
               backbone_parameters=backbone_params, fitted_ridge_coefficients=fit_slopes,
               best_epoch=epoch, wall_seconds=total, worker_wall_seconds=wall,
               peak_MiB=saved["peak_MiB"], relative_rotation_error=relative_error,
               checkpoint_sha256=digest(ck_file), predictions_sha256=digest(run/"test_predictions.npz"),
               **metrics)
    return row, errors


def audit():
    ref = references()
    rows, errors = {}, {}
    for model in RUNS:
        for mode in MODES:
            for seed in SEEDS:
                key = model, mode, seed
                rows[key], errors[key] = verify_run(*key,ref)
    report = dict(seeds=list(SEEDS), splits=dict(train=512, validation=128, test=512),
                  data_sha256=ref["data_digest"],split_sha256=ref["split_digest"],
                  radius_graph_sha256=ref["graph_digest"],species=ref["species"],
                  target_scales=np.asarray(ref["scale"]).tolist(), gap_threshold=ref["gap"],
                  training_order_sha256={s:order_digest(s) for s in SEEDS},
                  training_order="Wide logs are verified; historical minibatch order is reconstructed from the "
                                 "same runner algorithm and seed because those logs did not save order digests.",
                  baseline=ref["composition"], chlorine_molecule_counts=ref["chlorine_count"],
                  time_convention="Full process wall time. Refit totals add measured parent training and readout refit.",
                  ci_convention="Paired 95% bootstrap intervals resample the same 512 held-out molecules across "
                                "all three seeds, conditional on this split and the three initializations.",
                  models={},paired={})
    metrics = ["iso_mae","aniso_frob_mae","full_frob_mae","aniso_magnitude_mae","axis_median_deg",
               "axis_selected_count","axis_valid_count","wall_seconds","worker_wall_seconds","peak_MiB",
               "relative_rotation_error","native_parameters","fitted_ridge_coefficients","best_epoch",
               "aniso_chlorine","aniso_no_chlorine"]
    for label in RUNS:
        for mode in MODES:
            selected = [rows[label,mode,s] for s in SEEDS]
            report["models"][f"{label}/{mode}"] = {k:stats([r[k] for r in selected]) for k in metrics}
    comparisons = [((model,mode),(WIDE,mode)) for model in ("field_c4","painn_c4") for mode in MODES]
    comparisons += [((model,"frozen"),(model,"refit")) for model in RUNS]
    comparisons += [((WIDE,"trained"),(WIDE,"refit"))]
    samples = np.random.default_rng(2026).integers(0,len(ref["ids"]),size=(8192,len(ref["ids"])))
    pairs = []
    for before, after in comparisons:
        records, effect = paired_summary(before,after,rows,errors,samples)
        pairs.extend(records)
        for key in ("axis_median_deg","aniso_magnitude_mae","wall_seconds"):
            effect[key] = stats([rows[(*before,s)][key]-rows[(*after,s)][key] for s in SEEDS])
        report["paired"]["/".join(before)+" minus "+"/".join(after)] = effect
    OUT.mkdir(exist_ok=True,parents=True)
    write_csv(OUT/"summary.csv",list(rows.values()))
    write_csv(OUT/"paired.csv",pairs)
    (OUT/"summary.json").write_text(json.dumps(report,indent=2,allow_nan=False)+"\n")
    print(f"Verified {len(rows)} checkpoints on {len(ref['ids'])} test molecules.")
    return report


if __name__ == "__main__":
    audit()
