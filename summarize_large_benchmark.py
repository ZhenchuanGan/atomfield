"""Verify held-out predictions and collect full-job time and accuracy for the large-system sweep."""
import csv
import hashlib
import json
from pathlib import Path

import numpy as np


ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data" / "large_benchmark"
RESULTS = ROOT / "results" / "large_benchmark"
MODELS = ("field_shared", "field_distinct", "painn", "nequip_l1")
PANELS = {
    "aspirin": MODELS,
    "ala3": (*MODELS, "nequip_l2"),
    "stachyose": MODELS,
    "nanotube": (*MODELS, "nequip_l2", "nequip_l3"),
    "ala3_256": (*MODELS, "nequip_l2"),
}


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def rows_for_panel(panel, models):
    file = DATA / f"{panel}.npz"
    manifest = json.loads(file.with_suffix(".json").read_text())
    assert manifest["subset_sha256"] == digest(file)
    with np.load(file) as data:
        tr, va, te = (data[s + "_idx"] for s in ("train", "val", "test"))
        frame = data["frame_idx"]
        assert frame[tr].max() < frame[va].min() <= frame[va].max() < frame[te].min()
        assert len(np.unique(frame)) == len(frame)
        test_ids = frame[te]
        atoms = len(data["z"])
        test_e = data["energy"][te]
        test_f = data["force"][te]
        mean_e = data["energy"][tr].mean()
    order = hashlib.sha256()
    rng = np.random.default_rng(43)
    for _ in range(16):
        order.update(frame[rng.permutation(tr)].astype("<i8").tobytes())

    for model in models:
        folder = RESULTS / panel / model
        metrics = json.loads((folder / "metrics.json").read_text())
        history = json.loads((folder / "history.json").read_text())
        timing = json.loads((folder / "timing.json").read_text())
        assert metrics["data_sha256"] == manifest["subset_sha256"]
        assert metrics["checkpoint_sha256"] == digest(folder / "best.pt")
        assert metrics["train_order_sha256"] == order.hexdigest()
        assert metrics["updates"] == 16 * len(tr)
        assert metrics["split_size"] == dict(train=len(tr), val=len(va), test=len(te))
        assert len(history) == metrics["epochs"] == 16
        assert metrics["selected_epoch"] == min(history, key=lambda h: h["val"]["selection_score"])["epoch"]
        assert metrics["model"] == model and metrics["atoms"] == atoms
        assert metrics["device"] == "cuda:0" and metrics["cpu_affinity"] == [10]
        assert metrics["batch_size"] == 1 and metrics["seed"] == 43
        assert metrics["adam_lr"] == .003 and metrics["cutoff_A"] == 3.
        assert metrics["fp32_tf32"] is False
        assert timing["wall_seconds"] >= metrics["fit_wall_s"] > 0
        with np.load(folder / "test_predictions.npz") as pred:
            np.testing.assert_array_equal(pred["frame_idx"], test_ids)
            pred_e, pred_f = pred["energy_eV"], pred["force_eV_A"].astype(np.float64)
        assert pred_e.shape == test_e.shape and pred_f.shape == test_f.shape
        e_mae, f_mae = np.abs(pred_e - test_e).mean(), np.abs(pred_f - test_f).mean()
        baseline_e, baseline_f = np.abs(test_e - mean_e).mean(), np.abs(test_f).mean()
        for reported, actual in ((metrics["test"], (e_mae, f_mae)),
                                 (metrics["test_mean_energy_zero_force"], (baseline_e, baseline_f))):
            np.testing.assert_allclose([reported["energy_mae_eV"], reported["force_mae_eV_A"]],
                                       actual, rtol=1e-8, atol=1e-10)
        force_norm = np.linalg.norm(pred_f)
        ref_norm = np.linalg.norm(test_f)
        yield dict(panel=panel, atoms=atoms, model=model, train=len(tr), val=len(va), test=len(te),
                   params=metrics["params"], updates=metrics["updates"], selected_epoch=metrics["selected_epoch"],
                   wall_s=timing["wall_seconds"], peak_tensor_MiB=metrics["peak_tensor_MiB"],
                   energy_MAE_eV=e_mae, force_MAE_eV_A=f_mae,
                   baseline_energy_MAE_eV=baseline_e, baseline_force_MAE_eV_A=baseline_f,
                   predicted_reference_force_norm_ratio=force_norm / ref_norm,
                   force_cosine=np.vdot(pred_f, test_f) / (force_norm * ref_norm) if force_norm else np.nan)


if __name__ == "__main__":
    with np.load(DATA / "ala3_256.npz") as big, np.load(DATA / "ala3.npz") as small:
        assert not np.intersect1d(big["frame_idx"], small["frame_idx"]).size
    rows = [row for panel, models in PANELS.items() for row in rows_for_panel(panel, models)]
    tmp = RESULTS / "summary.csv.tmp"
    with tmp.open("w", newline="") as output:
        writer = csv.DictWriter(output, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)
    tmp.replace(RESULTS / "summary.csv")
    print(f"Verified {len(rows)} runs in {len(PANELS)} panels.")
