"""Export fitted quadratic heads and compare energy gradients with the feature-based predictions."""
import json
from pathlib import Path

import numpy as np
import torch

from benchmark_large_training import file_sha, save_json
from extract_large_readout import radius_edges
from large_field_energy import build_large_field


ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data/large_benchmark/ala3_256.npz"
SOURCE = ROOT / "results/large_benchmark/ala3_256"
FITS = ROOT / "results/large_quadratic/fits"


def double_linear_head(model):
    model.base.readout.double()
    model.base.element_bias.double()
    model.offset = torch.nn.Parameter(model.offset.detach().double())


def load_model(checkpoint, device):
    width = checkpoint["model"].removeprefix("field_")
    if checkpoint.get("bridge") == "shell_average":
        from md22_spherical_field import SphericalAtomField
        model = SphericalAtomField(len(checkpoint["elements"]), **checkpoint["spherical_settings"])
    else:
        channels = checkpoint["state_dict"]["base.readout.weight"].shape[1]
        model = build_large_field(len(checkpoint["elements"]), width, readout=checkpoint["readout"], channels=channels)
    if checkpoint["readout"] == "linear" and checkpoint["state_dict"]["base.readout.weight"].dtype == torch.float64:
        double_linear_head(model)
    model.base.field.cutoff = float(checkpoint.get("cutoff_A", model.base.field.cutoff))
    model.load_state_dict(checkpoint["state_dict"])
    return model.to(device).eval().requires_grad_(False)


def set_head(model, head, counts):
    weights = torch.as_tensor(head["weights"], dtype=torch.float64)
    channels = model.base.readout.in_features
    n_linear = len(counts) * channels
    linear = weights[:n_linear].reshape(-1, channels)
    n_quad = 0 if model.quadratic_weights is None else model.quadratic_weights.numel()
    assert weights.numel() == n_linear + n_quad
    with torch.no_grad():
        model.base.readout.weight.copy_(linear[-1:])
        model.offset.copy_(linear[:-1] - linear[-1])
        if model.quadratic_weights is not None:
            model.quadratic_weights.copy_(weights[n_linear:].reshape_as(model.quadratic_weights))
        biases = model.base.element_bias.weight[:, 0]
        old_bias = float(biases.cpu().numpy() @ counts)
        biases.add_((head["relative_intercept_eV"] - old_bias) / counts.sum())


def export(source, width, kind, fit, elements, counts):
    parent = torch.load(source, weights_only=True, map_location="cpu")
    assert parent["elements"] == elements.tolist()
    model = build_large_field(len(elements), width.removeprefix("field_"), readout=kind)
    missing, extra = model.load_state_dict(parent["state_dict"], strict=False)
    assert missing == ["quadratic_weights"] and not extra
    set_head(model, fit["models"][kind], counts)
    return {**parent, "readout": kind, "state_dict": model.state_dict(),
            "parent_sha256": file_sha(source), "fit_sha256": file_sha(FITS / width / "fit.json"),
            "bias_gauge": "equal per-atom shift at fixed composition"}


def run(width):
    device = "cuda:0"
    source = SOURCE / width / "best.pt"
    out = FITS / width
    fit = json.loads((out / "fit.json").read_text())
    with np.load(DATA) as data:
        xyz, frame = data["pos"], data["frame_idx"]
        elements, types, counts = np.unique(data["z"], return_inverse=True, return_counts=True)
        splits = {s: data[s + "_idx"] for s in ("val", "test")}
    metrics = json.loads((SOURCE / width / "metrics.json").read_text())
    assert metrics["data_sha256"] == file_sha(DATA)
    assert metrics["checkpoint_sha256"] == file_sha(source)
    z = torch.as_tensor(types, device=device)
    checks = {}
    with np.load(out / "predictions.npz") as pred:
        np.testing.assert_array_equal(pred["frame_idx"], frame)
        for kind in ("tied", "element"):
            checkpoint = export(source, width, kind, fit, elements, counts)
            tmp = out / f"{kind}.tmp"
            torch.save(checkpoint, tmp)
            model = load_model(torch.load(tmp, weights_only=True, map_location="cpu"), device)
            by_split = {}
            for split, ids in splits.items():
                energies, forces = [], []
                for i in ids:
                    p = torch.tensor(xyz[i], device=device, dtype=torch.float32, requires_grad=True)
                    edges = radius_edges(xyz[i], checkpoint["cutoff_A"], device)
                    energy = model(z, p, edges)
                    forces.append((-torch.autograd.grad(energy, p)[0]).cpu().numpy())
                    energies.append(energy.item() + checkpoint["train_mean_eV"])
                de = np.asarray(energies) - pred[f"{kind}_energy_eV"][ids]
                df = np.asarray(forces) - pred[f"{kind}_force_eV_A"][ids]
                by_split[split] = dict(n_frames=len(ids), max_abs_E_eV=float(np.abs(de).max()),
                    max_abs_F_eV_A=float(np.abs(df).max()), rms_E_eV=float(np.mean(de**2)**.5),
                    rms_F_eV_A=float(np.mean(df**2)**.5))
                if np.max(np.abs(de)) > 2e-3 or np.max(np.abs(df)) > 3e-3:
                    raise ArithmeticError(f"Live energy/force and saved predictions differ: {by_split[split]}")
            checkpoint_path = out / f"{kind}.pt"
            tmp.replace(checkpoint_path)
            checks[kind] = dict(sha256=file_sha(checkpoint_path), splits=by_split)
            print(width, kind, by_split, flush=True)
    save_json(out / "replay.json", checks)


if __name__ == "__main__":
    torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    for width in ("field_shared", "field_distinct"):
        run(width)
