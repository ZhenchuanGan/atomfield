"""Save the train-only joint readout in normal AtomField checkpoint format and replay held-out frames."""
import json
from pathlib import Path

import numpy as np
import torch

from benchmark_large_training import file_sha, save_json
from extract_large_readout import radius_edges
from large_field_energy import build_large_field


ROOT = Path(__file__).resolve().parent
PANEL = "ala3_256"
DATA = ROOT / "data" / "large_benchmark" / f"{PANEL}.npz"
SOURCE = ROOT / "results" / "large_benchmark" / PANEL
FITS = ROOT / "results" / "large_readout" / "fits"


def export_and_replay(name, device):
    folder = FITS / name
    fit = json.loads((folder / "fit.json").read_text())
    src = SOURCE / name / "best.pt"
    ck = torch.load(src, map_location="cpu", weights_only=True)
    with np.load(DATA) as data:
        xyz, species, frames = data["pos"], data["z"], data["frame_idx"]
        split_ids = {s: data[s + "_idx"] for s in ("val", "test")}
    elements, types, counts = np.unique(species, return_inverse=True, return_counts=True)
    assert ck["elements"] == elements.tolist()
    source_metrics = json.loads((SOURCE / name / "metrics.json").read_text())
    assert file_sha(src) == source_metrics["checkpoint_sha256"] == fit["source_checkpoint_sha256"]
    assert file_sha(DATA) == source_metrics["data_sha256"] == fit["data_sha256"]
    state = ck["state_dict"]
    head = fit["models"]["joint"]
    weights = np.asarray(head["weights"], dtype=float).reshape(len(elements), 4)
    state["base.readout.weight"].copy_(torch.from_numpy(weights[-1:]))
    state["offset"].copy_(torch.from_numpy(weights[:-1] - weights[-1]))
    # This one composition identifies one energy offset. Shift each old atomic
    # bias equally, preserving every difference between species biases.
    biases = state["base.element_bias.weight"][:, 0]
    old_offset = np.dot(counts, biases.numpy().astype(float))
    biases.add_((head["relative_intercept_eV"] - old_offset) / len(species))
    ck["readout_refit"] = dict(method="train-only joint linear least squares",
                               parent_sha256=file_sha(src), train_panel=PANEL,
                               fit_sha256=file_sha(folder / "fit.json"),
                               bias_gauge="equal per-atom shift at fixed composition")
    tmp_ck = folder / "refit.tmp"
    torch.save(ck, tmp_ck)
    saved = torch.load(tmp_ck, map_location="cpu", weights_only=True)
    model = build_large_field(len(elements), name.removeprefix("field_")).to(device)
    model.load_state_dict(saved["state_dict"])
    model.eval().requires_grad_(False)
    z = torch.tensor(types, device=device)
    ref = ck["train_mean_eV"]
    with np.load(folder / "predictions.npz") as pred:
        np.testing.assert_array_equal(pred["frame_idx"], frames)
        expected_e, expected_f = pred["joint_energy_eV"], pred["joint_force_eV_A"]
    stats = {}
    for split, ids in split_ids.items():
        energies, forces = [], []
        for i in ids:
            edges = radius_edges(xyz[i], ck["cutoff_A"], device)
            p = torch.tensor(xyz[i], device=device, dtype=torch.float32, requires_grad=True)
            e = model(z, p, edges)
            f = -torch.autograd.grad(e, p)[0]
            energies.append(e.item() + ref)
            forces.append(f.cpu().numpy())
        de = np.array(energies) - expected_e[ids]
        df = np.array(forces) - expected_f[ids]
        stats[split] = dict(n=len(ids), max_abs_energy_eV=float(np.max(np.abs(de))),
                            max_abs_force_eV_A=float(np.max(np.abs(df))),
                            rms_energy_eV=float(np.mean(de**2)**.5),
                            rms_force_eV_A=float(np.mean(df**2)**.5))
        np.testing.assert_allclose(de, 0., atol=2e-3)
        np.testing.assert_allclose(df, 0., atol=5e-4)
    tmp_ck.replace(folder / "refit.pt")
    save_json(folder / "replay.json", dict(parent_sha256=file_sha(src),
              refit_sha256=file_sha(folder / "refit.pt"), split_errors=stats))
    print(name, stats, flush=True)


if __name__ == "__main__":
    torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    for name in ("field_shared", "field_distinct"):
        export_and_replay(name, "cuda:0")
