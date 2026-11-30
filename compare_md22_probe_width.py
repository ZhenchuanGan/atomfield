"""Compare fixed-width field probes and an equal-size center-only control."""
import argparse
import json
import os

import numpy as np
import torch

from benchmark_large_training import file_sha, save_json
from benchmark_md22_field_probe import OUT, refit, time_heads
from benchmark_md22_varpro import OUT as CHECKPOINTS, Panel
from export_large_quadratic import load_model
from md22_varpro_fit import _fixed_field, coordinate_columns, pool_quadratic_channels

WIDTHS = (.25, .50, .85)
VARIANCES = tuple(width**2 for width in WIDTHS)
PANELS = ("ala3_256", "atat_cgcg_256", "nanotube_256")
ARMS = ("center_cubic", *(f"probe_{width:.2f}" for width in WIDTHS))


def run(panel, seed, device):
    d = Panel(panel, device)
    source = CHECKPOINTS / panel / f"seed{seed}" / "best.pt"
    source_hash = file_sha(source)
    frozen_metrics = read_previous(d, panel, seed, source_hash)
    center = torch.as_tensor(frozen_metrics["train_center"], device=device, dtype=torch.float64)
    model = load_model(torch.load(source, map_location=device, weights_only=True), device)
    plans = d.topology(model)
    values, forces = [], []
    n = len(d.elements)
    with _fixed_field(model, True):
        for pos, graph in zip(d.pos, plans):
            p = pos.detach().requires_grad_()
            h, *smooth = model.atomic_channels(d.z, p, graph, probe_variance=VARIANCES)
            h = h.double()
            centered = h-center[d.z]
            base = pool_quadratic_channels(centered, d.z, model.quadratic_pairs, n)

            def pool(local):
                return local.new_zeros((n, 4)).index_add(0, d.z, local).flatten()
            row = torch.cat((base, pool(centered.pow(3)), *(pool(s.double()-h) for s in smooth)))
            forces.append(coordinate_columns(row, p, 7).cpu().numpy())
            values.append(row.detach().cpu().numpy())
    values, forces = np.stack(values), np.stack(forces)
    base_count = 14*n
    block = 4*n
    readouts, predictions = {}, {}
    for k, arm in enumerate(ARMS):
        indices = np.r_[np.arange(base_count),
                        np.arange(base_count + k*block, base_count + (k+1)*block)]
        record, energy, force = refit(d, values[:, indices], forces[..., indices], len(indices))
        readouts[arm] = record
        predictions[arm] = energy, force
    previous = frozen_metrics["heads"]["center_probe"]["test"]
    np.testing.assert_allclose(readouts["probe_0.50"]["test"]["force_mae_eV_A"],
                               previous["force_mae_eV_A"], atol=.001, rtol=.002)
    chosen = min(ARMS[1:], key=lambda arm: readouts[arm]["val"]["selection_score"])
    folder = OUT / "width" / panel / f"seed{seed}"
    folder.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(folder / "test_predictions.npz",frame_idx=d.ids[d.splits["test"]],
        reference_eV=d.reference, **{arm+"_"+key: v for arm, pair in predictions.items()
                                      for key, v in zip(("centered_energy_eV","force_eV_A"),pair)})
    save_json(folder / "metrics.json", dict(panel=panel, seed=seed, device=device,
             checkpoint_sha256=source_hash, data_sha256=file_sha(d.path),
             selected_probe=chosen, readouts=readouts))
    print(panel, seed, chosen, {arm:round(row["test"]["force_mae_eV_A"],5)
                               for arm,row in readouts.items()}, flush=True)


def read_previous(d,panel,seed,source_hash):
    with (OUT / panel / f"seed{seed}" / "metrics.json").open() as f:
        record = json.load(f)
    assert record["data_sha256"] == file_sha(d.path)
    assert record["checkpoint_sha256"] == source_hash
    return record


def time_selected(panel, seed, device):
    d = Panel(panel, device)
    source = CHECKPOINTS / panel / f"seed{seed}" / "best.pt"
    source_hash = file_sha(source)
    folder = OUT / "width" / panel / f"seed{seed}"
    with (folder / "metrics.json").open() as f:
        trial = json.load(f)
    assert trial["checkpoint_sha256"] == source_hash
    reference = read_previous(d, panel, seed, source_hash)
    center = torch.as_tensor(reference["train_center"],device=device,dtype=torch.float64)
    model = load_model(torch.load(source,map_location=device,weights_only=True),device)
    plans = d.topology(model)
    names = ("fixed", "selected")
    arms = ("probe_0.50", trial["selected_probe"])
    widths = dict(zip(names, (float(arm.removeprefix("probe_")) for arm in arms)))
    heads = {name:trial["readouts"][arm] for name,arm in zip(names,arms)}
    with np.load(folder/"test_predictions.npz") as stored:
        np.testing.assert_array_equal(stored["frame_idx"],d.ids[d.splits["test"]])
        predictions = {name:(stored[arm+"_centered_energy_eV"], stored[arm+"_force_eV_A"])
                       for name,arm in zip(names,arms)}
    result = time_heads(model,d,plans,center,heads,predictions,probe_widths=widths)
    save_json(folder/"timing.json", dict(widths_A=widths,latency=result))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--panel", choices=PANELS, required=True)
    parser.add_argument("--seed", choices=(43,44,45), type=int, nargs="+", default=(43,44,45))
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--timing", action="store_true", help="Time the selected width after fitting.")
    args = parser.parse_args()
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    torch.set_num_threads(1)
    torch.cuda.set_device(args.device)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.use_deterministic_algorithms(True)
    task = time_selected if args.timing else run
    for seed in args.seed:
        task(args.panel,seed,args.device)


if __name__ == "__main__":
    main()
