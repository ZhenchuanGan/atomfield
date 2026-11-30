"""Extract fixed-composition energy and conservative force bases from a trained AtomField.

Columns group the four final center values by element, in the training species
order. The force basis is the negative Cartesian Jacobian of the energy basis.
"""
import argparse
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
import torch.nn.functional as F

from benchmark_large_training import file_sha, save_json
from large_field_energy import build_large_field


def radius_edges(pos, cutoff, device):
    delta = pos[:, None, :] - pos[None, :, :]
    neighbors = np.einsum("abi,abi->ab", delta, delta) < cutoff**2
    np.fill_diagonal(neighbors, False)
    return torch.tensor(np.stack(neighbors.nonzero()), device=device)


def extract(args):
    start = perf_counter()
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.cuda.set_device(args.device)
    metrics = json.loads((args.run / "metrics.json").read_text())
    checkpoint_path = args.run / "best.pt"
    data_sha = file_sha(args.data)
    ckpt_sha = file_sha(checkpoint_path)
    assert data_sha == metrics["data_sha256"] and ckpt_sha == metrics["checkpoint_sha256"]
    checkpoint = torch.load(checkpoint_path, map_location=args.device, weights_only=True)
    assert checkpoint["model"] == metrics["model"] and checkpoint["epoch"] == metrics["selected_epoch"]

    with np.load(args.data, allow_pickle=False) as data:
        species, types = np.unique(data["z"].reshape(-1), return_inverse=True)
        pos_np = data["pos"].astype(np.float64)
        frame_idx = data["frame_idx"]
        splits = {split: data[split + "_idx"] for split in ("train", "val", "test")}
    assert species.tolist() == checkpoint["elements"]
    assert sorted(np.concatenate(list(splits.values())).tolist()) == list(range(len(pos_np)))
    assert len(np.unique(frame_idx)) == len(pos_np)
    model = build_large_field(len(species), checkpoint["model"].removeprefix("field_"))
    model.to(device=args.device, dtype=torch.float32).eval().requires_grad_(False)
    model.load_state_dict(checkpoint["state_dict"])
    cutoff = checkpoint["cutoff_A"]
    z = torch.tensor(types, device=args.device)
    weights = model.base.readout.weight + F.pad(model.offset, (0, 0, 0, 1))
    weights = weights.double().flatten().cpu().numpy()
    rel_intercept = model.base.element_bias(z).double().sum().item()
    intercept = rel_intercept + checkpoint["train_mean_eV"]

    nframes, natoms, _ = pos_np.shape
    features = np.empty((nframes, len(weights)))
    force_basis = np.empty((nframes, natoms, 3, len(weights)))
    direct_energy = np.empty(nframes)
    direct_force = np.empty((nframes, natoms, 3))
    for i, frame in enumerate(pos_np):
        edges = radius_edges(frame, cutoff, args.device)
        assert edges.shape[1] == metrics["edge_counts"][i]
        plan = model.prepare_topology(z, edges)
        pos = torch.tensor(frame, device=args.device, dtype=torch.float32, requires_grad=True)
        channels = model.atomic_channels(z, pos, plan)
        by_element = channels.new_zeros((len(species), channels.shape[1]), dtype=torch.float64)
        columns = by_element.index_add(0, z, channels.double()).flatten()
        features[i] = columns.detach().cpu().numpy()
        gradients = [
            torch.autograd.grad(col, pos, retain_graph=j < len(weights)-1)[0]
            for j, col in enumerate(columns.unbind())
        ]
        force_basis[i] = -torch.stack(gradients, dim=-1).detach().cpu().numpy()

        # Independently evaluate the trained energy entry point with its original head.
        e = model(z, pos, plan)
        f = -torch.autograd.grad(e, pos)[0]
        direct_energy[i] = checkpoint["train_mean_eV"] + e.item()
        direct_force[i] = f.detach().cpu().numpy()
        if (i + 1) % 64 == 0:
            print(f"{checkpoint['model']} {i+1}/{nframes} frames", flush=True)
    predicted_e = intercept + features @ weights
    predicted_f = force_basis @ weights
    checks = {}
    for split, ids in splits.items():
        checks[split] = dict(
            max_abs_energy_reconstruction_eV=float(np.abs(predicted_e[ids] - direct_energy[ids]).max()),
            max_abs_force_reconstruction_eV_A=float(np.abs(predicted_f[ids] - direct_force[ids]).max()),
        )
    test = splits["test"]
    with np.load(args.run / "test_predictions.npz", allow_pickle=False) as archived:
        assert np.array_equal(archived["frame_idx"], frame_idx[test])
        checks["archived_test"] = dict(
            max_abs_energy_reconstruction_eV=float(np.abs(predicted_e[test] - archived["energy_eV"]).max()),
            max_abs_force_reconstruction_eV_A=float(np.abs(predicted_f[test] - archived["force_eV_A"]).max()),
        )
    assert np.isfinite(features).all() and np.isfinite(force_basis).all()
    for split in checks.values():
        assert split["max_abs_energy_reconstruction_eV"] < 1.e-4, checks
        assert split["max_abs_force_reconstruction_eV_A"] < 1.e-4, checks

    args.output.mkdir(parents=True, exist_ok=True)
    output = args.output / "features.npz"
    temp = output.with_suffix(".tmp")
    with temp.open("wb") as stream:
        np.savez_compressed(
            stream, features=features, force_basis=force_basis, original_weights=weights,
            original_relative_intercept=rel_intercept, original_intercept=intercept,
            frame_idx=frame_idx, species=species, data_sha256=data_sha, checkpoint_sha256=ckpt_sha,
            **{name + "_idx": ids for name, ids in splits.items()},
        )
    temp.replace(output)
    save_json(args.output / "qa.json", dict(
        model=checkpoint["model"], data=str(args.data), data_sha256=data_sha,
        checkpoint=str(checkpoint_path), checkpoint_sha256=ckpt_sha, epoch=checkpoint["epoch"],
        npz_sha256=file_sha(output), extraction_seconds=perf_counter()-start,
        device=args.device, torch_version=str(torch.__version__), device_name=torch.cuda.get_device_name(args.device),
        species=species.tolist(), columns="atomic-number ascending, then four channels",
        force_basis="-d(features)/dR", energy_offset="original_intercept includes the train mean energy",
        dtype="original FP32 model; FP64 sums over atoms and storage for linear algebra", checks=checks,
    ))
    print(checkpoint["model"], checks, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("data/large_benchmark/ala3_256.npz"))
    parser.add_argument("--run", type=Path, required=True, help="benchmark run containing best.pt and metrics.json")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", default="cuda:0")
    extract(parser.parse_args())
