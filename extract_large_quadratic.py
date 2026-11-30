"""Extract exact atomwise quadratic energy features and conservative force columns.

Usage: python extract_large_quadratic.py --model field_shared
"""
import argparse
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

from benchmark_large_training import file_sha, save_json
from extract_large_readout import radius_edges
from large_field_energy import build_large_field


ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data/large_benchmark/ala3_256.npz"
RESULTS = ROOT / "results"


def extract(name, device):
    start = perf_counter()
    run = RESULTS / "large_benchmark/ala3_256" / name
    output = RESULTS / "large_quadratic" / name
    output.mkdir(parents=True, exist_ok=True)
    original = RESULTS / "large_readout" / name / "features.npz"
    provenance = json.loads(original.with_name("qa.json").read_text())
    metrics = json.loads((run / "metrics.json").read_text())
    data_sha, checkpoint_sha = file_sha(DATA), file_sha(run / "best.pt")
    assert file_sha(original) == provenance["npz_sha256"]
    assert data_sha == metrics["data_sha256"] == provenance["data_sha256"]
    assert checkpoint_sha == metrics["checkpoint_sha256"] == provenance["checkpoint_sha256"]
    ck = torch.load(run / "best.pt", map_location=device, weights_only=True)
    with np.load(DATA) as data, np.load(original) as linear:
        species, types, counts = np.unique(data["z"], return_inverse=True, return_counts=True)
        positions, frames = data["pos"], data["frame_idx"]
        splits = {s + "_idx": data[s + "_idx"] for s in ("train", "val", "test")}
        for key, ids in dict(frame_idx=frames, **splits).items():
            np.testing.assert_array_equal(linear[key], ids)
        np.testing.assert_array_equal(linear["species"], species)
        linear_energy = linear["features"].reshape(len(frames), len(species), 4)
        linear_force = linear["force_basis"].reshape(*positions.shape, len(species), 4)
    assert species.tolist() == ck["elements"]
    dimension = len(species)
    centers = linear_energy[splits["train_idx"]].mean(axis=0) / counts[:, None]
    center_t = torch.as_tensor(centers, device=device)
    z = torch.as_tensor(types, device=device)
    width = name.removeprefix("field_")
    model = build_large_field(dimension, width).to(device=device, dtype=torch.float32)
    model.load_state_dict(ck["state_dict"])
    model.eval().requires_grad_(False)

    left, right = np.triu_indices(4)
    pairs = np.column_stack((left, right))
    l_t, r_t = torch.as_tensor(pairs.T, device=device)
    q_shape = (dimension, len(pairs))
    raw_e = np.empty((len(frames), *q_shape))
    centered_e = np.empty_like(raw_e)
    centered_f = np.empty((*positions.shape, *q_shape))
    raw_f = np.empty_like(centered_f)
    weights = np.random.default_rng(43).normal(size=q_shape)
    # Independently form each atom's quadratic form through a symmetric matrix.
    matrix = np.zeros((dimension, 4, 4))
    matrix[:, left, right] += weights / 2.
    matrix[:, right, left] += weights / 2.
    matrix_t = torch.as_tensor(matrix, device=device)
    qa_rows = {int(ids[k]) for ids in splits.values() for k in (0, -1)}
    checks = []
    for i, frame in enumerate(positions):
        edges = radius_edges(frame, ck["cutoff_A"], device)
        assert edges.shape[1] == metrics["edge_counts"][i]
        plan = model.prepare_topology(z, edges)
        pos = torch.tensor(frame, dtype=torch.float32, device=device, requires_grad=True)
        h = model.atomic_channels(z, pos, plan).double()
        g = h - center_t[z]
        sums = h.new_zeros(q_shape)
        centered = sums.index_add(0, z, g[:, l_t] * g[:, r_t])
        with torch.no_grad():
            raw_e[i] = sums.index_add(0, z, h[:, l_t] * h[:, r_t]).cpu().numpy()
            centered_e[i] = centered.detach().cpu().numpy()
        columns = centered.flatten().unbind()
        grads = [torch.autograd.grad(col, pos, retain_graph=j+1 < len(columns))[0]
                 for j, col in enumerate(columns)]
        centered_f[i] = -torch.stack(grads, dim=-1).reshape(*frame.shape, *q_shape).cpu().numpy()
        # d(h_c h_d) = d(g_c g_d) + mu_c dh_d + mu_d dh_c for g = h - mu.
        raw_f[i] = (centered_f[i] + centers[:, left] * linear_force[i][..., right]
                    + centers[:, right] * linear_force[i][..., left])
        if i in qa_rows:
            h2 = model.atomic_channels(z, pos, plan).double()
            direct = torch.einsum("ac,acd,ad->", h2, matrix_t[z], h2)
            forces = -torch.autograd.grad(direct, pos)[0]
            e_error = abs(np.sum(raw_e[i] * weights) - direct.item())
            f_error = np.max(np.abs((raw_f[i] * weights).sum(axis=(-1,-2)) - forces.cpu().numpy()))
            checks.append(dict(frame_idx=int(frames[i]), energy_error_eV=float(e_error),
                               max_force_error_eV_A=float(f_error)))
            assert e_error < 5.e-5 and f_error < 5.e-5, checks[-1]
        if (i+1) % 64 == 0:
            print(f"{name}: {i+1}/{len(frames)}", flush=True)
    reconstructed = (centered_e + centers[:, left] * linear_energy[..., right]
                     + centers[:, right] * linear_energy[..., left]
                     - counts[:, None] * centers[:, left] * centers[:, right])
    max_centering_error = np.max(np.abs(reconstructed - raw_e))
    assert max_centering_error < 2.e-4
    assert all(np.isfinite(x).all() for x in (raw_e, raw_f, centered_e, centered_f))
    outfile = output / "quadratic_features.npz"
    tmp = outfile.with_suffix(".tmp")
    with tmp.open("wb") as stream:
        np.savez_compressed(stream, features=raw_e.reshape(len(frames), -1),
                            force_basis=raw_f.reshape(*positions.shape, -1),
                            centered_features=centered_e.reshape(len(frames), -1),
                            centered_force_basis=centered_f.reshape(*positions.shape, -1),
                            element_centers=centers, frame_idx=frames, species=species,
                            pairs=pairs, data_sha256=data_sha, checkpoint_sha256=checkpoint_sha, **splits)
    tmp.replace(outfile)
    save_json(output / "qa.json", dict(
        model=name, checkpoint_sha256=checkpoint_sha, data_sha256=data_sha,
        linear_archive_sha256=provenance["npz_sha256"], npz_sha256=file_sha(outfile),
        extraction_seconds=perf_counter()-start, device=device, epoch=ck["epoch"],
        columns="element-major, then np.triu_indices(4); product once for c<=d",
        centering="mean training atom features by element; force columns are negative Jacobians",
        precision="FP32 hidden model, FP64 products, element sums and force-column reconstruction",
        max_quadratic_feature_centering_error=float(max_centering_error),
        direct_quadratic_energy_force_checks=checks))
    print(name, checks, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=("field_shared", "field_distinct"), required=True)
    parser.add_argument("--device", default="cuda:0")
    args = parser.parse_args()
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.cuda.set_device(args.device)
    extract(args.model, args.device)
