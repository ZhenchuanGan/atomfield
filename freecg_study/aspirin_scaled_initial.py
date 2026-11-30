"""Reconstruct the pre-Adam aspirin model and compare it with the archived epoch-zero scores."""
import argparse
import hashlib
import json
import multiprocessing as mp
from pathlib import Path

import numpy as np
import torch

from prepare_large_benchmark import EV_PER_KCAL_MOL
from .aspirin_scaled_model import ScaledAtomField
from .aspirin_scaled_readout import load_snapshot
from .train import Data, atomic_json, atomic_torch


def tensor_hash(tensor):
    return hashlib.sha256(tensor.detach().contiguous().numpy().tobytes()).hexdigest()


def train_energy(index):
    with torch.no_grad():
        return index, model(species, positions[index:index + 1]).item()


def validation(index):
    x = positions[index:index + 1].detach().requires_grad_()
    energy = model(species, x) * energy_scale
    force, = torch.autograd.grad(-energy.sum(), x)
    return index, energy.item(), force[0].numpy()


def reconstruct(trained_checkpoint, folder, workers):
    global model, positions, species, energy_scale
    state, trained_sha = load_snapshot(trained_checkpoint)
    cfg = state["config"]
    if state["epoch"] != 88 or cfg["stage"] != "full" or cfg["channels"] != 512 or cfg["seed"] != 43:
        raise ValueError("Expected the locked full-split 512-channel epoch-88 aspirin model, seed 43")
    train_run = trained_checkpoint.parent.parent
    initial_row = json.loads((train_run / "curve.json").read_text())[0]
    if initial_row["epoch"] != 0 or json.loads((train_run / "config.json").read_text()) != cfg:
        raise ValueError("Training log provenance differs from the checkpoint")
    data = Data("rMD17", "aspirin")
    unique, z = np.unique(data.z, return_inverse=True)
    species = torch.from_numpy(z)
    np.testing.assert_array_equal(unique, cfg["elements"])
    np.testing.assert_array_equal(data.train, cfg["train_rows"])
    np.testing.assert_array_equal(data.val, cfg["val_rows"])
    split_sha = hashlib.sha256(np.r_[data.train, data.val, data.test].astype("<i8").tobytes()).hexdigest()
    if data.sha != cfg["source_sha256"] or split_sha != cfg["split_sha256"]:
        raise ValueError("The dataset or split differs from the formal run")
    ids = np.r_[data.train, data.val]
    positions = torch.tensor(data.pos[ids], dtype=torch.float32)
    energy_scale = cfg["energy_scale_eV"]
    nt = len(data.train)
    shift = data.y[data.train].mean()
    if float(data.center + shift) != cfg["energy_center_kcal_mol"]:
        raise ValueError("Energy reference differs from the training configuration")
    reference = torch.tensor((data.y[ids] - shift) * EV_PER_KCAL_MOL, dtype=torch.float32)
    reference_f = torch.tensor(data.force[data.val].astype(np.float64) * EV_PER_KCAL_MOL, dtype=torch.float32)
    torch.set_num_threads(1)
    torch.manual_seed(cfg["seed"])
    model = ScaledAtomField(len(unique), cfg["channels"], cfg["cutoff_A"])
    model.requires_grad_(False).eval()
    for name in ("feature_mean", "feature_std"):
        getattr(model, name).copy_(state["weights"][name])
    folder.mkdir(parents=True, exist_ok=True)
    initial = folder / "initial.pt"
    audit_file = folder / "initial_reconstruction.json"
    if initial.exists() and audit_file.exists():
        audit = json.loads(audit_file.read_text())
        prior, sha = load_snapshot(initial)
        if (audit["checkpoint_sha256"] != sha or audit["normalization_source_sha256"] != trained_sha
                or cfg != prior["config"]):
            raise ValueError("Existing reconstructed checkpoint has different provenance")
        for k,v in model.state_dict().items():
            if k != "intercept":
                torch.testing.assert_close(v, prior["weights"][k], atol=0., rtol=0.)
        print(f"Verified {initial}, SHA-256 {sha}", flush=True)
        return

    # The original trainer profiles its single molecular offset on training energies
    # before the first validation and before the first optimizer update.
    seed_hash = {k: tensor_hash(v) for k, v in model.state_dict().items() if k != "intercept"}
    with mp.get_context("fork").Pool(workers) as pool:
        pred = torch.empty(nt)
        for i, value in pool.imap_unordered(train_energy, range(nt)):
            pred[i] = value
    model.intercept.add_(reference[:nt].mean() / energy_scale - pred.mean())
    atomic_torch(initial, dict(config=cfg, epoch=0, weights=model.state_dict(), metrics=initial_row))
    _, sha = load_snapshot(initial)
    print(f"Published {initial}, SHA-256 {sha}", flush=True)
    with mp.get_context("fork").Pool(workers) as pool:
        ep = np.empty(len(data.val))
        fp = np.empty((len(data.val), len(z), 3))
        for i, e, f in pool.imap_unordered(validation, range(nt, len(ids))):
            ep[i - nt] = e
            fp[i - nt] = f
    de = ep - reference[nt:].numpy()
    df = fp - reference_f.numpy()
    me, mf = np.mean(de ** 2), np.mean(df ** 2)
    measured = dict(energy_mae_eV=np.abs(de).mean(), force_mae_eV_A=np.abs(df).mean(),
                    objective=me / energy_scale ** 2 + cfg["force_weight"] * mf / cfg["force_scale_eV_A"] ** 2,
                    freecg_joint_loss_kcal=(.05 * me + .95 * mf) / EV_PER_KCAL_MOL ** 2)
    for k, value in measured.items():
        np.testing.assert_allclose(value, initial_row["val"][k], atol=2.e-5, rtol=2.e-5)
    audit = dict(
        checkpoint_sha256=sha, epoch=0, normalization_source_sha256=trained_sha,
        data_sha256=data.sha, split_sha256=split_sha, seed=cfg["seed"],
        reconstruction="CPU torch.manual_seed(43) and the original ScaledAtomField constructor. Exact original immutable calibration buffers copied from the locked epoch-88 state. Original random head retained. Only the pre-Adam profiled intercept was recalculated on 950 training energies in native FP32 on CPU; rounding may differ from the training GPU.",
        deploy_validation="All 50 validation rows, original FP32 model, forces from direct torch autograd",
        scored_train_frames=nt, scored_val_frames=len(data.val), intercept_normalized=float(model.intercept),
        initialized_state_sha256_by_tensor=seed_hash, logged_validation=initial_row["val"], cpu_validation=measured,
        absolute_replay_difference={k: abs(v - initial_row["val"][k]) for k,v in measured.items()})
    atomic_json(audit_file, audit)
    print(f"Verified epoch-zero validation {measured}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("trained_checkpoint", type=Path)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--workers", type=int, default=6)
    args = parser.parse_args()
    if args.workers < 1:
        parser.error("Worker count must be positive")
    reconstruct(args.trained_checkpoint, args.folder, args.workers)
