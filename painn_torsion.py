"""Train or replay official SchNetPack PaiNN on the matched three-bond scan."""
import argparse
import csv
import hashlib
import json
from typing import TypeVar
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
from torch.utils.data import dataloader

# SchNetPack 2.1.1 imports this legacy type annotation even when no loader is used.
if not hasattr(dataloader, "T_co"):
    dataloader.T_co = TypeVar("T_co", covariant=True)

from schnetpack import properties
from schnetpack.atomistic import Atomwise
from schnetpack.nn import BesselRBF, CosineCutoff
from schnetpack.representation import PaiNN
from torch import nn

from torsion_train import SEEDS, Scan, score


class BondPaiNN(nn.Module):
    def __init__(self, species, depth=2):
        super().__init__()
        self.representation = PaiNN(
            n_atom_basis=4,
            n_interactions=depth,
            radial_basis=BesselRBF(n_rbf=20, cutoff=3.0),
            cutoff_fn=CosineCutoff(cutoff=3.0),
            nuclear_embedding=nn.Embedding(len(species), 4),
        )
        self.readout = Atomwise(n_in=4, n_out=1, n_layers=2, output_key="energy")

    def forward(self, pos, z, edges):
        return self.readout(self._represent(pos,z,edges))["energy"]

    def atomic_channels(self, pos, z, edges):
        """Four scalar channels per atom from the same representation used by the energy head."""
        features = self._represent(pos,z,edges)["scalar_representation"]
        return features.reshape(*pos.shape[:2],-1)

    def _represent(self, pos, z, edges):
        batch_size, atom_count = pos.shape[:2]
        offsets = atom_count * torch.arange(batch_size, device=pos.device)
        i, j = (edges[None, :, :] + offsets[:, None, None]).reshape(-1, 2).T
        coords = pos.flatten(0, 1)
        inputs = {
            properties.Z: z.repeat(batch_size),
            properties.Rij: coords[j] - coords[i],
            properties.idx_i: i,
            properties.idx_j: j,
            properties.idx_m: torch.arange(batch_size, device=pos.device).repeat_interleave(atom_count),
        }
        return self.representation(inputs)


def predict(model, scan, ids, train):
    coords = scan.pos[np.append(ids, scan.anchor)].detach().requires_grad_(True)
    energy = model(coords, scan.z, scan.edge_mask.nonzero())
    force = -torch.autograd.grad(energy.sum(), coords, create_graph=train)[0][:-1]
    return energy[:-1] - energy[-1], force, (force * scan.tangent[ids]).sum((1, 2))


def evaluate(model, scan, ids):
    return tuple(x.detach().numpy() for x in predict(model, scan, ids, False))


def write_json(path, obj):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(obj, indent=2) + "\n")
    tmp.replace(path)


def sha_file(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def train(args, scan):
    torch.manual_seed(args.seed)
    rng = np.random.default_rng(args.seed)
    model = BondPaiNN(scan.species).double()
    optimizer = torch.optim.Adam(model.parameters(), lr=.003)
    folder = args.out / f"seed{args.seed}"
    folder.mkdir(parents=True, exist_ok=True)
    params = list(model.parameters())
    val_ids = scan.indices("val")
    train_ids = scan.indices("train")
    epoch_digest = hashlib.sha256()
    history = {
        "seed": args.seed, "parameter_count": sum(p.numel() for p in params),
        "data_sha256": scan.fingerprint, "history": [], "complete": False,
        "species": scan.species,
        "split": {part: scan.degrees[scan.indices(part)].tolist() for part in ("train","val","test","guard")},
        "scales": dict(energy_eV=scan.E_scale, force_eV_A=scan.F_scale, torque_eV_rad=scan.T_scale),
    }
    start = perf_counter()
    best = float("inf")
    for epoch in range(1, 201):
        ids = rng.permutation(train_ids)
        epoch_digest.update(ids.astype("<i8").tobytes())
        for offset in range(0, len(ids), 8):
            batch = ids[offset:offset+8]
            energy, force, torque = predict(model, scan, batch, train=True)
            loss = (((energy-scan.energy[batch])/scan.E_scale).square().mean()
                    + ((force-scan.force[batch])/scan.F_scale).square().mean()
                    + ((torque-scan.torque[batch])/scan.T_scale).square().mean())
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
        val = score(scan, val_ids, evaluate(model, scan, val_ids))
        if not np.isfinite(val["selection_score"]):
            raise ArithmeticError(f"Nonfinite validation score at epoch {epoch}")
        history["history"].append(dict(epoch=epoch, **val))
        if val["selection_score"] < best:
            best = val["selection_score"]
            tmp = folder / "best.tmp"
            torch.save(dict(epoch=epoch, state_dict=model.state_dict()), tmp)
            tmp.replace(folder / "best.pt")
            history.update(best_epoch=epoch, best_val=val)
        history.update(complete=epoch == 200, epochs_run=epoch, seconds=perf_counter()-start,
                       batch_order_sha256=epoch_digest.hexdigest())
        write_json(folder / "history.json", history)
        if epoch % 25 == 0:
            print(args.seed, epoch, best, flush=True)


def replay(args, scan):
    chosen, records = {}, []
    for seed in SEEDS:
        folder = args.out / f"seed{seed}"
        h = json.loads((folder / "history.json").read_text())
        paired = json.loads((args.atomfield / f"full_seed{seed}" / "history.json").read_text())
        assert h["complete"] and h["epochs_run"] == len(h["history"]) == 200
        for field in ("data_sha256", "batch_order_sha256", "scales", "split"):
            assert h[field] == paired[field], f"Unmatched {field}"
        best = min(h["history"], key=lambda row: row["selection_score"])
        assert best["epoch"] == h["best_epoch"]
        chosen[seed] = dict(epoch=best["epoch"], sha256=sha_file(folder / "best.pt"),
                            validation_score=best["selection_score"])
    write_json(args.out / "selection.json", chosen)
    for seed, selection in chosen.items():
        checkpoint = torch.load(args.out / f"seed{seed}" / "best.pt", weights_only=True)
        model = BondPaiNN(scan.species).double().eval()
        model.load_state_dict(checkpoint["state_dict"])
        assert selection["epoch"] == checkpoint["epoch"]
        ids = np.arange(len(scan.degrees))
        energy, force, torque = evaluate(model, scan, ids)
        val = scan.indices("val")
        actual = score(scan, val, [x[val] for x in (energy, force, torque)])
        assert abs(actual["selection_score"] - selection["validation_score"]) < 1.0e-8
        for i, deg in enumerate(scan.degrees):
            records.append(dict(seed=seed, angle_deg=deg, split=scan.split[i],
                                ref_energy_eV=scan.energy[i].item(), pred_energy_eV=energy[i],
                                ref_torque_eV_rad=scan.torque[i].item(), pred_torque_eV_rad=torque[i],
                                cartesian_force_mae_eV_A=np.abs(force[i]-scan.force[i].numpy()).mean()))
    with (args.out / "predictions.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=records[0])
        writer.writeheader()
        writer.writerows(records)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("data/torsion_scan.npz"))
    parser.add_argument("--out", type=Path, default=Path("results/painn_bond"))
    parser.add_argument("--atomfield", type=Path, default=Path("results/torsion_bond"))
    parser.add_argument("--seed", type=int, choices=SEEDS, default=43)
    parser.add_argument("--evaluate", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(1)
    torch.set_default_dtype(torch.float64)
    scan = Scan(args.data, "cpu", bond_only=True)
    if args.evaluate:
        replay(args, scan)
    else:
        train(args, scan)
