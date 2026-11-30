"""Train small AtomField and official NequIP models on the same QM9 subset."""

import argparse
import copy
import hashlib
import json
import time
from pathlib import Path

import numpy as np
import torch

from training import energy_force_loss


def metrics(error, counts):
    return {"mae_eV": float(abs(error).mean()), "rmse_eV": float(np.sqrt((error**2).mean())),
            "mae_eV_per_atom": float(abs(error / counts).mean())}


def main(args):
    torch.manual_seed(args.seed)
    torch.set_num_threads(2)
    rng = np.random.default_rng(args.seed)
    with np.load(args.data) as data:
        z, pos, energy = (data[k] for k in ("z", "pos", "energy"))
        train, val, test = (data[k + "_idx"] for k in ("train", "val", "test"))
    species = np.unique(z[train])
    species = species[species > 0]
    counts = np.stack([(z == s).sum(axis=1) for s in species], axis=1)
    n = counts.sum(axis=1)
    if not np.array_equal(n, (z > 0).sum(axis=1)):
        raise ValueError("evaluation contains a species absent from training")
    ref = np.linalg.lstsq(counts[train], energy[train], rcond=None)[0]
    residual = energy - counts @ ref
    scale = float(np.std(energy[train] / n[train]))
    records = []
    edges = []
    for elems, points in zip(z, pos):
        points = points[elems > 0]
        records.append((torch.tensor(np.searchsorted(species, elems[elems > 0])),
                        torch.tensor(points, dtype=torch.float32)))
        dist2 = ((points[:, None] - points[None])**2).sum(-1)
        edges.append(int((dist2 < 9).sum() - len(points)))
    avg_neighbors = float(np.array(edges)[train].sum() / n[train].sum())
    if args.model == "field":
        from atom_field import AtomFieldPotential
        model = AtomFieldPotential(len(species))
    else:
        from nequip_baseline import build_model
        model = build_model(len(species), avg_neighbors, cutoff=3.0)
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)

    def forward(ids):
        elements, points = zip(*(records[i] for i in ids))
        sizes = torch.tensor(n[ids], dtype=torch.long)
        batch = torch.arange(len(ids)).repeat_interleave(sizes)
        prediction = model(torch.cat(elements), torch.cat(points), batch).reshape(len(ids))
        return prediction, sizes

    @torch.no_grad()
    def evaluate(ids):
        model.eval()
        preds = [forward(ids[j:j+8])[0].cpu().numpy() for j in range(0, len(ids), 8)]
        err = np.concatenate(preds) - residual[ids]
        return metrics(err, n[ids]), err

    start = time.monotonic()
    history = []
    best_mae = float("inf")
    for epoch in range(1, args.epochs + 1):
        model.train()
        order = rng.permutation(train)
        for j in range(0, len(order), 8):
            ids = order[j:j+8]
            prediction, sizes = forward(ids)
            target = torch.as_tensor(residual[ids], dtype=prediction.dtype)
            loss = energy_force_loss(prediction, target, sizes, scale)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
        val_metrics, _ = evaluate(val)
        history.append(val_metrics)
        if val_metrics["mae_eV"] < best_mae:
            best_mae = val_metrics["mae_eV"]
            best = copy.deepcopy(model.state_dict())
            best_epoch = epoch
        print(f"{args.model} epoch {epoch}: val MAE {val_metrics['mae_eV']:.4f} eV", flush=True)
    model.load_state_dict(best)
    test_metrics, err = evaluate(test)
    out = Path("results")
    out.mkdir(exist_ok=True)
    torch.save({"state_dict": best, "atomic_numbers": species.tolist(), "reference_eV": ref.tolist(),
                "avg_neighbors": avg_neighbors, "model": args.model}, out / (args.model + ".pt"))
    result = dict(model=args.model, torch_version=str(torch.__version__), device="cpu", threads=2,
                  epochs=args.epochs, batch_size=8, lr=0.001, seed=args.seed, best_epoch=best_epoch,
                  parameters=sum(p.numel() for p in model.parameters() if p.requires_grad),
                  split_sizes=[len(train), len(val), len(test)], energy_scale_eV_per_atom=scale,
                  species=species.tolist(), reference_eV=ref.tolist(), avg_neighbors=avg_neighbors,
                  data_sha256=hashlib.sha256(args.data.read_bytes()).hexdigest(),
                  val_by_epoch=history, test=test_metrics, train=evaluate(train)[0],
                  composition_only_test=metrics(-residual[test], n[test]),
                  test_indices=test.tolist(), test_errors_eV=err.tolist(), seconds=time.monotonic()-start)
    (out / (args.model + ".json")).write_text(json.dumps(result, indent=2) + "\n")
    print(result["test"], flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=["field", "nequip"], required=True)
    parser.add_argument("--data", type=Path, default=Path("data/qm9_small.npz"))
    parser.add_argument("--epochs", type=int, default=8)
    parser.add_argument("--seed", type=int, default=43)
    main(parser.parse_args())
