"""Select QM9 residual-energy models using only the train and validation splits."""

import argparse
import hashlib
import json
from pathlib import Path
import time

import numpy as np
import torch

from benchmark import metrics
from training import energy_force_loss


def build_candidate(config, num_elements, avg_neighbors):
    if config["model"] == "nequip":
        if (config["no_square"] or config["zero_readout"] or config["depth"] != 2
                or config.get("interlayer", "full") != "full"):
            raise ValueError("field ablations are specific to AtomField")
        from nequip_baseline import build_model
        return build_model(num_elements, avg_neighbors, config["cutoff"])
    from atom_field import AtomFieldPotential
    model = AtomFieldPotential(num_elements, depth=config["depth"], cutoff=config["cutoff"],
                               interlayer=config.get("interlayer", "full"))
    with torch.no_grad():
        if config["zero_readout"]:
            model.readout.weight.zero_()
        if config["no_square"]:
            for layer in model.field.layers:
                layer.gamma.zero_().requires_grad_(False)
    return model


def main(args):
    torch.manual_seed(args.seed)
    torch.set_num_threads(args.threads)
    rng = np.random.default_rng(args.seed)
    with np.load(args.data) as data:
        # Slice before computing statistics to keep the test labels outside selection.
        train_idx, val_idx = data["train_idx"], data["val_idx"]
        selected = np.concatenate([train_idx, val_idx])
        z, positions, energies = (data[k][selected] for k in ("z", "pos", "energy"))
        qm9_ids = data["qm9_id"][selected]
    tr, va = np.split(np.arange(len(selected)), [len(train_idx)])
    species = np.unique(z[tr][z[tr] > 0])
    counts = np.stack([(z == s).sum(1) for s in species], axis=1)
    sizes = counts.sum(1)
    if not np.array_equal(sizes, (z > 0).sum(1)):
        raise ValueError("validation contains an unseen species")
    reference = np.linalg.lstsq(counts[tr], energies[tr], rcond=None)[0]
    residual = energies - counts @ reference
    scale = float(np.std(energies[tr] / sizes[tr]))
    records = []
    edges = []
    for elem, pts in zip(z, positions):
        valid = elem > 0
        xyz = pts[valid]
        records.append((torch.from_numpy(np.searchsorted(species, elem[valid])), torch.from_numpy(xyz).float()))
        dsq = ((xyz[:, None] - xyz[None, :])**2).sum(-1)
        edges.append((dsq < 9.0).sum() - len(xyz))
    avg_neighbors = float(np.sum(edges[:len(tr)]) / sizes[tr].sum())
    config = dict(model=args.model, depth=args.depth, no_square=args.no_square, zero_readout=args.zero_readout,
                  cutoff=3.0, seed=args.seed, lr=args.lr, max_epochs=args.epochs,
                  patience=args.patience, batch_size=8, threads=args.threads, interlayer=args.interlayer)
    model = build_candidate(config, len(species), avg_neighbors)
    optimizer = torch.optim.Adam((p for p in model.parameters() if p.requires_grad), lr=args.lr)
    baseline = {split: metrics(-residual[idx], sizes[idx]) for split, idx in (("train", tr), ("val", va))}
    out = args.output_dir / args.name
    out.mkdir(parents=True, exist_ok=True)
    start = time.monotonic()
    manifest = dict(config=config, torch_version=str(torch.__version__), device="cpu",
                    parameters=sum(p.numel() for p in model.parameters() if p.requires_grad),
                    atomic_numbers=species.tolist(), reference_eV=reference.tolist(), avg_neighbors=avg_neighbors,
                    energy_scale_eV_per_atom=scale, data_sha256=hashlib.sha256(args.data.read_bytes()).hexdigest(),
                    train_count=len(tr), val_count=len(va), baseline=baseline, history=[])

    # Check that matched trials began with bit-identical tensors and saw identical batches.
    init_hash = hashlib.sha256()
    for key, tensor in model.state_dict().items():
        init_hash.update(key.encode())
        init_hash.update(tensor.detach().cpu().contiguous().numpy().tobytes())
    manifest["initial_state_sha256"] = init_hash.hexdigest()
    order_hash = hashlib.sha256()

    def predict(idx):
        elements, points = zip(*(records[j] for j in idx))
        n = torch.as_tensor(sizes[idx])
        batch = torch.arange(len(idx)).repeat_interleave(n)
        return model(torch.cat(elements), torch.cat(points), batch).reshape(len(idx)), n

    @torch.no_grad()
    def evaluate(ids):
        model.eval()
        predicted = [predict(ids[i:i+8])[0].numpy() for i in range(0, len(ids), 8)]
        err = np.concatenate(predicted) - residual[ids]
        return metrics(err, sizes[ids]), (energies[ids] + err).tolist()

    # Measure the initial residual correction separately. Epoch 0 is not a trained checkpoint.
    manifest["initial"] = {"train": evaluate(tr)[0], "val": evaluate(va)[0]}
    best = float("inf")
    for epoch in range(1, args.epochs+1):
        model.train()
        order = rng.permutation(tr)
        order_hash.update(qm9_ids[order].astype("<i8").tobytes())
        for j in range(0, len(tr), 8):
            idx = order[j:j+8]
            pred, ns = predict(idx)
            loss = energy_force_loss(pred, torch.as_tensor(residual[idx], dtype=pred.dtype), ns, scale)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
        train, _ = evaluate(tr)
        val, val_predictions = evaluate(va)
        if not np.isfinite([train["mae_eV"], val["mae_eV"]]).all():
            raise ValueError(f"Nonfinite MAE at epoch {epoch}")
        manifest["history"].append(dict(epoch=epoch, train=train, val=val))
        if val["mae_eV"] < best:
            best = val["mae_eV"]
            manifest.update(best_epoch=epoch, best_val=val, best_train=train,
                            val_qm9_ids=qm9_ids[va].tolist(), best_val_predictions_eV=val_predictions)
            tmp = out / "best.tmp"
            torch.save(dict(state_dict=model.state_dict(), atomic_numbers=species.tolist(),
                            reference_eV=reference.tolist(), avg_neighbors=avg_neighbors,
                            model=args.model, config=config), tmp)
            tmp.replace(out / "best.pt")
        stopped = args.patience > 0 and epoch - manifest["best_epoch"] >= args.patience
        manifest.update(epochs_run=epoch, complete=(stopped or epoch == args.epochs),
                        cumulative_order_sha256=order_hash.hexdigest(), seconds=time.monotonic()-start)
        tmp = out / "history.tmp"
        tmp.write_text(json.dumps(manifest, indent=2) + "\n")
        tmp.replace(out / "history.json")
        if epoch % 10 == 0 or manifest["complete"]:
            print(f"{args.name} epoch {epoch} train {train['mae_eV']:.4f}, val {val['mae_eV']:.4f}, "
                  f"best {best:.4f} at {manifest['best_epoch']}", flush=True)
        if stopped:
            break


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=["field", "nequip"], required=True)
    parser.add_argument("--lr", type=float, required=True)
    parser.add_argument("--name", required=True)
    parser.add_argument("--output-dir", type=Path, default=Path("results/tuning"))
    parser.add_argument("--interlayer", choices=["full", "center_gaussian"], default="full")
    parser.add_argument("--depth", type=int, default=2)
    parser.add_argument("--no-square", action="store_true")
    parser.add_argument("--zero-readout", action="store_true")
    parser.add_argument("--data", type=Path, default=Path("data/qm9_small.npz"))
    parser.add_argument("--epochs", type=int, default=200)
    parser.add_argument("--patience", type=int, default=20, help="0 trains for the full epoch budget")
    parser.add_argument("--seed", type=int, default=43)
    parser.add_argument("--threads", type=int, default=1)
    main(parser.parse_args())
