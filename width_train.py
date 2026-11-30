"""Matched width-learning experiment on QM9. Only train and validation data select weights."""
import argparse
import hashlib
import json
from pathlib import Path
import time

import numpy as np
import torch

from atom_field import AtomFieldPotential
from width_energy import width_energy


class WidthData:
    def predict(self, model, ids):
        pair_fn = None
        if self.pos.is_cuda and self.pos.dtype == torch.float32:
            from width_pairs_cuda import width_pairs_cuda
            pair_fn = width_pairs_cuda
        return width_energy(model, self.z[ids], self.pos[ids], self.mask[ids], pair_fn=pair_fn)


def load_data(device="cuda:0", include_holdouts=False):
    """Compact species IDs; all targets are in eV. test and extra exist only on request."""
    d = WidthData()
    with np.load("data/qm9_small.npz") as source:
        tr, va = source["train_idx"], source["val_idx"]
        parts = [tr, va]
        if include_holdouts:
            parts.append(source["test_idx"])
        ids = np.concatenate(parts)
        arrays = {k: source[k][ids] for k in ("z","pos","energy","qm9_id")}
    if include_holdouts:
        with np.load("data/qm9_fresh.npz") as extra:
            arrays = {k: np.concatenate((v,extra[k])) for k,v in arrays.items()}
    sizes = arrays["z"].astype(bool).sum(-1)
    species = np.unique(arrays["z"][:len(tr)])
    species = species[species>0]
    counts = np.stack([(arrays["z"] == z).sum(-1) for z in species], axis=-1)
    if not np.array_equal(counts.sum(-1), sizes):
        raise ValueError("evaluation contains an element absent from training")
    reference = np.linalg.lstsq(counts[:len(tr)], arrays["energy"][:len(tr)],rcond=None)[0]
    tensor = lambda x: torch.as_tensor(x, device=device)
    d.species = species.tolist()
    d.reference_eV = reference.tolist()
    d.reference = tensor(counts @ reference)
    d.full_energy = tensor(arrays["energy"])
    d.residual = d.full_energy - d.reference
    d.scale = float(np.std(arrays["energy"][:len(tr)] / sizes[:len(tr)]))
    d.sizes, d.qm9_id = tensor(sizes), tensor(arrays["qm9_id"])
    d.mask = tensor(arrays["z"]!=0)
    d.z = tensor(np.searchsorted(species,arrays["z"]))
    d.pos = tensor(arrays["pos"].astype(np.float32))
    d.train = tensor(np.arange(len(tr)))
    d.val = tensor(np.arange(len(tr),len(tr)+len(va)))
    if include_holdouts:
        d.test = tensor(np.arange(len(tr)+len(va),len(ids)))
        d.extra = tensor(np.arange(len(ids),len(sizes)))
    return d


def digest_shared(model):
    h = hashlib.sha256()
    for k,v in model.state_dict().items():
        if k != 'field.log_sigma':
            h.update(k.encode())
            h.update(v.detach().cpu().contiguous().numpy().tobytes())
    return h.hexdigest()


def run(args):
    torch.manual_seed(args.seed)
    torch.set_num_threads(1)
    rng = np.random.default_rng(args.seed)
    data = load_data(args.device)
    model = AtomFieldPotential(len(data.species), width_mode=args.mode).to(args.device)
    optimizer = torch.optim.Adam(model.parameters(), lr=0.003)
    output = Path(args.root)/f"{args.mode}_seed{args.seed}"
    output.mkdir(parents=True,exist_ok=True)
    config = {"width_mode":args.mode,"num_elements":len(data.species),"seed":args.seed,
              "lr":0.003,"epochs":args.epochs,"batch_size":8,"device":args.device,"dtype":"float32"}
    def widths():
        return model.field.initial_widths().detach().cpu().flatten().tolist()

    @torch.no_grad()
    def mae(ids):
        err = torch.cat([data.predict(model, batch) for batch in ids.split(8)])-data.residual[ids]
        return err.abs().mean().item()

    record = dict(config=config, parameters=sum(p.numel() for p in model.parameters()),
                  shared_init_sha256=digest_shared(model),initial_widths_A=widths(),
                  reference_eV=data.reference_eV,atomic_numbers=data.species,energy_scale=data.scale,
                  initial_train_mae_eV=mae(data.train),initial_val_mae_eV=mae(data.val),
                  train_count=len(data.train),val_count=len(data.val),history=[],complete=False)
    best = float("inf")
    batch_digest = hashlib.sha256()
    start=time.monotonic()
    for epoch in range(1,args.epochs+1):
        order = rng.permutation(len(data.train))
        batch_digest.update(order.astype('<i8').tobytes())
        for ids in torch.tensor(order,device=args.device).split(8):
            pred=data.predict(model,ids)
            loss=((pred-data.residual[ids].float())/(data.scale*data.sizes[ids])).square().mean()
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
        val=mae(data.val)
        if not np.isfinite(val):
            raise ValueError("nonfinite validation error")
        row=dict(epoch=epoch,val_mae_eV=val,widths_A=widths())
        record['history'].append(row)
        if val<best:
            best=val
            record.update(best_epoch=epoch,best_val_mae_eV=val,best_train_mae_eV=mae(data.train),
                          best_widths_A=row['widths_A'])
            tmp=output/'best.tmp'
            torch.save(dict(state_dict=model.state_dict(), config=config,epoch=epoch, val_mae_eV=val,
                            atomic_numbers=data.species,reference_eV=data.reference_eV), tmp)
            tmp.replace(output/'best.pt')
        record.update(complete=epoch==args.epochs,epochs_run=epoch,cumulative_order_sha256=batch_digest.hexdigest(),
                      seconds=time.monotonic()-start)
        tmp=output/'history.tmp'
        tmp.write_text(json.dumps(record,indent=2)+'\n')
        tmp.replace(output/'history.json')
        if epoch % 25 == 0 or epoch==1:
            print(args.mode,args.seed,epoch,f'val={val:.4f} best={best:.4f}',flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode",choices=["fixed","shared","per_channel"],required=True)
    parser.add_argument("--seed",type=int,default=43)
    parser.add_argument("--epochs",type=int,default=200)
    parser.add_argument("--device",default="cuda:0")
    parser.add_argument("--root",default="results/widths")
    run(parser.parse_args())
