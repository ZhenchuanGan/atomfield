"""Paired QM9 head refits on cached, frozen per-atom field features."""
import argparse
import hashlib
import io
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
from torch import nn

from benchmark_large_training import file_sha, save_json
from benchmark_qm9_properties import (
    AtomFieldFeatures, DEFAULT_SPLIT, KEYS, MoleculeModel, OUT as NATIVE, SEEDS, SPLIT_SEED, arrays, split,
)
from prepare_qm9_properties import QM9, SPECIES, THERMO
from qm9_frozen_readout import OUT, grouped_error, grouped_pairs, native_prediction, write_csv


LABELS = ("U0", "alpha")
COLS = [KEYS.index(label) for label in LABELS]
BATCH_SIZE = 32
EPOCHS = 32
LR = .002


class CachedFeatures(nn.Module):
    def forward(self, batch):
        return batch.x


def make_batches(raw, z, target, ids, device):
    batches = []
    sizes = (z != 0).sum(1)
    offsets = np.r_[0, np.cumsum(sizes)]
    assert len(raw) == offsets[-1] and raw.shape[1] == 42
    for start in range(0, len(z), BATCH_SIZE):
        stop = min(start+BATCH_SIZE, len(z))
        numbers = z[start:stop]
        types = np.searchsorted(SPECIES, numbers[numbers != 0])
        attrs = torch.nn.functional.one_hot(torch.as_tensor(types, device=device), len(SPECIES)).float()
        sizes_batch = sizes[start:stop]
        batches.append(SimpleNamespace(
            x=torch.as_tensor(raw[offsets[start]:offsets[stop]], device=device),
            attrs=attrs,
            sizes=torch.as_tensor(sizes_batch, device=device),
            group=torch.as_tensor(np.repeat(np.arange(stop-start), sizes_batch), device=device),
            y=torch.as_tensor(target[start:stop], device=device, dtype=torch.float32),
            ids=ids[start:stop],
        ))
    return np.split(np.arange(len(batches)), np.cumsum(DEFAULT_SPLIT)[:-1]//BATCH_SIZE), batches


@torch.no_grad()
def predict(model, batches, indices):
    return torch.cat([model(batches[j]) for j in indices]).cpu().numpy().astype(np.float64)


def fit(seed, task, batches, batch_ids, center, scale, expected_order, locked=None):
    # Same random initialization of every head parameter, including the 15 output rows.
    torch.manual_seed(seed)
    model = MoleculeModel(AtomFieldFeatures())
    model.features = CachedFeatures()
    buffer = io.BytesIO()
    torch.save(model.state_dict(),buffer)
    init_hash = hashlib.sha256(buffer.getvalue()).hexdigest()
    device = batches[0].x.device
    model = model.to(device)
    opt = torch.optim.Adam(model.parameters(), lr=LR)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(opt, EPOCHS, eta_min=.1*LR)
    train, val, test = batch_ids
    active = COLS if task=="joint" else [KEYS.index(task)]
    loss_cols = slice(None) if task=="joint" else slice(active[0],active[0]+1)
    yt = torch.cat([batches[j].y for j in val]).cpu().numpy().astype(np.float64)
    rng = np.random.default_rng(seed)
    order = hashlib.sha256()
    best = {k:float("inf") for k in active}
    checkpoints, epochs, history = {}, {}, []
    for epoch in range(1,EPOCHS+1):
        model.train()
        for j in rng.permutation(train):
            b = batches[j]
            opt.zero_grad(set_to_none=True)
            loss = nn.functional.mse_loss(model(b)[:,loss_cols], b.y[:,loss_cols])
            loss.backward()
            opt.step()
            order.update(b.ids.astype("<i8",copy=False).tobytes())
        scheduler.step()
        model.eval()
        val_errors = np.abs((predict(model,batches,val)-yt)*scale).mean(0)
        row = {KEYS[k]:float(val_errors[k]) for k in active}
        if not np.isfinite(list(row.values())).all():
            raise FloatingPointError(f"Non-finite validation errors: {row}")
        history.append(row)
        for k in active:
            selected = epoch == locked['best_epoch'][KEYS[k]] if locked else val_errors[k] < best[k]
            if selected:
                best[k] = val_errors[k]
                epochs[k] = epoch
                checkpoints[k] = {n:v.detach().clone() for n,v in model.state_dict().items()}
    assert order.hexdigest() == expected_order
    pred = {}
    for k in active:
        model.load_state_dict(checkpoints[k])
        pred[KEYS[k]] = predict(model,batches,test)[:,k]*scale[k]+center[k]
    return pred, checkpoints, dict(initial_head_sha256=init_hash,order_sha256=order.hexdigest(),
                      best_epoch={KEYS[k]:v for k,v in epochs.items()},val_history=history)


def run(seed, device, dest, recover=False):
    ids,z,_,ys,atomref = arrays(QM9)
    ix = np.concatenate(split(len(ids), DEFAULT_SPLIT))
    ids,z,ys,atomref = ids[ix],z[ix],ys[ix],atomref[ix]
    tr,va,te = np.split(np.arange(len(ix)), np.cumsum(DEFAULT_SPLIT)[:-1])
    center,scale = ys[tr].mean(0),ys[tr].std(0)
    y_scaled = (ys-center)/scale
    ytest = ys[te].copy()
    ytest[:,THERMO] += atomref[te]
    counts = np.stack([(z==a).sum(1) for a in SPECIES],axis=1)
    pairs,formulae = grouped_pairs(counts[te])
    data_hash = file_sha(QM9)
    native, checkpoint_hash = native_prediction("atomfield_multiscale", seed, data_hash, ids[te], ytest)
    native_meta = json.loads((NATIVE/"atomfield_multiscale"/f"seed{seed}"/"metrics.json").read_text())
    for key,value in (("lr",LR),("epochs",EPOCHS),("batch_size",BATCH_SIZE)):
        assert native_meta[key]==value
    path = OUT/"features"/f"seed{seed}.npz"
    with np.load(path) as data:
        np.testing.assert_array_equal(ids,data["qm9_id"])
        assert checkpoint_hash==data["checkpoint_sha256"].item() and data_hash==data["data_sha256"].item()
        np.testing.assert_array_equal(counts,data["counts"])
        raw = data["raw"]
    n_train_atoms = int(counts[tr].sum())
    x_mean = raw[:n_train_atoms].mean(0,dtype=np.float64)
    x_std = raw[:n_train_atoms].std(0,dtype=np.float64)
    if not np.all(np.isfinite(x_std)) or np.any(x_std<=0):
        raise ValueError("Invalid training feature scale")
    folder = dest/f"seed{seed}"
    folder.mkdir(parents=True,exist_ok=True)
    outputs = dict(native=native[:,COLS])
    protocol = {}
    recovery = {}
    if recover:
        orig = json.loads((folder/"metrics.json").read_text())
        assert orig["files"]["features"]==file_sha(path) and orig["files"]["data"]==data_hash
        assert orig["files"]["checkpoint"]==checkpoint_hash
        archived = np.load(folder/"predictions.npz")
        np.testing.assert_array_equal(archived["x_mean"],x_mean)
        np.testing.assert_array_equal(archived["x_std"],x_std)
        np.testing.assert_array_equal(archived["qm9_id"],ids[te])
    order_hash = native_meta["order_sha256"]

    for mode in ("raw","standardized"):
        features = raw if mode=="raw" else ((raw-x_mean)/x_std).astype(np.float32)
        batch_ids,batches = make_batches(features,z,y_scaled,ids,device)
        for task in ("joint",*LABELS):
            name = mode+"_"+task
            pred,states,record = fit(seed,task,batches,batch_ids,center,scale,order_hash,
                                     orig["training"][name] if recover else None)
            protocol[name] = record
            for label,p in pred.items():
                k = KEYS.index(label)
                if label=="U0":
                    p = p+atomref[te,0]
                outputs[name+"_"+label] = p
            if recover:
                previous = orig["training"][name]
                for key in ("order_sha256","initial_head_sha256","best_epoch"):
                    assert previous[key]==record[key], key
                deltas = {label:float(np.max(np.abs(outputs[name+"_"+label]-archived[name+"_"+label]))) for label in pred}
                recovery[name] = deltas
                print("replay",seed,name,deltas,flush=True)
            for label in pred:
                k = KEYS.index(label)
                torch.save({n:v.cpu() for n,v in states[k].items()},folder/(name+"_"+label+".pt"))
            print(seed,name,record["best_epoch"],flush=True)

    assert len({r["initial_head_sha256"] for r in protocol.values()})==1
    if recover:
        archived.close()
        save_json(folder/"recovery.json",dict(provenance="Replayed saved training trajectory and locked epochs",
                  maximum_original_test_prediction_differences=recovery))
        return []
    scores = []
    for label_id,label in enumerate(LABELS):
        y = ytest[:,COLS[label_id]]
        for mode in ("native","raw_joint","raw_"+label,"standardized_joint","standardized_"+label):
            pred = outputs["native"][:,label_id] if mode=="native" else outputs[mode+"_"+label]
            residual = pred-y
            scores.append(dict(seed=seed,label=label,mode=mode,
                               mae=float(np.abs(residual).mean()),
                               isomer_pair_mae=float(grouped_error(residual,pairs).mean())))
    np.savez_compressed(folder/"predictions.npz",**outputs,qm9_id=ids[te],target=ytest[:,COLS],
                        x_mean=x_mean,x_std=x_std)
    save_json(folder/"recovery.json",dict(provenance="Saved selected tensors in the original fit",
              maximum_original_test_prediction_differences={
                  name:{label:0. for label in record["best_epoch"]} for name,record in protocol.items()}))
    save_json(folder/"metrics.json",dict(scores=scores,training=protocol,seed=seed,split_seed=SPLIT_SEED,
              batch_size=BATCH_SIZE,epochs=EPOCHS,lr=LR,formula_groups=len(formulae),files=dict(
              checkpoint=checkpoint_hash,data=data_hash,features=file_sha(path))))
    return scores


def confirm(seed, device, dest):
    folder = dest/f"seed{seed}"
    meta = json.loads((folder/"metrics.json").read_text())
    replay = json.loads((folder/"recovery.json").read_text())["maximum_original_test_prediction_differences"]
    replay_max = max(max(v.values()) for v in replay.values())
    if not np.isfinite(replay_max) or replay_max>1e-3:
        raise ValueError(f"Restored head deviates on the original test set by {replay_max}")
    ids,z,_,ys,atomref = arrays(QM9)
    seq = np.random.default_rng(SPLIT_SEED).permutation(len(ids))
    start = sum(DEFAULT_SPLIT)
    ix = seq[start:start+2048]
    previous = np.concatenate(split(len(ids),DEFAULT_SPLIT))
    np.testing.assert_array_equal(seq[:start],previous)
    assert len(np.unique(ids[np.r_[previous,ix]])) == start+2048
    train_ys = ys[seq[:DEFAULT_SPLIT[0]]]
    center,scale = train_ys.mean(0),train_ys.std(0)
    ids,z,atomref,ys = ids[ix],z[ix],atomref[ix],ys[ix]
    counts = np.stack([(z==a).sum(1) for a in SPECIES],axis=1)
    pairs,formulae = grouped_pairs(counts)
    path = OUT/"features"/"confirmation"/f"seed{seed}.npz"
    with np.load(path) as f:
        np.testing.assert_array_equal(f["qm9_id"],ids)
        np.testing.assert_array_equal(f["counts"],counts)
        assert f["checkpoint_sha256"].item()==meta["files"]["checkpoint"]
        assert f["data_sha256"].item()==meta["files"]["data"]==file_sha(QM9)
        raw = f["raw"]
        outputs = {"native":f["native_pred"][:,COLS]}
    with np.load(folder/"predictions.npz") as f:
        x_mean,x_std = f["x_mean"],f["x_std"]
    model = MoleculeModel(AtomFieldFeatures())
    model.features = CachedFeatures()
    model = model.to(device).eval()
    hashes = {}
    for mode in ("raw","standardized"):
        features = raw if mode=="raw" else ((raw-x_mean)/x_std).astype(np.float32)
        _,batches = make_batches(features,z,np.zeros((len(ids),len(KEYS))),ids,device)
        for task in ("joint",*LABELS):
            for label in (LABELS if task=="joint" else (task,)):
                key = mode+"_"+task+"_"+label
                checkpoint = folder/(key+".pt")
                model.load_state_dict(torch.load(checkpoint, map_location=device,weights_only=True))
                k = KEYS.index(label)
                pred = predict(model,batches,range(len(batches)))[:,k]*scale[k]+center[k]
                outputs[key] = pred+atomref[:,0] if label=="U0" else pred
                hashes[key] = file_sha(checkpoint)
    ys[:,THERMO] += atomref
    scores = []
    for j,label in enumerate(LABELS):
        for mode in ("native","raw_joint","raw_"+label,"standardized_joint","standardized_"+label):
            pred = outputs["native"][:,j] if mode=="native" else outputs[mode+"_"+label]
            error = pred-ys[:,COLS[j]]
            scores.append(dict(seed=seed,label=label,mode=mode,mae=float(np.abs(error).mean()),
                               isomer_pair_mae=float(grouped_error(error,pairs).mean())))
    out = dest/"confirmation"/f"seed{seed}"
    out.mkdir(parents=True,exist_ok=True)
    np.savez_compressed(out/"predictions.npz",**outputs,qm9_id=ids,target=ys[:,COLS])
    save_json(out/"metrics.json",dict(scores=scores,seed=seed,training_metadata=file_sha(folder/"metrics.json"),
              replay_max_abs_original_test_difference=replay_max,maximum_original_test_prediction_differences=replay,
              repeated_formulae=len(formulae),prelocked_epoch_weight_sha256=hashes,features_sha256=file_sha(path)))
    return scores


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="cuda:1")
    parser.add_argument("--recover",action="store_true")
    parser.add_argument("--confirmation",action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(1)
    torch.cuda.set_device(args.device)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    dest = OUT/"mlp"
    rows = []
    if args.recover and args.confirmation:
        raise ValueError("Recover the locked epochs first in a separate invocation.")
    for seed in SEEDS:
        if args.confirmation:
            rows.extend(confirm(seed,args.device,dest))
        else:
            rows.extend(run(seed,args.device,dest,args.recover))
    if args.recover:
        return
    if args.confirmation:
        dest = dest/"confirmation"
    write_csv(dest/"per_seed.csv",rows)
    mean = []
    for label in LABELS:
        for mode in ("native","raw_joint","raw_"+label,"standardized_joint","standardized_"+label):
            sample = [row for row in rows if row["label"]==label and row["mode"]==mode]
            avg = {k:float(np.mean([r[k] for r in sample])) for k in ("mae","isomer_pair_mae")}
            mean.append(dict(label=label,mode=mode,**avg))
    write_csv(dest/"summary.csv",mean)
    print(mean,flush=True)


if __name__=="__main__":
    main()
