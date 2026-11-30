"""Extract frozen atomic, radial, and directional descriptors on the archived QM9 split."""
import argparse
import json
from pathlib import Path

import numpy as np
import torch

from benchmark_large_training import file_sha
from benchmark_qm9_properties import (
    AtomFieldFeatures, Batch, DEFAULT_SPLIT, FreeCGFeatures, MoleculeModel, OUT,
    PaiNNFeatures, MaceFeatures, SEEDS, SPLIT_SEED, arrays, split,
)
from prepare_qm9_properties import QM9, SPECIES
from qm9_directional_probe import directional_gram


DEST = Path("results/qm9_readout_diagnosis/features")


def extract(method, device, confirmation=False):
    ids, z, xyz, _, _ = arrays(QM9)
    train, val, test = split(len(ids), DEFAULT_SPLIT)
    discovery = np.concatenate((train, val, test))
    if confirmation:
        order = np.random.default_rng(SPLIT_SEED).permutation(len(ids))[len(discovery):len(discovery)+2048]
        assert np.intersect1d(discovery, order).size == 0 and len(order) == 2048
        test_start = 0
    else:
        order = discovery
        test_start = len(train) + len(val)
    builders = {"atomfield_multiscale": AtomFieldFeatures, "painn": PaiNNFeatures, "freecg": FreeCGFeatures}
    if method == "mace":
        batches = [Batch(z,xyz,train[i:i+32],"cpu") for i in range(0,len(train),32)]
        neighbors = sum(b.edges.shape[1] for b in batches)/sum(len(b.z) for b in batches)
        builders["mace"] = lambda: MaceFeatures(neighbors)
        del batches
    is_field = method == "atomfield_multiscale"
    models, records, metadata = {}, {}, {}
    data_sha = file_sha(QM9)
    for seed in SEEDS:
        folder = OUT / method / f"seed{seed}"
        meta = json.loads((folder / "metrics.json").read_text())
        assert meta["data_sha256"] == data_sha and file_sha(folder/"best.pt") == meta["checkpoint_sha256"]
        m = MoleculeModel(builders[method]()).to(device).eval().requires_grad_(False)
        m.load_state_dict(torch.load(folder/"best.pt", map_location=device, weights_only=True))
        models[seed] = m
        metadata[seed] = meta
        records[seed] = {k: [] for k in (("base","raw","angular","radial","pred") if is_field else ("base","pred"))}
    for start in range(0,len(order),32):
        ix = order[start:start+32]
        batch = Batch(z, xyz, ix, device)
        if is_field:
            batch.plan = models[SEEDS[0]].features.model.prepare_topology(batch.z, batch.edges_cpu)
        local = batch.group*len(SPECIES) + batch.z

        def pool(values):
            sums = values.new_zeros((len(ix)*len(SPECIES), values.shape[-1]), dtype=torch.float64)
            sums.index_add_(0,local,values.double())
            return sums.reshape(len(ix),len(SPECIES),-1).cpu().numpy()

        for seed, model in models.items():
            store = records[seed]
            with torch.no_grad():
                features = model.features(batch)
                store["base"].append(pool(features))
                if is_field:
                    field = model.features.model
                    _, narrow, wide = field.atomic_channels(batch.z,batch.pos,batch.plan,probe_variance=(.45**2,.55**2))
                    radial = (wide.double()-narrow.double())/.10
                    i,j = model.features.pairs
                    store["radial"].append(pool(radial[:,i]*radial[:,j]))
                    store["angular"].append(pool(directional_gram(field,batch.z,batch.pos,batch.plan,width=.5)))
                    store["raw"].append(features.cpu().numpy())
                if start >= test_start:
                    atom = model.atom(torch.cat((features,batch.attrs),1))
                    vals = torch.cat((atom,batch.attrs),1)
                    sums = vals.new_zeros((len(ix),vals.shape[1])).index_add_(0,batch.group,vals)
                    prediction = model.molecule(torch.cat((sums[:,:32]/batch.sizes[:,None], sums[:,32:]/8.),1)).cpu().numpy()
                    store["pred"].append(prediction)
    counts = np.stack([(z[order]==s).sum(1) for s in SPECIES],axis=1)
    destination = DEST/"confirmation" if confirmation else DEST
    destination.mkdir(parents=True,exist_ok=True)
    for seed,store in records.items():
        meta = metadata[seed]
        folder = OUT / method / f"seed{seed}"
        out = {key: np.concatenate(values) for key,values in store.items()}
        pred = out.pop("pred").astype(np.float64)*meta["scale"]+meta["center"]
        with np.load(QM9) as data:
            ref = counts[test_start:]@data["ref_eV"]
        pred[:,10:14] += ref
        if confirmation:
            out["native_pred"] = pred
        else:
            with np.load(folder/"test_predictions.npz") as old:
                np.testing.assert_array_equal(old["qm9_id"],ids[test])
                np.testing.assert_allclose(pred,old["pred"][:,:15],atol=3.e-3,rtol=2.e-5)
        for key,v in out.items():
            assert np.isfinite(v).all(), key
        stem = f"seed{seed}" if is_field else f"baseline_{method}_seed{seed}"
        filename = destination/(stem+".npz")
        tmp = destination/(stem+".tmp.npz")
        np.savez(tmp,**out,qm9_id=ids[order],counts=counts,checkpoint_sha256=meta["checkpoint_sha256"],
                 data_sha256=data_sha)
        tmp.replace(filename)
        print(filename,flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model",choices=("atomfield_multiscale","painn","mace","freecg"))
    parser.add_argument("--confirmation",action="store_true")
    parser.add_argument("--device",default="cuda:0")
    args = parser.parse_args()
    torch.set_num_threads(1)
    torch.cuda.set_device(args.device)
    torch.backends.cuda.matmul.allow_tf32 = False
    extract(args.model,args.device,args.confirmation)
