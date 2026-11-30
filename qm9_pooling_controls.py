"""Ablate pooling and refit only the original final layer on frozen QM9 fields."""
import csv
import json

import numpy as np
import torch

from benchmark_large_training import file_sha
from benchmark_qm9_properties import AtomFieldFeatures, DEFAULT_SPLIT, MoleculeModel, OUT as NATIVE, SEEDS, SPLIT_SEED, arrays
from prepare_qm9_properties import KEYS, QM9, SPECIES, THERMO, UNITS
from qm9_frozen_readout import CONFIRMATION_SIZE, OUT, ridge_readout


def apply_weights(state, x, counts):
    v = (x-counts@state["projection"])[:,state["active"]]/state["std"][state["active"]]
    return state["y_center"] + state["y_scale"]*(counts@state["composition_weights"] + v@state["weights"])


def descriptors(path, seed, ids, z, rows):
    folder = NATIVE/"atomfield_multiscale"/f"seed{seed}"
    m = MoleculeModel(AtomFieldFeatures()).eval().requires_grad_(False)
    m.load_state_dict(torch.load(folder/"best.pt",map_location="cpu",weights_only=True))
    with np.load(path) as d:
        np.testing.assert_array_equal(d["qm9_id"],ids[rows])
        counts = d["counts"]
        np.testing.assert_array_equal(counts,np.stack([(z[rows]==s).sum(1) for s in SPECIES],1))
        assert d["checkpoint_sha256"].item()==file_sha(folder/"best.pt")
        raw = torch.from_numpy(d["raw"])
        summed = d["base"]
    n = counts.sum(1)
    offsets = np.r_[0,n.cumsum()]
    assert offsets[-1]==len(raw)
    last, pred = [],[]
    with torch.no_grad():
        for i in range(0,len(rows),32):
            j=min(i+32,len(rows))
            elems=z[rows[i:j]]
            types=torch.tensor(np.searchsorted(SPECIES,elems[elems>0]))
            attrs=torch.nn.functional.one_hot(types,len(SPECIES)).float()
            features=raw[offsets[i]:offsets[j]]
            atom=m.atom(torch.cat((features,attrs),dim=1))
            agg=torch.segment_reduce(atom,"sum",lengths=torch.tensor(n[i:j]))
            inputs=torch.cat((agg/torch.tensor(n[i:j,None]),torch.as_tensor(counts[i:j]).float()/8.),1)
            q=m.molecule[:2](inputs)
            last.append(q.numpy())
            pred.append(m.molecule[2](q).numpy())
    archive=json.loads((folder/"metrics.json").read_text())
    native=np.concatenate(pred)*archive["scale"]+archive["center"]
    total=summed.sum(1)
    by_element=summed.reshape(len(n),-1)
    arms=dict(native_final_layer=np.concatenate(last).astype(np.float64),global_mean=total/n[:,None],
              global_sum=total,element_mean=by_element/n[:,None],element_sum=by_element)
    return arms,counts,native


def main():
    torch.set_num_threads(1)
    ids,z,_,truth,atomic_ref=arrays(QM9)
    perm = np.random.default_rng(SPLIT_SEED).permutation(len(ids))
    end = sum(DEFAULT_SPLIT)
    source, fresh = perm[:end], perm[end:end+CONFIRMATION_SIZE]
    tr,va,te=np.split(np.arange(end),np.cumsum(DEFAULT_SPLIT)[:-1])
    folder=OUT/"pooling"
    folder.mkdir(parents=True,exist_ok=True)
    summary=[]
    for seed in SEEDS:
        sf=f"seed{seed}.npz"
        X,c,native=descriptors(OUT/"features"/sf,seed,ids,z,source)
        X2,c2,native2=descriptors(OUT/"features/confirmation"/sf,seed,ids,z,fresh)
        with np.load(NATIVE/"atomfield_multiscale"/f"seed{seed}"/"test_predictions.npz") as replay:
            check=native[te].copy()
            check[:,THERMO]+=atomic_ref[source[te]]
            # CPU replays the original GPU summation and MLP.
            np.testing.assert_allclose(check,replay["pred"][:,:15],rtol=1e-5,atol=.003)
        for name,x in X.items():
            counts = np.ones((end,1)) if name=="native_final_layer" else np.column_stack((np.ones(end),c))
            counts2 = np.ones((len(fresh),1)) if name=="native_final_layer" else np.column_stack((np.ones(len(fresh)),c2))
            fitted,state=ridge_readout(x,counts,truth[source],tr,va)
            np.testing.assert_allclose(apply_weights(state,x[te],counts[te]),fitted[te],rtol=1e-10,atol=1e-8)
            predicted=apply_weights(state,X2[name],counts2)
            for split,y,p in (("test",truth[source[te]],fitted[te]),("confirmation",truth[fresh],predicted)):
                errs=np.abs(y-p).mean(0)
                summary.extend(dict(split=split,seed=seed,arm=name,label=k,unit=u,mae=float(err))
                               for k,u,err in zip(KEYS,UNITS,errs))
            if name=="element_sum":
                with np.load(OUT/f"seed{seed}"/"test_predictions.npz") as replay:
                    old=replay["base"].copy()
                    old[:,THERMO]-=atomic_ref[source[te]]
                    np.testing.assert_allclose(old,fitted[te],rtol=1e-6,atol=1e-6)
        for name,rs,p in (("test",source[te],native[te]),("confirmation",fresh,native2)):
            summary.extend(dict(split=name,seed=seed,arm="native",label=k,unit=u,mae=float(err))
                           for k,u,err in zip(KEYS,UNITS,np.abs(truth[rs]-p).mean(0)))
    with (folder/"scores.csv").open("w",newline="") as f:
        w=csv.DictWriter(f,fieldnames=list(summary[0]))
        w.writeheader()
        w.writerows(summary)
    print("Verified archived frozen heads and pooled feature arms.",flush=True)


if __name__=="__main__":
    main()
