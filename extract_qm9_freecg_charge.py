"""Apply the AtomField neutral charge dipole readout to frozen FreeCG scalar channels."""
import argparse
import json

import numpy as np
import torch

from benchmark_qm9_properties import Batch, DEFAULT_SPLIT, SEEDS, SPLIT_SEED
from extract_qm9_dipole_features import MU, dipole_magnitude, frozen, neutral_charge_basis
from prepare_qm9_properties import QM9, SPECIES
from qm9_dipole_readout import OUT as DIPOLE, fit_arm, matrix
from qm9_frozen_readout import CONFIRMATION_SIZE, file_sha, write_csv


OUT = DIPOLE / "freecg_charge"
WIDTH = len(SPECIES)*(1+64)


def cohorts(length):
    order = np.random.default_rng(SPLIT_SEED).permutation(length)
    discovery = sum(DEFAULT_SPLIT)
    total = discovery+2*CONFIRMATION_SIZE
    assert total <= length and len(np.unique(order[:total])) == total
    return {
        "discovery": order[:discovery],
        "confirmation": order[discovery:discovery+CONFIRMATION_SIZE],
        "blind": order[discovery+CONFIRMATION_SIZE:total],
    }


def save_arrays(path, **items):
    tmp = path.with_suffix(".tmp.npz")
    np.savez(tmp, **items)
    tmp.replace(path)


@torch.no_grad()
def extract(seed, device):
    # This phase opens geometry and IDs only. The blind labels are never needed
    # to generate descriptors or to verify the archived native-head replay.
    with np.load(QM9) as data:
        ids,z,xyz = (data[k] for k in ("qm9_id","z","pos"))
    data_sha = file_sha(QM9)
    model,meta = frozen("freecg",seed,data_sha,device)
    groups = cohorts(len(ids))
    for tag, ix in groups.items():
        charge = np.empty((len(ix), WIDTH, 3))
        native = np.empty(len(ix))
        for i in range(0,len(ix),32):
            group = ix[i:i+32]
            batch = Batch(z,xyz,group,device)
            scalar = model.features(batch)
            assert scalar.shape == (len(batch.z),64)
            local = neutral_charge_basis(batch,scalar)
            charge[i:i+len(group)] = local
            native[i:i+len(group)] = dipole_magnitude(model,batch,scalar,meta)

        # Check that translating, rotating, and inverting actual input geometry
        # before recomputing frozen FreeCG states gives the transformed basis.
        check_ids = ix[:8]
        moved = xyz[check_ids]@np.array([[0.,0.,1.],[0.,1.,0.],[1.,0.,0.]],dtype=xyz.dtype)
        transformed = Batch(z[check_ids],moved+np.array([2.,-1.,.5],dtype=xyz.dtype),
                            np.arange(len(check_ids)),device)
        moved_basis = neutral_charge_basis(transformed,model.features(transformed))
        np.testing.assert_allclose(moved_basis,charge[:len(check_ids),:,[2,1,0]],atol=3e-4,rtol=2e-4)
        equiv_error = float(np.abs(moved_basis-charge[:len(check_ids),:,[2,1,0]]).max())
        np.testing.assert_allclose(charge[:,::65].sum(1),0,atol=1e-10)
        if tag == "blind":
            reference = DIPOLE/"features"/tag/f"seed{seed}.npz"
            with np.load(reference) as old:
                np.testing.assert_array_equal(old["qm9_id"],ids[ix])
                checked_mu = old["freecg_native_mu"]
            native_subset = native
        else:
            subset = slice(sum(DEFAULT_SPLIT[:2]),None) if tag=="discovery" else slice(None)
            root = DIPOLE.parent if tag=="discovery" else DIPOLE.parent/tag
            with np.load(root/f"seed{seed}"/"test_predictions.npz") as old:
                np.testing.assert_array_equal(old["qm9_id"],ids[ix][subset])
                checked_mu = old["freecg_native"][:,MU]
            native_subset = native[subset]
        np.testing.assert_allclose(native_subset,checked_mu,atol=3e-5,rtol=1e-5)
        assert np.isfinite(charge).all() and np.isfinite(native).all()
        dest = OUT/"features"/tag
        dest.mkdir(parents=True,exist_ok=True)
        save_arrays(dest/f"seed{seed}.npz",charge=charge,native_mu=native,qm9_id=ids[ix],
                    checkpoint_sha256=meta["checkpoint_sha256"],data_sha256=data_sha,
                    equivariance_max_abs=equiv_error)
        print("extracted",seed,tag,charge.shape,equiv_error,flush=True)


def fit(seed,device):
    path = OUT/"features"/"discovery"/f"seed{seed}.npz"
    n,nval,_ = DEFAULT_SPLIT
    with np.load(QM9) as data, np.load(path) as features:
        ix = cohorts(len(data["qm9_id"]))["discovery"][:n+nval]
        train_val_id = data["qm9_id"][ix]
        np.testing.assert_array_equal(features["qm9_id"][:len(ix)],train_val_id)
        v = features["charge"][:len(ix)]
        y = data["y"][ix,MU]
    w,details = fit_arm(v,y,n,device)
    dest = OUT/f"seed{seed}"
    dest.mkdir(parents=True,exist_ok=True)
    save_arrays(dest/"weights.npz",w=w,descriptor_sha256=file_sha(path),train_val_id=train_val_id)
    record = dict(seed=seed,weights_sha256=file_sha(dest/"weights.npz"),charge=details)
    (dest/"fit.json").write_text(json.dumps(record,indent=2)+"\n")
    print("fit",seed,details["rank"],min(details["val_mae_D"]),flush=True)


def score():
    weights = {}
    for seed in SEEDS:
        path = OUT/f"seed{seed}"/"weights.npz"
        with np.load(path) as params:
            assert json.loads((path.parent/"fit.json").read_text())["weights_sha256"]==file_sha(path)
            assert str(params["descriptor_sha256"].item())==file_sha(OUT/"features"/"discovery"/f"seed{seed}.npz")
            weights[seed] = params["w"]
    with np.load(QM9) as data:
        ids,target = data["qm9_id"],data["y"][:,MU]
    per_seed,summary,contrasts = [],[],[]
    for tag,ix in cohorts(len(ids)).items():
        subset = slice(sum(DEFAULT_SPLIT[:2]),None) if tag=="discovery" else slice(None)
        label = "test" if tag=="discovery" else tag
        y = target[ix][subset]
        pred = {}
        for seed,weight in weights.items():
            with np.load(OUT/"features"/tag/f"seed{seed}.npz") as f:
                np.testing.assert_array_equal(f["qm9_id"],ids[ix])
                v = f["charge"][subset]
                pred[f"freecg_charge_seed{seed}"] = np.linalg.norm((matrix(v)@weight).reshape(-1,3),axis=1)
                pred[f"freecg_native_seed{seed}"] = f["native_mu"][subset]
        for arm in ("freecg_charge","freecg_native"):
            maes = []
            for seed in SEEDS:
                value = float(np.abs(pred[f"{arm}_seed{seed}"]-y).mean())
                per_seed.append(dict(cohort=label,arm=arm,seed=seed,mae_D=value))
                maes.append(value)
            summary.append(dict(cohort=label,arm=arm,mae_D=np.mean(maes),seed_sd_D=np.std(maes,ddof=1)))
        # Paired bootstrap across molecules. Keep the three frozen seeds fixed
        # and include their average signed difference in absolute error.
        with np.load(DIPOLE/f"{label}_predictions.npz") as atomfield:
            np.testing.assert_array_equal(atomfield["qm9_id"],ids[ix][subset])
            np.testing.assert_allclose(atomfield["target"],y,rtol=0,atol=0)
            ref = np.stack([np.abs(pred[f"freecg_charge_seed{seed}"]-y) for seed in SEEDS])
            samples = np.random.default_rng(7291).multinomial(len(y),np.full(len(y),1/len(y)),size=2000)/len(y)
            for tag_name,arm,source in (("atomfield_charge","charge",atomfield),
                                        ("atomfield_both","both",atomfield),
                                        ("freecg_native","freecg_native",pred)):
                residual = np.stack([np.abs(source[f"{arm}_seed{seed}"]-y) for seed in SEEDS])
                delta = (residual-ref).mean(0)
                lower,upper = np.quantile(samples@delta,[.025,.975])
                contrasts.append(dict(cohort=label,contrast=f"{tag_name}_minus_freecg_charge",
                                      delta_mae_D=delta.mean(),lo95_D=lower,hi95_D=upper))
        np.savez_compressed(OUT/f"{label}_predictions.npz",qm9_id=ids[ix][subset],target=y,**pred)
    write_csv(OUT/"per_seed.csv",per_seed)
    write_csv(OUT/"scores.csv",summary)
    write_csv(OUT/"paired.csv",contrasts)
    for row in summary: print(row,flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("action",choices=("extract","fit","score"))
    p.add_argument("--seed",type=int,choices=SEEDS,default=43)
    p.add_argument("--device",default="cuda:1")
    args = p.parse_args()
    torch.set_num_threads(1)
    if args.device.startswith("cuda"):
        torch.cuda.set_device(args.device)
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
    if args.action=="extract":
        extract(args.seed,args.device)
    elif args.action=="fit":
        fit(args.seed,args.device)
    else:
        score()
