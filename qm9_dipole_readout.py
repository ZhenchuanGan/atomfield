"""Train and score charge and local field vector readouts of QM9 dipole magnitudes."""
import argparse
import json

import numpy as np
import torch

from benchmark_qm9_properties import DEFAULT_SPLIT, KEYS, OUT as NATIVE, QM9, SEEDS, SPLIT_SEED
from qm9_frozen_readout import CONFIRMATION_SIZE, OUT as DIAG, file_sha, write_csv


OUT = DIAG / "dipole"
FEATURES = OUT / "features"
ARMS = ("constant_charge", "charge", "moment", "both")
LAMBDAS = np.array([0., 1.e-8, 1.e-6, 1.e-4, 1.e-2])
SVD_CUT = 1.e-6
NSTEPS = 320
NSTART = 5
MU = KEYS.index("mu")


def dataset():
    with np.load(QM9) as d:
        ids = d["qm9_id"]
        target = d["y"][:,MU]
    perm = np.random.default_rng(SPLIT_SEED).permutation(len(ids))
    sizes = (*DEFAULT_SPLIT,CONFIRMATION_SIZE,CONFIRMATION_SIZE)
    sections = np.split(perm[:sum(sizes)],np.cumsum(sizes)[:-1])
    return [(ids[s], target[s]) for s in sections]


def load_vectors(path, ids, subset, seed):
    with np.load(path) as d:
        np.testing.assert_array_equal(d["qm9_id"],ids)
        if "checkpoint_sha256" in d.files:
            ckpt = NATIVE/"atomfield_multiscale"/f"seed{seed}"/"best.pt"
            assert str(d["checkpoint_sha256"].item()) == file_sha(ckpt)
        charge = d["charge"][subset]
        moment = d["moment"][subset]
    if charge.shape != (len(ids[subset]),215,3) or moment.shape != (len(ids[subset]),20,3):
        raise ValueError("Unexpected vector feature dimensions")
    if not (np.isfinite(charge).all() and np.isfinite(moment).all()):
        raise ArithmeticError("Nonfinite vector descriptors")
    return charge,moment


def features(charge, moment, name):
    if name == "constant_charge":
        return charge[:,::43]
    if name == "charge":
        return charge
    if name == "moment":
        return moment
    if name == "both":
        return np.concatenate((charge,moment),axis=1)
    raise KeyError(name)


def matrix(v):
    return np.ascontiguousarray(v.transpose(0,2,1).reshape(3*len(v),-1),dtype=np.float64)


def fit_arm(v, y, n, device):
    x = matrix(v)
    # No per-axis means: subtracting a laboratory-frame vector breaks equivariance.
    rms = np.sqrt((x[:3*n]**2).sum(0)/n)
    active = rms > 0
    scaled = x[:,active]/rms[active]
    left, singular, vt = np.linalg.svd(scaled[:3*n], full_matrices=False)
    keep = singular > singular[0]*SVD_CUT
    sigma = singular[keep]/np.sqrt(n)
    transform = vt[keep].T / (rms[active,None]*sigma)
    tensor = lambda value: torch.as_tensor(np.ascontiguousarray(value),dtype=torch.float64,device=device)
    design = tensor(left[:,keep]*np.sqrt(n))
    target = tensor(y[:n])
    penalty = tensor(np.repeat(LAMBDAS,NSTART)[None,:]/sigma[:,None]**2)
    rng = np.random.default_rng(20261129)
    # Two spectral directions of the training-only amplitude-weighted Gram and three fixed random starts.
    weighted = design * torch.repeat_interleave(target.square(),3)[:,None]
    _, directions = torch.linalg.eigh(design.T @ weighted/n)
    random_starts = tensor(rng.normal(size=(len(sigma),NSTART-2)))
    starts = torch.cat((directions[:,-2:],random_starts),1)
    starts /= torch.linalg.vector_norm(starts,dim=0)
    w = starts.repeat(1,len(LAMBDAS))*torch.sqrt(target.square().mean())
    # Alternately align a latent dipole with each predicted vector and solve the vector ridge exactly.
    # The extrapolated candidate is accepted only if it beats the ordinary monotone step.
    def magnitudes(weights):
        projections = (design @ weights).reshape(n,3,-1)
        return projections,torch.linalg.vector_norm(projections,dim=1)
    def objective(length, weights):
        return (length-target[:,None]).square().mean(0)+(penalty*weights.square()).sum(0)
    mapped, radius = magnitudes(w)
    previous = objective(radius,w)
    for step in range(NSTEPS):
        pseudo = mapped * (target[:,None] / radius.clamp_min(1.e-30))[:,None,:]
        fresh = (design.T @ pseudo.reshape(3*n,-1)/n)/(1.+penalty)
        candidate = fresh+.65*(fresh-w)
        mapped_f, radius_f = magnitudes(fresh)
        mapped_c, radius_c = magnitudes(candidate)
        objective_f, objective_c = objective(radius_f,fresh),objective(radius_c,candidate)
        take = objective_c < objective_f
        w = torch.where(take,candidate,fresh)
        mapped = torch.where(take,mapped_c,mapped_f)
        radius = torch.where(take,radius_c,radius_f)
        current = torch.minimum(objective_c,objective_f)
        if step%20==19:
            change = (previous-current).abs().max().item()
            if change < 1.e-10:
                break
            previous = current
    losses = current.cpu().numpy().reshape(len(LAMBDAS),NSTART)
    chosen = losses.argmin(1)+NSTART*np.arange(len(LAMBDAS))
    weights = np.zeros((len(rms),len(LAMBDAS)))
    weights[active] = transform @ w[:,chosen].cpu().numpy()
    val_pred = np.linalg.norm((x[3*n:] @ weights).reshape(len(v)-n,3,-1),axis=1)
    val_mae = np.abs(val_pred-y[n:,None]).mean(0)
    k = val_mae.argmin()
    details = dict(rank=int(keep.sum()),columns=len(rms),relative_svd_cut=SVD_CUT,steps=step+1,
                   ridge_grid=LAMBDAS.tolist(),start_objectives=losses.tolist(),val_mae_D=val_mae.tolist(),
                   selected_ridge=float(LAMBDAS[k]),selected_start=int(chosen[k]%NSTART))
    return weights[:,k],details


def fit(seed, device):
    d = dataset()
    ids = np.concatenate([row[0] for row in d[:3]])
    y = np.concatenate([row[1] for row in d[:2]])
    path = FEATURES/f"seed{seed}.npz"
    charge,moment = load_vectors(path,ids,slice(0,len(y)),seed)
    path_hash = file_sha(path)
    weights = {}
    details = {}
    for name in ARMS:
        v = features(charge,moment,name)
        w,record = fit_arm(v,y,DEFAULT_SPLIT[0],device)
        assert np.isfinite(w).all()
        weights[name] = w
        details[name] = record
        print("fit",seed,name,"rank",record["rank"],"validation D",min(record["val_mae_D"]),flush=True)
    dest = OUT/f"seed{seed}"
    dest.mkdir(exist_ok=True,parents=True)
    tmp = dest/"weights.tmp.npz"
    np.savez(tmp,**weights,descriptor_sha256=path_hash,train_val_id=np.concatenate([r[0] for r in d[:2]]))
    tmp.replace(dest/"weights.npz")
    metadata = dict(seed=seed,weights_sha256=file_sha(dest/"weights.npz"),arms=details,objective="mean squared error of dipole magnitude (D) + ridge in column-RMS-scaled unwhitened basis")
    (dest/"fit.json").write_text(json.dumps(metadata,indent=2)+"\n")


def score():
    d = dataset()
    ids = np.concatenate([r[0] for r in d[:3]])
    locked = {}
    for seed in SEEDS:
        p = OUT/f"seed{seed}"
        assert json.loads((p/"fit.json").read_text())["weights_sha256"] == file_sha(p/"weights.npz")
        with np.load(p/"weights.npz") as f:
            np.testing.assert_array_equal(f["train_val_id"],np.concatenate([row[0] for row in d[:2]]))
            assert str(f["descriptor_sha256"].item()) == file_sha(FEATURES/f"seed{seed}.npz")
            locked[seed]={k:f[k] for k in ARMS}
    # All model selection and coefficient fitting is complete before opening any held-out labels.
    rows,per_seed = [],[]
    rng = np.random.default_rng(15722)
    for group,idx in (("test",2),("confirmation",3),("blind",4)):
        test_ids,target = d[idx]
        if group=="test":
            feature_dir = FEATURES
            subset = slice(DEFAULT_SPLIT[0]+DEFAULT_SPLIT[1],None)
            expected=ids
        else:
            feature_dir = FEATURES/group
            expected=test_ids
            subset=slice(None)
        scores = {}
        predictions = {}
        for seed in SEEDS:
            p=feature_dir/f"seed{seed}.npz"
            charge,moment = load_vectors(p,expected,subset,seed)
            preds = {}
            for arm in ARMS:
                v = features(charge,moment,arm)
                w=locked[seed][arm]
                pred = (matrix(v)@w).reshape(-1,3)
                preds[arm] = np.linalg.norm(pred,axis=1)
                # Rotate each molecule's vector basis with its own random proper rotation.
                q, _ = np.linalg.qr(rng.normal(size=(32,3,3)))
                q[:,:,0] *= np.linalg.det(q)[:,None]
                rotated = (matrix(np.einsum("nfc,ncd->nfd",v[:32],q))@w).reshape(32,3)
                np.testing.assert_allclose(rotated,np.einsum("nc,ncd->nd",pred[:32],q),rtol=1e-6,atol=1e-6)
            if group in ("test","confirmation"):
                area = DIAG if group=="test" else DIAG/group
                with np.load(area/f"seed{seed}"/"test_predictions.npz") as f:
                    np.testing.assert_array_equal(f["qm9_id"],test_ids)
                    np.testing.assert_allclose(f["target"][:,MU],target,atol=1e-10)
                    preds.update({k:f[k][:,MU] for k in ("native","base","freecg_native","freecg_ridge")})
            else:
                with np.load(p) as f:
                    for k,v in (("native_mu","native"),("freecg_native_mu","freecg_native"),("base_mu","base"),("freecg_ridge_mu","freecg_ridge")):
                        if k in f.files:
                            preds[v]=f[k].reshape(-1)
                assert "native" in preds and "freecg_native" in preds
            for arm,pred in preds.items():
                assert pred.shape==target.shape and np.isfinite(pred).all()
                per_seed.append(dict(cohort=group,arm=arm,seed=seed,mae_D=float(np.abs(pred-target).mean())))
                predictions[f"{arm}_seed{seed}"]=pred
                scores.setdefault(arm,[]).append(np.abs(pred-target))
        for arm,resids in scores.items():
            a=np.array(resids)
            rows.append(dict(cohort=group,arm=arm,mae_D=a.mean(),seed_sd_D=a.mean(1).std(ddof=1)))
        # Paired molecule bootstrap, conditional on frozen seeds and the fitted weights.
        differences = {}
        for a,b in (("charge","constant_charge"),("both","charge"),("both","moment"),("both","freecg_native"),("both","native")):
            differences[a+"_minus_"+b]=np.mean(np.array(scores[a])-np.array(scores[b]),axis=0)
        draw=np.random.default_rng(7291).multinomial(len(target),np.full(len(target),1/len(target)),size=2000)/len(target)
        delta=[]
        for name,sample in differences.items():
            lo,hi=np.quantile(draw@sample,[.025,.975])
            delta.append(dict(contrast=name,delta_mae_D=sample.mean(),lo95_D=lo,hi95_D=hi))
        write_csv(OUT/(group+"_paired.csv"),delta)
        np.savez_compressed(OUT/(group+"_predictions.npz"),qm9_id=test_ids,target=target,**predictions)
    write_csv(OUT/"scores.csv",rows)
    write_csv(OUT/"per_seed.csv",per_seed)
    for row in rows: print(row,flush=True)


def check_coordinates(device):
    from benchmark_qm9_properties import Batch
    from extract_qm9_dipole_features import frozen, vector_bases
    from qm9_directional_probe import first_moments

    with np.load(QM9) as dataset_archive:
        n = len(dataset_archive["qm9_id"])
        val = np.random.default_rng(SPLIT_SEED).permutation(n)[DEFAULT_SPLIT[0]:DEFAULT_SPLIT[0]+128]
        z = dataset_archive["z"][val]
        original = dataset_archive["pos"][val]
        ids = dataset_archive["qm9_id"][val]
    rng = np.random.default_rng(2121)
    q, r = np.linalg.qr(rng.normal(size=(len(val),3,3)))
    q *= np.sign(np.diagonal(r,axis1=1,axis2=2))[:,None,:]
    q[:,:,0] *= np.linalg.det(q)[:,None]
    moved64 = np.einsum("nac,ncd->nad",original,q)+rng.uniform(-2.,2.,size=(len(val),1,3))
    moved = moved64.astype(original.dtype)
    changed = np.zeros(len(val),dtype=int)
    for idx in range(len(val)):
        graphs = [Batch(z,coords,[idx],"cpu").edges_cpu.numpy() for coords in (original,moved)]
        edge_sets = [set(map(tuple,g.T)) for g in graphs]
        changed[idx] = len(edge_sets[0]^edge_sets[1])
    rows,extreme = [],[]
    for seed in SEEDS:
        model,_ = frozen("atomfield_multiscale",seed,file_sha(QM9),device)
        field = model.features.model
        with np.load(OUT/f"seed{seed}"/"weights.npz") as f:
            weights={a:f[a] for a in ARMS}
        vals = []
        for coordinates in (original,moved):
            values={a:[] for a in ARMS}
            for ix in np.array_split(np.arange(len(val)),4):
                batch=Batch(z,coordinates,ix,device)
                batch.plan=field.prepare_topology(batch.z,batch.edges_cpu)
                with torch.no_grad():
                    scalar=model.features(batch)
                moment=first_moments(field,batch.z,batch.pos,batch.plan)
                charge,local=vector_bases(batch,scalar,moment)
                for a in ARMS:
                    v=features(charge,local,a)
                    values[a].append((matrix(v)@weights[a]).reshape(-1,3))
            vals.append({a:np.concatenate(parts) for a,parts in values.items()})
        base,moved_pred=vals
        for a in ARMS:
            vec=np.linalg.norm(np.einsum("nc,ncd->nd",base[a],q)-moved_pred[a],axis=1)
            mag=np.abs(np.linalg.norm(base[a],axis=1)-np.linalg.norm(moved_pred[a],axis=1))
            assert np.isfinite(vec).all()
            rows.append(dict(seed=seed,arm=a,n=len(val),mean_vector_error_D=vec.mean(),max_vector_error_D=vec.max(),
                             mean_magnitude_error_D=mag.mean(),max_magnitude_error_D=mag.max()))
        # Repeat the largest magnitude change with unrounded coordinates and dense float64 Gaussian sums.
        arm = "both"
        changes = np.abs(np.linalg.norm(base[arm],axis=1)-np.linalg.norm(moved_pred[arm],axis=1))
        worst = int(np.argmax(changes))
        model.double()
        field.backend = "dense"
        result = []
        for coords in (original.astype("float64"),moved64,moved.astype("float64")):
            b = Batch(z,coords,[worst],device)
            b.plan = field.prepare_topology(b.z,b.edges_cpu)
            with torch.no_grad():
                scalar = model.features(b)
            charge,local = vector_bases(b,scalar,first_moments(field,b.z,b.pos,b.plan))
            vector = (matrix(features(charge,local,arm)) @ weights[arm]).reshape(1,3)
            result.append(np.linalg.norm(vector))
        extreme.append(dict(seed=seed,qm9_id=ids[worst],changed_edges=changed[worst],
                            molecules_with_changed_edges=int((changed>0).sum()),total_checked=len(val),
                            max_float32_magnitude_change_D=changes[worst],
                            float64_magnitude_change_D=abs(result[0]-result[1]),
                            float64_with_float32_input_rounding_change_D=abs(result[0]-result[2])))
    write_csv(OUT/"coordinate_extreme.csv",extreme)
    print(extreme)
    write_csv(OUT/"coordinate_check.csv",rows)
    print([r for r in rows if r["arm"]=="both"])


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("action",choices=("fit","score","check"))
    p.add_argument("--seed",type=int,choices=SEEDS,default=43)
    p.add_argument("--device",default="cuda:0")
    opt=p.parse_args()
    torch.set_num_threads(1)
    if opt.action=="fit":
        fit(opt.seed,opt.device)
    elif opt.action=="check":
        check_coordinates(opt.device)
    else:
        score()
