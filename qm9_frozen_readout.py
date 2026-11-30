"""Compare frozen QM9 field descriptors with molecule-held-out, labelwise ridge regression."""
import argparse
import csv
import json
from pathlib import Path

import numpy as np

from benchmark_large_training import file_sha, save_json
from benchmark_qm9_properties import DEFAULT_SPLIT, KEYS, OUT as NATIVE, SEEDS, SPLIT_SEED, arrays, split
from prepare_qm9_properties import QM9, SPECIES, THERMO, UNITS


OUT = Path("results/qm9_readout_diagnosis")
RIDGES = 10.**np.arange(-12, 2, dtype=float)
FIELD_ARMS = ("native", "counts", "base", "radial", "angular")
REFERENCE_MODELS = {"painn":4, "mace":16, "freecg":64}
FIELD_WIDTHS = dict(base=42,radial=10,angular=10)
CONFIRMATION_SIZE = 2048
ARMS = (*FIELD_ARMS, *(f"{m}_{form}" for m in REFERENCE_MODELS for form in ("native","ridge")))
CONTRASTS = (("base","native"), ("radial","base"), ("angular","base"), ("angular","radial"),
             ("angular","painn_ridge"), ("angular","mace_ridge"), ("angular","freecg_ridge"))


def ridge_readout(x, composition, y, train, valid):
    """Fit unpenalized composition terms plus an L2-penalized per-label descriptor fit."""
    center = y[train].mean(0)
    scale = y[train].std(0)
    if np.any(scale <= 0):
        raise ValueError("Constant training target")
    target = (y - center) / scale
    composition_weights = np.linalg.lstsq(composition[train], target[train], rcond=None)[0]
    fitted_counts = composition @ composition_weights
    state = dict(y_center=center, y_scale=scale, composition_weights=composition_weights)
    if x is None:
        prediction = center + scale*fitted_counts
        return prediction, state

    # Partial out the element counts and intercept using only the training population.
    projection = np.linalg.lstsq(composition[train], x[train], rcond=None)[0]
    remainder = x - composition @ projection
    std = remainder[train].std(0)
    rms = np.sqrt((x[train]**2).mean(0))
    active = std > 100*np.finfo(float).eps*rms
    if not np.any(active):
        raise ValueError("No geometry-dependent feature in this arm")
    design = remainder[:,active] / std[active]
    u, s, vt = np.linalg.svd(design[train], full_matrices=False)
    rhs = u.T @ (target[train] - fitted_counts[train])
    val_left = design[valid] @ vt.T
    val_error = []
    for ridge in RIDGES:
        factor = s / (s*s + len(train)*ridge)
        candidate = fitted_counts[valid] + val_left @ (factor[:,None]*rhs)
        val_error.append(np.abs(target[valid]-candidate).mean(0))
    index = np.argmin(val_error, axis=0)
    ridge = RIDGES[index]
    factors = s[:,None] / (s[:,None]**2 + len(train)*ridge)
    weights = vt.T @ (factors*rhs)
    prediction = center + scale*(fitted_counts + design @ weights)
    np.testing.assert_allclose(np.abs(prediction[valid]-y[valid]).mean(0),
                               np.min(val_error,axis=0)*scale, rtol=1e-7, atol=1e-8)
    state.update(projection=projection, active=active, std=std, weights=weights, ridge=ridge,
                 val_mae=np.asarray(val_error)*scale)
    return prediction, state


def load_descriptors(path, ids, counts, checkpoint_hash, data_hash, widths):
    geometry = {}
    with np.load(path, allow_pickle=False) as f:
        np.testing.assert_array_equal(f["qm9_id"], ids)
        np.testing.assert_array_equal(f["counts"], counts)
        if str(f["checkpoint_sha256"].item()) != checkpoint_hash or str(f["data_sha256"].item()) != data_hash:
            raise ValueError(f"Descriptor provenance mismatch: {path}")
        for name, width in widths.items():
            v = np.asarray(f[name],dtype=np.float64)
            if v.shape != (len(ids),len(SPECIES),width) or not np.isfinite(v).all():
                raise ValueError(f"Invalid {name} descriptors: {path}")
            np.testing.assert_array_equal(v[counts==0],0.)
            geometry[name] = v.reshape(len(v), -1)
    return geometry


def grouped_pairs(counts):
    groups, membership = np.unique(counts,axis=0,return_inverse=True)
    pair_indices = []
    formulae = []
    for i, formula in enumerate(groups):
        rows = np.flatnonzero(membership==i)
        if len(rows) < 2:
            continue
        left, right = np.triu_indices(len(rows),k=1)
        pair_indices.append((rows[left],rows[right]))
        formulae.append(dict(counts=formula.tolist(),molecules=len(rows),pairs=len(left)))
    return pair_indices, formulae


def grouped_error(residual, pairs):
    return np.stack([np.abs(residual[i]-residual[j]).mean(0) for i,j in pairs])


def native_prediction(model, seed, data_hash, test_ids, test_truth):
    native_dir = NATIVE/model/f"seed{seed}"
    metadata = json.loads((native_dir/"metrics.json").read_text())
    assert metadata["data_sha256"] == data_hash and metadata["split_size"] == list(DEFAULT_SPLIT)
    assert metadata["model"] == model and metadata["seed"] == seed and metadata["split_seed"] == SPLIT_SEED
    checkpoint_hash = file_sha(native_dir/"best.pt")
    assert checkpoint_hash == metadata["checkpoint_sha256"]
    with np.load(native_dir/"test_predictions.npz") as archived:
        np.testing.assert_array_equal(archived["qm9_id"],test_ids)
        np.testing.assert_allclose(archived["target"][:,:len(KEYS)],test_truth,rtol=0,atol=1e-10)
        native = archived["pred"][:,:len(KEYS)]
    np.testing.assert_allclose(np.abs(native-test_truth).mean(0),[metadata["test_mae"][k] for k in KEYS],atol=1e-9)
    return native,checkpoint_hash


def field_designs(geometry):
    yield "counts", None
    yield "base", geometry["base"]
    for name in ("radial","angular"):
        yield name, np.column_stack((geometry["base"],geometry[name]))


def fit_seed(seed, out, data_hash, ids, counts, truth, reference, train, valid, test, pairs):
    test_truth = truth[test].copy()
    test_truth[:,THERMO] += reference[test]
    native, field_hash = native_prediction("atomfield_multiscale",seed,data_hash,ids[test],test_truth)
    path = out/"features"/f"seed{seed}.npz"
    geometry = load_descriptors(path,ids,counts,field_hash,data_hash,FIELD_WIDTHS)
    provenance = dict(seed=seed,checkpoint_sha256=field_hash,features_sha256=file_sha(path),reference_models={})
    predictions = {"native":native}
    states = {}
    composition = np.column_stack((np.ones(len(counts)), counts))
    for name,x in field_designs(geometry):
        pred, state = ridge_readout(x,composition,truth,train,valid)
        direct = pred[test].copy()
        direct[:,THERMO] += reference[test]
        if not np.isfinite(direct).all():
            raise ArithmeticError(f"Nonfinite prediction for {name}")
        predictions[name] = direct
        states.update({f"{name}_{key}":v for key,v in state.items()})
    for model,width in REFERENCE_MODELS.items():
        native, model_hash = native_prediction(model,seed,data_hash,ids[test],test_truth)
        predictions[model+"_native"] = native
        model_path = out/"features"/f"baseline_{model}_seed{seed}.npz"
        feature = load_descriptors(model_path,ids,counts,model_hash,data_hash,dict(base=width))["base"]
        pred,state = ridge_readout(feature,composition,truth,train,valid)
        direct = pred[test].copy()
        direct[:,THERMO] += reference[test]
        predictions[model+"_ridge"] = direct
        states.update({f"{model}_ridge_{key}":v for key,v in state.items()})
        provenance["reference_models"][model] = dict(checkpoint_sha256=model_hash,features_sha256=file_sha(model_path))
    folder = out/f"seed{seed}"
    folder.mkdir(parents=True,exist_ok=True)
    np.savez_compressed(folder/"ridge.npz",**states)
    np.savez_compressed(folder/"test_predictions.npz",qm9_id=ids[test],target=test_truth,**predictions)
    errors = np.stack([predictions[a]-test_truth for a in ARMS])
    assert np.isfinite(errors).all()
    group_errors = np.stack([grouped_error(r,pairs) for r in errors])
    provenance.update(predictions_sha256=file_sha(folder/"test_predictions.npz"),ridge_sha256=file_sha(folder/"ridge.npz"))
    return np.abs(errors),group_errors,provenance


def predict_locked(features, composition, atomic_ref, state):
    estimate = composition @ state["composition_weights"]
    if features is not None:
        use = state["active"]
        centered = features-composition@state["projection"]
        estimate += (centered[:,use]/state["std"][use]) @ state["weights"]
    value = estimate*state["y_scale"]+state["y_center"]
    value[:,THERMO] += atomic_ref
    return value


def confirm_seed(seed, out, source, data_hash, ids, counts, target, reference, pairs):
    source_path = out/f"seed{seed}"/"ridge.npz"
    assert source["seed"] == seed and file_sha(source_path) == source["ridge_sha256"]
    preds = {}
    composition = np.column_stack((np.ones(len(counts)),counts))
    provenance = dict(seed=seed,locked_ridge_sha256=source["ridge_sha256"],features={})
    with np.load(source_path) as archive:
        states = {k:archive[k] for k in archive.files}

    for model in ("atomfield_multiscale",*REFERENCE_MODELS):
        is_field = model == "atomfield_multiscale"
        checkpoint_hash = (source if is_field else source["reference_models"][model])["checkpoint_sha256"]
        assert file_sha(NATIVE/model/f"seed{seed}"/"best.pt") == checkpoint_hash
        stem = f"seed{seed}" if is_field else f"baseline_{model}_seed{seed}"
        path = out/"features"/"confirmation"/(stem+".npz")
        widths = FIELD_WIDTHS if is_field else dict(base=REFERENCE_MODELS[model])
        geometry = load_descriptors(path,ids,counts,checkpoint_hash,data_hash,widths)
        with np.load(path) as f:
            native = f["native_pred"]
        assert native.shape == target.shape and np.isfinite(native).all()
        preds["native" if is_field else model+"_native"] = native
        designs = field_designs(geometry) if is_field else [(model+"_ridge",geometry["base"])]
        for name,features in designs:
            prefix = name+"_"
            state = {k[len(prefix):]:v for k,v in states.items() if k.startswith(prefix)}
            preds[name] = predict_locked(features,composition,reference,state)
        provenance["features"][model] = dict(checkpoint_sha256=checkpoint_hash,features_sha256=file_sha(path))
    err = np.stack([preds[a]-target for a in ARMS])
    assert np.isfinite(err).all()
    folder = out/"confirmation"/f"seed{seed}"
    folder.mkdir(parents=True,exist_ok=True)
    np.savez_compressed(folder/"test_predictions.npz",qm9_id=ids,target=target,**preds)
    provenance["predictions_sha256"] = file_sha(folder/"test_predictions.npz")
    return np.abs(err),np.stack([grouped_error(r,pairs) for r in err]),provenance


def summarize(errors):
    # [seed,arm,sample,label]; resample paired held-out molecules or whole formula groups.
    by_seed = errors.mean(axis=2)
    sample = errors.mean(axis=0)
    n = sample.shape[1]
    draws = np.random.default_rng(3301).multinomial(n,np.full(n,1./n),size=2000)/n
    rows = [dict(label=key,unit=unit) for key,unit in zip(KEYS,UNITS)]
    for a, name in enumerate(ARMS):
        for k,row in enumerate(rows):
            row[name] = float(by_seed[:,a,k].mean())
            row[name+"_seed_sd"] = float(by_seed[:,a,k].std(ddof=1))
    for a,b in CONTRASTS:
        i,j = ARMS.index(a),ARMS.index(b)
        diff = sample[i]-sample[j]
        key = a+"_minus_"+b
        lo,hi = np.quantile(draws @ diff, (.025,.975), axis=0)
        for k,row in enumerate(rows):
            row[key] = float(diff[:,k].mean())
            row[key+"_ci_lo"] = float(lo[k])
            row[key+"_ci_hi"] = float(hi[k])
            row[key+"_seed_wins"] = int((by_seed[:,i,k] < by_seed[:,j,k]).sum())
    return rows, by_seed


def write_csv(path, rows):
    with path.open("w",newline="") as f:
        writer = csv.DictWriter(f,fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def write_summary(folder, errors, isomer_errors, provenance, formulae, data_hash, **extra):
    rows,seed_mae = summarize(np.stack(errors))
    isomer_rows,seed_pair_mae = summarize(np.stack(isomer_errors))
    write_csv(folder/"summary.csv",rows)
    write_csv(folder/"isomer_pairs.csv",isomer_rows)
    save_json(folder/"summary.json",dict(arms=ARMS,seeds=SEEDS,labels=KEYS,units=UNITS,
              split_size=DEFAULT_SPLIT,split_seed=SPLIT_SEED,data_sha256=data_hash,provenance=provenance,
              ridge_grid=RIDGES.tolist(),ridge_definition="Training mean squared standardized residual plus lambda times squared coefficient norm; unpenalized intercept and counts; per-target validation MAE.",
              intervals="Pointwise paired 95% bootstrap across molecules or groups, after averaging fixed seeds; 2000 draws.",
              summary=rows,isomer_pairs=isomer_rows,per_seed_mae=seed_mae.tolist(),
              per_seed_pair_mae=seed_pair_mae.tolist(),isomer_formulae=formulae,**extra))
    print(f"Verified {len(SEEDS)} seeds, {len(KEYS)} properties and {len(formulae)} repeated molecular formulae.",flush=True)


def confirmation(out, ids, z, y, reference, data_hash):
    locked_path = out/"summary.json"
    summary = json.loads(locked_path.read_text())
    assert summary["data_sha256"] == data_hash and tuple(summary["arms"]) == ARMS
    seq = np.random.default_rng(SPLIT_SEED).permutation(len(ids))
    start = sum(DEFAULT_SPLIT)
    ix = seq[start:start+CONFIRMATION_SIZE]
    locked = np.concatenate(split(len(ids),DEFAULT_SPLIT))
    np.testing.assert_array_equal(seq[:start],locked)
    with np.load(out/"split_qm9_ids.npz") as saved:
        previous = np.concatenate([saved[k] for k in ("train","val","test")])
    np.testing.assert_array_equal(previous,ids[locked])
    if len(np.unique(np.r_[previous,ids[ix]])) != start+CONFIRMATION_SIZE:
        raise ValueError("Confirmation split overlaps a previous molecule")
    counts = np.stack([(z[ix]==v).sum(1) for v in SPECIES],axis=1)
    target = y[ix].copy()
    target[:,THERMO] += reference[ix]
    pairs,formulae = grouped_pairs(counts)
    archives = {r["seed"]:r for r in summary["provenance"]}
    runs = [confirm_seed(seed,out,archives[seed],data_hash,ids[ix],counts,target,reference[ix],pairs)
            for seed in SEEDS]
    raw,grouped,provenance = zip(*runs)
    write_summary(out/"confirmation",raw,grouped,provenance,formulae,data_hash,
                  confirmation_size=CONFIRMATION_SIZE,locked_summary_sha256=file_sha(locked_path))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out",type=Path,default=OUT)
    parser.add_argument("--confirmation",action="store_true",help="Score saved fits on the next disjoint 2048 QM9 molecules.")
    args = parser.parse_args()
    ids,z,_,y,reference = arrays(QM9)
    data_hash = file_sha(QM9)
    if args.confirmation:
        confirmation(args.out,ids,z,y,reference,data_hash)
        return
    expected = np.concatenate(split(len(ids),DEFAULT_SPLIT))
    ids,y,reference = ids[expected],y[expected],reference[expected]
    counts = np.stack([(z[expected]==v).sum(1) for v in SPECIES],axis=1)
    train,valid,test = np.split(np.arange(len(ids)),np.cumsum(DEFAULT_SPLIT)[:-1])
    pairs, formulae = grouped_pairs(counts[test])
    errors = []
    isomer_errors = []
    provenance = []
    for seed in SEEDS:
        raw,grouped,record = fit_seed(seed,args.out,data_hash,ids,counts,y,reference,train,valid,test,pairs)
        errors.append(raw)
        isomer_errors.append(grouped)
        provenance.append(record)
        print(f"Fitted and verified seed {seed}",flush=True)
    split_ids = {n:ids[ix] for n,ix in zip(("train","val","test"),(train,valid,test))}
    np.savez_compressed(args.out/"split_qm9_ids.npz",**split_ids)
    write_summary(args.out,errors,isomer_errors,provenance,formulae,data_hash)


if __name__=="__main__":
    main()
