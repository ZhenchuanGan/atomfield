"""Resolve small ridge penalties for one fixed aspirin field using FP64 QR and SVD."""
import argparse
import fcntl
import json
from pathlib import Path
from time import monotonic

import numpy as np
from scipy.linalg import svd
from scipy.linalg.lapack import dgeqrf

from prepare_large_benchmark import EV_PER_KCAL_MOL
from .aspirin_scaled_fit_readout import errors, read_columns
from .aspirin_scaled_readout import load_snapshot
from .aspirin_scaled_verify_refit import split_data
from .train import atomic_json


# Training-only model selection. A rank-truncated LS reference is reported
# separately and never competes against the ridge models.
RIDGES = [1e-10, 1e-12] + [10.0**(-k) for k in range(13, 29)]
ANCHOR = 1e-12


def qr_upper(augmented):
    """In-place Householder QR of [A | y]; the last column stores Q.T @ y."""
    # Retain the same 64-column workspace allowance for both QR stages.
    workspace = 64 * augmented.shape[1]
    factored, _, _, status = dgeqrf(augmented, lwork=workspace, overwrite_a=True)
    if status:
        raise RuntimeError(f"QR failed: {status}")
    return np.triu(factored[:augmented.shape[1]])


def compress(augmented):
    """Factor a column-scaled design, then restore its original units in R."""
    norms = np.sqrt(np.einsum("ij,ij->j", augmented[:, :-1], augmented[:, :-1]))
    norms[norms == 0] = 1.
    augmented[:, :-1] /= norms
    r = qr_upper(augmented)
    r[:, :-1] *= norms
    return r


def group_factor(x, j, e, f, ids, energy_scale, force_factor):
    """Profile one molecular offset in this group; only energy rows are centered."""
    n, cols = len(ids), x.shape[1]
    group_mean = np.r_[x[ids].mean(0), e[ids].mean()]
    rows = n*(1 + j.shape[1])
    aug = np.empty((rows, cols+1), dtype=np.float64, order="F")
    aug[:n, :-1] = (x[ids] - group_mean[:-1]) / energy_scale
    aug[:n, -1] = (e[ids] - group_mean[-1]) / energy_scale
    # Write column blocks contiguously in the Fortran destination without a
    # second several-gigabyte copy of the selected Jacobians.
    for start in range(0, cols, 96):
        sl = slice(start, start+96)
        j_selected = j[ids, :, sl].reshape(n*j.shape[1], -1)
        aug[n:, sl.start:min(sl.stop, cols)] = j_selected * force_factor
    aug[n:, -1] = f[ids].ravel() * force_factor
    return compress(aug), group_mean


def combine_groups(r1, r2, m1, m2, n1, n2, energy_scale):
    """Restore global energy centering through the weighted group-mean contrast."""
    mean = (n1*m1 + n2*m2)/(n1+n2)
    between = (m1 - m2) * (np.sqrt(n1*n2/(n1+n2))/energy_scale)
    joined = np.array(np.vstack((r1,r2,between)), dtype=np.float64, order="F")
    return compress(joined), mean


def data_for_run(checkpoint, features, out):
    state, sha = load_snapshot(checkpoint)
    cfg = state["config"]
    data, types = split_data(cfg)
    ids = np.r_[data.train, data.val]
    expected = dict(source_sha256=data.sha, split_sha256=cfg["split_sha256"], checkpoint_sha256=sha)
    settings = json.loads((features/"manifest.json").read_text())["settings"]
    if (any(settings[k] != v for k, v in expected.items()) or settings["epoch"] != state["epoch"]
            or state["epoch"]!=180 or cfg["channels"]!=512):
        raise ValueError("Unexpected checkpoint, feature cache or source")
    with np.load(out.parent/"mixed.npz", allow_pickle=False) as record:
        for k, v in expected.items():
            if record[k].item()!=v:
                raise ValueError(f"Original head disagrees on {k}")
        np.testing.assert_array_equal(record["train_rows"], data.train)
        np.testing.assert_array_equal(record["val_rows"], data.val)
        channels = np.load(features/"channels.npy")
        np.testing.assert_array_equal(record["channel_ids"], channels)
        order = np.random.default_rng(923).permutation(len(data.train))
        fit, hold = np.sort(order[:800]), np.sort(order[800:])
        np.testing.assert_array_equal(record["inner_fit_rows"], ids[fit])
        np.testing.assert_array_equal(record["inner_select_rows"], ids[hold])
    np.testing.assert_array_equal(channels, np.linspace(0,511,32).round().astype(int))
    np.testing.assert_array_equal(np.load(features/"ids.npy"), ids)
    energy = (data.y[ids]+(data.center-cfg["energy_center_kcal_mol"]))*EV_PER_KCAL_MOL
    forces = data.force[ids].astype("float64").reshape(len(ids),-1)*EV_PER_KCAL_MOL
    hs, ds = [np.load(features/name, mmap_mode="r") for name in ("h.npy","dh.npy")]
    x, j = read_columns(hs, ds, types.numpy(), mixed=True, scale=cfg["energy_scale_eV"])
    return cfg, expected, ids, channels, energy, forces, x, j, fit, hold


def factors_only(checkpoint,features,out,cache):
    start = monotonic()
    cfg, meta, ids, channels, energy, forces, x, j, fit, hold = data_for_run(checkpoint,features,out)
    print(f"Features built in {monotonic()-start:.1f}s", flush=True)
    np.save(cache/"x.npy",x)
    np.save(cache/"j.npy",j)
    np.savez(cache/"info.npz",ids=ids,channels=channels,energy=energy,forces=forces,fit=fit,hold=hold)
    atomic_json(cache/"settings.json", dict(config=cfg, provenance=meta))
    es = cfg["energy_scale_eV"]
    ff = np.sqrt(cfg["force_weight"]/forces.shape[1])/cfg["force_scale_eV_A"]
    for name, group in (("inner",fit),("hold",hold)):
        rf, mean = group_factor(x,j,energy,forces,group,es,ff)
        np.save(cache/(name+"_r.npy"), rf)
        np.save(cache/(name+"_mean.npy"), mean)
        print(f"{name} Householder QR complete at {monotonic()-start:.1f}s", flush=True)


def spectral_path(r, mean, original_rows, ridges):
    """Tikhonov path from singular values of the standardized design itself."""
    design = r[:-1, :-1]
    norms = np.linalg.norm(design, axis=0)
    norms[norms==0.] = 1.
    compact = np.array(design/norms, dtype=np.float64, order="F")
    u, s, vt = svd(compact, full_matrices=False, overwrite_a=True, check_finite=False, lapack_driver="gesdd")
    projected = u.T @ r[:-1, -1]
    relative = s/s[0]
    tsvd_rcond = max(original_rows, len(s))*np.finfo(np.float64).eps
    # Smooth filters for ridge candidates and a separately labelled conservative
    # floating-point cutoff for the unpenalized, truncated least-squares reference.
    filters = [relative/(relative**2+lam) for lam in ridges]
    retained = relative>tsvd_rcond
    filters.append(np.divide(1.,relative,out=np.zeros_like(s),where=retained))
    filters = np.array(filters).T
    weights = (vt.T @ ((projected/s[0])[:,None]*filters))/norms[:,None]
    offsets = mean[-1]-mean[:-1]@weights
    degrees = relative@filters
    stats = dict(sigma_max=float(s[0]), sigma_min=float(s[-1]), reference_rcond=float(tsvd_rcond),
                 reference_rank=int(retained.sum()), original_rows=original_rows, columns=len(norms))
    return weights, offsets, degrees, stats, s


def estimates(x, j, weights, intercept):
    e = x@weights+intercept
    f = (j.reshape(-1,j.shape[-1])@weights).reshape(len(x),j.shape[1],-1)
    return e,f


def per_fit_scores(ids, e, f, e_pred, f_pred):
    return [errors(e[ids]-e_pred[ids,i], f[ids]-f_pred[ids,:,i]) for i in range(e_pred.shape[-1])]


def save_model(folder,meta,cfg,ids,channels,fit,hold,train,val,e,f,ridge,w,b,
               inner_e,inner_f,ep,fp,inner_grid,inner_reference,ss1,ss2,dfs,train_score,val_score,role,
               *, epoch=180):
    folder.mkdir(parents=True,exist_ok=True)
    natoms = f.shape[1]//3
    tmp = folder/"mixed.tmp.npz"
    np.savez(tmp, **meta, weights=w, intercept_eV=b, channel_ids=channels, train_rows=ids[train],
             val_rows=ids[val], inner_fit_rows=ids[fit], inner_select_rows=ids[hold], ridge=ridge,
             inner_energy=inner_e, inner_force=inner_f.reshape(len(hold),natoms,3),
             train_energy=ep[train], train_force=fp[train].reshape(len(train),natoms,3),
             val_energy=ep[val], val_force=fp[val].reshape(len(val),natoms,3),
             reference_val_energy=e[val], reference_val_force=f[val].reshape(len(val),natoms,3))
    tmp.replace(folder/"mixed.npz")
    atomic_json(folder/"fit.json",dict(**meta,epoch=epoch,role=role,method="float64 Householder QR of augmented design + thin SVD of standardized reduced factor",
               intercept_eV=float(b),largest_abs_coefficient=float(np.max(np.abs(w))),coefficient_l2_norm=float(np.linalg.norm(w)),
               coefficients=len(w),channel_ids=channels.tolist(),energy_scale_eV=cfg["energy_scale_eV"],
               force_scale_eV_A=cfg["force_scale_eV_A"],force_weight=cfg["force_weight"],
               inner_seed=923,inner_fit=len(fit),inner_holdout=len(hold),training_frames=len(train),validation_frames=len(val),
               relative_ridge_grid=RIDGES,inner_grid=inner_grid,inner_tsvd_reference=inner_reference,
               selection_metric="minimum joint_loss_kcal on 150 inner held-out configurations; truncated LS is excluded",
               selected_ridge=float(ridge),inner_svd=ss1,full_svd=ss2,full_effective_df=float(dfs),
               train=train_score,validation=val_score))


def fit_from_cache(cache, out):
    start=monotonic()
    settings=json.loads((cache/"settings.json").read_text())
    cfg,meta=settings["config"],settings["provenance"]
    with np.load(cache/"info.npz") as info:
        ids=info["ids"]; channels=info["channels"]; fit=info["fit"]; hold=info["hold"]
        e=info["energy"]; f=info["forces"]
    nt=len(fit)+len(hold)
    train=np.arange(nt); val=np.arange(nt,len(ids))
    x=np.load(cache/"x.npy",mmap_mode="r")
    j=np.load(cache/"j.npy",mmap_mode="r")
    inner_r=np.load(cache/"inner_r.npy")
    inner_mean=np.load(cache/"inner_mean.npy")
    row_factor=f.shape[1]+1
    w,b,edf,inner_svd,s=spectral_path(inner_r,inner_mean,len(fit)*row_factor,RIDGES)
    # Do not score or use any official holdout frame for ridge selection.
    ep,fp=estimates(x[:nt],j[:nt],w,b)
    train_scores=per_fit_scores(fit,e,f,ep,fp)
    hold_scores=per_fit_scores(hold,e,f,ep,fp)
    diagnostics = [dict(train=ts,holdout=hs,max_abs_weight=float(np.abs(w[:,i]).max()),
                        effective_df=float(edf[i])) for i,(ts,hs) in enumerate(zip(train_scores,hold_scores))]
    inner_grid={str(lam): d for lam,d in zip(RIDGES,diagnostics)}
    inner_reference=diagnostics[-1]
    best = min(range(len(RIDGES)),key=lambda i:hold_scores[i]["joint_loss_kcal"])
    roles = ["training_selected","anchor_1e-12","tsvd_reference"]
    # A fixed three-model diagnostic irrespective of the selected candidate.
    inner_indices=np.array([best,RIDGES.index(ANCHOR),len(RIDGES)])
    small_e=ep[hold][:,inner_indices]
    small_f=fp[hold][:,:,inner_indices]
    print(f"Selected ridge {RIDGES[best]} on 150 internal frames ({monotonic()-start:.1f}s).",flush=True)
    atomic_json(out/"inner_path.json",dict(inner_grid=inner_grid,inner_tsvd_reference=inner_reference,
                selected_ridge=RIDGES[best],inner_svd=inner_svd))
    hold_r=np.load(cache/"hold_r.npy")
    hold_mean=np.load(cache/"hold_mean.npy")
    all_r,all_mean=combine_groups(inner_r,hold_r,inner_mean,hold_mean,len(fit),len(hold),cfg["energy_scale_eV"])
    del inner_r,hold_r
    w,b,edf,full_svd,sf=spectral_path(all_r,all_mean,len(train)*row_factor,[RIDGES[best],ANCHOR])
    ep,fp=estimates(x,j,w,b)
    train_scores=per_fit_scores(train,e,f,ep,fp)
    val_scores=per_fit_scores(val,e,f,ep,fp)
    for i,(role,ridge) in enumerate(zip(roles,[RIDGES[best],ANCHOR,0.])):
        target = out if role=="training_selected" else out/role
        save_model(target,meta,cfg,ids,channels,fit,hold,train,val,e,f,ridge,w[:,i],b[i],
                   small_e[:,i],small_f[:,:,i],ep[:,i],fp[:,:,i],inner_grid,inner_reference,
                   inner_svd,full_svd,edf[i],train_scores[i],val_scores[i],role)
        print(role,ridge,train_scores[i],val_scores[i],"max w",np.max(np.abs(w[:,i])),flush=True)
    np.savez(out/"singular_values.npz",inner=s,full=sf)
    return roles


def main():
    from tempfile import TemporaryDirectory
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint",type=Path)
    parser.add_argument("features",type=Path)
    parser.add_argument("output",type=Path)
    args=parser.parse_args()
    args.output.mkdir(parents=True,exist_ok=True)
    with (args.output/"solve.lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        with TemporaryDirectory(prefix="atomfield_weak_qr_") as temp:
            cache=Path(temp)
            factors_only(args.checkpoint,args.features,args.output,cache)
            fit_from_cache(cache,args.output)


if __name__ == "__main__":
    main()
