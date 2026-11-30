"""Fit two nested corrections to an existing trained field using its cached coordinate derivatives.

All ridge selection uses a subset of the 950 official training configurations. The 50
official validation configurations are scored only after the coefficients are locked.
"""
import argparse
import json
from pathlib import Path
from time import monotonic

import numpy as np
from scipy.linalg import eigh
from scipy.linalg.blas import dsyrk

from prepare_large_benchmark import EV_PER_KCAL_MOL
from .aspirin_scaled_readout import load_snapshot
from .train import Data, atomic_json


RIDGES = (1e-12, 1e-10, 1e-8, 1e-6, 1e-4, 1e-2)


def pooled_columns(h, neg_dh, species, mixed):
    """h [B,N,4,K], neg_dh [B,3N,N,4,K]. Order matches atomic_features in the original model."""
    b, n, _, k = h.shape
    neg_dh = neg_dh.reshape(b, 3*n, n, 4, k)
    upper = np.triu_indices(k)
    rows, jac = [], []
    for element in np.unique(species):
        mask = species == element
        local = np.ascontiguousarray(h[:,mask])
        local_j = np.ascontiguousarray(neg_dh[:,:,mask])
        values = local.sum(axis=1)
        derivatives = local_j.sum(axis=2)
        if not mixed:
            rows.append(values.reshape(b,-1))
            jac.append(derivatives.reshape(b,3*n,-1))
            continue
        center = local[:,:,0]
        middle = local[:,:,2]
        center_j = local_j[:,:,:,0]
        middle_j = local_j[:,:,:,2]
        q = center.swapaxes(-1,-2) @ center
        qj = center_j.swapaxes(-1,-2) @ center[:,None]
        qj = qj + qj.swapaxes(-1,-2)
        cross = center.swapaxes(-1,-2) @ middle
        cross_j = center_j.swapaxes(-1,-2) @ middle[:,None] + center.swapaxes(-1,-2)[:,None] @ middle_j
        rows.append(np.concatenate((values[:,0], q[:,upper[0],upper[1]],
                                    values[:,1:].reshape(b,-1), cross.reshape(b,-1)),axis=-1))
        jac.append(np.concatenate((derivatives[:,:,0], qj[:,:,upper[0],upper[1]],
                                   derivatives[:,:,1:].reshape(b,3*n,-1), cross_j.reshape(b,3*n,-1)),axis=-1))
    return np.concatenate(rows,axis=-1), np.concatenate(jac,axis=-1)


def read_columns(h, dh, species, mixed, scale):
    k=h.shape[-1]
    ncoef=len(np.unique(species))*(4*k + (k*(k+1)//2 + k*k if mixed else 0))
    x=np.empty((len(h),ncoef),dtype=np.float64)
    j=np.empty((len(h),3*len(species),ncoef),dtype=np.float64)
    for i in range(0,len(h),4):
        chunk=slice(i,i+4)
        x[chunk],j[chunk]=pooled_columns(np.asarray(h[chunk],dtype=np.float64),
                                         np.asarray(dh[chunk],dtype=np.float64),species,mixed)
        x[chunk]*=scale
        j[chunk]*=scale
    return x,j


def force_moments(j, df, ids, force_scale, multiplier):
    """Accumulate the lower Gram triangle, avoiding a duplicate full force matrix."""
    factor=multiplier/(force_scale**2*j.shape[1])
    n=j.shape[-1]
    gram=np.zeros((n,n),dtype=np.float64,order="F")
    rhs=np.zeros(n)
    for chunk in np.array_split(ids,max(1,(len(ids)+95)//96)):
        a=np.ascontiguousarray(j[chunk].reshape(-1,n))
        gram=dsyrk(factor,a.T,beta=1.,c=gram,lower=1,overwrite_c=1)
        rhs+=factor*(a.T@df[chunk].ravel())
    return gram,rhs


def solutions(x, de, fit, force_g, force_rhs, energy_scale, ridges, *, spectrum=None):
    xmean=x[fit].mean(0)
    ymean=de[fit].mean()
    a=(x[fit]-xmean)/energy_scale
    rhs=force_rhs+a.T@((de[fit]-ymean)/energy_scale)
    gram=dsyrk(1.,np.ascontiguousarray(a).T,beta=1.,c=np.array(force_g,order="F",copy=True),lower=1,overwrite_c=1)
    norms=np.sqrt(gram.diagonal())
    norms[norms==0]=1.
    gram/=norms[:,None]
    gram/=norms[None,:]
    eig,vec=eigh(gram,lower=True,driver="evd",check_finite=False,overwrite_a=True)
    if eig[0]<-1e-12*eig[-1]:
        raise ArithmeticError(f"Unexpected negative eigenvalue: {eig[0]}/{eig[-1]}")
    if spectrum is not None:
        spectrum.update(gram_largest=float(eig[-1]), gram_smallest=float(eig[0]),
                        resolved_modes_above_1e12_inverse=int(np.sum(eig > eig[-1]*1e-12)),
                        total_modes=len(eig))
    eig=eig.clip(0.)
    rhs=vec.T@(rhs/norms)
    for ridge in ridges:
        w=(vec@(rhs/(eig+ridge*eig[-1])))/norms
        yield ridge,w,float(ymean-xmean@w)


def errors(de,df):
    return dict(energy_mae_eV=float(np.abs(de).mean()),force_mae_eV_A=float(np.abs(df).mean()),
                joint_loss_kcal=float((.05*np.mean(de**2)+.95*np.mean(df**2))/EV_PER_KCAL_MOL**2))


def run(checkpoint,features,pooled_linear=False):
    started=monotonic()
    state,sha=load_snapshot(checkpoint)
    cfg=state["config"]
    folder=checkpoint.parent/"fit32"
    folder.mkdir(exist_ok=True)
    data=Data("rMD17","aspirin")
    tr,va=data.train,data.val
    ids=np.r_[tr,va]
    np.testing.assert_array_equal(cfg["train_rows"],tr)
    np.testing.assert_array_equal(cfg["val_rows"],va)
    if cfg["source_sha256"]!=data.sha:
        raise ValueError("Source data differ from the locked model")
    np.testing.assert_array_equal(np.load(features/"ids.npy"),ids)
    channels=np.load(features/"channels.npy")
    manifest=json.loads((features/"manifest.json").read_text())
    info=manifest["settings"]
    if (info["checkpoint_sha256"]!=sha or info["source_sha256"]!=data.sha
            or info["split_sha256"]!=cfg["split_sha256"]):
        raise ValueError("Features belong to a different checkpoint")
    with np.load(checkpoint.parent/"adam_predictions.npz") as af:
        np.testing.assert_array_equal(af["ids"],ids)
        if str(af["checkpoint_sha256"])!=sha or str(af["data_sha256"])!=data.sha or str(af["split_sha256"])!=cfg["split_sha256"]:
            raise ValueError("Cached Adam energy/forces differ from the locked experiment")
        pred_e=af["energy"].astype(float)
        pred_f=af["forces"].astype(float).reshape(len(ids),-1)
    target_e=(data.y[ids]-data.y[tr].mean())*EV_PER_KCAL_MOL
    target_f=data.force[ids].astype(np.float64).reshape(len(ids),-1)*EV_PER_KCAL_MOL
    residual_e,residual_f=target_e-pred_e,target_f-pred_f
    h,dh=[np.load(features/name,mmap_mode="r") for name in ("h.npy","dh.npy")]
    if pooled_linear:
        k=4*len(cfg["elements"])*len(channels)
        if h.shape!=(len(ids),k) or dh.shape!=(len(ids),len(data.z),3,k):
            raise ValueError("Unexpected coordinates for the linear-only experiment")
    elif h.shape!=(len(ids),len(data.z),4,len(channels)) or dh.shape!=(len(ids),len(data.z),3,len(data.z),4,len(channels)):
        raise ValueError(f"Unexpected feature shapes {h.shape}, {dh.shape}")
    _,species=np.unique(data.z,return_inverse=True)
    fs,es,mult=cfg["force_scale_eV_A"],cfg["energy_scale_eV"],cfg["force_weight"]
    inner=np.random.default_rng(923).permutation(len(tr))
    fit,select=np.sort(inner[:800]),np.sort(inner[800:])
    train=np.arange(len(tr)); val=np.arange(len(tr),len(ids))
    def stats(idx,w,b,x,j):
        return errors(residual_e[idx]-x[idx]@w-b,residual_f[idx]-j[idx]@w)
    summary=dict(checkpoint_sha256=sha,epoch=state["epoch"],data_sha256=data.sha,split_sha256=cfg["split_sha256"],
                 channel_ids=channels.tolist(),inner_fit_source_rows=ids[fit].tolist(),ridge_selection_source_rows=ids[select].tolist(),
                 force_weight=mult,relative_ridges=list(RIDGES),selection_rule="min joint MSE on 150 internal training frames; refit all 950; official val only evaluated at end",
                 unchanged=dict(train=errors(residual_e[train],residual_f[train]),validation=errors(residual_e[val],residual_f[val])),arms={})
    for name in (("linear512",) if pooled_linear else ("linear","mixed")):
        start=monotonic()
        if pooled_linear:
            x=h*es
            j=dh.reshape(len(ids),3*len(data.z),-1)*es
        else:
            x,j=read_columns(h,dh,species,name=="mixed",es)
        print(f"{name}: {x.shape[1]} columns assembled in {monotonic()-start:.1f}s",flush=True)
        gf,rf=force_moments(j,residual_f,fit,fs,mult)
        gs,rs=force_moments(j,residual_f,select,fs,mult)
        candidates={"unchanged":errors(residual_e[select],residual_f[select])}
        selected="unchanged"
        for ridge,w,b in solutions(x,residual_e,fit,gf,rf,es,RIDGES):
            key=str(ridge)
            candidates[key]=stats(select,w,b,x,j)
            if candidates[key]["joint_loss_kcal"]<candidates[selected]["joint_loss_kcal"]:
                selected=key
        ridge=None if selected=="unchanged" else float(selected)
        if ridge is None:
            w,b=np.zeros(x.shape[1]),0.
        else:
            _,w,b=next(solutions(x,residual_e,train,gf+gs,rf+rs,es,[ridge]))
        del gf,rf,gs,rs
        ep=pred_e+x@w+b
        fp=pred_f+j@w
        if not (np.isfinite(ep).all() and np.isfinite(fp).all()):
            raise FloatingPointError("Nonfinite corrected predictions")
        output=folder/f"{name}.npz"
        tmp=folder/f"{name}.tmp.npz"
        np.savez(tmp,weights=w,intercept_eV=b,channel_ids=channels,checkpoint_sha256=sha,source_sha256=data.sha,
                 split_sha256=cfg["split_sha256"],train_rows=tr,val_rows=va,ridge=np.nan if ridge is None else ridge,
                 val_energy=ep[val],val_force=fp[val].reshape(len(val),-1,3))
        tmp.replace(output)
        score=errors(target_e[val]-ep[val],target_f[val]-fp[val])
        summary["arms"][name]=dict(readout_coefficients=len(w),intercept_fitted=ridge is not None,selection=candidates,
                                   selected_ridge=ridge,train=errors(target_e[train]-ep[train],target_f[train]-fp[train]),
                                   validation_matrix=score,max_abs_weight=float(abs(w).max()),elapsed_seconds=monotonic()-start)
        atomic_json(folder/("fit_all_linear.json" if pooled_linear else "fit_summary.json"),summary)
        print(f"{name}: ridge {ridge}; validation {score}",flush=True)
        del x,j
    print(f"Completed in {monotonic()-started:.1f}s",flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint",type=Path)
    parser.add_argument("features",type=Path)
    parser.add_argument("--pooled-linear",action="store_true")
    opts=parser.parse_args(); run(opts.checkpoint,opts.features,opts.pooled_linear)
