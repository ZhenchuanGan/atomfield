"""Construct a stable attainable fit in a predetermined subset of the original aspirin head."""
import argparse
import fcntl
import json
import os
from pathlib import Path
from time import monotonic

if __name__ == '__main__':
    for var in ('OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'OMP_NUM_THREADS'):
        os.environ[var] = '8'

import numpy as np
from scipy.linalg import svd
from scipy.linalg.lapack import dgeqrf, dormqr
import torch

from .aspirin_fit32_readout import blocks, direct, scores, training_features
from .aspirin_scaled_readout import load_snapshot
from .train import atomic_json, atomic_torch


def column_subset(c, types):
    """Use every linear term, 2,048 square and 4,096 mixed terms per element (C512)."""
    gen = np.random.default_rng(7913)
    nq = c*(c+1)//2
    selected = []
    for _ in range(types):
        sq = gen.choice(nq,size=min(2048,nq),replace=False)+c
        mix = gen.choice(c*c,size=min(4096,c*c),replace=False)+4*c+nq
        selected.append(np.sort(np.concatenate((np.arange(c),sq,np.arange(c+nq,4*c+nq),mix))))
    return np.stack(selected)


def qr_solutions(at, target, cutoffs):
    """QR on the transpose, followed by SVD of R; avoid squaring the condition number."""
    _,_,workspace,info = dgeqrf(at,overwrite_a=True,lwork=-1)
    if info:
        raise ArithmeticError(f'LAPACK workspace query returned {info}')
    qr,tau,_,info = dgeqrf(at,lwork=int(workspace[0]),overwrite_a=True)
    if info:
        raise ArithmeticError(f'LAPACK QR returned {info}')
    n = len(target)
    u,s,vt = svd(np.triu(qr[:n]).T,check_finite=False,lapack_driver='gesdd')
    proj = u.T @ target
    residuals, coeffs, ranks = [], [], []
    for cutoff in cutoffs:
        use = s > cutoff*s[0]
        residuals.append(u[:,~use] @ proj[~use])
        coeffs.append(vt[use].T @ (proj[use]/s[use]))
        ranks.append(int(use.sum()))
    orth = np.zeros((len(qr),len(cutoffs)),order='F')
    orth[:n] = np.column_stack(coeffs)
    _,work,info = dormqr('L','N',qr,tau,orth,-1)
    if info:
        raise ArithmeticError(f'LAPACK apply-Q workspace query returned {info}')
    weights,_,info = dormqr('L','N',qr,tau,orth,int(work[0]),overwrite_c=True)
    if info:
        raise ArithmeticError(f'LAPACK apply-Q returned {info}')
    return weights, ranks, residuals, s


DEFAULT_CUTS = (1e-6,1e-7,1e-8,1e-9,1e-10,1e-11,1e-12)


def fit_training_heads(cfg, y, f, z, model, h, j, cuts):
    scale = cfg['energy_scale_eV']
    fw = scale*np.sqrt(cfg['force_weight']/f.shape[1])/cfg['force_scale_eV_A']
    target = np.r_[(y-y.mean())/scale, (fw*f/scale).ravel()]
    indices = column_subset(cfg['channels'],len(cfg['elements']))
    active = np.zeros(model.coeff.shape,dtype=bool)
    np.put_along_axis(active,indices,True,axis=1)
    means, norms = np.empty(indices.shape), np.empty(indices.shape)
    at = np.empty((indices.size,len(target)),order='F')
    for elem, cols, e, df in blocks(h,j,z):
        sel = active[elem,cols]
        if not sel.any():
            continue
        local = np.searchsorted(indices[elem],cols[sel])
        x = e[:,sel]
        mean = x.mean(0)
        a = np.vstack((x-mean, fw*df[:,:,sel].reshape(-1,len(local))))
        norm = np.linalg.norm(a,axis=0)
        norm[norm==0] = 1.
        means[elem,local],norms[elem,local] = mean,norm
        at[elem*indices.shape[1]+local] = (a/norm).T
    x, ranks, residual, singular = qr_solutions(at,target,cuts)
    del at
    offsets, heads = [],[]
    for col in x.T:
        w = col.reshape(indices.shape)/norms
        full = np.zeros(model.coeff.shape)
        np.put_along_axis(full,indices,w,axis=1)
        offsets.append(y.mean()/scale - (w*means).sum())
        heads.append(full)
    spec = {str(c):dict(rank=r,**scores(err[:len(y)]*scale,err[len(y):]*scale/fw,0.,0.))
            for c,r,err in zip(cuts,ranks,residual)}
    return heads, offsets, spec, singular, indices.size


def run(checkpoint, out):
    started = monotonic()
    state, sha = load_snapshot(checkpoint)
    if (out/'result.json').is_file():
        saved = json.loads((out/'result.json').read_text())
        if saved['checkpoint_sha256'] != sha:
            raise ValueError('Checkpoint changed')
        if (out/'witness_fp64.pt').is_file() and (out/'witness_fp32.pt').is_file():
            print(out/'result.json',flush=True)
            return
    cfg, source, split, ids, xyz, y, f, z, model, h, j = training_features(state)
    print(f'Extracted frozen channels in {monotonic()-started:.1f} s',flush=True)
    cuts = DEFAULT_CUTS
    heads, offsets, spec, singular, ncols = fit_training_heads(cfg, y, f, z, model, h, j, cuts)
    del h, j
    scale = cfg['energy_scale_eV']
    print('Projected errors',spec,flush=True)
    report = dict(checkpoint_sha256=sha,source_sha256=source,split_sha256=split,train_rows=ids.tolist(),
                  validation_frames=0,test_frames=0,selection_seed=7913,channels=cfg['channels'],
                  selected_coefficients=ncols,full_coefficients=model.coeff.numel(),
                  total_singular_values=len(singular),largest_singular_value=float(singular[0]),solver='QR of un-squared design followed by truncated SVD',
                  spectral_estimates=spec,replay={},epoch=state['epoch'],updates=state['metrics']['updates'])
    atomic_json(out/'spectrum.json',report)
    for label,dtype,batch in [('fp64',torch.float64,1),('fp32',torch.float32,cfg['batch_size'])]:
        es,fs=direct(model,z,xyz,heads,offsets,scale,dtype,'cpu',batch)
        grid=[scores(e,force,y,f) for e,force in zip(es,fs)]
        best = min(range(len(grid)),key=lambda k:grid[k]['force_mae_eV_A'])
        report['replay'][label]=dict(grid=dict(zip(map(str,cuts),grid)),batch_size=batch,best=grid[best],
                                     cutoff=cuts[best],max_coefficient=float(abs(heads[best]).max()))
        weights={key:v.to(dtype) if v.is_floating_point() else v for key,v in state['weights'].items()}
        weights['coeff']=torch.as_tensor(heads[best],dtype=dtype)
        weights['intercept']=torch.tensor(offsets[best],dtype=dtype)
        atomic_torch(out/f'witness_{label}.pt',dict(weights=weights,config=cfg,checkpoint_sha256=sha,
                    cutoff=cuts[best],train=grid[best],train_rows=ids.tolist(),dtype=label))
        print(label,report['replay'][label],flush=True)
    report['elapsed_seconds']=monotonic()-started
    atomic_json(out/'result.json',report)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('checkpoint',type=Path)
    parser.add_argument('outdir',type=Path)
    opts=parser.parse_args()
    torch.set_num_threads(8)
    opts.outdir.mkdir(exist_ok=True,parents=True)
    with (opts.outdir/'fit.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX | fcntl.LOCK_NB)
        run(opts.checkpoint,opts.outdir)
