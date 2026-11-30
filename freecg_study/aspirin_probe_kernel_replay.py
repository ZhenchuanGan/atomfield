"""Replay the same fixed weak-ridge head over two Gaussian probe implementations."""
import argparse
import json
import multiprocessing as mp
from pathlib import Path
from time import monotonic

import numpy as np
import torch

from .aspirin_scaled_direct_probes import raw_probes
from .aspirin_scaled_model import ScaledAtomField
from .aspirin_scaled_verify_field_pair import load_head
from .aspirin_scaled_verify_refit import atomic_npz
from .train import atomic_json


def readout(raw, dtype):
    raw = raw.to(dtype)
    means, scales, w, bias = (v.to(dtype) for v in (_MU,_STD,_W,_BIAS))
    h, fine, middle, coarse = ((raw-means)/scales).unbind(2)
    p, q = _PAIR
    feat = torch.cat((h, h[...,p]*h[...,q], fine, middle, coarse,
                       (h.unsqueeze(-1)*middle.unsqueeze(-2)).flatten(-2)), dim=-1)
    return ((feat*w[_TYPES]).sum() + bias)*_SCALE


def one_frame(i):
    out = {}
    for dtype, label in ((torch.float64,"fp64"),(torch.float32,"fp32")):
        coords = torch.as_tensor(_XYZ[i:i+1],dtype=dtype).requires_grad_()
        for termwise in ((True,) if dtype==torch.float64 else (False,True)):
            name = "termwise" if termwise else "late"
            raw = raw_probes(_MODELS[label], _TYPES, coords, _IDS, termwise=termwise)
            heads = [(torch.float64,"fp64")] if dtype==torch.float64 else [(torch.float64,"fp64"),(torch.float32,"fp32")]
            for k,(head_dtype,tag) in enumerate(heads):
                e = readout(raw,head_dtype)
                f, = torch.autograd.grad(-e,coords,retain_graph=k+1<len(heads))
                out[f"{name}_{label}_{tag}"]=(e.item(),f[0].detach().double().numpy())
    return i,out


def check_reference():
    coords = torch.as_tensor(_XYZ[:1],dtype=torch.float64).requires_grad_()
    model = _MODELS['fp64']
    ref_raw = model._readout_inputs(_TYPES,coords).index_select(-1,_IDS)
    actual_raw = raw_probes(model,_TYPES,coords,_IDS)
    contraction = torch.randn(ref_raw.shape, generator=torch.Generator().manual_seed(841), dtype=torch.float64)
    expected, = torch.autograd.grad((ref_raw*contraction).sum(),coords)
    actual, = torch.autograd.grad((actual_raw*contraction).sum(),coords)
    diff={"feature":float((actual_raw.detach()-ref_raw.detach()).abs().max()),
          "random_coordinate_gradient":float((actual-expected).abs().max())}
    assert max(diff.values())<1e-10, diff
    return diff
    print("Native FP64 check",diff,flush=True)



def initialize(ck, fit):
    global _MODELS,_TYPES,_XYZ,_IDS,_PAIR,_MU,_STD,_W,_BIAS,_SCALE
    torch.set_num_threads(1)
    cfg, state, info, _TYPES, data, truth, _ = load_head(ck,fit)
    _MODELS = {}
    for dtype, tag in [(torch.float32,"fp32"),(torch.float64,"fp64")]:
        model = ScaledAtomField(len(cfg['elements']),cfg['channels'],cfg['cutoff_A']).to(dtype)
        model.load_state_dict(state)
        model.requires_grad_(False).eval()
        _MODELS[tag]=model
    _XYZ=data.pos[data.val]
    with np.load(fit/'mixed.npz') as f:
        _IDS=torch.from_numpy(f['channel_ids'])
        _W=torch.from_numpy(f['weights'].reshape(len(cfg['elements']),-1))
        _BIAS=torch.tensor(float(f['intercept_eV'])/cfg['energy_scale_eV'],dtype=torch.float64)
    _PAIR=torch.triu_indices(len(_IDS),len(_IDS))
    _MU=state['feature_mean'][_TYPES].index_select(-1,_IDS)
    _STD=state['feature_std'][_TYPES].index_select(-1,_IDS)
    _SCALE=cfg['energy_scale_eV']
    return data, truth, info


def run(ck, fit, workers, limit):
    data, truth, info = initialize(ck, fit)
    n=limit or len(data.val)
    st=monotonic()
    result={}
    with mp.get_context("spawn").Pool(workers, initializer=initialize, initargs=(ck, fit)) as pool:
        diff = pool.apply(check_reference)
        for count,(i,row) in enumerate(pool.imap_unordered(one_frame,range(n)),1):
            for mode,(e,f) in row.items():
                if mode not in result: result[mode]=(np.empty(n), np.empty((n,len(_TYPES),3)))
                result[mode][0][i]=e
                result[mode][1][i]=f
            if count==1 or count%10==0:
                print(f"Finished {count}/{n} in {monotonic()-st:.1f} s",flush=True)
    with np.load(fit/'direct_predictions.npz') as old:
        ref=(old['fp64_energy'][:n],old['fp64_force'][:n])
        np.testing.assert_array_equal(old['val_rows'][:n],data.val[:n])
    metrics={}
    for mode,(e,f) in result.items():
        vals=dict(energy_mae_eV=float(np.abs(e-truth[0][:n]).mean()),
                  force_mae_eV_A=float(np.abs(f-truth[1][:n]).mean()),
                  max_energy_difference_vs_native_fp64=float(abs(e-ref[0]).max()),
                  max_force_difference_vs_native_fp64=float(abs(f-ref[1]).max()))
        if mode=='termwise_fp64_fp64':
            assert max(vals['max_energy_difference_vs_native_fp64'],vals['max_force_difference_vs_native_fp64']) < 5e-6, vals
        metrics[mode]=vals
    print(json.dumps(metrics,indent=2),flush=True)
    if limit: return
    out=fit/'field_contrasts'/'direct_kernel'
    out.mkdir(parents=True,exist_ok=True)
    arrays={m+'_'+k:v for m,pair in result.items() for k,v in zip(('energy','force'),pair)}
    atomic_npz(out/'validation_predictions.npz',val_rows=data.val,reference_energy=truth[0],reference_force=truth[1],**arrays)
    atomic_json(out/'validation.json',dict(**info,readout='fixed epoch180 lambda 1e-23',workers=workers,n_frames=n,
               cpu_seconds_elapsed=monotonic()-st,direct_reference_check=diff,validation=metrics))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('checkpoint',type=Path)
    p.add_argument('fit',type=Path)
    p.add_argument('--workers',type=int,default=5)
    p.add_argument('--limit',type=int,default=0)
    args=p.parse_args()
    run(args.checkpoint,args.fit,args.workers,args.limit)
