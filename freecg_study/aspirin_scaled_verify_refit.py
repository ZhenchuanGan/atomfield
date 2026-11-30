"""Directly evaluate locked, pre-fitted readouts on the 50 aspirin validation frames."""
import argparse
import fcntl
import hashlib
import json
import multiprocessing as mp
from pathlib import Path
from time import monotonic

import numpy as np
import torch

from prepare_large_benchmark import EV_PER_KCAL_MOL
from .aspirin_scaled_model import ScaledAtomField
from .aspirin_scaled_readout import load_snapshot
from .train import Data, atomic_json, atomic_torch, digest


def head_columns(width, ids, name):
    ids = np.asarray(ids, dtype=np.int64)
    k = len(ids)
    probe_start = width + width*(width+1)//2
    mid = [ids+probe_start+b*width for b in range(3)]
    if name in ("linear","linear512"):
        return np.concatenate([ids, *mid])
    i, j = np.triu_indices(k)
    a, b = ids[i], ids[j]
    # torch.triu_indices and flattened center ⊗ middle both enumerate by row.
    triangle = width + a*width-a*(a-1)//2+b-a
    mixed = probe_start+3*width+(ids[:,None]*width+ids[None,:]).ravel()
    return np.concatenate([ids,triangle,*mid,mixed])


def atomic_npz(path, **values):
    tmp = path.with_name(path.stem+".tmp.npz")
    np.savez(tmp, **values)
    tmp.replace(path)


def split_data(cfg):
    data = Data("rMD17","aspirin")
    split = hashlib.sha256(np.r_[data.train,data.val,data.test].astype("<i8").tobytes()).hexdigest()
    if cfg["source_sha256"] != data.sha or cfg["split_sha256"] != split or cfg["channels"] != 512:
        raise ValueError("Unexpected data source, split, or model")
    np.testing.assert_array_equal(cfg["train_rows"],data.train)
    np.testing.assert_array_equal(cfg["val_rows"],data.val)
    units,z = np.unique(data.z,return_inverse=True)
    np.testing.assert_array_equal(units,cfg["elements"])
    return data, torch.from_numpy(z.astype(np.int64))


def direct_frame(i):
    x = torch.from_numpy(_POS[i:i+1]).to(_MODEL.coeff).requires_grad_()
    feats = _MODEL.atomic_features(_Z,x)
    es, fs = [],[]
    for h,(coeff,offset) in enumerate(_HEADS):
        en = ((feats*coeff[_Z]).sum((-1,-2))+offset)*_ENERGY_SCALE
        force, = torch.autograd.grad(-en.sum(), x, retain_graph=h+1 < len(_HEADS))
        es.append(en.item())
        fs.append(force[0].numpy().astype(np.float64))
    return i, es, fs


def direct(data, z, state, heads, dtype, workers):
    global _MODEL,_Z,_POS,_HEADS,_ENERGY_SCALE
    cfg = state["config"]
    _MODEL = ScaledAtomField(len(cfg["elements"]),cfg["channels"],cfg["cutoff_A"]).to(dtype)
    _MODEL.load_state_dict(state["weights"])
    _MODEL.requires_grad_(False).eval()
    _Z,_POS = z, data.pos[data.val]
    _ENERGY_SCALE = cfg["energy_scale_eV"]
    _HEADS = [(head["coeff"].to(dtype),head["intercept"].to(dtype)) for head in heads]
    energy = np.empty((len(heads),len(data.val)))
    force = np.empty((len(heads),len(data.val),len(z),3))
    t = monotonic()
    with mp.get_context("fork").Pool(workers) as pool:
        for n,(i,e,f) in enumerate(pool.imap_unordered(direct_frame,range(len(data.val))),start=1):
            energy[:,i],force[:,i]=e,f
            if n%10==0:
                print(f"Direct {dtype} {n}/{len(data.val)} ({len(heads)} readouts), {monotonic()-t:.1f}s",flush=True)
    if not np.isfinite(energy).all() or not np.isfinite(force).all():
        raise FloatingPointError("Nonfinite direct prediction")
    return energy,force


def base_replay(out, state, src, data, z, workers):
    cache = out/"baseline_fp64.npz"
    if cache.exists():
        with np.load(cache,allow_pickle=False) as d:
            if str(d["checkpoint_sha256"])!=src:
                raise ValueError("Baseline cache belongs to another checkpoint")
            np.testing.assert_array_equal(d["val_rows"],data.val)
            return d["energy"],d["force"]
    e,f = direct(data,z,state,[state["weights"]],torch.float64,workers)
    atomic_npz(cache,checkpoint_sha256=src,val_rows=data.val,energy=e[0],force=f[0])
    return e[0],f[0]


def load_corrected(state, src, data, folder, name):
    cfg=state["config"]
    fn=folder/f"{name}.npz"
    with np.load(fn,allow_pickle=False) as d:
        for key,wanted in (("checkpoint_sha256",src),("source_sha256",cfg["source_sha256"]),("split_sha256",cfg["split_sha256"])):
            if d[key].item()!=wanted:
                raise ValueError(f"Incorrect {key} for {name}")
        np.testing.assert_array_equal(d["train_rows"],data.train)
        np.testing.assert_array_equal(d["val_rows"],data.val)
        ids=d["channel_ids"]
        expected=(np.arange(cfg["channels"]) if name=="linear512" else
                  torch.linspace(0,cfg["channels"]-1,32).round().long().numpy())
        np.testing.assert_array_equal(ids,expected)
        index=head_columns(cfg["channels"],ids,name)
        coef=np.asarray(d["weights"],dtype=np.float64)
        if coef.size!=len(cfg["elements"])*len(index):
            raise ValueError(f"Wrong coefficient count in {fn}")
        delta=torch.from_numpy(coef.reshape(len(cfg["elements"]),len(index)))
        bias=float(d["intercept_eV"].item())
        ridge=float(d["ridge"].item())
        if np.isnan(ridge):
            if bias!=0 or torch.count_nonzero(delta):
                raise ValueError("Unchanged head should have zero correction")
            ridge=None
        estimated_energy=np.asarray(d["val_energy"],dtype=np.float64)
        estimated_force=np.asarray(d["val_force"],dtype=np.float64)
        if estimated_force.shape==(len(data.val),len(data.z)*3):
            estimated_force=estimated_force.reshape(len(data.val),len(data.z),3)
        if estimated_energy.shape!=(len(data.val),) or estimated_force.shape!=(len(data.val),len(data.z),3):
            raise ValueError(f"Unexpected matrix prediction shape in {fn}")
        if not torch.isfinite(delta).all() or not np.isfinite(bias):
            raise ValueError("Nonfinite readout correction")
    original=state["weights"]
    corrected={k:(v.double() if v.is_floating_point() else v) for k,v in original.items()}
    coeff=corrected["coeff"].clone()
    if len(np.unique(index))!=len(index) or index.min()<0 or index.max()>=coeff.shape[1]:
        raise ValueError("Invalid selected coefficient columns")
    mask=torch.zeros(coeff.shape[1],dtype=torch.bool)
    mask[index]=True
    coeff[:,index]+=delta
    corrected["coeff"]=coeff
    corrected["intercept"]=corrected["intercept"]+bias/cfg["energy_scale_eV"]
    if not torch.equal(corrected["coeff"][:,~mask],original["coeff"].double()[:,~mask]):
        raise AssertionError("Unexpected changes outside selected coefficients")
    for key in original.keys()-{"coeff","intercept"}:
        assert torch.equal(corrected[key],original[key].to(corrected[key]))
    info=dict(source_checkpoint_sha256=src,fit_sha256=digest(fn),head=name,ridge=ridge,
              channel_ids=ids.tolist(),modified_coefficients=delta.numel(),intercept_delta_eV=bias,
              max_abs_weight_delta=float(delta.abs().max()),coefficient_L2_delta=float(delta.norm()),
              field_unchanged=True)
    return corrected,info,(estimated_energy,estimated_force)


def differences(left, right):
    e=np.abs(left[0]-right[0])
    f=np.abs(left[1]-right[1])
    return dict(mean_abs_energy_eV=float(e.mean()),max_abs_energy_eV=float(e.max()),
                mean_abs_force_eV_A=float(f.mean()),max_abs_force_eV_A=float(f.max()))


def accuracy(pred,truth,base):
    de=pred[0]-truth[0]
    df=pred[1]-truth[1]
    frame_e=np.abs(de)
    frame_f=np.abs(df).mean(axis=(1,2))
    base_e=np.abs(base[0]-truth[0])
    base_f=np.abs(base[1]-truth[1]).mean(axis=(1,2))
    return dict(energy_mae_eV=float(frame_e.mean()),force_mae_eV_A=float(frame_f.mean()),
                energy_rmse_eV=float(np.sqrt(np.square(de).mean())),
                force_rmse_eV_A=float(np.sqrt(np.square(df).mean())),
                joint_loss_freecg_native=float((.05*np.square(de).mean()+.95*np.square(df).mean())/EV_PER_KCAL_MOL**2),
                frame_wins_energy=int(np.count_nonzero(frame_e<base_e)),frame_wins_force=int(np.count_nonzero(frame_f<base_f)),
                n_frames=len(de),per_frame_energy_abs_eV=frame_e.tolist(),per_frame_force_mae_eV_A=frame_f.tolist())


def verify_all(state,src,data,z,folder,workers,baseline64,all_linear):
    cfg=state["config"]
    started=monotonic()
    names=("linear512",) if all_linear else ("linear","mixed")
    heads,meta,matrix={}, {}, {}
    for name in names:
        heads[name],meta[name],matrix[name]=load_corrected(state,src,data,folder,name)
    stem="deployment_all_linear" if all_linear else "deployment"
    final_path=folder/(stem+".json")
    if final_path.exists():
        result=json.loads(final_path.read_text())
        if (result["checkpoint_sha256"]!=src or result["fits"]!={n:meta[n]["fit_sha256"] for n in names}):
            raise ValueError("Previous verification used different weights")
        files=result["artifact_sha256"]
        if all((folder/k).is_file() and digest(folder/k)==v for k,v in files.items()):
            print("Verified files already exist",flush=True)
            return
    truth=((data.y[data.val]+(data.center-cfg["energy_center_kcal_mol"]))*EV_PER_KCAL_MOL,
           data.force[data.val].astype(np.float64)*EV_PER_KCAL_MOL)
    predictions={"fp64":{"adam":baseline64}}
    e64,f64=direct(data,z,state,[heads[n] for n in names],torch.float64,workers)
    for i,name in enumerate(names):
        predictions["fp64"][name]=(e64[i],f64[i])
    e32,f32=direct(data,z,state,[state["weights"],*(heads[n] for n in names)],torch.float32,workers)
    predictions["fp32"]={name:(e32[i],f32[i]) for i,name in enumerate(("adam",*names))}
    result=dict(epoch=state["epoch"],checkpoint_sha256=src,source_sha256=data.sha,split_sha256=cfg["split_sha256"],
                fits={n:meta[n]["fit_sha256"] for n in names},host_device="CPU",workers=workers,
                guidance="Each direct energy is the updated original normalized readout times its training energy scale; forces are obtained by differentiating that molecular energy in coordinates. Wins compare to original Adam in the same arithmetic.",
                reference_energy_center_kcal_mol=cfg["energy_center_kcal_mol"],val_rows=data.val.tolist(),
                precision={},matrix_differences={},precision_differences={},artifact_sha256={})
    save_arrays=dict(checkpoint_sha256=src,train_count=len(data.train),val_rows=data.val,reference_energy=truth[0],reference_force=truth[1])
    for prec,all_heads in predictions.items():
        base=all_heads["adam"]
        result["precision"][prec]={n:accuracy(p,truth,base) for n,p in all_heads.items()}
        for n,(e,f) in all_heads.items():
            save_arrays[f"{prec}_{n}_energy"]=e
            save_arrays[f"{prec}_{n}_force"]=f
            print(prec,n,"E/F",result["precision"][prec][n]["energy_mae_eV"],
                  result["precision"][prec][n]["force_mae_eV_A"],flush=True)
    if "metrics" in state:
        for k in ("force_mae_eV_A","energy_mae_eV"):
            np.testing.assert_allclose(result["precision"]["fp32"]["adam"][k],state["metrics"]["val"][k],atol=1e-4,rtol=1e-4)
    for n in ("adam",*names):
        result["precision_differences"][n]=differences(predictions["fp32"][n],predictions["fp64"][n])
    for n in names:
        # The matrix predictor uses the original FP32 prediction plus an FP64 correction.
        delta=(matrix[n][0]-predictions["fp32"]["adam"][0],matrix[n][1]-predictions["fp32"]["adam"][1])
        direct_delta=(predictions["fp64"][n][0]-baseline64[0],predictions["fp64"][n][1]-baseline64[1])
        result["matrix_differences"][n]={prec:differences(predictions[prec][n],matrix[n]) for prec in predictions}
        result["matrix_differences"][n]["fp64_delta_only"]=differences(direct_delta,delta)
        lock_path=folder/f"{n}_locked.pt"
        normcfg=dict(cfg,precision="float64",base_checkpoint_precision=cfg["precision"])
        atomic_torch(lock_path,dict(config=normcfg,weights=heads[n],epoch=state["epoch"],refit=meta[n],
                     metrics=dict(val=result["precision"]["fp64"][n])))
        result["artifact_sha256"][lock_path.name]=digest(lock_path)
    npz=folder/(stem+"_predictions.npz")
    atomic_npz(npz,**save_arrays)
    result["artifact_sha256"][npz.name]=digest(npz)
    result["verified_seconds"]=monotonic()-started
    atomic_json(final_path,result)


def run(checkpoint, folder, workers, base_only, all_linear):
    torch.set_num_threads(1)
    state, src = load_snapshot(checkpoint)
    cfg = state["config"]
    data,z=split_data(cfg)
    baseline64=base_replay(folder,state,src,data,z,workers)
    if base_only:
        return
    verify_all(state,src,data,z,folder,workers,baseline64,all_linear)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint",type=Path)
    parser.add_argument("folder",type=Path)
    parser.add_argument("--workers",type=int,default=4)
    parser.add_argument("--baseline-only",action="store_true")
    parser.add_argument("--all-linear",action="store_true",help="Replay the 512-channel linear-only correction separately.")
    args=parser.parse_args()
    if args.workers<1:
        parser.error("workers must be positive")
    args.folder.mkdir(parents=True,exist_ok=True)
    lockname="verification_all_linear.lock" if args.all_linear else "verification.lock"
    with (args.folder/lockname).open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        run(args.checkpoint,args.folder,args.workers,args.baseline_only,args.all_linear)
