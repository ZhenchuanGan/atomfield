"""Replay the frozen scale-contrast heads on real coordinates with Cartesian autograd."""
import argparse
import multiprocessing as mp
from pathlib import Path

import numpy as np
import torch

from prepare_large_benchmark import EV_PER_KCAL_MOL
from .aspirin_scaled_model import ScaledAtomField
from .aspirin_scaled_readout import load_snapshot
from .aspirin_scaled_verify_refit import atomic_npz, differences, split_data
from .train import atomic_json, digest


def load_fits(folder, cfg, data, field_hash):
    normfile = folder / "normalization.npz"
    with np.load(normfile, allow_pickle=False) as buf:
        for key, expected in (("source_sha256", data.sha), ("split_sha256", cfg["split_sha256"]),
                              ("checkpoint_sha256",field_hash), ("basis", folder.name)):
            if buf[key].item() != expected:
                raise ValueError(f"Contrast normalization disagrees on {key}")
        np.testing.assert_array_equal(buf["train_rows"],data.train)
        np.testing.assert_array_equal(buf["channel_ids"],np.linspace(0,511,32).round().astype(int))
        transform, means, std = [buf[k].copy() for k in ("newton_matrix","mean","std")]
    if transform.shape != (4,4) or means.shape != (len(cfg["elements"]),4,32) or std.shape != means.shape:
        raise ValueError("Unexpected scale contrast normalization dimensions")
    if (std <= 0).any():
        raise ValueError("Nonpositive contrast normalization")
    norms_hash = digest(normfile)
    out = {}
    for name, path in (("selected", folder), ("anchor",folder / "anchor_1e-12")):
        with np.load(path/"mixed.npz", allow_pickle=False) as fit:
            for k,v in (("source_sha256",data.sha), ("split_sha256",cfg["split_sha256"]),("checkpoint_sha256",field_hash)):
                if fit[k].item() != v:
                    raise ValueError(f"{k} disagrees with loaded checkpoint")
            np.testing.assert_array_equal(fit["train_rows"], data.train)
            np.testing.assert_array_equal(fit["val_rows"], data.val)
            ids = fit["channel_ids"]
            np.testing.assert_array_equal(ids, np.linspace(0,511,32).round().astype(int))
            matrix = (fit["val_energy"].copy(), fit["val_force"].reshape(len(data.val),len(data.z),3).copy())
            data_for_head = (transform,means,std,fit["weights"].reshape(len(cfg["elements"]),-1).copy(),
                             float(fit["intercept_eV"])/cfg["energy_scale_eV"])
            if data_for_head[3].shape != (len(cfg["elements"]),1680):
                raise ValueError("Unexpected number of mixed readout coefficients")
            meta = dict(fit_sha256=digest(path/"mixed.npz"), normalization_sha256=norms_hash,
                        checkpoint_sha256=field_hash, ridge=float(fit["ridge"]), channel_ids=ids.tolist(),
                        source_sha256=data.sha, split_sha256=cfg["split_sha256"])
            out[name] = (data_for_head, matrix, meta)
    return out


def prepare_head(parameters, types, dtype):
    transform, means, std, coeff, intercept = parameters
    values = tuple(torch.as_tensor(a, dtype=dtype) for a in (transform,means,std,coeff,intercept))
    return (values[0], values[1][types], values[2][types], values[3][types], values[4])


def molecule(coords):
    if _NATIVE:
        # Returns unnormalized center and three kernel-level probe-minus-center contrasts.
        from .aspirin_scaled_direct_probes import raw_probes
        raw = raw_probes(_MODEL, _TYPES, coords, _IDS, basis="newton") if _NATIVE_NEWTON else raw_probes(_MODEL, _TYPES, coords, _IDS)
    else:
        samples = _MODEL.atomic_fields(_TYPES,coords).index_select(-1,_IDS).transpose(1,2)
    predictions = []
    for headnum,(dtype,prepared) in enumerate(_HEADS):
        transform,mu,std,w,bias = prepared
        if _NATIVE:
            deltas = raw.to(dtype)
        else:
            # In the mixed arm the four absolute probes are promoted before subtraction.
            field = samples.to(dtype)
            center = field[:,:,0:1]
            deltas = torch.cat((center,field[:,:,1:] - center),dim=2)
        contrasts = deltas if _NATIVE_NEWTON else torch.einsum("kg,bngc->bnkc",transform,deltas)
        h,d1,d2,d3 = ((contrasts-mu)/std).unbind(-2)
        p,q = _TRIU
        cross = (h.unsqueeze(-1)*d2.unsqueeze(-2)).flatten(-2)
        features = torch.cat((h,h[...,p]*h[...,q],d1,d2,d3,cross),dim=-1)
        e = ((features*w).sum()+bias)*_ENERGY_SCALE
        f,=torch.autograd.grad(-e,coords,retain_graph=headnum+1<len(_HEADS))
        predictions.append((e.item(), f[0].double().numpy()))
    return predictions


def frame(i):
    coords = torch.from_numpy(_POSITIONS[i:i+1]).to(_MODEL.coeff).requires_grad_()
    return i,molecule(coords)


def scores(energy,force,reference):
    return dict(energy_mae_eV=float(np.mean(np.abs(energy-reference[0]))),
                force_mae_eV_A=float(np.abs(force-reference[1]).mean()))


def paired(energy,force,reference,baseline_e,baseline_f):
    n = len(energy)
    draws = np.random.default_rng(43088).integers(n,size=(20000,n))
    result = {}
    for target,pred,old,truth in (("energy",energy,baseline_e,reference[0]),("force",force,baseline_f,reference[1])):
        de = (abs(old-truth)-abs(pred-truth)).reshape(n,-1).mean(1)
        result[target] = dict(new_wins=int((de>0).sum()),ties=int((de==0).sum()),
                              delta_baseline_minus_new=float(de.mean()),
                              delta_mean_percentile95=np.quantile(de[draws].mean(1),(.025,.975)).tolist())
    return result


def verify(checkpoint, root, folders, mode, workers):
    global _MODEL,_NATIVE,_NATIVE_NEWTON,_TYPES,_HEADS,_IDS,_TRIU,_POSITIONS,_ENERGY_SCALE
    torch.set_num_threads(1)
    snap, field_hash = load_snapshot(checkpoint)
    cfg = snap["config"]
    data,_TYPES = split_data(cfg)
    _POSITIONS = data.pos[data.val]
    _ENERGY_SCALE = cfg["energy_scale_eV"]
    _NATIVE = mode.startswith("kernel")
    _NATIVE_NEWTON = mode.startswith("kernel_newton")
    if _NATIVE_NEWTON and list(folders) != ["newton"]:
        raise ValueError("Termwise Newton kernels yield Newton contrasts only")
    field_dtype = torch.float64 if mode.endswith("fp64") else torch.float32
    head_precisions = (("fp64",torch.float64),) if field_dtype==torch.float64 else (("fp32",torch.float32),("mixed",torch.float64))
    _MODEL = ScaledAtomField(len(cfg["elements"]),cfg["channels"],cfg["cutoff_A"]).to(field_dtype)
    _MODEL.load_state_dict(snap["weights"])
    _MODEL.requires_grad_(False).eval()
    _TRIU = torch.triu_indices(32,32)
    _IDS = torch.from_numpy(np.linspace(0,511,32).round().astype(int))

    ref = ((data.y[data.val]-data.y[data.train].mean())*EV_PER_KCAL_MOL,data.force[data.val].astype(float)*EV_PER_KCAL_MOL)
    _HEADS = []
    keys, fits = [], {}
    for name in folders:
        fits[name] = load_fits(root/name,cfg,data,field_hash)
        for variant, (parameters,_,_) in fits[name].items():
            for precision, dtype in head_precisions:
                keys.append((name,variant,precision))
                _HEADS.append((dtype,prepare_head(parameters,_TYPES,dtype)))
    energy = np.empty((len(keys),len(data.val)))
    force = np.empty((len(keys),*ref[1].shape))
    with mp.get_context("fork").Pool(workers) as pool:
        for count,(i,predictions) in enumerate(pool.imap_unordered(frame,range(len(data.val))),1):
            for k,(e,f) in enumerate(predictions):
                energy[k,i],force[k,i] = e,f
            if count%10 == 0: print(f"{mode}: {count}/{len(data.val)}",flush=True)

    # Compare each regularizer with the existing center/probe head in its own arithmetic.
    weak = root.parent
    ancestors = {"selected":weak, "anchor":weak.parent}
    for name in folders:
        outputs,metrics = {}, {}
        for i,(family,variant,precision) in enumerate(keys):
            if family!=name: continue
            _,matrix,meta = fits[name][variant]
            prod,fr = energy[i], force[i]
            if not (np.isfinite(prod).all() and np.isfinite(fr).all()):
                raise FloatingPointError(f"Nonfinite deployment: {keys[i]}")
            pref = f"{variant}_{precision}"
            outputs[f"{pref}_energy"],outputs[f"{pref}_force"] = prod,fr
            path = ancestors[variant]
            if precision=="mixed" and not (path/"mixed_precision_predictions.npz").exists():
                oldpath,oldkey = path/"direct_predictions.npz","fp32_"
            elif precision=="mixed":
                oldpath,oldkey = path/"mixed_precision_predictions.npz", ""
            else:
                oldpath,oldkey = path/"direct_predictions.npz", f"{precision}_"
            with np.load(oldpath) as a:
                np.testing.assert_array_equal(a["val_rows"],data.val)
                comparison=paired(prod,fr,ref,a[oldkey+"energy"],a[oldkey+"force"])
            diff=differences((prod,fr),matrix)
            metrics[pref] = dict(**meta,**scores(prod,fr,ref),matrix_disagreement=diff,
                                 baseline=str(oldpath.relative_to(weak.parent)),baseline_array_prefix=oldkey,
                                 paired_versus_original_probes=comparison)
            print(f"{family}/{mode}/{pref}: E={metrics[pref]['energy_mae_eV']:.7g}, "
                  f"F={metrics[pref]['force_mae_eV_A']:.7g}, max matrix F diff={diff['max_abs_force_eV_A']:.3g}",flush=True)
        here=root/name
        atomic_npz(here/(mode+"_predictions.npz"),val_rows=data.val,reference_energy=ref[0],reference_force=ref[1],**outputs)
        atomic_json(here/(mode+".json"),dict(basis=name,field_evaluation=mode,metrics=metrics,validation_frames=len(data.val)))


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint",type=Path)
    parser.add_argument("root",type=Path)
    parser.add_argument("--families",nargs="+",default=["newton"])
    parser.add_argument("--mode",choices=("conventional_fp64","conventional_fp32","kernel_fp32","kernel_fp64","kernel_newton_fp32","kernel_newton_fp64"),required=True)
    parser.add_argument("--workers",type=int,default=5)
    args=parser.parse_args()
    verify(args.checkpoint,args.root,args.families,args.mode,args.workers)
