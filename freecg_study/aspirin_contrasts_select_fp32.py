"""Select the deployable ridge on the training-only 150 frames using actual FP32 forces."""
import argparse
import json
from pathlib import Path
from time import monotonic

import numpy as np
import torch

from prepare_large_benchmark import EV_PER_KCAL_MOL
from .aspirin_scaled_direct_probes import raw_probes
from .aspirin_scaled_fit_readout import errors
from .aspirin_scaled_model import ScaledAtomField
from .aspirin_scaled_readout import load_snapshot
from .aspirin_scaled_verify_field_pair import atomic_npz, split_data
from .train import atomic_json, digest

BASIS = ("recentered", "newton")
# Each arm gets exactly this same preregistered FP32 deployment budget.
GRID = [1e-10,1e-12,1e-13,1e-14,1e-15,1e-16,1e-17,1e-19,1e-23]


def read_candidates(folder, name, rows, inner, indices):
    with np.load(folder/name/"normalization.npz",allow_pickle=False) as n:
        for key in ("train_rows","inner_fit_rows","channel_ids"):
            np.testing.assert_array_equal(n[key],rows[key])
        mu, std = (n["inner_mean"],n["inner_std"]) if inner else (n["mean"],n["std"])
        transform, field_hash = n["newton_matrix"], n["checkpoint_sha256"].item()
    candidate_path=folder/name/"fp32_candidates.npz"
    with np.load(candidate_path,allow_pickle=False) as d:
        np.testing.assert_allclose(d["ridges"],GRID,rtol=1e-13,atol=0.)
        for key in ("train_rows","inner_fit_rows","inner_select_rows","channel_ids"):
            if key in d:
                np.testing.assert_array_equal(d[key],rows[key])
        if "checkpoint_sha256" in d and field_hash!=d["checkpoint_sha256"].item():
            raise ValueError("Candidate checkpoint differs from normalization checkpoint")
        prefix="inner" if inner else "full"
        w=d[prefix+"_weights"][indices].reshape(-1,len(mu),1680)
        b=d[prefix+"_intercept_eV"][indices]
    return transform,mu,std,w,b


def predictions(model,z,xyz,channels,heads,scale,batch, *, kernel_basis="deltas"):
    params={}
    for name,(transform,mu,std,w,b) in heads.items():
        cast=lambda v: torch.as_tensor(v,dtype=xyz.dtype,device=xyz.device)
        params[name]=cast(transform),cast(mu)[z],cast(std)[z],cast(w)[:,z,:],cast(b/scale)
    outputs={name:([],[]) for name in heads}
    p,q=torch.triu_indices(32,32,device=z.device)
    started=monotonic()
    for start in range(0,len(xyz),batch):
        coords=xyz[start:start+batch].detach().requires_grad_()
        raw=raw_probes(model,z,coords,channels,termwise=True,basis=kernel_basis)
        es=[]
        for name,(T,mu,std,w,b) in params.items():
            a=raw if kernel_basis=="newton" else torch.einsum("kg,bngc->bnkc",T,raw)
            h,d1,d2,d3=((a-mu)/std).unbind(-2)
            features=torch.cat((h,h[...,p]*h[...,q],d1,d2,d3,
                                (h.unsqueeze(-1)*d2.unsqueeze(-2)).flatten(-2)),-1)
            # Keep per-frame reductions identical for inner selection and final scoring.
            es.extend((name, ((features*wi).sum(dim=(-1,-2))+bi)*scale) for wi,bi in zip(w,b))
        energies={name:[] for name in heads}
        forces={name:[] for name in heads}
        for i,(name,energy) in enumerate(es):
            f,=torch.autograd.grad(-energy.sum(),coords,retain_graph=i<len(es)-1)
            energies[name].append(energy.detach())
            forces[name].append(f.detach())
        for name in heads:
            outputs[name][0].append(torch.stack(energies[name],dim=1).double().cpu().numpy())
            outputs[name][1].append(torch.stack(forces[name],dim=1).double().cpu().numpy())
        if min(start+batch,len(xyz))%30==0 or start+batch>=len(xyz):
            print(f"{xyz.dtype} {min(start+batch,len(xyz))}/{len(xyz)} frames, {monotonic()-started:.1f}s",flush=True)
    return {name:(np.concatenate(arrays[0]),np.concatenate(arrays[1])) for name,arrays in outputs.items()}


def run(checkpoint, folder, device, batch, *, native_newton=False, epoch=180,
        locked_rows_path=None, recentered_only=False):
    state, field_sha=load_snapshot(checkpoint)
    cfg=state["config"]
    data,types=split_data(cfg)
    if state["epoch"] != epoch or cfg["channels"] != 512:
        raise ValueError(f"Expected epoch-{epoch} C512 checkpoint")
    if native_newton and recentered_only:
        raise ValueError("Choose either native Newton probes or original recentered probes")
    with np.load(locked_rows_path or folder.parent/"mixed.npz",allow_pickle=False) as locked:
        rows={key:locked[key].copy() for key in ("train_rows","val_rows","inner_fit_rows","inner_select_rows","channel_ids")}
    np.testing.assert_array_equal(rows['train_rows'],data.train)
    np.testing.assert_array_equal(rows['val_rows'],data.val)
    rows150=rows['inner_select_rows']
    assert not set(rows150).intersection(data.val)
    z=types.to(device)
    channels=torch.as_tensor(rows['channel_ids'],dtype=torch.long,device=device)
    summary=dict(epoch=epoch,checkpoint_sha256=field_sha,data_sha256=data.sha,split_sha256=cfg['split_sha256'],
                 backend=torch.cuda.get_device_name(device) if device.type=='cuda' else 'CPU',
                 batch=batch,tf32=False,scales="probe differences formed per Gaussian kernel",
                 inner_selection="minimum FreeCG joint energy and force MSE over 150 training-only frames",
                 grid=GRID,inner={},selected={},validation={},candidate_sha256={})
    arms=("newton",) if native_newton else BASIS
    if recentered_only:
        arms = ("recentered",)
    kernel_basis="newton" if native_newton else "deltas"
    prefix="native_newton_" if native_newton else ""
    summary["kernel_basis"]=kernel_basis
    choice={}
    save=dict(val_rows=data.val,inner_select_rows=rows150)
    def target(ix):
        return ((data.y[ix]+(data.center-cfg['energy_center_kcal_mol']))*EV_PER_KCAL_MOL,
                data.force[ix].astype(float)*EV_PER_KCAL_MOL)
    for stage,dtype in [('inner',torch.float32),('val_fp32',torch.float32),('val_fp64',torch.float64)]:
        inner=stage=='inner'
        ix=rows150 if inner else data.val
        for name in arms:
            with np.load(folder/name/'normalization.npz',allow_pickle=False) as n:
                assert n['checkpoint_sha256'].item()==field_sha
        heads={name:read_candidates(folder,name,rows,inner,list(range(len(GRID))) if inner else [choice[name]]) for name in arms}
        model=ScaledAtomField(len(cfg["elements"]),512,cfg["cutoff_A"]).to(device=device,dtype=dtype)
        model.load_state_dict(state["weights"])
        model.requires_grad_(False).eval()
        out=predictions(model,z,torch.tensor(data.pos[ix],dtype=dtype,device=device),channels,heads,cfg['energy_scale_eV'],batch,kernel_basis=kernel_basis)
        ref_e,ref_f=target(ix)
        for name,(es,fs) in out.items():
            scores=[errors(es[:,i]-ref_e,fs[:,i]-ref_f) for i in range(es.shape[1])]
            if inner:
                choice[name]=min(range(len(scores)),key=lambda i:scores[i]['joint_loss_kcal'])
                summary['inner'][name]=dict(zip(map(str,GRID),scores))
                summary['selected'][name]=GRID[choice[name]]
                summary['candidate_sha256'][name]=digest(folder/name/'fp32_candidates.npz')
                print(name,'training-only FP32 choice',GRID[choice[name]],scores[choice[name]],flush=True)
            else:
                summary['validation'].setdefault(name,{})[stage]=scores[0]
                save[stage+'_'+name+'_energy']=es[:,0]
                save[stage+'_'+name+'_force']=fs[:,0]
        if inner:
            atomic_json(folder/(prefix+'fp32_inner_selection.json'),summary)
        else:
            save.update(reference_energy=ref_e,reference_force=ref_f)
    if native_newton or recentered_only:
        name=arms[0]
        pars=read_candidates(folder,name,rows,False,[choice[name]])
        transform,mean,std,w,b=pars
        output = "fp32_native_selected_head.npz" if native_newton else "fp32_selected_head.npz"
        atomic_npz(folder/name/output,newton_matrix=transform,mean=mean,std=std,
                   weights=w[0],intercept_eV=b[0],ridge=summary["selected"][name],channel_ids=rows["channel_ids"],
                   checkpoint_sha256=field_sha,fit_sha256=summary["candidate_sha256"][name])
    atomic_npz(folder/(prefix+'fp32_selected_predictions.npz'),**save)
    atomic_json(folder/(prefix+'fp32_deployment_selection.json'),summary)


def replay_locked_newton(checkpoint, folder, device, batch):
    """Assess the identical chosen head with its three differences formed inside each kernel."""
    summary=json.loads((folder/"fp32_deployment_selection.json").read_text())
    state,field_sha=load_snapshot(checkpoint)
    if summary["checkpoint_sha256"]!=field_sha or summary["grid"]!=GRID:
        raise ValueError("The selection uses different weights or candidate grid")
    cfg=state["config"]
    data,types=split_data(cfg)
    with np.load(folder.parent/"mixed.npz",allow_pickle=False) as locked:
        rows={k:locked[k].copy() for k in ("train_rows","val_rows","inner_fit_rows","inner_select_rows","channel_ids")}
    scores={}
    save=dict(val_rows=data.val)
    z=types.to(device)
    channels=torch.as_tensor(rows["channel_ids"],device=device)
    for name in BASIS:
        if digest(folder/name/"fp32_candidates.npz")!=summary["candidate_sha256"][name]:
            raise ValueError("The candidate file changed after selection")
        idx=GRID.index(summary["selected"][name])
        params=read_candidates(folder,name,rows,False,[idx])
        matrix,mean,std,w,b=params
        atomic_npz(folder/name/"fp32_selected_head.npz",newton_matrix=matrix,mean=mean,std=std,
                   weights=w[0],intercept_eV=b[0],ridge=GRID[idx],channel_ids=rows["channel_ids"],
                   checkpoint_sha256=field_sha,fit_sha256=summary["candidate_sha256"][name])
    for dtype,label in [(torch.float32,"fp32"),(torch.float64,"fp64")]:
        model=ScaledAtomField(len(cfg["elements"]),512,cfg["cutoff_A"]).to(device=device,dtype=dtype)
        model.load_state_dict(state["weights"]); model.requires_grad_(False).eval()
        idx=GRID.index(summary["selected"]["newton"])
        head={"newton":read_candidates(folder,"newton",rows,False,[idx])}
        xyz=torch.tensor(data.pos[data.val],dtype=dtype,device=device)
        ee,ff=predictions(model,z,xyz,channels,head,cfg["energy_scale_eV"],batch,kernel_basis="newton")["newton"]
        e,f=ee[:,0],ff[:,0]
        eref=(data.y[data.val]+(data.center-cfg["energy_center_kcal_mol"]))*EV_PER_KCAL_MOL
        fref=data.force[data.val].astype(float)*EV_PER_KCAL_MOL
        scores[label]=errors(e-eref,f-fref)
        save[label+"_energy"]=e
        save[label+"_force"]=f
    atomic_npz(folder/"fp32_selected_termwise_predictions.npz",reference_energy=eref,reference_force=fref,**save)
    atomic_json(folder/"fp32_selected_termwise.json",dict(checkpoint_sha256=field_sha,
                ridge=summary["selected"]["newton"],backend=summary["backend"],validation=scores,
                fit_sha256=summary["candidate_sha256"]["newton"]))


def replay_selected_cpu(checkpoint,folder,batch):
    """Check the two GPU-selected heads on a second backend without choosing new parameters."""
    state,field_sha=load_snapshot(checkpoint)
    cfg=state["config"]
    data,z=split_data(cfg)
    model=ScaledAtomField(len(cfg["elements"]),cfg["channels"],cfg["cutoff_A"]).requires_grad_(False)
    model.load_state_dict(state["weights"])
    model.eval()
    xyz=torch.from_numpy(data.pos[data.val])
    e_ref=(data.y[data.val]+(data.center-cfg["energy_center_kcal_mol"]))*EV_PER_KCAL_MOL
    f_ref=data.force[data.val].astype(float)*EV_PER_KCAL_MOL
    save=dict(val_rows=data.val,reference_energy=e_ref,reference_force=f_ref)
    hashes,scores={},{}
    for name,filename,kernel_basis in (("recentered","fp32_selected_head.npz","deltas"),
                                      ("newton","fp32_native_selected_head.npz","newton")):
        head_path=folder/name/filename
        with np.load(head_path,allow_pickle=False) as h:
            if h["checkpoint_sha256"].item()!=field_sha:
                raise ValueError("Locked head belongs to a different field")
            channels=torch.from_numpy(h["channel_ids"].copy())
            head=(h["newton_matrix"],h["mean"],h["std"],h["weights"][None],h["intercept_eV"].reshape(1))
        es,fs=predictions(model,z,xyz,channels,{name:head},cfg["energy_scale_eV"],batch,kernel_basis=kernel_basis)[name]
        e,f=es[:,0],fs[:,0]
        scores[name]=errors(e-e_ref,f-f_ref)
        save[name+"_energy"]=e
        save[name+"_force"]=f
        hashes[name]=digest(head_path)
    atomic_npz(folder/"cpu_fp32_locked_predictions.npz",**save)
    atomic_json(folder/"cpu_fp32_locked_metrics.json",dict(precision="float32",backend="CPU",batch=batch,
                checkpoint_sha256=field_sha,head_sha256=hashes,validation=scores))


if __name__=='__main__':
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('checkpoint',type=Path)
    ap.add_argument('folder',type=Path)
    ap.add_argument('--device',default='cpu')
    ap.add_argument('--batch',type=int,default=1)
    ap.add_argument('--locked-only',action='store_true')
    ap.add_argument('--replay-selected-cpu',action='store_true',help='Replay the fixed GPU-selected heads on CPU')
    ap.add_argument('--native-selection',action='store_true',help='Select using Newton differences formed inside every Gaussian kernel')
    args=ap.parse_args()
    torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=False
    if args.replay_selected_cpu:
        replay_selected_cpu(args.checkpoint,args.folder,args.batch)
    elif args.native_selection:
        run(args.checkpoint,args.folder,torch.device(args.device),args.batch,native_newton=True)
    else:
        if not args.locked_only:
            run(args.checkpoint,args.folder,torch.device(args.device),args.batch)
        replay_locked_newton(args.checkpoint,args.folder,torch.device(args.device),args.batch)
