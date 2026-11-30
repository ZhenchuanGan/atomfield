"""Replay a validation-selected MD22 VarPro field with only its interlayer spherical projection changed."""
import argparse
import json
from pathlib import Path

import numpy as np
import torch

from benchmark_large_training import file_sha, save_json
from benchmark_md22_varpro import OUT, PANELS, SEEDS, Panel
from extract_large_readout import radius_edges
from fit_large_readout import scores
from init_field_provenance import state_fingerprint
from md22_spherical_field import SphericalAtomField


# Fixed sequence. A resolution only graduates when checked at the next one, on
# validation geometry with all learned coefficients held fixed.
RESOLUTIONS=((12,16,.08),(18,24,.05),(24,32,.035),(32,40,.025))


def predictions(model,data,plans,ids):
    energy, force=[],[]
    for i in ids:
        p=data.pos[i].detach().requires_grad_()
        e=model(data.z,p,plans[i])
        f=-torch.autograd.grad(e,p)[0]
        energy.append(e.detach())
        force.append(f.detach())
    return torch.stack(energy).double().cpu().numpy(),torch.stack(force).double().cpu().numpy()


def choose_resolution(model,data,plans):
    ids=data.splits['val'][[0,16,31]]
    tests=[]
    for lo,hi in zip(RESOLUTIONS,RESOLUTIONS[1:]):
        model.nr,model.na,model.step=lo
        le,lf=predictions(model,data,plans,ids)
        model.nr,model.na,model.step=hi
        he,hf=predictions(model,data,plans,ids)
        energy=np.abs(he-le)
        force=np.abs(hf-lf)
        average=force.mean(axis=(1,2))
        peak=force.max(axis=(1,2))
        tests.append(dict(standard=lo,refined=hi,frame_idx=data.ids[ids].tolist(),
                          energy_abs_diff_eV=energy.tolist(),force_mean_abs_diff_eV_A=average.tolist(),
                          force_max_abs_diff_eV_A=peak.tolist()))
        if energy.max()<.01 and average.max()<.0005 and peak.max()<.005:
            model.nr,model.na,model.step=lo
            return tests
    raise ArithmeticError(f"No integration resolution converged on the three fixed validation examples: {tests}")


def rigid_check(model,data,plans):
    i=int(data.splits["val"][0])
    q=torch.linalg.qr(torch.randn(3,3,generator=torch.Generator().manual_seed(43),
                                  dtype=torch.float64)).Q.to(data.device)
    q[:,0]*=torch.linalg.det(q)
    coords=data.pos[i].double()
    evaluations=[]
    for positions in (coords,coords@q+coords.new_tensor([.4,-.3,1.6])):
        p=positions.detach().requires_grad_()
        e=model(data.z,p,plans[i])
        f=-torch.autograd.grad(e,p)[0]
        evaluations.append((e.detach(),f.detach()))
    (e0,f0),(e1,f1)=evaluations
    df=(f1-f0@q).abs()
    return dict(frame_idx=int(data.ids[i]),abs_energy_difference_eV=(e1-e0).abs().item(),
                mean_abs_force_difference_eV_A=df.mean().item(),max_abs_force_difference_eV_A=df.max().item())


def run(data,plans,seed):
    panel,device=data.name,data.device
    parent=OUT/panel/f'seed{seed}'
    m=json.loads((parent/'metrics.json').read_text())
    ckpt=parent/'best.pt'
    digest=file_sha(ckpt)
    ck=torch.load(ckpt,map_location='cpu',weights_only=True)
    if digest!=m['checkpoint_sha256'] or ck['seed']!=seed or ck['epoch']!=m['best_step']:
        raise ValueError("Selected checkpoint mismatch")
    if file_sha(data.path)!=m['data_sha256'] or m['split_frame_sha256']!=data.split_sha:
        raise ValueError("Data or split mismatch")
    if ck['train_mean_eV']!=data.reference or ck['elements']!=data.elements.tolist():
        raise ValueError("Energy units or composition mismatch")
    model=SphericalAtomField(len(data.elements)).to(device)
    model.load_state_dict(ck['state_dict'],strict=True)
    model.requires_grad_(False)
    model.eval()
    model.cache_force_derivatives=False  # one energy gradient per geometry
    state_hash=state_fingerprint(ck['state_dict'])
    if state_fingerprint(model.state_dict())!=state_hash:
        raise ValueError("Projection changed a parameter")
    checks=choose_resolution(model,data,plans)
    rigid=rigid_check(model,data,plans)
    if max(rigid["abs_energy_difference_eV"],rigid["max_abs_force_difference_eV_A"])>1.e-4:
        raise ArithmeticError(f"Projected force/energy covariance mismatch: {rigid}")
    ids=data.splits['test']
    pe,pf=predictions(model,data,plans,ids)
    metrics=scores(pe,pf,data.e[ids],data.force[ids],data.se,data.sf)
    pe+=data.reference
    baseline=parent/'test_predictions.npz'
    with np.load(baseline) as old:
        np.testing.assert_array_equal(old['frame_idx'],data.ids[ids])
        old_e,old_f=old['energy_eV'],old['force_eV_A']
    original=scores(old_e-data.reference,old_f,data.e[ids],data.force[ids],data.se,data.sf)
    for k in ('energy_mae_eV','force_mae_eV_A'):
        np.testing.assert_allclose(original[k],m['splits']['test'][k],rtol=1e-7,atol=1e-7)
    de=pe-old_e
    df=pf-old_f
    d_mean=float(de.mean())
    diagnostics=dict(energy_mean_difference_eV=d_mean,energy_mean_abs_change_eV=float(np.abs(de).mean()),
                     energy_change_about_mean_eV=float(np.abs(de-d_mean).mean()),
                     force_mean_abs_change_eV_A=float(np.abs(df).mean()),
                     force_frame_error_increased=int((np.abs(pf-data.force[ids]).mean((1,2)) >
                                                      np.abs(old_f-data.force[ids]).mean((1,2))).sum()))
    out=parent/'spherical_switch'
    out.mkdir(exist_ok=True,parents=True)
    np.savez_compressed(out/'test_predictions.npz',frame_idx=data.ids[ids],energy_eV=pe,force_eV_A=pf)
    save_json(out/'metrics.json',dict(panel=panel,seed=seed,epoch=ck['epoch'],parent_sha256=digest,
              state_sha256=state_hash,data_sha256=m['data_sha256'],split_frame_sha256=data.split_sha,
              reference_predictions_sha256=file_sha(baseline),
              predictions_sha256=file_sha(out/'test_predictions.npz'),quadrature=(model.nr,model.na,model.step),
              validation_quadrature_check=checks,rigid_check=rigid,original=original,
              spherical=metrics,spherical_minus_original=diagnostics))
    print(panel,seed,original['force_mae_eV_A'],metrics['force_mae_eV_A'],diagnostics['force_mean_abs_change_eV_A'],flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--panel',choices=PANELS,required=True)
    parser.add_argument('--seeds',nargs='+',type=int,choices=SEEDS,default=SEEDS)
    parser.add_argument('--device',default='cuda:1')
    args=parser.parse_args()
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=False
    if torch.device(args.device).type=='cuda':
        torch.cuda.set_device(args.device)
    data=Panel(args.panel,args.device)
    factory=SphericalAtomField(len(data.elements))
    needed=np.r_[data.splits["test"],data.splits["val"][[0,16,31]]]
    plans={i:factory.prepare_topology(data.z,radius_edges(data.xyz[i],3.0,args.device)) for i in needed}
    for seed in args.seeds:
        run(data,plans,seed)
