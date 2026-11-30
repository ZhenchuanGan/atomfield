"""Fit every coefficient of the frozen aspirin head on the 32 fitting frames."""
import argparse
import fcntl
import hashlib
import json
import os
from pathlib import Path
from time import monotonic

if __name__ == '__main__':
    preparse = argparse.ArgumentParser(add_help=False)
    preparse.add_argument('--threads', type=int, default=6)
    workers = str(preparse.parse_known_args()[0].threads)
    for var in ('OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'OMP_NUM_THREADS'):
        os.environ[var] = workers

import numpy as np
from scipy.linalg import eigh
from scipy.linalg.blas import dsyrk
import torch

from prepare_large_benchmark import EV_PER_KCAL_MOL
from .aspirin_scaled_model import ScaledAtomField
from .aspirin_scaled_readout import load_snapshot
from .frozen_scaled_features import FrozenInputs
from .train import Data, atomic_json, atomic_torch


def blocks(values, jacobians, species, width=16):
    """One element and a block of original readout columns. Jacobians carry the force sign."""
    channels = values.shape[-1]
    pair_offset = channels
    n_pairs = channels*(channels+1)//2
    probe_offset = pair_offset+n_pairs
    mixed_offset = probe_offset+3*channels
    arange = np.arange(channels)
    upper = np.triu_indices(channels)
    for element in np.unique(species):
        atoms = np.flatnonzero(species == element)
        raw = np.take(values, atoms, axis=1)
        jac = np.take(jacobians, atoms, axis=2)
        for p, start in enumerate((0, probe_offset, probe_offset+channels, probe_offset+2*channels)):
            yield element, start+arange, raw[:,:,p].sum(1), jac[:,:,:,p].sum(2)
        h, m = raw[:,:,0], raw[:,:,2]
        dh, dm = jac[:,:,:,0], jac[:,:,:,2]
        for start in range(0, channels, width):
            stop = min(start+width, channels)
            ix = slice(start, stop)
            left = h[:,:,ix].swapaxes(1,2)
            dleft = dh[:,:,:,ix].swapaxes(2,3)
            for square, right, dright in ((True, h, dh), (False, m, dm)):
                e = left @ right
                f = dleft @ right[:,None] + left[:,None] @ dright
                if square:
                    sel = (upper[0] >= start) & (upper[0] < stop)
                    p, q = upper[0][sel]-start, upper[1][sel]
                    yield element, pair_offset+np.flatnonzero(sel), e[:,p,q], f[:,:,p,q]
                else:
                    idx = mixed_offset+np.arange(start*channels,stop*channels)
                    yield element, idx, e.reshape(len(e),-1), f.reshape(*f.shape[:2],-1)


def weighted_blocks(h, j, species, weight):
    for element, cols, e, f in blocks(h, j, species):
        mean = e.mean(axis=0)
        a = np.concatenate((e-mean, weight*f.reshape(-1,len(cols))), axis=0)
        norm = np.sqrt(np.einsum('ij,ij->j', a, a))
        norm[norm == 0] = 1.
        a /= norm
        yield element, cols, a, norm, mean


def scores(e, f, ref_e, ref_f):
    if not np.isfinite(e).all() or not np.isfinite(f).all():
        raise FloatingPointError("Nonfinite energy or force in frozen readout fit")
    return dict(energy_mae_eV=float(abs(e-ref_e).mean()), force_mae_eV_A=float(abs(f-ref_f).mean()))


def direct(model, z, xyz, coeffs, offsets, scale, dtype, device, batch_size):
    """Differentiate the original energy, including the original order of atomic reductions."""
    model.to(device=device, dtype=dtype)
    types = torch.as_tensor(z, device=device)
    heads = [torch.as_tensor(w, device=device, dtype=dtype) for w in coeffs]
    biases = [torch.as_tensor(b, device=device, dtype=dtype) for b in offsets]
    energies, forces = [[] for _ in heads], [[] for _ in heads]
    # Separate native summations for each candidate, sharing the unchanged atomic features.
    for start in range(0,len(xyz),batch_size):
        coords = xyz[start:start+batch_size]
        pos = torch.tensor(coords, device=device, dtype=dtype, requires_grad=True)
        features = model.atomic_features(types, pos)
        for k, (w, b) in enumerate(zip(heads, biases)):
            energy = ((features*w[types]).sum((-1,-2))+b)*scale
            force, = torch.autograd.grad(-energy.sum(), pos, retain_graph=k+1<len(heads))
            energies[k].extend(energy.detach().double().cpu().numpy())
            forces[k].extend(force.detach().double().cpu().reshape(len(pos),-1).numpy())
    return np.array(energies), np.array(forces)


def training_features(state):
    cfg = state['config']
    data = Data('rMD17', 'aspirin')
    ids = np.array(cfg['train_rows'])
    split_sha = hashlib.sha256(np.concatenate([data.train,data.val,data.test]).astype('<i8').tobytes()).hexdigest()
    if cfg['source_sha256'] != data.sha or cfg['split_sha256'] != split_sha:
        raise ValueError('Data or split differs from checkpoint')
    np.testing.assert_array_equal(ids, np.random.default_rng(3451).permutation(data.train)[:32])
    elements, z = np.unique(data.z, return_inverse=True)
    np.testing.assert_array_equal(elements,cfg['elements'])
    xyz = data.pos[ids]
    y = (data.y[ids]+(data.center-cfg['energy_center_kcal_mol']))*EV_PER_KCAL_MOL
    f = data.force[ids].astype(np.float64).reshape(len(ids),-1)*EV_PER_KCAL_MOL
    model = ScaledAtomField(len(elements),cfg['channels'],cfg['cutoff_A']).double()
    model.load_state_dict(state['weights'])
    model.eval().requires_grad_(False)
    channels, n = cfg['channels'], len(z)
    engine = FrozenInputs(model,z,np.arange(channels))
    h = np.empty((len(ids),n,4,channels))
    j = np.empty((len(ids),3*n,n,4,channels))
    for i, coords in enumerate(xyz):
        value, derivative = engine(coords)
        h[i], j[i] = value, derivative.reshape(j.shape[1:])
    return cfg, data.sha, split_sha, ids, xyz, y, f, z, model, h, j


def run(ck, folder, threads, replay_device):
    started = monotonic()
    state, checkpoint_hash = load_snapshot(ck)
    final = folder/'result.json'
    if final.exists():
        saved = json.loads(final.read_text())
        if saved['checkpoint_sha256'] != checkpoint_hash or saved['replay_device'] != replay_device:
            raise ValueError('Existing result uses a different checkpoint or replay backend')
        for name in ('readout.pt','readout_fp64.pt'):
            if not (folder/name).is_file():
                raise FileNotFoundError(folder/name)
        print(final, flush=True)
        return
    cfg, source_sha, split_sha, ids, xyz, y, f, z, model, h, j = training_features(state)
    channels = cfg['channels']
    print(f'Computed {channels} frozen channels and Cartesian derivatives in {monotonic()-started:.1f} s',flush=True)

    # In model coordinates, E=scale*h@w, F=scale*J@w. The original joint objective
    # is proportional to squared residual norm with the force rows weighted as below.
    scale = cfg['energy_scale_eV']
    force_factor = scale*np.sqrt(cfg['force_weight']/f.shape[1])/cfg['force_scale_eV_A']
    target = np.r_[(y-y.mean())/scale, (f/scale*force_factor).ravel()]
    gram = np.zeros((len(target),len(target)),order='F')
    count = 0
    for _, cols, a, _, _ in weighted_blocks(h,j,z,force_factor):
        # a.T in Fortran order avoids the BLAS wrapper allocating another large copy.
        gram = dsyrk(1., np.asfortranarray(a.T), trans=1, beta=1., c=gram, lower=1, overwrite_c=1)
        count += len(cols)
    if count != model.coeff.numel():
        raise AssertionError('Incomplete readout design')
    eig, vec = eigh(gram,lower=True,driver='evd',overwrite_a=True,check_finite=False)
    if eig[0] < -eig[-1]*1e-12:
        raise ArithmeticError(f'Indefinite dual Gram: {eig[0]}, {eig[-1]}')
    eig = eig.clip(0.)
    proj = vec.T @ target
    # Small eigenvectors are dominated by the six invariant rigid-body modes per frame.
    # Avoid inverting unresolved eigenvalues; the fine end is an attained fit, not a lower bound.
    out = {}
    relative = (1e-6,1e-8,1e-10,1e-12,1e-14)
    for ridge in relative:
        residual = vec @ (proj * (ridge*eig[-1]/(eig+ridge*eig[-1])))
        out[str(ridge)] = scores(residual[:len(y)]*scale, residual[len(y):]*scale/force_factor, 0., 0.)
    selected = relative
    alpha = vec @ (proj[:,None]/(eig[:,None]+eig[-1]*np.array(selected)))
    coeff = np.zeros((len(selected),*model.coeff.shape))
    intercept = np.full(len(selected),y.mean()/scale)
    for element, cols, a, norm, mean in weighted_blocks(h,j,z,force_factor):
        w = (a.T @ alpha)/norm[:,None]
        coeff[:,element,cols] = w.T
        intercept -= mean @ w
    del h,j
    print(f'Fitted all {count} coefficients plus intercept in {monotonic()-started:.1f} s. Direct replay: {selected}',flush=True)
    ref_coeff = model.coeff.detach().clone().numpy()
    ref_bias = model.intercept.item()
    heads, offsets = [ref_coeff,*coeff], [ref_bias,*intercept]
    result = dict(checkpoint_sha256=checkpoint_hash, source_sha256=source_sha, split_sha256=split_sha,
                  train_rows=ids.tolist(), frames=len(ids), test_frames=0, validation_frames=0,
                  channels=channels, coefficients=count, intercept=True, replay_device=replay_device,
                  threads=threads, force_weight=cfg['force_weight'], estimated_grid=out,
                  epoch=state.get('epoch'), updates=state.get('metrics',{}).get('updates',state.get('updates')),
                  estimated_grid_description='Dual FP64 ridge residuals on the same 32 training frames. Direct replay decides the attainable errors.',
                  selected_by='minimum force MAE among replayed heads on those same 32 frames per precision',
                  spectrum=dict(largest=float(eig[-1]),resolved_above_1e14_inverse=int((eig>eig[-1]*1e-14).sum())),
                  replay={})
    for label, dtype in [('fp64',torch.float64),('fp32',torch.float32)]:
        batch_size = cfg['batch_size'] if label=='fp32' else 1
        e,d = direct(model,z,xyz,heads,offsets,scale,dtype,replay_device,batch_size)
        metrics = [scores(ei,di,y,f) for ei,di in zip(e,d)]
        k = min(range(1,len(metrics)),key=lambda ix: metrics[ix]['force_mae_eV_A'])
        result['replay'][label] = dict(batch_size=batch_size,original=metrics[0], grid=dict(zip(map(str,selected),metrics[1:])),
                                      best=metrics[k], best_relative_ridge=selected[k-1])
        print(label,result['replay'][label],flush=True)
    for label, dtype, filename in (('fp32',torch.float32,'readout.pt'),('fp64',torch.float64,'readout_fp64.pt')):
        best_r = result['replay'][label]['best_relative_ridge']
        best_id = selected.index(best_r)
        weights = {key: (v.to(dtype) if v.is_floating_point() else v) for key,v in state['weights'].items()}
        weights['coeff'] = torch.as_tensor(coeff[best_id],dtype=dtype)
        weights['intercept'] = torch.tensor(intercept[best_id],dtype=dtype)
        atomic_torch(folder/filename,dict(config=cfg,weights=weights,source_checkpoint_sha256=checkpoint_hash,
                                         dtype=label,ridge=best_r,train_rows=ids.tolist(),train=result['replay'][label]['best']))
    result['elapsed_seconds'] = monotonic()-started
    atomic_json(final,result)
    print(final,flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('checkpoint', type=Path)
    parser.add_argument('outdir', type=Path)
    parser.add_argument('--threads', type=int, default=6)
    parser.add_argument('--replay-device', default='cpu')
    args = parser.parse_args()
    if args.threads < 1:
        parser.error('Positive thread count required')
    args.outdir.mkdir(parents=True,exist_ok=True)
    torch.set_num_threads(args.threads)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    with (args.outdir/'fit.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX | fcntl.LOCK_NB)
        run(args.checkpoint,args.outdir,args.threads,args.replay_device)
