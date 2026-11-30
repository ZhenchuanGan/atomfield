"""Test species-dependent linear atom energies on the frozen seed-45 bond graph."""
import hashlib
import json
from pathlib import Path

import numpy as np
import torch

from atom_field import AtomFieldPotential
from audit_torsion_projection import center_values
from fit_torsion_quadratic import SOURCES
from refit_bond_readout import design
from torsion_train import Scan, score


def element_features(model, scan, widths, hydrogen):
    energy_blocks, force_blocks = [], []
    for positions in scan.pos.split(4):
        pos = positions.detach().requires_grad_()
        atom = center_values(model, scan, pos, widths)
        terms = torch.cat((atom.sum(1), atom[:, hydrogen].sum(1)), dim=-1)
        cols = [-torch.autograd.grad(terms[:, c].sum(), pos, retain_graph=c+1 < terms.shape[1])[0]
                for c in range(terms.shape[1])]
        energy_blocks.append(terms.detach().numpy())
        force_blocks.append(torch.stack(cols, dim=-1).numpy())
    energy, force = np.concatenate(energy_blocks), np.concatenate(force_blocks)
    torque = np.einsum("naic,nai->nc", force, scan.tangent.numpy())
    return energy - energy[scan.anchor], force, torque


def direct_readout(model, scan, widths, hydrogen, coeff):
    # Apply the two sets of weights to individual atoms before differentiating total energy.
    weights = torch.as_tensor(coeff[:4]).repeat(len(scan.z), 1)
    if len(coeff) == 8:
        weights[hydrogen] += torch.as_tensor(coeff[4:])
    energies, forces = [], []
    for positions in scan.pos.split(4):
        pos = positions.detach().requires_grad_()
        atom = center_values(model, scan, pos, widths)
        energy = ((atom * weights).sum(-1) + model.element_bias(scan.z).squeeze(-1)).sum(1)
        force = -torch.autograd.grad(energy.sum(), pos)[0]
        energies.append(energy.detach().numpy())
        forces.append(force.numpy())
    energy, force = np.concatenate(energies), np.concatenate(forces)
    return energy-energy[scan.anchor], force, (force * scan.tangent.numpy()).sum((1, 2))


def support(matrix, target, observable, budget, reference):
    left, singular, right = np.linalg.svd(matrix, full_matrices=False)
    keep = singular > max(matrix.shape) * np.finfo(float).eps * singular[0]
    null_loading = float(np.linalg.norm(right[~keep] @ observable))
    if null_loading > 1e-11 * np.linalg.norm(observable):
        raise ArithmeticError("Torque varies in the null space of the training design.")
    lift = right[keep].T / singular[keep]
    fit = lift @ (left[:, keep].T @ target)
    optimum = np.linalg.norm(matrix @ fit - target)**2
    direction = observable @ lift
    size = np.linalg.norm(direction)
    center = float(observable @ fit)
    radius = float(np.sqrt(budget - optimum) * size)
    step = lift @ (np.sqrt(budget - optimum) * direction / size)
    # Nearest point on the target-torque hyperplane in whitened training coordinates.
    reference_fit = fit + lift @ (direction * ((reference-center) / size**2))
    metadata = dict(rank=int(keep.sum()), singular_values=singular.tolist(),
                    null_torque_loading=null_loading, train_minimum_loss=optimum,
                    lower=center-radius, upper=center+radius,
                    minimum_loss_to_reach_reference=float(optimum + ((reference-center) / size)**2),
                    minimum_loss_to_reach_zero=float(optimum + (center / size)**2))
    return metadata, fit, (fit-step, fit+step), reference_fit


def analyze(scan, directory, previous):
    selected = json.loads((directory/'selection.json').read_text())['45']
    path = Path(selected['path'])
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    if digest != selected['sha256'] or digest != previous['checkpoint_sha256']:
        raise ValueError(f"Checkpoint digest mismatch: {path}")
    ck = torch.load(path, weights_only=True, map_location='cpu')
    if ck['seed'] != 45 or ck['epoch'] != selected['best_epoch']:
        raise ValueError(f"Wrong checkpoint: {path}")
    model = AtomFieldPotential(len(scan.species)).double().eval().requires_grad_(False)
    model.load_state_dict(ck['state_dict'])
    widths = ck.get('model_settings', {}).get('input_widths_A')
    hydrogen = scan.z == scan.species.index(1)
    basis = element_features(model, scan, widths, hydrogen)
    matrix, target = design(scan, basis)
    original = model.readout.weight.numpy().ravel()
    budget = np.linalg.norm(matrix[:, :4] @ original - target)**2
    old_bounds = previous['frozen_readout_bounds_at_original_train_objective']
    np.testing.assert_allclose(budget, old_bounds['train_objective_limit'], rtol=1e-11)
    i136 = scan.degrees.tolist().index(136)
    ref = scan.torque[i136].item()
    group = dict(path=str(path), sha256=digest, epoch=ck['epoch'], train_loss_limit=budget,
                 H_max_abs_anchored_feature=float(np.abs(basis[0][:, 4:]).max()),
                 H_max_abs_torque_column=float(np.abs(basis[2][:, 4:]).max()),
                 H_force_columns_singular_values=np.linalg.svd(
                     basis[1][scan.indices('train'), ..., 4:].reshape(-1,4), compute_uv=False).tolist(),
                 heads={})

    def replay(coeff):
        values = direct_readout(model, scan, widths, hydrogen, coeff)
        errors = [float(np.max(np.abs(v - col[..., :len(coeff)] @ coeff))) for v,col in zip(values, basis)]
        if max(errors) > 1e-8:
            raise ArithmeticError(f"Direct atomwise replay discrepancy: {errors}")
        subsets = {}
        for split in ('train', 'test'):
            ix = scan.indices(split)
            subsets[split] = score(scan, ix, tuple(v[ix] for v in values))
        ix = scan.indices('train')
        loss_terms = [(((v[ix]-label[ix].numpy())/scale)**2).mean() for v,label,scale in
                      zip(values, (scan.energy,scan.force,scan.torque), (scan.E_scale,scan.F_scale,scan.T_scale))]
        train_loss = float(sum(loss_terms))
        np.testing.assert_allclose(train_loss, np.linalg.norm(matrix[:,:len(coeff)]@coeff-target)**2,
                                   atol=1e-9, rtol=1e-8)
        tangent = scan.tangent[ix].numpy().reshape(len(ix),-1)
        unit = tangent / np.linalg.norm(tangent, axis=1, keepdims=True)
        err = (values[1][ix] - scan.force[ix].numpy()).reshape(len(ix),-1)
        perp = err - (err*unit).sum(1, keepdims=True)*unit
        return dict(weights=coeff.tolist(), replay_max_abs_E_F_T=errors,
                    train_normalized_MSE_E_F_T=loss_terms, train_loss=train_loss,
                    train_perpendicular_force_component_RMS=float(np.sqrt(np.mean(perp**2))),
                    tau136=values[2][i136], scan_min_deg=float(scan.degrees[values[0].argmin()]),
                    delta180_128_meV=float(1000*(values[0][-1]-values[0][scan.degrees.tolist().index(128)])),
                    **subsets)

    for head, k in (('tied',4), ('element',8)):
        a = basis[2][i136,:k]
        info, fit, ends, reference_fit = support(matrix[:,:k], target, a, budget, ref)
        group['heads'][head] = info
        for label, coeff in zip(('lower','upper'), ends):
            point = replay(coeff)
            np.testing.assert_allclose([point['tau136'],point['train_loss']], [info[label],budget],
                                       atol=1e-9, rtol=1e-8)
            info[label+'_point'] = point
        if k == 4:
            for new, old in (('lower','min'), ('upper','max')):
                np.testing.assert_allclose(info[new], old_bounds['torque136_eV_rad'][old]['analytic'],
                                           atol=1e-10, rtol=0)
        info['minimum_absolute_error'] = max(info['lower']-ref, ref-info['upper'], 0.)
        info['covers_reference'] = bool(info['lower'] <= ref <= info['upper'])
        if k == 8 and info['covers_reference']:
            info['train_only_fit'] = replay(fit)
            point = replay(reference_fit)
            np.testing.assert_allclose([point['tau136'], point['train_loss']],
                                       [ref, info['minimum_loss_to_reach_reference']], atol=1e-9, rtol=1e-8)
            info['reference_constrained_diagnostic'] = point
    return group


if __name__ == '__main__':
    torch.set_num_threads(1)
    scan = Scan(Path('data/torsion_scan.npz'), 'cpu', bond_only=True)
    prev = json.loads(Path('results/torsion_projection/replay.json').read_text())['models']
    result = dict(data_sha256=scan.fingerprint, train_angles=scan.degrees[scan.indices('train')].tolist(),
                  reference_tau136=scan.torque[scan.degrees.tolist().index(136)].item(),
                  feature_order='sum over all atoms (4 channels), sum over H atoms (4 channels)',
                  fit_protocol='SVD on 43 original rigid-scan training angles, anchored energy, all 12 '
                               'Cartesian force components, projected torque; original training scales. '
                               'Use minimum-norm solutions on the identifiable subspace. Only the '
                               'reference-constrained diagnostic imposes the held-out torque label.',
                  models={name:analyze(scan,directory,prev[name]) for name,directory in SOURCES.items()})
    out = Path('results/torsion_element_readout')
    out.mkdir(exist_ok=True)
    (out/'metrics.json').write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')
    for name, model in result['models'].items():
        for key, head in model['heads'].items():
            print(name, key, head['rank'], head['lower'], head['upper'], head['covers_reference'])
