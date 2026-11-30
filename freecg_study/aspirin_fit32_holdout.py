"""Score locked small32 C512 readouts on new frames in the original training pool."""
import argparse
import fcntl
import json
from pathlib import Path

import numpy as np
import torch

from prepare_large_benchmark import EV_PER_KCAL_MOL
from .aspirin_fit32_readout import direct, scores, training_features
from .aspirin_fit32_svd import DEFAULT_CUTS, fit_training_heads
from .aspirin_scaled_readout import load_snapshot
from .train import Data, atomic_json


def run(folder):
    output = folder / 'locked_holdout32'
    old = json.loads((folder / 'readout_svd/result.json').read_text())
    original, sha = load_snapshot(folder / 'best.pt')
    witness, witness_sha = load_snapshot(folder / 'readout_svd/witness_fp64.pt')
    strong = 1e-12
    moderate = 1e-8
    if witness['cutoff'] != strong or sha != witness['checkpoint_sha256'] or sha != old['checkpoint_sha256']:
        raise ValueError('The archived witnesses differ from the prespecified checkpoints')
    cfg, source, split, ids, xyz, y, f, z, model, h, j = training_features(original)
    heads, offsets, _, _, _ = fit_training_heads(cfg, y, f, z, model, h, j, DEFAULT_CUTS)
    del h, j
    # Score the archived strong checkpoint itself; the moderate weights must be reconstructed.
    k = DEFAULT_CUTS.index(strong)
    heads[k] = witness['weights']['coeff'].numpy()
    offsets[k] = float(witness['weights']['intercept'])
    indices = [DEFAULT_CUTS.index(moderate), k]
    scale = cfg['energy_scale_eV']
    te, tf = direct(model, z, xyz, [heads[i] for i in indices], [offsets[i] for i in indices],
                    scale, torch.float64, 'cpu', 1)
    train = {}
    for i, e, force in zip(indices, te, tf):
        key = str(DEFAULT_CUTS[i])
        train[key] = scores(e, force, y, f)
        for metric, actual in train[key].items():
            np.testing.assert_allclose(actual, old['replay']['fp64']['grid'][key][metric], rtol=1e-4, atol=2e-8)
    print('Verified the two training scores:', train, flush=True)

    data = Data('rMD17', 'aspirin')
    order = np.random.default_rng(3451).permutation(data.train)
    heldout = order[48:80]
    np.testing.assert_array_equal(ids, order[:32])
    np.testing.assert_array_equal(witness['train_rows'], ids)
    if set(heldout) & (set(order[:48]) | set(data.val) | set(data.test)) or len(set(heldout)) != 32:
        raise ValueError('Unexpected overlap in holdout indices')
    # Use the original energy reference. No heldout offset or force calibration is fitted.
    e_true = (data.y[heldout] + data.center - cfg['energy_center_kcal_mol']) * EV_PER_KCAL_MOL
    f_true = data.force[heldout].astype(np.float64).reshape(len(heldout), -1) * EV_PER_KCAL_MOL
    labels = [str(c) for c in DEFAULT_CUTS] + ['original_joint_head']
    heads.append(original['weights']['coeff'].double().numpy())
    offsets.append(float(original['weights']['intercept']))
    energies, forces = direct(model, z, data.pos[heldout], heads, offsets, scale, torch.float64, 'cpu', 1)
    by_cutoff = {}
    frame_errors = {}
    for label, e, force in zip(labels, energies, forces):
        by_cutoff[label] = scores(e, force, e_true, f_true)
        frame_errors[label] = dict(energy_abs_error_eV=np.abs(e - e_true).tolist(),
                                   force_mae_eV_A=np.abs(force - f_true).mean(1).tolist())
    force_change = np.array(frame_errors[str(strong)]['force_mae_eV_A']) - frame_errors[str(moderate)]['force_mae_eV_A']
    result = dict(checkpoint_sha256=sha, witness_sha256=witness_sha, source_sha256=source, split_sha256=split,
                  training_rows=ids.tolist(), excluded_previous_pilot_rows=order[32:48].tolist(),
                  holdout_rows=heldout.tolist(), original_validation_and_test_frames_scored=0,
                  protocol='Seed 3451 permutation of the original 950 training rows; score offsets 48 through 79 only. No fitting or selection on these rows.',
                  precision='CPU FP64, batch 1, forces from autograd on the original C512 atomic readout',
                  primary_comparison=[str(moderate), str(strong)], verified_training=train, holdout=by_cutoff,
                  original_training_grid=old['replay']['fp64']['grid'],
                  frame_errors=frame_errors,
                  strong_minus_moderate_force=dict(mean_eV_A=float(force_change.mean()),
                                                   strong_lower_frames=int((force_change < 0).sum()),
                                                   strong_higher_frames=int((force_change > 0).sum())))
    atomic_json(output / 'svd.json', result)
    print('Holdout metrics', by_cutoff, flush=True)
    print(output / 'svd.json', flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('fit32_folder', type=Path)
    args = parser.parse_args()
    dst = args.fit32_folder / 'locked_holdout32'
    dst.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(8)
    with (dst / 'svd.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        run(args.fit32_folder)
