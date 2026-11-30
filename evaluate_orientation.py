"""Measure energy sensitivity to first-layer field orientation in frozen AtomField checkpoints."""
import argparse
import csv
import hashlib
import json
from pathlib import Path

import numpy as np
import torch

from atom_field import GaussianField
from evaluate_frozen_switch import DATA, ROOT, load_run
from evaluate_holdout import formula_and_size, take_records
from orientation_energy import FrozenOrientation


BANK_SEEDS = (61031, 192071)
DRAWS = 64
MODEL_SEEDS = (43, 44, 45)


def rotations(mol_id, n_atoms, bank_seed, device):
    """A unit isotropic Gaussian quaternion is uniform on S³; its rotation is Haar on SO(3)."""
    rng = np.random.default_rng(np.random.SeedSequence([bank_seed, mol_id]))
    unit = rng.normal(size=(DRAWS, n_atoms, 4))
    w, x, y, z = (unit / np.linalg.norm(unit, axis=-1, keepdims=True)).transpose(2, 0, 1)
    entries = [1-2*(y*y+z*z), 2*(x*y-w*z), 2*(x*z+w*y),
               2*(x*y+w*z), 1-2*(x*x+z*z), 2*(y*z-w*x),
               2*(x*z-w*y), 2*(y*z+w*x), 1-2*(x*x+y*y)]
    return torch.from_numpy(np.stack(entries, axis=-1).reshape(DRAWS, n_atoms, 3, 3)).to(device)


def field_invariance(fields, q):
    # Pair directions on each shell: h_rot(Qx) must reproduce h(x) in all channels.
    directions = q.new_tensor([[1.,0.,0.],[0.,1.,0.],[0.,0.,1.],[-1.,2.,3.],[3.,1.,-2.]])
    rays = directions / directions.norm(dim=-1, keepdim=True)
    points = (rays[None] * q.new_tensor([.3,.9,1.7])[:,None,None]).reshape(-1,3)
    origin = q.new_zeros(3)
    center, shells, radii = [], [], []
    for field, qi in zip(fields, q):
        moved = GaussianField(field.centers @ qi.T, field.variances, field.amplitudes)
        center.append((moved.evaluate(origin)-field.evaluate(origin)).abs().max())
        shells.append((moved.evaluate(points @ qi.T)-field.evaluate(points)).abs().max())
        radii.append((moved.centers.norm(dim=-1)-field.centers.norm(dim=-1)).abs().max())
    return [float(torch.stack(x).max()) for x in (center,shells,radii)]


def write_csv(path, rows):
    tmp = path.with_suffix(".tmp")
    with tmp.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)
    tmp.replace(path)


@torch.inference_mode()
def main(device):
    torch.set_num_threads(1)
    with np.load(DATA) as data:
        rec = take_records(data, data["val_idx"])
    selection = json.loads((ROOT/"selection.json").read_text())
    rows, checks = [], []
    for seed in MODEL_SEEDS:
        net, saved_full, species, ref = load_run(f"full_seed{seed}", selection, rec)
        net.to(device=device, dtype=torch.float64).requires_grad_(False).eval()
        assert net.field.interlayer == 'full'
        for i, mol_id in enumerate(rec["qm9_id"]):
            mol_id = int(mol_id)
            valid = rec["z"][i] > 0
            z = torch.tensor(np.searchsorted(species, rec["z"][i][valid]), device=device)
            pos = torch.tensor(rec["pos"][i][valid], dtype=torch.float64, device=device)
            formula, n = formula_and_size(rec["z"][i])
            engine = FrozenOrientation(net, z, pos)
            eye = torch.eye(3, dtype=pos.dtype, device=device)
            identity = eye.expand(1,n,3,3)
            baseline = float(net(z,pos).squeeze())
            identity_err = abs(float(engine.energy(identity)[0]) - baseline)
            full = baseline + ref[i]
            rigid_err = orth_err = det_err = frame_err = rigid_public_err = 0.
            center_err = shell_err = radius_err = 0.
            for bank, random_seed in enumerate(BANK_SEEDS, start=1):
                q = rotations(mol_id,n,random_seed,device)
                common = q[:,0]
                common_q = common[:,None].expand_as(q)
                orth_err = max(orth_err, float((q.transpose(-1,-2) @ q - eye).abs().max()))
                det_err = max(det_err,float((torch.linalg.det(q)-1).abs().max()))
                energies = engine.energy(q)
                energies_common = engine.energy(common_q)
                rigid_err = max(rigid_err,float((engine.energy(common_q,geometry_rotation=common)-baseline).abs().max()))
                # Rebuild a molecule in another arbitrary frame (active rotations on column vectors).
                # G Q_i G^T then acts on local fields already transformed by G.
                g = common[-1]
                newpos = pos @ g.T
                frame = FrozenOrientation(net,z,newpos)
                frame_err = max(frame_err, abs(float(frame.energy(g @ q[:1] @ g.T)[0] - energies[0])))
                rigid_public_err = max(rigid_public_err, abs(float(net(z,newpos).squeeze())-baseline))
                c,s,r = field_invariance(engine.fields,q[0])
                center_err, shell_err, radius_err = max(center_err,c), max(shell_err,s), max(radius_err,r)
                for draw, (v,v_common) in enumerate(zip(energies.tolist(),energies_common.tolist()),start=1):
                    rows.append(dict(seed=seed,qm9_id=mol_id,bank=bank,draw=draw,full_eV=full,
                                     rotated_eV=ref[i]+v,delta_eV=v-baseline,
                                     common_rotated_eV=ref[i]+v_common,common_delta_eV=v_common-baseline))
            if max(identity_err,rigid_err,frame_err,rigid_public_err,center_err,shell_err,radius_err)>1e-9:
                raise AssertionError(f"field/rotation control failed: model {seed}, molecule {mol_id}")
            if max(det_err,orth_err)>1e-13 or abs(saved_full[i]-full)>1e-5:
                raise AssertionError(f"rotation or checkpoint replay failed: {seed}, {mol_id}")
            checks.append(dict(seed=seed,qm9_id=mol_id,formula=formula,n_atoms=n,target_eV=rec['energy'][i],
                               full_eV=full,saved_full_eV=saved_full[i],identity_err_eV=identity_err,
                               global_rigid_err_eV=rigid_err,global_public_err_eV=rigid_public_err,
                               frame_covariance_err_eV=frame_err,center_value_error=center_err,
                               shell_value_error=shell_err,center_radius_error_A=radius_err,
                               rotations_det_error=det_err,rotations_orth_error=orth_err))
        print(f"Completed full_seed{seed}",flush=True)
    out = Path("results/orientation")
    out.mkdir(exist_ok=True, parents=True)
    write_csv(out/"draws.csv",rows)
    write_csv(out/"molecules.csv",checks)
    (out/"manifest.json").write_text(json.dumps(dict(
        data_path=str(DATA),data_sha256=hashlib.sha256(DATA.read_bytes()).hexdigest(),
        checkpoints={f"full_seed{s}":selection[f"full_seed{s}"] for s in MODEL_SEEDS},
        split="validation",qm9_ids=rec['qm9_id'].tolist(),rng_seeds=BANK_SEEDS,
        rng="NumPy default_rng(SeedSequence([bank_seed,qm9_id])); normalized Gaussian unit quaternions (w,x,y,z)",
        draws_per_bank=DRAWS,dtype="float64",torch_version=str(torch.__version__),
        device=device,hardware=torch.cuda.get_device_name(device) if device.startswith("cuda") else "CPU",
        delta_definition="rotated minus full molecular energy (eV); constant elemental reference cancels",
        source_precision="Trained FP32 state_dict lifted to FP64 with original QM9 coordinates.",
        common_condition="Atom zero's Q in each draw is applied to every local field, fixed coordinates.",
        controls="Identity vs public model; all common-Q with geometry co-rotated; public model on co-rotated positions and conjugated random intervention in each bank; one draw/bank checks radial, center and shell values."
    ),indent=2)+"\n")


if __name__ == "__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device",default="cuda:0" if torch.cuda.is_available() else "cpu")
    main(parser.parse_args().device)
