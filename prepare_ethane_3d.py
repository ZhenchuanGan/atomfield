"""Reference energies and forces on mixed three-dimensional perturbations."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import hashlib
import json
from pathlib import Path

import numpy as np

from prepare_ethane_torsion import energy_force, geometry


OUT = Path(__file__).resolve().parent/"results/ethane_3d"
BLOCKS = {"train": (0,12,24,36,48,60), "val": (8,32), "test": (16,28,44,56)}
AMPLITUDES = (.015,.035,.060)
REPEATS = 4


def orthogonal_perturbation(pos, rng, amplitude):
    centered = pos-pos.mean(0)
    motion = np.stack([np.tile(v,(len(pos),1)).ravel() for v in np.eye(3)]
                      +[np.cross(v,centered).ravel() for v in np.eye(3)],axis=1)
    q,_ = np.linalg.qr(motion)
    delta = rng.normal(size=pos.size)
    delta -= q@(q.T@delta)
    delta *= amplitude*np.sqrt(len(pos))/np.linalg.norm(delta)
    assert np.linalg.norm(q.T@delta)<1.e-12
    return delta.reshape(pos.shape)


def main(molecule):
    if molecule == "h2o2":
        from make_torsion_scan import energy_force as reference, geometry as make_geometry
        out = OUT.parent/"h2o2_3d"
        base_length = 1.475
        blocks = {k:tuple(3*a for a in v) for k,v in BLOCKS.items()}
        numbers = [1,8,8,1]
    else:
        reference,make_geometry = energy_force,geometry
        out,base_length,blocks = OUT,1.53,BLOCKS
        numbers = [6,1,1,1,6,1,1,1]
    rng = np.random.default_rng(21617)
    positions, roles, angles, amplitudes = [],[],[],[]
    for role,group in blocks.items():
        for angle in group:
            pos,_ = make_geometry(angle,base_length)
            for amplitude in AMPLITUDES:
                for _ in range(REPEATS):
                    positions.append(pos+orthogonal_perturbation(pos,rng,amplitude))
                    roles.append(role)
                    angles.append(angle)
                    amplitudes.append(amplitude)
    positions = np.stack(positions)
    distances = np.linalg.norm(positions[:,:,None]-positions[:,None],axis=-1)
    if molecule=="ethane":
        actual = (distances<1.65)&(distances>0.)
        expected = np.zeros((8,8),dtype=bool)
        a,b = [0,0,0,0,4,4,4],[1,2,3,4,5,6,7]
        expected[a,b] = expected[b,a] = True
        if not (actual==expected).all():
            raise ValueError("Sample left the 1.65 Å projection-support topology")
    elif not (distances<3.).all():
        raise ValueError("H2O2 radius projection supports changed across samples")
    with ProcessPoolExecutor(max_workers=8) as pool:
        ee, ff = map(np.stack,zip(*pool.map(reference,positions)))
    assert np.isfinite(ee).all() and np.isfinite(ff).all()
    out.mkdir(parents=True,exist_ok=True)
    path = out/"geometries.npz"
    np.savez_compressed(path,pos=positions,energy=ee,force=ff,split=roles,z=numbers,
                        base_angle_deg=angles,amplitude_A=amplitudes)
    manifest = dict(data_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
                    data_method="RKS PBE0/6-31G*, same grid and analytic derivatives as rigid scan",
                    base_central_bond_A=base_length, angles_by_split_deg=blocks, perturbation_atom_rms_A=AMPLITUDES,
                    repeats=REPEATS, seed=21617, sizes={s:roles.count(s) for s in blocks},
                    perturbation="Cartesian Gaussian draw with infinitesimal rigid motions projected out")
    (out/"data.json").write_text(json.dumps(manifest,indent=2)+"\n")
    print(manifest,flush=True)


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--molecule",choices=("ethane","h2o2"),default="ethane")
    main(parser.parse_args().molecule)
