"""Reference energies and forces for rigid C–C torsion and stretch in ethane."""
from concurrent.futures import ProcessPoolExecutor
import hashlib
import json
from pathlib import Path

import numpy as np
from pyscf import dft, gto, lib

from make_torsion_scan import BASIS, BOHR_TO_ANGSTROM, CONV_TOL, EH_TO_EV, GRID_LEVEL, XC


OUT = Path(__file__).resolve().parent/"results/ethane_torsion"
LENGTHS = (1.505,1.515,1.53,1.545,1.555)
ELEMENTS = ("C","H","H","H","C","H","H","H")


def geometry(angle, length):
    azimuth = np.deg2rad([0.,120.,240.])
    cos, sin = np.cos(azimuth),np.sin(azimuth)
    vectors = 1.09 * np.column_stack((np.full(3,-1/3),np.sqrt(8/9)*cos,np.sqrt(8/9)*sin))
    left = np.vstack((np.zeros(3),vectors))
    right = left.copy()
    right[:,0] = length-right[:,0]
    theta = np.deg2rad(angle)
    right[:,1:] = right[:,1:]@np.array([[np.cos(theta),np.sin(theta)],[-np.sin(theta),np.cos(theta)]])
    tangent = np.zeros((8,3))
    tangent[4:,1] = -right[:,2]
    tangent[4:,2] = right[:,1]
    return np.vstack((left,right)),tangent


def calculate(job):
    angle,length = job
    pos,tangent = geometry(angle,length)
    energy,force = energy_force(pos)
    return pos,tangent,energy,force


def energy_force(pos):
    lib.num_threads(1)
    mol = gto.M(atom=list(zip(ELEMENTS,pos)),unit="Angstrom",basis=BASIS,charge=0,spin=0,verbose=0)
    ks = dft.RKS(mol)
    ks.xc,ks.grids.level,ks.conv_tol = XC,GRID_LEVEL,CONV_TOL
    ks.conv_tol_grad,ks.max_cycle,ks.chkfile = 1.e-7,100,None
    energy = ks.kernel()
    if not ks.converged:
        raise RuntimeError("Ethane SCF did not converge")
    force = -ks.nuc_grad_method().run(grid_response=True).de*(EH_TO_EV/BOHR_TO_ANGSTROM)
    return energy*EH_TO_EV,force


def main():
    r,phi = np.meshgrid(LENGTHS,np.arange(0.,120.1,4.),indexing="ij")
    with ProcessPoolExecutor(max_workers=8) as pool:
        rows = list(pool.map(calculate,zip(phi.ravel(),r.ravel())))
    pos,tangent,energy,force = map(np.stack,zip(*rows))
    curves = energy.reshape(r.shape)
    torque = (force*tangent).sum((1,2)).reshape(r.shape)
    fd = -(curves[:,0:-4]-8*curves[:,1:-3]+8*curves[:,3:-1]-curves[:,4:])/(12*np.deg2rad(4.))
    err = float(np.max(np.abs(fd-torque[:,2:-2])))
    assert np.isfinite(force).all() and np.isfinite(energy).all() and err<2.e-4
    np.testing.assert_allclose(curves[:,0],curves[:,-1],atol=1.e-5,rtol=0)
    OUT.mkdir(parents=True,exist_ok=True)
    path = OUT/"surface.npz"
    np.savez_compressed(path,length_A=r.ravel(),angle_deg=phi.ravel(),pos=pos,tangent=tangent,energy=energy,
                        force=force,z=[6,1,1,1,6,1,1,1])
    path.with_suffix(".json").write_text(json.dumps(dict(method="PySCF RKS PBE0/6-31G*, same grid as H2O2 study",
        n_geometries=len(rows),geometry="Rigid tetrahedral methane-like groups; C-H=1.09 Å; C-C on x axis; 0° eclipsed",
        lengths_A=LENGTHS, angle_step_deg=4, max_torque_fd_error_eV_rad=err,
        data_sha256=hashlib.sha256(path.read_bytes()).hexdigest()),indent=2)+"\n")
    print(f"Wrote {len(rows)} structures, maximum torque check error {err:.3g}",flush=True)


if __name__ == "__main__":
    main()
