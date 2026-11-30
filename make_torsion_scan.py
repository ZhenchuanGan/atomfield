"""Unrelaxed gas-phase H-O-O-H torsion scan; PySCF reference energies and forces.

Install pyscf==2.10.0, then run:
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python make_torsion_scan.py --workers 6

The first three sites are stationary. The last H rotates around the O–O x axis.
Absolute total energies include electronic and nuclear-repulsion contributions.
"""
import argparse
from concurrent.futures import ProcessPoolExecutor
import hashlib
import json
from pathlib import Path

import numpy as np
from pyscf import dft, gto, lib
import pyscf
from scipy.constants import physical_constants

R_OO, R_OH, ANGLE_HOO = 1.475, 0.950, 94.8
EH_TO_EV = physical_constants["Hartree energy in eV"][0]
BOHR_TO_ANGSTROM = lib.parameters.BOHR
ELEMENTS = ("H", "O", "O", "H")
BASIS = "6-31g*"
XC = "pbe0"
GRID_LEVEL = 3
CONV_TOL = 1.0e-11


def geometry(phi_deg, oo_length=R_OO):
    """Return Cartesian positions in Å and analytic path tangent in Å/rad."""
    th, phi = np.deg2rad([ANGLE_HOO, phi_deg])
    side, height = R_OH * np.cos(th), R_OH * np.sin(th)
    positions = np.array([[side, height, 0.0], [0., 0., 0.], [oo_length, 0., 0.],
                          [oo_length-side, height*np.cos(phi), height*np.sin(phi)]])
    tangent = np.zeros_like(positions)
    tangent[-1, 1:] = [-height*np.sin(phi), height*np.cos(phi)]
    return positions, tangent


def calculate(phi_deg, oo_length=R_OO):
    pos, tangent = geometry(phi_deg, oo_length)
    energy, force = energy_force(pos)
    return pos,tangent,energy,force


def energy_force(pos):
    """PBE0 reference energy and analytic Cartesian forces for the fixed H,O,O,H order."""
    lib.num_threads(1)
    mol = gto.M(atom=list(zip(ELEMENTS, pos)), unit="Angstrom", basis=BASIS,
                charge=0, spin=0, verbose=0)
    ks = dft.RKS(mol)
    ks.xc = XC
    ks.grids.level = GRID_LEVEL
    ks.conv_tol = CONV_TOL
    ks.conv_tol_grad = 1e-7
    ks.max_cycle = 100
    ks.chkfile = None
    energy = ks.kernel()
    if not ks.converged:
        raise RuntimeError("H2O2 SCF did not converge")
    gradient = ks.nuc_grad_method().run(grid_response=True).de
    return energy*EH_TO_EV, -gradient*(EH_TO_EV/BOHR_TO_ANGSTROM)


def main(workers, output):
    angles = np.arange(0., 180.1, 2.)
    with ProcessPoolExecutor(max_workers=workers) as pool:
        rows = list(pool.map(calculate, angles))
    pos, tangent, energy, force = (np.stack(x) for x in zip(*rows))
    # Fourth-order central differences on the interior of a uniform 2-degree grid.
    h = np.deg2rad(angles[1]-angles[0])
    fd = -(-energy[4:] + 8*energy[3:-1] - 8*energy[1:-3] + energy[:-4])/(12*h)
    torque = np.einsum("nij,nij->n", force, tangent)
    err = fd-torque[2:-2]
    if not np.isfinite(force).all() or np.max(abs(err)) > 2e-4:
        raise RuntimeError(f"projection check failed: {np.max(abs(err)):.6g} eV/rad")
    output.parent.mkdir(exist_ok=True, parents=True)
    temp = output.with_suffix(".tmp.npz")
    np.savez_compressed(temp, pos=pos, tangent=tangent, energy=energy, force=force,
                        z=np.array([1,8,8,1]), angle_deg=angles, torque=torque)
    temp.replace(output)
    metadata = {
        "system": "neutral singlet gas-phase H2O2, unrelaxed rigid torsion scan",
        "geometry_source": "https://cccbdb.nist.gov/exp2x.asp?casno=7722841",
        "geometry": {"OO_A":R_OO, "OH_A":R_OH, "HOO_deg":ANGLE_HOO,
                     "atoms":ELEMENTS,"phi_zero":"cis","phi_180":"trans"},
        "program":"PySCF","version":pyscf.__version__,"method":"RKS PBE0",
        "basis":BASIS,"grid_level":GRID_LEVEL,"xc_grid_gradient_response":True,
        "scf_energy_tolerance_Ha":CONV_TOL,"scf_gradient_tolerance":1e-7,
        "all_converged":True,"n_structures":len(angles), "dihedral_step_deg":2,
        "energy":"eV; absolute electronic + nuclear repulsion",
        "force":"eV/Å; analytic negative gradient of total energy, all 4 atoms",
        "tangent":"Å/rad; d(position)/d(phi), only fourth H moves",
        "torque":"eV/rad; sum_i F_i dot d(r_i)/d(phi) = -dE/dphi",
        "Hartree_to_eV":EH_TO_EV,"Bohr_to_Angstrom":BOHR_TO_ANGSTROM,
        "interior_stencil":"5-point central, omits first/last 2 frames",
        "torque_fd_max_error_eV_per_rad":float(abs(err).max()),
        "torque_fd_rms_error_eV_per_rad":float(np.sqrt(np.mean(err**2))),
        "maximum_net_force_eV_per_A":float(np.max(np.linalg.norm(force.sum(axis=1),axis=1))),
        "sha256":hashlib.sha256(output.read_bytes()).hexdigest(),
    }
    output.with_suffix(".json").write_text(json.dumps(metadata,indent=2,ensure_ascii=False)+"\n")
    print(json.dumps(metadata,indent=2,ensure_ascii=False),flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers",type=int,default=4)
    parser.add_argument("--output",type=Path,default=Path("data/torsion_scan.npz"))
    args=parser.parse_args()
    main(args.workers,args.output)
