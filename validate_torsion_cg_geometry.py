"""Probe torsion sensitivity of untrained NequIP models on the fixed three-bond graph."""
import json

import torch
from nequip.data import AtomicDataDict as Keys

from benchmark_full_torsion_cg import BASE, DATA, write_json
from nequip_baseline import NequIPEnergy
from torsion_train import Scan


def probe(scan, depth, lmax):
    torch.manual_seed(45)
    model = NequIPEnergy(2, 1.5, 3.0, num_layers=depth, l_max=lmax).network.eval().requires_grad_(False)
    coords = scan.pos.detach().requires_grad_()
    size, n = coords.shape[:2]
    systems = torch.arange(size)
    edges = scan.edge_mask.nonzero().T
    graph = {
        Keys.POSITIONS_KEY:coords.reshape(-1,3),
        Keys.EDGE_INDEX_KEY:(edges[:,None,:]+n*systems[None,:,None]).reshape(2,-1).contiguous(),
        Keys.ATOM_TYPE_KEY:scan.z.repeat(size)[:,None],
        Keys.BATCH_KEY:systems.repeat_interleave(n), Keys.BATCH_PTR_KEY:n*torch.arange(size+1),
    }
    energy = model(graph)[Keys.TOTAL_ENERGY_KEY].reshape(-1)
    force = -torch.autograd.grad(energy.sum(), coords)[0]
    span = float(energy.detach().max()-energy.detach().min())
    max_torque = float((force*scan.tangent).sum((1,2)).abs().max())
    assert (span < 1e-13 and max_torque < 1e-13) if depth == 2 else (span > 1e-12 and max_torque > 1e-12)
    return {"depth":depth, "lmax":lmax, "energy_span_eV":span,"max_abs_torque_eV_rad":max_torque}


if __name__ == "__main__":
    torch.set_num_threads(1)
    torch.set_default_dtype(torch.float64)
    scan = Scan(DATA,"cpu",bond_only=True)
    records = [probe(scan, depth, lmax) for depth,lmax in [(2,1),(2,2),(2,3),(2,4),(3,1)]]
    BASE.mkdir(parents=True,exist_ok=True)
    write_json(BASE/"cg_geometry_probe.json",dict(seed=45, n_angles=len(scan.pos), dtype="float64", models=records))
    print(json.dumps(records,indent=2))
