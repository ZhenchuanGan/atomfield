"""Validate the multiscale bond-graph readout against local explicit Gaussian fields."""
import argparse
import csv
import hashlib
import json
from pathlib import Path

import numpy as np
import torch

from atom_field import AtomFieldPotential, GaussianField
from torsion_energy import torsion_center_channels
from torsion_multiscale import multiscale_channels


def explicit_centers(model, z, pos, widths, edges):
    neighbors = [row.nonzero().flatten().tolist() for row in edges]
    first, second = model.field.layers
    t = (2 * second.log_tau).exp()
    var = pos.new_tensor(widths).square()
    origin = pos.new_zeros(3)
    values = []
    for points in pos:
        embedding = model.field.embedding(z)
        fields = [GaussianField(origin.expand(len(var), 3), var, row.diag()) for row in embedding]
        first_fields = first(fields, points, neighbors, model.field.cutoff)
        atomic = []
        for i, adjacent in enumerate(neighbors):
            message = second.aggregate(i, adjacent, first_fields, points, model.field.cutoff)
            # Explicitly expand each product, smooth the resulting term and query it.
            atomic.append(first_fields[i].evaluate(origin)
                          + message.smooth(t).evaluate(origin)
                          + second.gamma * message.square().smooth(t).evaluate(origin))
        values.append(torch.stack(atomic))
    return torch.stack(values)


def observables(model, z, pos, centers):
    energy = (model.readout(centers) + model.element_bias(z)).sum((1, 2))
    force, = torch.autograd.grad(-energy.sum(), pos, create_graph=True)
    # A deterministic contraction that probes dE/dw and the mixed derivatives
    # d²E/(dx dw) for the same set of all trainable parameters used in training.
    direction = torch.cos(torch.arange(pos.numel(), device=pos.device, dtype=pos.dtype)).reshape_as(pos)
    objective = energy.square().sum() + (force * direction).sum()
    grads = torch.autograd.grad(objective, tuple(model.parameters()))
    return centers.detach(), energy.detach(), force.detach(), torch.cat([g.flatten() for g in grads])


def errors(left, right):
    names = ("center_channels", "energy_eV", "force_components_eV_A", "joint_parameter_gradients")
    return {k: (a-b.to(a)).abs().max().item() for k, a, b in zip(names,left,right)}


def validate():
    torch.set_num_threads(1)
    torch.manual_seed(143)
    model = AtomFieldPotential(2).double()
    z = torch.tensor([0, 1, 1, 0])
    edge = (torch.arange(4)[:,None] - torch.arange(4)[None,:]).abs() == 1
    pos = torch.tensor(np.load("data/torsion_scan.npz")["pos"][[31,65]], dtype=torch.float64)
    pos[1, 2] += torch.tensor([.04,-.07,.09], dtype=pos.dtype)
    pos.requires_grad_()
    widths = (.36,.50,.72,1.00)
    def evaluate(fn):
        return observables(model, z, pos, fn())
    same = evaluate(lambda: multiscale_channels(model,z,pos,(.6,)*4,edge))
    legacy = evaluate(lambda: torsion_center_channels(model,z,pos,"full",edge_mask=edge))
    distinct = evaluate(lambda: multiscale_channels(model,z,pos,widths,edge))
    local = evaluate(lambda: explicit_centers(model,z,pos,widths,edge))
    results = dict(equal_width_vs_shared=errors(same,legacy), unequal_vs_local_gaussians=errors(distinct,local))
    if torch.cuda.is_available():
        model = model.cuda()
        pos = pos.detach().cuda().requires_grad_()
        z, edge = z.cuda(), edge.cuda()
        gpu = evaluate(lambda: multiscale_channels(model,z,pos,widths,edge))
        results["unequal_cuda_vs_local_cpu"] = errors(gpu,local)
    if max(max(group.values()) for group in results.values()) > 1e-10:
        raise RuntimeError(results)
    path = Path("results/torsion_multiscale/backend_validation.json")
    path.parent.mkdir(parents=True,exist_ok=True)
    path.write_text(json.dumps(results,indent=2) + "\n")
    print(path.read_text())


def validate_selected():
    """Recompute critical-angle predictions with the explicit local Gaussian expansion."""
    from torsion_train import Scan

    torch.set_num_threads(1)
    base = Path('results/torsion_multiscale')
    scan = Scan(Path('data/torsion_scan.npz'), 'cpu', bond_only=True)
    with (base / 'predictions.csv').open() as f:
        rows = list(csv.DictReader(f))
    audit = {}
    for number, selection in json.loads((base / 'selection.json').read_text()).items():
        path = Path(selection['path'])
        assert hashlib.sha256(path.read_bytes()).hexdigest() == selection['sha256']
        weights = torch.load(path, map_location='cpu', weights_only=True)
        model = AtomFieldPotential(2).double().requires_grad_(False)
        model.load_state_dict(weights['state_dict'])
        angles = (0, 128, 136, 180)
        indices = [list(scan.degrees).index(a) for a in angles]
        pos = scan.pos[indices].detach().requires_grad_(True)
        fields = explicit_centers(model, scan.z, pos, weights['model_settings']['input_widths_A'], scan.edge_mask)
        energy = (model.readout(fields) + model.element_bias(scan.z)).sum((1, 2))
        force = -torch.autograd.grad(energy.sum(), pos)[0]
        torque = (force * scan.tangent[indices]).sum((1,2))
        subset = {int(float(row['angle_deg'])): row for row in rows if row['seed'] == number}
        delta_e = [abs(float((energy[i] - energy[0]).detach())-float(subset[a]['pred_energy_eV'])) for i,a in enumerate(angles)]
        delta_t = [abs(float(torque[i])-float(subset[a]['pred_torque_eV_rad'])) for i,a in enumerate(angles)]
        audit[number] = dict(selected_epoch=weights['epoch'], max_abs_rel_energy_diff_eV=max(delta_e),
                             max_abs_torque_diff_eV_rad=max(delta_t), signed_E180_E128_meV=(1000*(energy[-1]-energy[1])).item(),
                             torque_136_eV_rad=torque[2].item())
        assert max(delta_e+delta_t) < 1e-10
    result = dict(check="CPU explicit local Gaussian product and convolution vs exported accelerated predictions",
                  angle_deg=list(angles), weights="validation-selected", by_seed=audit)
    (base / 'selected_explicit_check.json').write_text(json.dumps(result,indent=2)+'\n')

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--selected", action="store_true", help="also verify the saved experimental checkpoints")
    options = parser.parse_args()
    validate()
    if options.selected:
        validate_selected()
