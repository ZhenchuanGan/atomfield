"""Check the sparse MD22 shell-average operator against the H2O2 shell integral."""
import json
import math

import torch

from init_field_provenance import reconstruct_initial_field
from md22_spherical_field import SphericalAtomField
from torsion_energy import torsion_center_channels


def check():
    torch.manual_seed(43)
    torch.set_num_threads(1)
    z=torch.tensor([0,1,1,0])
    positions=torch.tensor([[-.25,.95,.08],[0.,0.,0.],[1.46,0.,0.],[1.7,.5,.81]],dtype=torch.float64)
    graph=(torch.cdist(positions,positions)<3.)
    graph.fill_diagonal_(False)
    model=SphericalAtomField(2).double()
    model.load_state_dict(reconstruct_initial_field(2,43).state_dict(),strict=False)
    model.requires_grad_(False)
    with torch.no_grad():
        model.quadratic_weights.normal_(std=.4)
    plan=model.prepare_topology(z,graph.nonzero().T)

    def compute(p,reference=False):
        p=p.detach().requires_grad_()
        h=(torsion_center_channels(model.base,z,p[None],"shell_average",order=32,edge_mask=graph)[0]
           if reference else model.atomic_channels(z,p,plan))
        e=(h*model.base.readout.weight).sum() + (model.quadratic_weights[z] *
              h[:,model.quadratic_pairs[0]]*h[:,model.quadratic_pairs[1]]).sum()
        f=-torch.autograd.grad(e,p)[0]
        return h.detach(),e.detach(),f.detach()

    ref=compute(positions,reference=True)
    standard=compute(positions)
    model.cache_force_derivatives=False
    eager=compute(positions)
    model.cache_force_derivatives=True
    q=torch.linalg.qr(torch.randn(3,3,dtype=torch.float64)).Q
    moved=compute(positions@q + torch.tensor([.3,-1.2,.7]))
    model.nr,model.na,model.step=18,24,.05
    refined=compute(positions)
    # Only the last H rotates around the central O-O (x) axis. The two
    # O-H lengths and both H-O-O angles stay fixed on this three-edge graph.
    bonded=torch.tensor([[0,1],[1,0],[1,2],[2,1],[2,3],[3,2]]).T
    bond_plan=model.prepare_topology(z,bonded)
    twist=positions.new_tensor([[1.,0.,0.],[0.,math.cos(.77),math.sin(.77)],
                                 [0.,-math.sin(.77),math.cos(.77)]])
    twisted=positions.clone()
    twisted[3]=positions[2]+(positions[3]-positions[2])@twist
    with torch.no_grad():
        rigid_scan_delta=(model.atomic_channels(z,positions,bond_plan)-
                          model.atomic_channels(z,twisted,bond_plan)).abs().max().item()

    def maxdiff(a,b):
        return [(x-y).abs().max().item() for x,y in zip(a,b)]

    records=dict(standard_vs_H2O2=maxdiff(standard,ref),refined_vs_H2O2=maxdiff(refined,ref),
                 cached_vs_eager=maxdiff(standard,eager),rigid=maxdiff(moved,(*standard[:2],standard[2]@q)),
                 three_bond_twist_channels_max=rigid_scan_delta)
    assert max(records["standard_vs_H2O2"])<3e-6
    assert max(records["refined_vs_H2O2"])<1e-7
    assert max(records["cached_vs_eager"])<1e-12
    assert max(records["rigid"])<1e-12
    assert rigid_scan_delta<1e-12
    return records


def compare_selected_quadrature(model, data, plans, base, spec):
    """Check finer integration on fixed validation frames with the same trained weights."""
    import numpy as np
    from switch_md22_varpro_spherical import predictions
    ids = data.splits["val"][spec["val_ordinals"]]
    fine = {key:spec[key] for key in base}
    standard = (model.nr,model.na,model.step)
    if standard != (base["radial_order"],base["angular_order"],base["grid_step"]):
        raise ValueError("Selected model has unexpected integration settings")
    cache = model.cache_force_derivatives
    try:
        model.cache_force_derivatives = False
        energy, force = predictions(model,data,plans,ids)
        model.nr,model.na,model.step = fine["radial_order"],fine["angular_order"],fine["grid_step"]
        refined_energy, refined_force = predictions(model,data,plans,ids)
    finally:
        model.nr,model.na,model.step = standard
        model.cache_force_derivatives = cache
    delta_e = np.abs(refined_energy-energy)
    delta_f = np.abs(refined_force-force)
    if not np.isfinite(delta_e).all() or not np.isfinite(delta_f).all():
        raise ArithmeticError("Non-finite validation quadrature comparison")
    return dict(frame_idx=data.ids[ids].tolist(), standard=base, refined=fine,
                abs_delta_energy_eV=delta_e.tolist(), mean_abs_delta_force_eV_A=delta_f.mean((1,2)).tolist(),
                max_abs_delta_force_eV_A=delta_f.max((1,2)).tolist())


def check_selected_quadrature(seed, device):
    """Compare resolutions with the independently trained weights fixed on validation geometries."""
    from benchmark_large_training import file_sha, save_json
    from benchmark_md22_varpro import INDEPENDENT, NEW_PANEL, Panel
    from export_large_quadratic import load_model
    from extract_large_readout import radius_edges

    protocol_path = INDEPENDENT / "protocol.json"
    protocol = json.loads(protocol_path.read_text())
    run = INDEPENDENT / "spherical" / f"seed{seed}"
    metrics = json.loads((run / "metrics.json").read_text())
    checkpoint = torch.load(run / "best.pt", map_location="cpu", weights_only=True)
    assert file_sha(run / "best.pt") == metrics["checkpoint_sha256"]
    assert checkpoint["variant"] == "spherical" and checkpoint["epoch"] == metrics["best_step"]
    assert checkpoint["protocol_sha256"] == file_sha(protocol_path)
    base = protocol["spherical_settings"]
    spec = protocol["quadrature_check"]
    data = Panel(NEW_PANEL,device)
    ids = data.splits["val"][spec["val_ordinals"]]
    model = load_model(checkpoint,device)
    plans = {i:model.prepare_topology(data.z,radius_edges(data.xyz[i],3.0,"cpu")) for i in ids}
    record = dict(seed=seed, checkpoint_sha256=metrics["checkpoint_sha256"], best_step=metrics["best_step"],
                  **compare_selected_quadrature(model, data, plans, base, spec))
    save_json(run/"refinement.json", record)
    return record


if __name__=="__main__":
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--independent-seed", type=int, choices=(43,44,45))
    parser.add_argument("--device", default="cuda:0")
    args = parser.parse_args()
    if args.independent_seed is None:
        print(json.dumps(check(),indent=2))
    else:
        import gc
        from md22_spherical_field import quadrature
        torch.set_num_threads(1)
        torch.set_num_interop_threads(1)
        torch.cuda.set_device(args.device)
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        result = check_selected_quadrature(args.independent_seed,args.device)
        # The memoized integration rules own CUDA tensors. Release them before
        # the interpreter shuts down its CUDA runtime.
        quadrature.cache_clear()
        gc.collect()
        torch.cuda.synchronize(args.device)
        with torch.cuda.device(args.device):
            torch.cuda.empty_cache()
        print(json.dumps(result,indent=2))
