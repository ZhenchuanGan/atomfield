"""Check local support collection and the force-training gradient versus dense Gaussian fields."""
import argparse
import json
from itertools import combinations_with_replacement
from pathlib import Path

import torch

from large_field_energy import build_large_field
from torsion_energy import torsion_center_channels
from torsion_multiscale import multiscale_channels


def check(device, width, *, quadratic=False):
    # This graph contains a two-hop neighbor and atoms beyond the radius.
    torch.manual_seed(43)
    points = torch.randn((8,3),dtype=torch.float64)*1.25
    elements = torch.tensor([0,1,1,2,1,2,0,2],device=device)
    use_cuda = torch.device(device).type == 'cuda'
    dtype = torch.float32 if use_cuda else torch.float64
    pos = points.to(device=device,dtype=dtype).requires_grad_()
    dist = torch.cdist(pos.detach(),pos.detach())
    edges = (dist<3.) & ~torch.eye(len(pos),dtype=torch.bool,device=device)
    model = build_large_field(3,width,readout="element" if quadratic else "linear").to(device=device)
    if not use_cuda or not quadratic:
        model.to(dtype=dtype)
    model.backend='stream' if use_cuda else 'torch'
    with torch.no_grad():
        model.offset.normal_(std=.1)
        if quadratic:
            model.quadratic_weights.normal_(std=.2)
    plan=model.prepare_topology(elements,edges.nonzero().T)
    outputs=[]
    for implementation in ("dense","sparse"):
        if implementation=="dense":
            if width=="shared":
                features=torsion_center_channels(model.base,elements,pos[None],"full",edge_mask=edges)[0]
            else:
                features=multiscale_channels(model.base,elements,pos[None],model.widths,edges)[0]
            head = model.base.readout.weight + torch.nn.functional.pad(model.offset,(0,0,0,1))[elements]
            features = features.to(head.dtype)
            energy=((features*head).sum(-1)+model.base.element_bias(elements).flatten()).sum()
            if quadratic:
                # Explicit monomials leave indexing and broadcasting independent of forward().
                energy = energy + sum(
                    (features[:, a] * features[:, b] * model.quadratic_weights[elements, k]).sum()
                    for k, (a, b) in enumerate(combinations_with_replacement(range(4), 2))
                )
        else:
            energy=model(elements,pos,plan)
        forces=-torch.autograd.grad(energy,pos,create_graph=True)[0]
        gradients=torch.autograd.grad(.17*energy+forces.square().sum(),tuple(model.parameters()))
        outputs.append((energy.detach(),forces.detach(),[g.detach() for g in gradients]))
    e0,f0,g0=outputs[0]
    e1,f1,g1=outputs[1]
    residuals=dict(max_abs_E=(e1-e0).abs().item(),max_abs_F=(f1-f0).abs().max().item(),
                   max_abs_joint_parameter_grad=max((b-a).abs().max().item() for a,b in zip(g0,g1)))
    if max(residuals.values())>(2e-5 if use_cuda else 1e-10):
        raise ArithmeticError(f"Mismatch for {implementation}, {width}: {residuals}")
    return residuals


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--device",default="cpu")
    p.add_argument("--quadratic",action="store_true")
    args=p.parse_args()
    torch.set_num_threads(1)
    if torch.device(args.device).type=='cuda':
        torch.cuda.set_device(args.device)
        torch.backends.cuda.matmul.allow_tf32=False
    widths = ("shared",) if args.quadratic else ("shared","distinct")
    result={w:check(args.device,w,quadratic=args.quadratic) for w in widths}
    folder = "quadratic_end_to_end" if args.quadratic else "large_benchmark"
    out=Path("results")/folder/("field_check_"+args.device.replace(":","")+".json")
    out.parent.mkdir(exist_ok=True,parents=True)
    out.write_text(json.dumps(dict(device=args.device,checks=result),indent=2)+"\n")
    print(result)
