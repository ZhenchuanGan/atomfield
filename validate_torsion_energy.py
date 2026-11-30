"""Check the shell-projected layer against independent 3D Gauss-Hermite integration."""
import argparse
import json
from pathlib import Path

import numpy as np
import torch

from atom_field import AtomFieldPotential, cutoff_weight, radius_neighbors
from torsion_energy import torsion_energy


def gh_reference(model,z,pos,order=22):
    """Direct quadrature of the terminal convolution on an explicit layer-1 mixture."""
    field=model.field
    first,second=field.layers
    graph=radius_neighbors(pos,field.cutoff)
    initial=field.initialize(pos,z)
    fields=first(initial,pos,graph,field.cutoff)
    nodes,weights=np.polynomial.hermite.hermgauss(order)
    nodes=pos.new_tensor(nodes)*2**.5
    weights=pos.new_tensor(weights)/np.pi**.5
    grid=torch.cartesian_prod(nodes,nodes,nodes)*second.log_tau.exp()
    w=torch.cartesian_prod(weights,weights,weights).prod(1)
    output=[]
    for i,adj in enumerate(graph):
        msg=0.
        for j in [i,*adj]:
            gf=fields[j]
            d=pos[i]-pos[j]
            # Uniform integral on the sphere for a single Gaussian. Evaluate
            # directly as exp(-(r²+R²)/(2v)) sinh(rR/v)/(rR/v).
            qr=(grid+d).square().sum(-1,keepdim=True)
            cr=gf.centers.square().sum(-1)
            v=gf.variances
            s=(qr*cr).clamp_min(1e-22).sqrt()/v
            # Separate near-zero polynomial branch keeps radial gradients finite.
            sm=s.clamp(min=1e-4,max=35.)
            near=1+s.clamp_max(1e-4).square()/6
            val=torch.where(s<1e-4,near,sm.sinh()/sm)
            kernel=torch.where(s>35,(-((qr+cr)/(2*v))+s).exp()/(2*s.clamp_min(1e-6)),
                               (-(qr+cr)/(2*v)).exp()*val)
            value=kernel@gf.amplitudes
            msg=msg+(second.self_mix(value) if j==i else
                     cutoff_weight(d,field.cutoff)*second.neighbor_mix(value))
        output.append(fields[i].evaluate(pos.new_zeros(3))+
                      (w[:,None]*(msg+second.gamma*msg.square())).sum(0))
    return (model.readout(torch.stack(output))+model.element_bias(z)).sum()


def probes(e,model,pos):
    f=-torch.autograd.grad(e,pos,create_graph=True,retain_graph=True)[0]
    # Distinct generic directions probe gradients of the energy plus forces.
    a=pos.new_tensor([[.4,.2,-.3],[-.7,.1,.23],[.3,-.36,.73],[.23,-.11,-.13]])
    g=torch.autograd.grad(e+(a*f).sum(),tuple(model.parameters()),allow_unused=False)
    return [e.detach(),f.detach(),torch.cat([x.detach().reshape(-1) for x in g])]


def main():
    torch.set_num_threads(2)
    torch.manual_seed(43)
    model=AtomFieldPotential(2).double()
    z=torch.tensor([0,1,1,0])
    x=torch.tensor([[-.25,.95,.08],[0.,0.,0.],[1.46,0.,0.],[1.7,.5,.81]],
                   dtype=torch.float64,requires_grad=True)
    errors={}
    for mode,options in [('full',{}),('center',{})]:
        ref=AtomFieldPotential(2,interlayer='full' if mode=='full' else 'center_gaussian').double()
        ref.load_state_dict(model.state_dict())
        computed=probes(torsion_energy(model,z,x[None],mode).sum(),model,x)
        target=probes(ref(z,x).sum(),ref,x)
        errors[mode]=[float((p-q).abs().max()) for p,q in zip(computed,target)]
    shell=probes(torsion_energy(model,z,x[None],'shell_average').sum(),model,x)
    gh=probes(gh_reference(model,z,x),model,x)
    errors['shell_vs_3d_quadrature']=[float((p-q).abs().max()) for p,q in zip(shell,gh)]
    high=probes(torsion_energy(model,z,x[None],'shell_average',order=24).sum(),model,x)
    errors['shell_order12_vs24']=[float((p-q).abs().max()) for p,q in zip(shell,high)]
    rot=torch.linalg.qr(torch.randn(3,3,dtype=x.dtype)).Q
    with torch.no_grad():
        xy=(x@rot)+x.new_tensor([1.4,-.7,2.1])
        perm=torch.tensor([2,1,3,0])
        rotated=torsion_energy(model,z[perm],xy[None,perm],'shell_average')
        errors['shell_rigid_and_permutation_energy']=float((rotated-shell[0]).abs().max())
    assert max(errors['full']+errors['center']+errors['shell_order12_vs24']) < 1e-9
    assert max(errors['shell_vs_3d_quadrature']) < 1e-8
    assert errors['shell_rigid_and_permutation_energy'] < 1e-10
    out=Path('results/torsion')
    out.mkdir(exist_ok=True,parents=True)
    (out/'backend_validation.json').write_text(json.dumps(errors,indent=2)+'\n')
    print(json.dumps(errors,indent=2))


def check_trained():
    """Repeat the independent direct integral at the selected model widths."""
    with np.load('data/torsion_scan.npz') as d:
        z = torch.as_tensor(np.searchsorted([1, 8], d['z']))
        positions = torch.from_numpy(d['pos']).double()
    root = Path('results/torsion')
    results = {}
    for seed, angle in [(43, 48), (44, 90), (45, 124)]:
        x = positions[angle // 2].clone().requires_grad_(True)
        model = AtomFieldPotential(2).double()
        ckpt = torch.load(root / f'shell_average_seed{seed}' / 'best.pt', weights_only=True)
        model.load_state_dict(ckpt['state_dict'])
        target = probes(torsion_energy(model, z, x[None], 'shell_average').sum(), model, x)
        case = {'angle_deg': angle}
        for order in (28, 40):
            reference = probes(gh_reference(model, z, x, order), model, x)
            case[f'order{order}_E_F_mixed'] = [float((a-b).abs().max()) for a,b in zip(reference, target)]
        assert max(case['order40_E_F_mixed']) < 1e-7
        results[seed] = case
    (root / 'gh_trained.json').write_text(json.dumps(results, indent=2) + '\n')


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--trained', action='store_true', help='check the saved torsion-scan models as well')
    args = parser.parse_args()
    main()
    if args.trained:
        check_trained()
