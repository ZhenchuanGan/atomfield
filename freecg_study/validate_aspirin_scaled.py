"""Check batched AtomField energies and force-supervision gradients against direct Gaussian sums."""
import argparse
import json
from pathlib import Path

import numpy as np
import torch

from extract_large_readout import radius_edges
from large_field_energy import build_large_field
from .aspirin_scaled_model import ScaledAtomField
from .train import Data, atomic_json, digest


def reference_energy(model, reference, z, pos):
    results = []
    for frame in pos:
        edges = radius_edges(frame.detach().numpy(), model.field.cutoff, "cpu")
        plan = reference.prepare_topology(z, edges)
        h, *probes = reference.atomic_channels(z, frame, plan, probe_variance=(.25**2, .5**2, .85**2))
        raw = torch.stack((h, *(p-h for p in probes)), dim=1)
        h, fine, middle, coarse = ((raw-model.feature_mean[z])/model.feature_std[z]).unbind(1)
        p, q = model.pairs
        row = torch.cat((h, h[:,p]*h[:,q], fine, middle, coarse, (h[:,:,None]*middle[:,None]).flatten(1)), 1)
        results.append((row*model.coeff[z]).sum()+model.intercept)
    return torch.stack(results)


def verify(model, reference, z, pos, label):
    def derivatives(energy, params, target):
        force = -torch.autograd.grad(energy.sum(), pos, create_graph=True)[0]
        gradients = torch.autograd.grad((force-target).square().mean(), params)
        return (energy.detach(), force.detach(), *(g.detach() for g in gradients))

    target = torch.randn_like(pos)
    calculated = derivatives(model(z, pos), model.field.parameters(), target)
    expected = derivatives(reference_energy(model, reference, z, pos), reference.base.field.parameters(), target)
    for x, y in zip(calculated, expected):
        torch.testing.assert_close(x, y, atol=1e-8, rtol=2e-8)

    energy, force = calculated[:2]
    rotation, _ = torch.linalg.qr(torch.randn(3, 3, dtype=pos.dtype))
    moved = (pos.detach() @ rotation + torch.randn(3,dtype=pos.dtype)).requires_grad_()
    moved_energy = model(z, moved)
    moved_force = -torch.autograd.grad(moved_energy.sum(), moved)[0]
    torch.testing.assert_close(moved_energy, energy, atol=1e-9, rtol=1e-9)
    torch.testing.assert_close(moved_force, force @ rotation, atol=1e-8, rtol=1e-8)

    shift = torch.zeros_like(pos)
    shift[0,1,2] = 1e-5
    numeric = (model(z, pos+shift)[0]-model(z, pos-shift)[0])/(2e-5)
    torch.testing.assert_close(numeric, -force[0,1,2], atol=2e-6, rtol=2e-6)
    errors = [(x-y).abs().max().item() for x, y in zip(calculated, expected)]
    print(f"{label} maximum errors: energy {errors[0]:.3g}, force {errors[1]:.3g}, "
          f"force-loss field gradients {max(errors[2:]):.3g}")


def check_trained_pilots(root):
    data = Data("rMD17","aspirin")
    _, types = np.unique(data.z,return_inverse=True)
    z = torch.tensor(types)
    widths = {}
    for channels in (16,128,512):
        folder = root/f"c{channels}_seed43/small32/profiled"
        state = torch.load(folder/"resume.pt",map_location="cpu",weights_only=True)
        cfg = state["config"]
        torch.manual_seed(cfg["seed"])
        model = ScaledAtomField(3,channels,cfg["cutoff_A"])
        initial = {k:v.detach().clone() for k,v in model.field.named_parameters()}
        model.load_state_dict(state["weights"])
        changes = {k:(initial[k]-v.detach()).double().norm().item() for k,v in model.field.named_parameters()}
        assert all(v>0 for v in changes.values()), "A field parameter tensor stayed at initialization"
        tr, va = cfg["train_rows"], cfg["val_rows"]
        assert len(tr)==32 and len(va)==16 and len(set(tr+va))==48 and np.isin(tr+va,data.train).all()
        x = torch.tensor(data.pos[va[:1]],requires_grad=True)
        e = model(z,x)*cfg["energy_scale_eV"]
        f = -torch.autograd.grad(e.sum(),x)[0]
        model.double()
        xd = x.detach().double().requires_grad_()
        ref = build_large_field(3,"shared",channels=channels).double()
        ref.base.field.load_state_dict(model.field.state_dict())
        ref.base.field.cutoff = cfg["cutoff_A"]
        ref.backend = "dense"
        er = reference_energy(model,ref,z,xd)*cfg["energy_scale_eV"]
        fr = -torch.autograd.grad(er.sum(),xd)[0]
        de, df = (e.detach()-er.detach()).abs().max().item(), (f-fr).abs().max().item()
        assert de<2e-4 and df<2e-4, "Trained fast field differs from direct FP64 Gaussian evaluation"
        result = json.loads((folder/"result.json").read_text())
        first, final = result["first"], result["final"]
        print(f"C{channels}: held force {first['val']['force_mae_eV_A']:.6f} -> "
              f"{final['val']['force_mae_eV_A']:.6f} eV/A")
        if channels==512 and (final["train"]["objective"]>=first["train"]["objective"]
                or final["val"]["force_mae_eV_A"]>=first["val"]["force_mae_eV_A"]):
            raise ValueError("Wide pilot did not improve training objective and held-out force error")
        widths[str(channels)] = dict(parameters=cfg["parameters"], field_parameters=cfg["field_parameters"],
            n_train=len(tr), n_held=len(va), held_source_rows=va, train_source_rows=tr, seed=cfg["seed"],
            field_lr=cfg["field_lr"], readout_lr=cfg["readout_lr"], checkpoint_sha256=digest(folder/"resume.pt"),
            epoch=state["epoch"], field_change_l2=changes, first=first, final=final,
            dense_fp64_check=dict(source_row=va[0], energy_abs_delta_eV=de, max_force_component_delta_eV_A=df))
    atomic_json(root/"small_validation.json",dict(
        scope="32 train and 16 held exclusively from the 950 training rows; one seed; width-specific learning rates",
        widths=widths))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--channels", type=int, default=16)
    parser.add_argument("--trained-pilots", type=Path, help="Verify and summarize completed 16/128/512-channel small fits")
    args = parser.parse_args()
    torch.set_num_threads(1)
    if args.trained_pilots:
        check_trained_pilots(args.trained_pilots)
        raise SystemExit(0)
    torch.manual_seed(43)
    model = ScaledAtomField(3, args.channels, 3.3).double()
    z = torch.tensor([0, 1, 2, 0, 1])
    x = torch.tensor([[0.,0.,0.], [1.,.1,0.], [.3,1.1,.3], [2.3,1.5,.78], [3.4,.23,1.3]],
                     dtype=torch.float64)
    pos = torch.stack((x, x+.17*torch.randn_like(x))).requires_grad_()
    reference = build_large_field(3, "shared", channels=args.channels).double()
    reference.backend = "dense"
    reference.base.field.cutoff = model.field.cutoff
    reference.base.field.load_state_dict(model.field.state_dict())
    verify(model, reference, z, pos, "uncalibrated")
    model.calibrate(z, pos.detach())
    verify(model, reference, z, pos, "calibrated")
