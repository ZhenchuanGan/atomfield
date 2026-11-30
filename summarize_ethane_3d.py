"""Score grouped holdouts and replay the earlier rigid-scan models."""
import argparse
import csv
import json

import numpy as np
import torch
from torch import nn

from benchmark_ethane_3d import Configurations, errors, make_model, predict
from benchmark_large_training import file_sha, save_json
from benchmark_torsion_depth import ETHANE_OUT, OUT as H2O2_SCAN
from probe_torsion_readout import RIDGE


class FieldEnergy(nn.Module):
    """Apply a frozen per-element quadratic head to the four atomic scalars."""
    def __init__(self, field, coefficients, species, kind="abb"):
        super().__init__()
        self.field = field
        self.kind = kind
        self.register_buffer("coefficients",torch.as_tensor(coefficients,dtype=torch.float64).reshape(species,14))
        self.register_buffer("pairs",torch.triu_indices(4,4))

    def forward(self, pos, z, edges):
        if self.kind=="abb":
            h = self.field.probe_channels(pos,z,pos.new_zeros(1)).squeeze(-2)
        else:
            h = self.field.atomic_channels(pos,z,edges)
        p,q = self.pairs
        features = torch.cat((h,h[...,p]*h[...,q]),dim=-1)
        return (features*self.coefficients[z]).sum((1,2))


def scan_control(seed,device,molecule):
    data = Configurations(device,molecule)
    root = ETHANE_OUT if molecule=="ethane" else H2O2_SCAN
    d = root/"field_readout"/"radius"/f"seed{seed}"
    name = "force_inclusive_quadratic_metrics.json" if molecule=="ethane" else "quadratic_metrics.json"
    readout = json.loads((d/name).read_text())
    source = root/"radius"/"partial3"/f"seed{seed}"/"best.pt"
    assert readout["source_sha256"] == file_sha(source)
    field = make_model(data,"abb").double()
    field.load_state_dict(torch.load(source,map_location="cpu",weights_only=True))
    model = FieldEnergy(field,readout["selected"]["quadratic"]["weights"],len(data.species))
    model.to(device).eval().requires_grad_(False)
    ids = data.ids["test"]
    # Re-anchor energies at the same train geometry. No labels are used to refit the model.
    e,f = predict(model,data,ids)
    d = data.root/"rigid_scan_control"/f"seed{seed}"
    d.mkdir(parents=True,exist_ok=True)
    np.savez_compressed(d/"predictions.npz",ids=ids,energy=e,force=f)
    save_json(d/"metrics.json",dict(seed=seed,data_sha256=data.sha,source_sha256=file_sha(source),
                                   scores=errors(data,ids,e,f)))


def replay(kind, seed, device, molecule):
    data = Configurations(device,molecule)
    folder = data.root/kind/f"seed{seed}"
    packet = json.loads((folder/"metrics.json").read_text())
    assert packet["data_sha256"]==data.sha and packet["checkpoint_sha256"]==file_sha(folder/"best.pt")
    field = make_model(data,kind).double()
    field.load_state_dict(torch.load(folder/"best.pt",map_location="cpu",weights_only=True))
    head = packet["head"]
    model = FieldEnergy(field,head["selected"]["weights"],len(data.species),kind).to(device).eval().requires_grad_(False)
    tr = data.ids["train"]
    with torch.no_grad():
        raw_train = torch.cat([model(data.pos[tr[i:i+8]],data.z,data.edges) for i in range(0,len(tr),8)])
        bias = head["energy_offset_eV"]-raw_train.mean().item()
    j = np.array([0,17,33,47])
    pos = data.pos[data.ids["test"][j]].detach().requires_grad_()
    energy = model(pos,data.z,data.edges)
    forces, = torch.autograd.grad(-energy.sum(),pos)
    with np.load(folder/"predictions.npz") as saved:
        de = float(np.max(np.abs((energy.detach().cpu().numpy()+bias)-saved["quadratic_energy"][j])))
        df = float(np.max(np.abs(forces.cpu().numpy()-saved["quadratic_force"][j])))
    assert max(de,df)<1.e-7
    save_json(folder/"readout_replay.json",dict(raw_energy_bias_eV=bias,max_abs_energy_error_eV=de,
              max_abs_force_error_eV_A=df,positions_checked=data.ids["test"][j].tolist()))
    print(kind,seed,de,df,flush=True)


def summarize(molecule):
    data = Configurations("cpu",molecule)
    ids = data.ids["test"]
    rows, slices = [],[]
    orders = {}
    for kind in ("abb","painn","rigid_scan_control"):
        for seed in (43,44,45):
            folder = data.root/kind/f"seed{seed}"
            m = json.loads((folder/"metrics.json").read_text())
            assert m["seed"]==seed and m["data_sha256"]==data.sha
            if kind=="rigid_scan_control":
                cases = (("quadratic","",m["scores"],None,None),)
            else:
                assert m["model"]==kind and m["epochs"]==100 and m["batch"]==8
                assert m["checkpoint_sha256"]==file_sha(folder/"best.pt")
                if seed in orders:
                    assert m["batch_order_sha256"]==orders[seed]
                orders[seed]=m["batch_order_sha256"]
                assert m["backbone_epoch"]==min(m["history"],key=lambda r:r["selection"])["epoch"]
                candidates = m["head"]["candidates"]
                best = m["head"]["selected"]
                assert best==min(candidates,key=lambda r:r["val"]["selection"]) and len(best["weights"])==28
                assert [h["ridge"] for h in candidates]==list(RIDGE)
                timing = json.loads((folder/"timing.json").read_text())["wall_seconds"]
                cases = (("original","original_",m["splits"]["test"]["original"],None,timing),
                         ("quadratic","quadratic_",m["splits"]["test"]["quadratic"],best["ridge"],timing))
            with np.load(folder/"predictions.npz") as packet:
                np.testing.assert_array_equal(packet["ids"],ids)
                for head,prefix,stored,ridge,timing in cases:
                    e,f = packet[prefix+"energy"],packet[prefix+"force"]
                    np.testing.assert_array_equal(f.shape,data.force[ids].shape)
                    actual = errors(data,ids,e,f)
                    for key,value in actual.items():
                        np.testing.assert_allclose(value,stored[key],atol=1.e-9)
                    rows.append(dict(model=kind,head=head,seed=seed,ridge=ridge,wall_seconds=timing,**actual))
                    for field in ("angle","amplitude"):
                        group = getattr(data,field)[ids]
                        for value in np.unique(group):
                            subset = group==value
                            slices.append(dict(model=kind,head=head,seed=seed,group=field,value=float(value),
                                               **errors(data,ids[subset],e[subset],f[subset])))
    summary = {}
    for kind,head in dict.fromkeys((r["model"],r["head"]) for r in rows):
        pair = [r for r in rows if r["model"]==kind and r["head"]==head]
        summary[f"{kind}_{head}"] = {
            key:dict(mean=float(np.mean([r[key] for r in pair])),by_seed=[r[key] for r in pair])
            for key in ("energy_mae_eV","force_mae_eV_A","force_rmse_eV_A")
        }
    for name,values in (("paired",rows),("grouped",slices)):
        with (data.root/f"{name}.csv").open("w",newline="") as f:
            writer = csv.DictWriter(f,fieldnames=list(values[0]))
            writer.writeheader()
            writer.writerows(values)
    save_json(data.root/"summary.json",summary)


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rigid-control",type=int,choices=(43,44,45))
    parser.add_argument("--replay",nargs=2,metavar=("MODEL","SEED"))
    parser.add_argument("--device",default="cpu")
    parser.add_argument("--molecule",choices=("ethane","h2o2"),default="ethane")
    args = parser.parse_args()
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    if args.rigid_control is not None:
        scan_control(args.rigid_control,args.device,args.molecule)
    elif args.replay:
        replay(args.replay[0],int(args.replay[1]),args.device,args.molecule)
    else:
        summarize(args.molecule)
