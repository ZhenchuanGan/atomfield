"""Per-conformer CPU validation replay of the locked FreeCG and two frozen C16 models."""
import argparse
import json
import os

from pathlib import Path
import numpy as np
import torch

from benchmark_large_training import save_json, file_sha
from compare_md22_multiscale_probe import feature_row
from extract_large_readout import radius_edges
from prepare_large_benchmark import EV_PER_KCAL_MOL
from .aspirin_varpro import AspirinPanel, PARENT, deployed, load_model
from .aspirin_frozen_test import ARM, validated_lock
from .models import Batch, build
from .train import Data


def metrics(energy_error, force_error, species):
    energy = np.abs(energy_error)
    f = np.abs(force_error)
    per_frame = f.mean(axis=(1,2))
    return dict(energy_mae_eV=float(energy.mean()),force_mae_eV_A=float(per_frame.mean()),
                energy_abs_error_eV=energy.tolist(), frame_force_mae_eV_A=per_frame.tolist(),
                element_force_mae_eV_A={int(z):float(f[:,species==z].mean()) for z in np.unique(species)})


def run():
    torch.set_num_threads(2)
    folder = PARENT/"validation_pair_cpu"
    folder.mkdir(exist_ok=True)
    snap = folder/"freecg_snapshot.pt"
    try:
        # Training publishes best.pt by atomic rename. A hard link holds that exact inode.
        os.link(PARENT/"freecg/best.pt", snap)
    except FileExistsError:
        pass
    ck = torch.load(snap,map_location="cpu",weights_only=True)
    p = AspirinPanel("cpu",load_test=False)
    data = Data("rMD17","aspirin")
    va = p.splits["val"]
    np.testing.assert_array_equal(p.ids[va],data.val)
    for key,expected in (("source_sha256",p.source_sha256),("split_sha256",p.split_sha256)):
        if ck["provenance"][key] != expected:
            raise ValueError(f"FreeCG checkpoint differs in {key}")
    truth = data.force[data.val].astype(np.float64) * EV_PER_KCAL_MOL
    target = data.y[data.val] * EV_PER_KCAL_MOL
    cg = build("freecg",5.,"aspirin",False,None).requires_grad_(False).eval()
    cg.load_state_dict(ck["weights"])
    energies,forces = [],[]
    for start in range(0,len(va),2):
        ix = data.val[start:start+2]
        b = Batch(data.atoms(ix),data.pos[ix],"cpu",5.,True)
        e = cg(b)*data.scale
        f = torch.autograd.grad(-e.sum(),b.pos)[0]
        energies.extend(e.detach().numpy().astype(np.float64)*EV_PER_KCAL_MOL)
        forces.extend(f.detach().numpy().reshape(len(ix),-1,3).astype(np.float64)*EV_PER_KCAL_MOL)
    baseline = metrics(np.asarray(energies)-target, np.asarray(forces)-truth,data.z)
    baseline.update(epoch=ck["epoch"], checkpoint_sha256=file_sha(snap), evaluation="CPU FP32")
    result=dict(source_sha256=p.source_sha256, split_sha256=p.split_sha256, val_source_rows=p.ids[va].tolist(),
                label_convention="FreeCG raw FP32 kcal/mol labels, evaluated in eV and eV/A",
                freecg=baseline, atomfield={})
    for seed in (43,44):
        archive = PARENT/f"atomfield_varpro/channels16/frozen/seed{seed}"
        fit = json.loads((archive/"fit.json").read_text())
        if (fit["provenance"]["split_sha256"] != p.split_sha256
                or fit["provenance"]["source_sha256"] != p.source_sha256
                or fit["checkpoint_sha256"] != file_sha(archive/"best.pt")):
            raise ValueError("AtomField checkpoint/data mismatch")
        m = load_model(torch.load(archive/"best.pt",map_location="cpu",weights_only=True),"cpu").double()
        m.backend = "dense"
        center = torch.tensor(fit["train_center"],dtype=torch.float64)
        head=fit["heads"]["multiscale_mixed"]
        coef=center.new_tensor(head["weights"])
        energies,forces=[],[]
        for i in va:
            x=p.pos[i].double().requires_grad_()
            graph=m.prepare_topology(p.z,radius_edges(p.xyz[i],fit["provenance"]["cutoff_A"],"cpu"))
            e=feature_row(m,p,x,graph,center,"multiscale_mixed") @ coef + head["intercept"]
            f=torch.autograd.grad(-e,x)[0]
            energies.append(e.item() + (p.reference-data.center*EV_PER_KCAL_MOL))
            forces.append(f.detach().numpy())
        met=metrics(np.asarray(energies)-target,np.asarray(forces)-truth,data.z)
        delta=np.subtract(met["frame_force_mae_eV_A"],baseline["frame_force_mae_eV_A"])
        met.update(fit_sha256=file_sha(archive/"fit.json"), checkpoint_sha256=fit["checkpoint_sha256"],
                   evaluation="CPU dense FP64 on the FP32 input coordinates",frames_lower_force=int((delta<0).sum()),
                   min_paired_force_delta_eV_A=float(delta.min()),max_paired_force_delta_eV_A=float(delta.max()))
        result["atomfield"][str(seed)]=met
        print(seed,met["energy_mae_eV"],met["force_mae_eV_A"],met["frames_lower_force"])
    save_json(folder/"results.json",result)
    print("FreeCG epoch",ck["epoch"],baseline["energy_mae_eV"],baseline["force_mae_eV_A"])


def compare_archive(archive):
    """Compare the locked validation-selected head to the saved per-frame FreeCG snapshot."""
    torch.set_num_threads(1)
    base_dir = PARENT/"validation_pair_cpu"
    baseline = json.loads((base_dir/"results.json").read_text())
    if file_sha(base_dir/"freecg_snapshot.pt") != baseline["freecg"]["checkpoint_sha256"]:
        raise ValueError("FreeCG validation snapshot checksum differs")
    panel = AspirinPanel("cpu", load_test=False)
    fit = json.loads((archive/"fit.json").read_text())
    model, center, head, use_double, info = validated_lock(panel, archive, fit)
    for key in ("source_sha256", "split_sha256"):
        if baseline[key] != fit["provenance"][key]:
            raise ValueError(f"Different {key} for FreeCG and AtomField")
    val = panel.splits["val"]
    ids = panel.ids[val]
    np.testing.assert_array_equal(baseline["val_source_rows"], ids)
    data = Data("rMD17", "aspirin")
    np.testing.assert_array_equal(ids, data.val)
    plans = [model.prepare_topology(panel.z, radius_edges(x,fit["provenance"]["cutoff_A"],"cpu"))
             for x in panel.xyz[val]]
    def matched_metrics(candidate):
        energy, force = deployed(model, panel, panel.xyz[val], plans, center, ARM, candidate, double_field=use_double)
        energy_error = energy + (panel.reference - data.center*EV_PER_KCAL_MOL) - data.y[ids]*EV_PER_KCAL_MOL
        force_error = force - data.force[ids].astype(np.float64)*EV_PER_KCAL_MOL
        return metrics(energy_error, force_error, data.z)
    met = matched_metrics(head)
    comparison = dict(provenance=fit["provenance"], **info, rows=ids.tolist(), atomfield=met,
                      checkpoint_sha256=fit["checkpoint_sha256"], freecg=baseline["freecg"],
                      label_convention=baseline["label_convention"])
    if use_double:
        comparison["by_force_weight"] = {
            weight:met if weight == info["selected_force_weight"] else matched_metrics(other)
            for weight, other in fit["heads"].items()
        }
    for key, field in (("force","frame_force_mae_eV_A"),("energy","energy_abs_error_eV")):
        delta = np.subtract(met[field], baseline["freecg"][field])
        comparison[key] = dict(frames_atomfield_better=int((delta<0).sum()), n=len(delta),
                               mean_paired_mae_delta=float(delta.mean()), median_paired_mae_delta=float(np.median(delta)))
    save_json(archive/"validation_vs_freecg.json",comparison)
    print("AtomField",met["energy_mae_eV"],met["force_mae_eV_A"],
          "paired frames with lower force MAE",comparison["force"]["frames_atomfield_better"],"/",len(val))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, help="Compare a locked full-training AtomField fit with the FreeCG snapshot")
    args = parser.parse_args()
    if args.archive is None:
        run()
    else:
        compare_archive(args.archive)
