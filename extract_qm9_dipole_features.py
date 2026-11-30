"""Neutral charge and Gaussian field-moment vector bases from frozen QM9 features."""
import argparse
import json
from pathlib import Path

import numpy as np
import torch

from benchmark_large_training import file_sha
from benchmark_qm9_properties import (
    AtomFieldFeatures, Batch, DEFAULT_SPLIT, FreeCGFeatures, MoleculeModel,
    OUT as NATIVE, SEEDS, SPLIT_SEED, split,
)
from prepare_qm9_properties import KEYS, QM9, SPECIES
from qm9_directional_probe import first_moments

OUT = Path("results/qm9_readout_diagnosis/dipole/features")
SCALAR = Path("results/qm9_readout_diagnosis/features")
MU = KEYS.index("mu")


def frozen(name, seed, data_hash, device):
    folder = NATIVE/name/f"seed{seed}"
    meta = json.loads((folder/"metrics.json").read_text())
    assert meta["data_sha256"]==data_hash and file_sha(folder/"best.pt")==meta["checkpoint_sha256"]
    features = AtomFieldFeatures() if name=="atomfield_multiscale" else FreeCGFeatures()
    model = MoleculeModel(features).to(device).eval().requires_grad_(False)
    model.load_state_dict(torch.load(folder/"best.pt",weights_only=True,map_location=device))
    return model,meta


@torch.no_grad()
def dipole_magnitude(model, batch, scalar, meta):
    reps = model.atom(torch.cat((scalar,batch.attrs),dim=1))
    atoms = torch.cat((reps,batch.attrs),dim=1)
    pooled = atoms.new_zeros((len(batch.ids),atoms.shape[1])).index_add_(0,batch.group,atoms)
    inp = torch.cat((pooled[:,:32]/batch.sizes[:,None],pooled[:,32:]/8.),dim=1)
    return model.molecule(inp)[:,MU].double().cpu().numpy()*meta["scale"][MU]+meta["center"][MU]


def pool_vectors(batch, values):
    channels = values.shape[1]
    element = batch.group*len(SPECIES)+batch.z
    result = values.new_zeros((len(batch.ids)*len(SPECIES),channels,3))
    result.index_add_(0,element,values)
    return result.reshape(len(batch.ids),len(SPECIES)*channels,3).cpu().numpy()


def neutral_charge_basis(batch, scalar):
    # Centering positions is equivalent to subtracting the molecular mean charge.
    positions = batch.pos.double()
    centers = positions.new_zeros((len(batch.ids),3)).index_add_(0,batch.group,positions)/batch.sizes[:,None]
    centered = positions-centers[batch.group]
    values = torch.cat((scalar.new_ones((len(scalar),1)),scalar),dim=1).double()
    return pool_vectors(batch,values[:,:,None]*centered[:,None,:])


def vector_bases(batch, scalar, first):
    return neutral_charge_basis(batch,scalar),pool_vectors(batch,first.double())


def transformed_check(model, z, xyz, device):
    # Repeat from positions on the same topology. Check both a proper rotation
    # plus translation and inversion; the target here is a polar vector.
    mats = [np.array([[0.,1.,0.],[0.,0.,1.],[1.,0.,0.]]),-np.eye(3)]
    def run(coords):
        batch = Batch(z,coords,np.arange(len(z)),device)
        field = model.features.model
        batch.plan = field.prepare_topology(batch.z,batch.edges_cpu)
        with torch.no_grad():
            raw = model.features(batch)
        moment = first_moments(field,batch.z,batch.pos,batch.plan)
        return vector_bases(batch,raw,moment)
    baseline = run(xyz)
    errors = np.zeros(2)
    for transform in mats:
        moved = run((xyz@transform+np.array([2.,-1.,.5])).astype(xyz.dtype))
        for k,(new,old) in enumerate(zip(moved,baseline)):
            expected = old@transform
            errors[k] = max(errors[k],np.max(np.abs(new-expected)))
            np.testing.assert_allclose(new,expected,atol=1e-4,rtol=4e-5)
    return errors


def extract(tag, device):
    with np.load(QM9) as data:
        ids,z,xyz = (data[k] for k in ("qm9_id","z","pos"))
    data_hash = file_sha(QM9)
    start = sum(DEFAULT_SPLIT)
    sequence = np.random.default_rng(SPLIT_SEED).permutation(len(ids))
    np.testing.assert_array_equal(sequence[:start],np.concatenate(split(len(ids),DEFAULT_SPLIT)))
    assert len(np.unique(ids[sequence[:start+4096]]))==start+4096
    orders = dict(discovery=sequence[:start],confirmation=sequence[start:start+2048],blind=sequence[start+2048:start+4096])
    order = orders[tag]
    subfolder = "" if tag=="discovery" else tag
    out = OUT/subfolder
    out.mkdir(parents=True,exist_ok=True)
    n_species = len(SPECIES)
    offsets = np.r_[0,np.cumsum((z[order]!=0).sum(1))]
    for seed in SEEDS:
        model,meta = frozen("atomfield_multiscale",seed,data_hash,device)
        field = model.features.model
        check = transformed_check(model,z[order[:4]],xyz[order[:4]],device)
        native = np.empty(len(order))
        charge = np.empty((len(order),n_species*43,3))
        moment = np.empty((len(order),n_species*4,3))
        raw = None
        extras = {}
        if tag=="blind":
            freecg,free_meta = frozen("freecg",seed,data_hash,device)
            free_pred = np.empty(len(order))
            extras["freecg_checkpoint_sha256"] = free_meta["checkpoint_sha256"]
        else:
            src = SCALAR/subfolder/f"seed{seed}.npz"
            with np.load(src) as archive:
                np.testing.assert_array_equal(archive["qm9_id"],ids[order])
                assert archive["data_sha256"].item()==data_hash and archive["checkpoint_sha256"].item()==meta["checkpoint_sha256"]
                raw = archive["raw"]
                assert raw.shape==(offsets[-1],42)
                if tag=="confirmation":
                    archived_mu = archive["native_pred"][:,MU]
            extras["scalar_features_sha256"] = file_sha(src)
        for i in range(0,len(order),32):
            j = min(i+32,len(order))
            b = Batch(z,xyz,order[i:j],device)
            b.plan = field.prepare_topology(b.z,b.edges_cpu)
            with torch.no_grad():
                scalar = model.features(b) if raw is None else torch.as_tensor(raw[offsets[i]:offsets[j]],device=device)
                native[i:j] = dipole_magnitude(model,b,scalar,meta)
                if tag=="blind":
                    free_pred[i:j] = dipole_magnitude(freecg,b,freecg.features(b),free_meta)
            first = first_moments(field,b.z,b.pos,b.plan)
            charge[i:j],moment[i:j] = vector_bases(b,scalar,first)
        if tag=="blind":
            extras["freecg_native_mu"] = free_pred
        elif tag=="discovery":
            archive_path = NATIVE/"atomfield_multiscale"/f"seed{seed}"/"test_predictions.npz"
            with np.load(archive_path) as orig:
                np.testing.assert_array_equal(orig["qm9_id"],ids[order[-DEFAULT_SPLIT[2]:]])
                np.testing.assert_allclose(native[-DEFAULT_SPLIT[2]:],orig["pred"][:,MU],atol=2e-5,rtol=1e-5)
        else:
            np.testing.assert_allclose(native,archived_mu,atol=2e-5,rtol=1e-5)
        # Constant-charge columns from all species sum to zero by construction.
        np.testing.assert_allclose(charge[:,::43].sum(1),0,atol=1e-10)
        for value in (charge,moment,native,extras.get("freecg_native_mu",native)):
            assert np.isfinite(value).all()
        path = out/f"seed{seed}.npz"
        tmp = out/f"seed{seed}.tmp.npz"
        np.savez(tmp,charge=charge,moment=moment,native_mu=native,qm9_id=ids[order],species=SPECIES,width_A=.5,
                 data_sha256=data_hash,checkpoint_sha256=meta["checkpoint_sha256"],equivariance_check_max_abs=check,**extras)
        tmp.replace(path)
        print(path,charge.shape,moment.shape,check,flush=True)


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("split",choices=("discovery","confirmation","blind"))
    p.add_argument("--device",default="cuda:0")
    args = p.parse_args()
    torch.cuda.set_device(args.device)
    torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    extract(args.split,args.device)
