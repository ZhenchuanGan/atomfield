"""Train and compare four invariant molecular models on the same QM9 properties."""
import argparse
import hashlib
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from benchmark_large_training import CUTOFF, file_sha, save_json
from large_field_energy import build_large_field
from prepare_qm9_properties import KEYS, QM9, SPECIES, THERMO, UNITS


MODELS = ("atomfield_multiscale", "painn", "mace", "freecg")
SEEDS = (43, 44, 45)
OUT = Path("results/qm9_properties")
DEFAULT_SPLIT = (8192,1024,2048)
SPLIT_SEED = 20261128
LEARNING_RATES = dict(atomfield_multiscale=.002,painn=.002,mace=.002,freecg=.001)
PROPERTY_NAMES = (*KEYS,"U0_atom","U_atom","H_atom","G_atom")
PROPERTY_UNITS = (*UNITS,"eV","eV","eV","eV")
PROBE_VARIANCES = tuple(width**2 for width in (.25,.50,.85))


class Batch:
    def __init__(self,zzz,xyz,ids,device):
        atoms, coords = zzz[ids],xyz[ids]
        valid = atoms > 0
        sizes = valid.sum(1)
        delta = coords[:,:,None,:]-coords[:,None,:,:]
        adjacent = ((delta**2).sum(-1) < CUTOFF**2) & valid[:,:,None] & valid[:,None,:]
        adjacent &= ~np.eye(adjacent.shape[-1],dtype=bool)[None]
        group, i, j = adjacent.nonzero()
        offsets = np.r_[0,sizes.cumsum()]
        edges = np.stack((offsets[group]+i,offsets[group]+j))
        self.ids = ids
        self.pos = torch.as_tensor(coords[valid],device=device)
        self.z = torch.as_tensor(np.searchsorted(SPECIES,atoms[valid]),device=device)
        self.numbers = torch.as_tensor(atoms[valid],device=device,dtype=torch.long)
        self.attrs = F.one_hot(self.z,len(SPECIES)).to(self.pos.dtype)
        self.group = torch.as_tensor(np.repeat(np.arange(len(ids)),sizes),device=device)
        self.sizes = torch.as_tensor(sizes,device=device)
        self.ptr = torch.as_tensor(offsets,device=device)
        self.edges_cpu = torch.as_tensor(edges)
        self.edges = self.edges_cpu.to(device)
        self.plan = None


class AtomFieldFeatures(nn.Module):
    channels = 42

    def __init__(self):
        super().__init__()
        self.model = build_large_field(len(SPECIES),"shared")
        self.model.plan_device = "cpu"
        self.model.base.readout.requires_grad_(False)
        self.model.base.element_bias.requires_grad_(False)
        self.model.offset.requires_grad_(False)
        self.register_buffer("pairs",torch.triu_indices(4,4),persistent=False)

    def forward(self,b):
        h,*probes = self.model.atomic_channels(b.z,b.pos,b.plan,probe_variance=PROBE_VARIANCES)
        differences = [p-h for p in probes]
        i,j = self.pairs
        mixed = (h[:,:,None]*differences[1][:,None,:]).flatten(1)
        return torch.cat((h,h[:,i]*h[:,j],*differences,mixed),dim=1)


class PaiNNFeatures(nn.Module):
    channels = 4

    def __init__(self):
        super().__init__()
        from painn_torsion import BondPaiNN, properties
        self.model = BondPaiNN(SPECIES).representation
        self.properties = properties

    def forward(self,b):
        i,j = b.edges
        p = self.properties
        x = {p.Z:b.z,p.Rij:b.pos[j]-b.pos[i],p.idx_i:i,p.idx_j:j,p.idx_m:b.group}
        return self.model(x)["scalar_representation"]


class MaceFeatures(nn.Module):
    def __init__(self,neighbors):
        super().__init__()
        from mace_baseline import CHANNELS, MaceEnergy
        self.channels = CHANNELS
        self.model = MaceEnergy(SPECIES,torch.arange(len(SPECIES)),neighbors,CUTOFF).network
        self.model.readouts.requires_grad_(False)

    def forward(self,b):
        x = dict(positions=b.pos,edge_index=b.edges,node_attrs=b.attrs,batch=b.group,
                 ptr=b.ptr,cell=b.pos.new_zeros((len(b.ids)*3,3)),
                 shifts=b.pos.new_zeros((b.edges.shape[1],3)))
        return self.model(x,compute_force=False)["node_feats"][:,-self.channels:]


class FreeCGFeatures(nn.Module):
    def __init__(self):
        super().__init__()
        from freecg_baseline import CHANNELS, FreeCGEnergy
        from torch_geometric.data import Data
        self.channels = CHANNELS
        self.model = FreeCGEnergy(SPECIES,torch.arange(len(SPECIES)),CUTOFF,1.).network.representation_model
        self.data_type = Data

    def forward(self,b):
        loops = torch.arange(len(b.z),device=b.z.device).expand(2,-1)
        self.model.distance.edge_index = torch.cat((b.edges,loops),dim=1)
        scalar,_ = self.model(self.data_type(z=b.numbers,pos=b.pos,batch=b.group))
        return scalar


class MoleculeModel(nn.Module):
    def __init__(self,features):
        super().__init__()
        self.features = features
        self.atom = nn.Sequential(nn.Linear(features.channels+len(SPECIES),32),nn.SiLU(),nn.Linear(32,32),nn.SiLU())
        self.molecule = nn.Sequential(nn.Linear(32+len(SPECIES),64),nn.SiLU(),nn.Linear(64,len(KEYS)))

    def forward(self,b):
        input_features = torch.cat((self.features(b),b.attrs),dim=1)
        atoms = torch.cat((self.atom(input_features),b.attrs),dim=1)
        total = atoms.new_zeros((len(b.ids),atoms.shape[1])).index_add(0,b.group,atoms)
        mean = total[:,:32]/b.sizes[:,None]
        counts = total[:,32:]/8.
        return self.molecule(torch.cat((mean,counts),dim=1))


def split(length,sizes):
    if len(sizes) != 3 or any(n<1 for n in sizes) or sum(sizes)>length:
        raise ValueError("Invalid QM9 split sizes")
    shuffle = np.random.default_rng(SPLIT_SEED).permutation(length)[:sum(sizes)]
    return np.split(shuffle,np.cumsum(sizes)[:-1])


def arrays(path):
    with np.load(path) as data:
        ids,z,pos,target,ref = (data[k] for k in ("qm9_id","z","pos","y","ref_eV"))
    counts = np.stack([(z==x).sum(1) for x in SPECIES],axis=1)
    target = target.copy()
    target[:,THERMO] -= counts@ref
    return ids,z,pos,target,counts@ref


def fit(args):
    start = perf_counter()
    device = args.device
    ids,zzz,xyz,y,atomic_ref = arrays(args.data)
    parts = split(len(ids),args.split_size)
    tr,va,te = parts
    center,scale = y[tr].mean(0),y[tr].std(0)
    assert np.isfinite(center).all() and (scale > 0).all()
    target = torch.as_tensor((y-center)/scale,dtype=torch.float32,device=device)
    batches = [[Batch(zzz,xyz,part[i:i+args.batch_size],device)
                for i in range(0,len(part),args.batch_size)] for part in parts]
    neighbors = sum(b.edges.shape[1] for b in batches[0])/sum(len(b.z) for b in batches[0])
    builders = dict(atomfield_multiscale=AtomFieldFeatures,painn=PaiNNFeatures,
                    mace=lambda:MaceFeatures(neighbors),freecg=FreeCGFeatures)
    model = MoleculeModel(builders[args.model]()).to(device)
    if args.model == "atomfield_multiscale":
        for chunk in batches:
            for b in chunk:
                b.plan = model.features.model.prepare_topology(b.z,b.edges_cpu)
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.Adam(params,lr=args.lr)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(opt,args.epochs,eta_min=args.lr*.1)
    rng = np.random.default_rng(args.seed)
    folder = args.out/args.model/f"seed{args.seed}"
    folder.mkdir(parents=True,exist_ok=True)
    metadata = dict(model=args.model,seed=args.seed,device=device,epochs=args.epochs,batch_size=args.batch_size,
                    lr=args.lr,split_size=list(args.split_size),split_seed=SPLIT_SEED,params=sum(p.numel() for p in params),
                    cutoff_A=CUTOFF,data_sha256=file_sha(args.data),center=center.tolist(),scale=scale.tolist())
    torch.cuda.synchronize(device)
    print(args.model,args.seed,"ready",round(perf_counter()-start,2),flush=True)

    @torch.no_grad()
    def predict(chunks):
        model.eval()
        return torch.cat([model(b) for b in chunks]).cpu().numpy().astype(np.float64)*scale+center

    best, records = float("inf"),[]
    best_epoch = None
    order = hashlib.sha256()
    for epoch in range(1,args.epochs+1):
        model.train()
        for j in rng.permutation(len(batches[0])):
            batch = batches[0][j]
            opt.zero_grad(set_to_none=True)
            loss = F.mse_loss(model(batch),target[batch.ids])
            loss.backward()
            opt.step()
            order.update(ids[batch.ids].astype("<i8",copy=False).tobytes())
        scheduler.step()
        errors = np.abs(predict(batches[1])-y[va]).mean(0)
        score = float(np.mean(errors/scale))
        if not np.isfinite(score):
            raise ArithmeticError(f"Nonfinite QM9 validation at epoch {epoch}")
        records.append(dict(epoch=epoch,val_mae=dict(zip(KEYS,errors)),val_score=score,seconds=perf_counter()-start))
        if score < best:
            best,best_epoch = score,epoch
            torch.save(model.state_dict(),folder/"best.pt")
        save_json(folder/"history.json",records)
        if epoch == 1 or epoch%8 == 0 or epoch == args.epochs:
            print(args.model,args.seed,epoch,round(score,5),round(perf_counter()-start,1),flush=True)

    model.load_state_dict(torch.load(folder/"best.pt",map_location=device,weights_only=True))
    prediction = predict(batches[2])
    original = prediction.copy()
    original[:,THERMO] += atomic_ref[te]
    prediction = np.concatenate((original,prediction[:,THERMO]),axis=1)
    reference = y[te].copy()
    reference[:,THERMO] += atomic_ref[te]
    reference = np.concatenate((reference,y[te,THERMO]),axis=1)
    np.savez_compressed(folder/"test_predictions.npz",qm9_id=ids[te],pred=prediction,target=reference)
    mae = np.abs(prediction-reference).mean(0)
    save_json(folder/"metrics.json",dict(**metadata,best_epoch=best_epoch,val_score=best,test_mae=dict(zip(PROPERTY_NAMES,mae)),
              wall_seconds=perf_counter()-start,order_sha256=order.hexdigest(),checkpoint_sha256=file_sha(folder/"best.pt")))
    print(args.model,args.seed,"complete",round(perf_counter()-start,1),flush=True)


def summarize(args):
    import csv
    from statistics import mean, stdev

    ids,_,_,y,atomic_ref = arrays(args.data)
    test = split(len(ids),args.split_size)[2]
    original = y[test].copy()
    original[:,THERMO] += atomic_ref[test]
    target = np.concatenate((original,y[test,THERMO]),axis=1)
    data_hash = file_sha(args.data)
    metrics = {}
    for m in MODELS:
        for seed in SEEDS:
            path = args.out/m/f"seed{seed}"
            scores = json.loads((path/"metrics.json").read_text())
            history = json.loads((path/"history.json").read_text())
            assert (scores["seed"],scores["model"])==(seed,m) and scores["data_sha256"]==data_hash
            assert scores["checkpoint_sha256"]==file_sha(path/"best.pt")
            assert scores["best_epoch"]==min(history,key=lambda r:r["val_score"])["epoch"]
            assert len(history)==scores["epochs"]==args.epochs and scores["batch_size"]==args.batch_size
            assert scores["lr"]==LEARNING_RATES[m]
            assert scores["split_size"]==list(args.split_size)
            assert scores["cutoff_A"]==CUTOFF and scores["split_seed"]==SPLIT_SEED
            with np.load(path/"test_predictions.npz") as run:
                np.testing.assert_array_equal(run["qm9_id"],ids[test])
                np.testing.assert_array_equal(run["target"],target)
                errors = np.abs(run["pred"]-target)
            np.testing.assert_allclose(errors.mean(0),[scores["test_mae"][k] for k in PROPERTY_NAMES],atol=1e-10)
            metrics[m,seed] = scores
    for seed in SEEDS:
        assert len({metrics[m,seed]["order_sha256"] for m in MODELS})==1
    rows = []
    for key,unit in zip(PROPERTY_NAMES,PROPERTY_UNITS):
        errors = {m:[metrics[m,s]["test_mae"][key] for s in SEEDS] for m in MODELS}
        row = dict(label=key,unit=unit,**{m:mean(values) for m,values in errors.items()},
                   **{m+"_std":stdev(values) for m,values in errors.items()})
        rows.append(dict(**row,best=min(MODELS,key=lambda m:row[m])))
    with (args.out/"summary.csv").open("w",newline="") as f:
        writer = csv.DictWriter(f,fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    save_json(args.out/"summary.json",dict(rows=rows,models=list(MODELS),seeds=list(SEEDS),split_size=list(args.split_size),
              timings={m:{str(s):metrics[m,s]["wall_seconds"] for s in SEEDS} for m in MODELS}))
    print(f"Verified {len(metrics)} QM9 runs and {len(rows)} property rows.",flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model",choices=MODELS)
    parser.add_argument("--seed",type=int,choices=SEEDS,default=43)
    parser.add_argument("--data",type=Path,default=QM9)
    parser.add_argument("--out",type=Path,default=OUT)
    parser.add_argument("--split-size",type=int,nargs=3,default=DEFAULT_SPLIT)
    parser.add_argument("--epochs",type=int,default=32)
    parser.add_argument("--batch-size",type=int,default=32)
    parser.add_argument("--lr",type=float)
    parser.add_argument("--device",default="cuda:0")
    args = parser.parse_args()
    torch.set_num_threads(1)
    if args.model:
        if args.lr is None:
            args.lr = LEARNING_RATES[args.model]
        torch.manual_seed(args.seed)
        torch.cuda.set_device(args.device)
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        fit(args)
    else:
        summarize(args)
