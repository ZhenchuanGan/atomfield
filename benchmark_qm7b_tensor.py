"""Matched small-sample QM7b full-tensor experiments. Run with the SchNetPack environment."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
from time import perf_counter


ROOT = Path(__file__).resolve().parent
OUT = ROOT / "results/qm7b_tensor"
DATA = ROOT / "data/qm7b_polarizability.npz"
SEEDS = (43, 44, 45)
BATCH = 8
EPOCHS = 24
LR = 0.003


def save_json(path, obj):
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(obj, indent=2, allow_nan=False) + "\n")
    temp.replace(path)


def dataset():
    import numpy as np
    with np.load(DATA) as data:
        orig_ids = data["id"]
        subset = np.random.default_rng(42).permutation(len(orig_ids))[:1152]
        ids, numbers, coords, alpha = (data[k][subset] for k in ("id", "z", "pos", "alpha"))
    train, val, test = np.split(np.arange(len(ids)), [512, 640])
    split_path = OUT / "split.npz"
    if split_path.exists():
        with np.load(split_path) as old:
            for name, idx in (("train",train), ("val",val), ("test",test)):
                np.testing.assert_array_equal(old[name], ids[idx])
    else:
        OUT.mkdir(exist_ok=True, parents=True)
        np.savez(split_path, train=ids[train], val=ids[val], test=ids[test])
    species = np.unique(numbers[train])
    species = species[species != 0]
    assert np.array_equal(np.unique(numbers), np.r_[0, species])
    counts = np.stack([(numbers == z).sum(1) for z in species], axis=1)
    return ids, numbers, coords, alpha, species, counts, (train,val,test)


def pack(numbers, coords, species, device):
    import numpy as np
    import torch
    types, positions, mol, edges = [], [], [], []
    offset = 0
    for m, (z, pos) in enumerate(zip(numbers, coords)):
        keep = z != 0
        p = pos[keep]
        positions.append(p)
        types.append(np.searchsorted(species, z[keep]))
        mol.append(np.full(len(p), m))
        distance2 = np.square(p[:, None] - p[None, :]).sum(-1)
        members = distance2 < 9.
        np.fill_diagonal(members, False)
        edges.append(np.stack(np.nonzero(members)) + offset)
        offset += len(p)
    z = torch.as_tensor(np.concatenate(types), device=device)
    pos = torch.as_tensor(np.concatenate(positions), dtype=torch.float32, device=device)
    edges = torch.as_tensor(np.concatenate(edges, axis=1), device=device)
    batch = torch.as_tensor(np.concatenate(mol), device=device)
    return z, pos, edges, batch


def irreps(tensor):
    import torch
    # Parallel atom sums can accumulate symmetric entries in different FP32 orders.
    tensor = .5 * (tensor + tensor.transpose(-1,-2))
    iso = tensor.diagonal(dim1=-2, dim2=-1).mean(-1)
    eye = torch.eye(3, device=tensor.device, dtype=tensor.dtype)
    return iso, tensor - iso[..., None, None] * eye


def rotate(pack_args):
    import torch
    z, pos, graph, mol = pack_args
    generator = torch.Generator().manual_seed(931)
    mats, _ = torch.linalg.qr(torch.randn(int(mol.max())+1,3,3,generator=generator,dtype=torch.float64))
    mats[:,:,0] *= torch.linalg.det(mats)[:,None]
    shifts = torch.randn(len(mats),3,generator=generator,dtype=torch.float64).to(pos)
    mats = mats.to(pos)
    transformed = (mats[mol] @ pos.unsqueeze(-1)).squeeze(-1) + shifts[mol]
    return (z, transformed, graph, mol), mats


def build(family, mode, species, *, field_channels=4, head_hidden=None):
    import torch
    from torch import nn
    if family == "painn":
        from qm7b_painn_tensor import PaiNNPolarizability, PaiNNTensorFeatures
        cls = PaiNNPolarizability if mode == "trained" else PaiNNTensorFeatures
        return cls(len(species), atomic_numbers=species)
    from qm7b_field_tensor import FieldTensorFeatures
    features = FieldTensorFeatures(len(species), channels=field_channels)
    if mode == "frozen":
        return features

    class FieldPolarizability(nn.Module):
        def __init__(self):
            super().__init__()
            self.features = features
            hidden = field_channels if head_hidden is None else head_hidden
            self.head = nn.Sequential(nn.Linear(field_channels,hidden), nn.SiLU(),
                                      nn.Linear(hidden,field_channels+1))

        def forward(self, z, pos, graph, mol):
            h, t = self.features(z,pos,graph,mol)
            scalar, gates = self.head(h).split([1,field_channels], dim=-1)
            atom = scalar[:,:,None] * torch.eye(3,device=h.device,dtype=h.dtype)
            atom = atom + (gates[:,:,None,None] * t).sum(1)
            return atom.new_zeros((int(mol[-1])+1,3,3)).index_add(0,mol,atom)

    return FieldPolarizability()


def run(args, folder):
    import numpy as np
    import torch
    from qm7b_tensor_metrics import score, training_gap_threshold
    from init_field_provenance import state_fingerprint

    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.manual_seed(args.seed)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    if args.device.startswith("cuda"):
        torch.cuda.set_device(args.device)
        torch.cuda.reset_peak_memory_stats()
    ids, numbers, coords, alpha, species, counts, splits = dataset()
    tr, va, te = splits
    gap = training_gap_threshold(alpha[tr])
    feature_only = args.mode in ("frozen", "refit")
    model = build(args.family,"frozen" if feature_only else "trained",species,
                  field_channels=args.field_channels, head_hidden=args.head_hidden).to(args.device)
    initial_features = model if feature_only else model.features
    extra = {"initial_feature_sha256": state_fingerprint(initial_features.state_dict())}
    if args.mode == "refit":
        parent = folder.parents[1]/"trained"/f"seed{args.seed}"
        previous = json.loads((parent/"metrics.json").read_text())
        ck = torch.load(parent/"best.pt", map_location="cpu", weights_only=True)
        if (previous["family"] != args.family or previous["seed"] != args.seed
                or previous["best_epoch"] != ck["selected_epoch"] or ck["species"] != species.tolist()
                or previous.get("field_channels",4) != args.field_channels
                or previous.get("head_hidden",4) != args.head_hidden
                or previous["data_sha256"] != hashlib.sha256(DATA.read_bytes()).hexdigest()
                or previous["split_sha256"] != hashlib.sha256((OUT/"split.npz").read_bytes()).hexdigest()):
            raise ValueError("The selected backbone and current split do not match")
        state = {k.removeprefix("features."):v for k,v in ck["model"].items() if k.startswith("features.")}
        model.load_state_dict(state, strict=True)
        if not all(torch.equal(v.cpu(),state[k]) for k,v in model.state_dict().items()):
            raise ValueError("Feature checkpoint reload changed a tensor")
        extra.update(parent_sha256=hashlib.sha256((parent/"best.pt").read_bytes()).hexdigest(),
                     parent_epoch=ck["selected_epoch"])
    blocks = [slice(i,i+BATCH) for i in range(0,len(ids),BATCH)]
    graphs = [pack(numbers[b],coords[b],species,args.device) for b in blocks]
    edge_hash = hashlib.sha256()
    for _,_,e,_ in graphs:
        edge_hash.update(e.cpu().numpy().astype("<i8").tobytes())
    if args.family == "field":
        extractor = model.features if args.mode == "trained" else model
        graphs = [(z,p,extractor.prepare(z,e,m),m) for z,p,e,m in graphs]
    test_block = te[0]//BATCH
    rotated, rotation = rotate(graphs[test_block])
    rot = rotation.double().cpu().numpy()
    xc = np.column_stack((np.ones(len(ids)),counts))
    iso_ref = np.trace(alpha,axis1=1,axis2=2)/3
    t_ref = alpha - iso_ref[:,None,None] * np.eye(3)
    comp_weights = np.linalg.lstsq(xc[tr],iso_ref[tr],rcond=None)[0]
    base = xc @ comp_weights
    control = score(base[te,None,None]*np.eye(3),alpha[te],gap_threshold=gap)
    se = float(np.sqrt(np.mean((iso_ref[tr]-base[tr])**2)))
    st = float(np.sqrt(np.mean(np.sum(t_ref[tr]**2,axis=(1,2)))))
    if feature_only:
        from qm7b_tensor_ridge import fit_frozen
        xs, ts = [], []
        model.eval().requires_grad_(False)
        with torch.no_grad():
            for g in [*graphs,rotated]:
                z,p,graph,m = g
                h,t = model(*g)
                slot = m*len(species)+z
                x0 = h.double().new_zeros(BATCH*len(species),h.shape[1]).index_add_(0,slot,h.double())
                x2 = t.double().new_zeros(BATCH*len(species),t.shape[1],3,3).index_add_(0,slot,t.double())
                xs.append(x0.reshape(BATCH,-1).cpu().numpy())
                ts.append(x2.reshape(BATCH,-1,3,3).cpu().numpy())
        ix = np.r_[np.arange(len(ids)),te[:BATCH]]
        predictions, extra["fit"] = fit_frozen(counts[ix],np.concatenate(xs),np.concatenate(ts),alpha[ix],tr,va)
        rotated_pred = predictions[len(ids):]
        pred = predictions[:len(ids)]
        ck = dict(model=model.state_dict(),species=species.tolist(),family=args.family,
                  field_channels=args.field_channels,head_hidden=args.head_hidden)
        torch.save(ck,folder/"features.pt")
    else:
        model.train()
        optimizer = torch.optim.Adam(model.parameters(),lr=LR)
        eye = torch.eye(3,device=args.device)
        residual = torch.as_tensor((iso_ref-base)/se,dtype=torch.float32,device=args.device)
        labels = torch.as_tensor(t_ref/st,dtype=torch.float32,device=args.device)
        with torch.no_grad():
            # Normalize each head's initial molecular outputs on the first 64 training structures.
            s0,t0 = irreps(torch.cat([model(*g) for g in graphs[:8]]))
            scalar_scale = max(.01,s0.square().mean().sqrt().item())
            tensor_scale = max(.01,t0.square().sum((-2,-1)).mean().sqrt().item())

        def predict(g,baseline):
            s,t=irreps(model(*g))
            b=torch.as_tensor(baseline,device=s.device,dtype=s.dtype)
            return (b+se*s/scalar_scale)[:,None,None]*eye+st*t/tensor_scale

        def evaluate(indices):
            model.eval()
            with torch.no_grad():
                return torch.cat([predict(graphs[i//BATCH],base[i:i+BATCH])
                                    for i in indices[::BATCH]]).double().cpu().numpy()

        rng = np.random.default_rng(args.seed)
        order_hash = hashlib.sha256()
        history = []
        best = float("inf")
        for epoch in range(EPOCHS+1):
            if epoch:
                model.train()
                order = rng.permutation(len(tr)//BATCH)
                order_hash.update(order.astype("<i8").tobytes())
                for k in order:
                    optimizer.zero_grad(set_to_none=True)
                    s,t=irreps(model(*graphs[k]))
                    loss=(s/scalar_scale-residual[blocks[k]]).square().mean()
                    loss=loss+(t/tensor_scale-labels[blocks[k]]).square().sum((-2,-1)).mean()
                    loss.backward()
                    optimizer.step()
            val = score(evaluate(va),alpha[va],gap_threshold=gap)
            sel=val["iso_mae"]/se+val["aniso_frob_mae"]/st
            if not np.isfinite(sel):
                raise ArithmeticError(f"nonfinite validation score at epoch {epoch}")
            history.append(dict(epoch=epoch,selection=sel,**val))
            if sel<best:
                best=sel
                best_epoch=epoch
                state={k:v.detach().cpu().clone() for k,v in model.state_dict().items()}
            if epoch % 4 == 0:
                print("epoch",epoch,round(sel,4),flush=True)
        ck=dict(model=state,selected_epoch=best_epoch,species=species.tolist(),
                scalar_scale=scalar_scale,tensor_scale=tensor_scale,iso_target_scale=se,
                aniso_target_scale=st,composition=comp_weights.tolist(),family=args.family,
                field_channels=args.field_channels,head_hidden=args.head_hidden)
        torch.save(ck,folder/"best.pt")
        model.load_state_dict(torch.load(folder/"best.pt",map_location=args.device,weights_only=True)["model"])
        pred=np.concatenate([evaluate(idx) for idx in splits])
        with torch.no_grad():
            rotated_pred=predict(rotated,base[te[:BATCH]]).double().cpu().numpy()
        np.testing.assert_allclose(best,score(pred[va],alpha[va],gap_threshold=gap)["iso_mae"]/se+
            score(pred[va],alpha[va],gap_threshold=gap)["aniso_frob_mae"]/st,atol=1e-4)
        extra.update(epochs=EPOCHS,updates=EPOCHS*len(tr)//BATCH,lr=LR,best_epoch=best_epoch,
                     train_order_sha256=order_hash.hexdigest())
        save_json(folder/"history.json",history)

    transformed_ref=rot @ pred[te[:BATCH]] @ rot.transpose(0,2,1)
    covariance_error=float(np.max(np.abs(transformed_ref-rotated_pred)))
    relative_cov=float(np.linalg.norm(transformed_ref-rotated_pred)/np.linalg.norm(transformed_ref))
    if relative_cov>1e-4:
        raise ArithmeticError(f"Tensor rotation test failed: {relative_cov}")
    results={k:score(pred[idx],alpha[idx],gap_threshold=gap) for k,idx in zip(("train","val","test"),splits)}
    np.savez_compressed(folder/"test_predictions.npz",id=ids[te],alpha_pred=pred[te],
                        rotation=rot,rotated_pred=rotated_pred)
    if args.device.startswith("cuda"):
        torch.cuda.synchronize()
    save_json(folder/"metrics.json",dict(family=args.family,mode=args.mode,seed=args.seed,
              split_sha256=hashlib.sha256((OUT/"split.npz").read_bytes()).hexdigest(),
              data_sha256=hashlib.sha256(DATA.read_bytes()).hexdigest(),radius_graph_sha256=edge_hash.hexdigest(),
              counts_control=control,target_scales=[se,st],gap_threshold=gap,cutoff_A=3.,species=species.tolist(),
              n_parameters=sum(p.numel() for p in model.parameters()),batch=BATCH,
              field_channels=args.field_channels,head_hidden=args.head_hidden,
              device_name=torch.cuda.get_device_name() if args.device.startswith("cuda") else "cpu",
              cpu_affinity=sorted(os.sched_getaffinity(0)),max_rotation_error=covariance_error,
              relative_rotation_error=relative_cov,
              peak_MiB=torch.cuda.max_memory_allocated()/2**20 if args.device.startswith("cuda") else None,
              scores=results,**extra))
    print(results["test"],flush=True)


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--family",choices=("field","painn"),required=True)
    ap.add_argument("--mode",choices=("frozen","trained","refit"),required=True)
    ap.add_argument("--seed",type=int,choices=SEEDS,required=True)
    ap.add_argument("--device",default="cuda:0")
    ap.add_argument("--field-channels",type=int,default=4)
    ap.add_argument("--head-hidden",type=int,help="Width of the AtomField readout hidden layer; defaults to its channel count.")
    ap.add_argument("--worker",action="store_true",help=argparse.SUPPRESS)
    args=ap.parse_args()
    if args.head_hidden is None:
        args.head_hidden = args.field_channels
    if min(args.field_channels, args.head_hidden) < 1:
        ap.error("Widths must be positive.")
    model_dir = OUT/args.family
    if (args.field_channels,args.head_hidden) != (4,4):
        if args.family != "field":
            ap.error("Field and head widths apply only to AtomField.")
        model_dir = ROOT/"results/qm7b_capacity"/f"field_c{args.field_channels}_h{args.head_hidden}"
    folder=model_dir/args.mode/f"seed{args.seed}"
    folder.mkdir(parents=True,exist_ok=True)
    if args.worker:
        run(args,folder)
        return
    if (folder/"timing.json").exists():
        raise FileExistsError(f"Measured output already exists at {folder}")
    env=dict(os.environ,OMP_NUM_THREADS="1",MKL_NUM_THREADS="1",OPENBLAS_NUM_THREADS="1")
    with (folder/"run.log").open("w") as log:
        start=perf_counter()
        subprocess.run([sys.executable,str(Path(__file__).resolve()),*sys.argv[1:],"--worker"],
                       env=env,stdout=log,stderr=subprocess.STDOUT,check=True)
        elapsed=perf_counter()-start
    timing = dict(wall_seconds=elapsed,
                  scope="Fresh worker launch to exit, includes imports, all graph setup, fit, validation, checkpoint writes, split evaluation, covariance check and output.")
    if args.mode == "refit":
        parent = model_dir/"trained"/f"seed{args.seed}"/"timing.json"
        timing["cumulative_wall_seconds"] = json.loads(parent.read_text())["wall_seconds"] + elapsed
    save_json(folder/"timing.json", timing)
    print(args.family,args.mode,args.seed,round(elapsed,2),flush=True)


if __name__=="__main__":
    main()
