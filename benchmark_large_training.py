"""End-to-end energy/force training on a fixed split of molecular dynamics frames.

Use the NequIP environment, for example:
  OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 taskset -c 10 \
    /tmp/atom-field-nequip/bin/python benchmark_large_training.py --model nequip_l1 \
    --data data/large_benchmark/ala3.npz --output results/large_benchmark/ala3/nequip_l1
"""
import argparse
import gc
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
from time import perf_counter


EPOCHS = 16
SEED = 43
LR = 0.003
CUTOFF = 3.0


def save_json(path, obj):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(obj, indent=2, allow_nan=False) + "\n")
    tmp.replace(path)


def file_sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def build_joint_quadratic(n_elements, seed, *, channels=4):
    from init_field_provenance import reconstruct_initial_field
    from large_field_energy import build_large_field

    initial = reconstruct_initial_field(n_elements, seed, channels=channels)
    model = build_large_field(n_elements, "shared", readout="element", channels=channels)
    missing, unexpected = model.load_state_dict(initial.state_dict(), strict=False)
    if missing != ["quadratic_weights"] or unexpected or model.quadratic_weights.count_nonzero().item():
        raise ValueError("Expected the historical linear initialization plus zero quadratic coefficients")
    return model, initial


def worker(args):
    import numpy as np
    import torch

    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.manual_seed(args.seed)
    rng = np.random.default_rng(args.seed)
    torch.cuda.set_device(args.device)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    with np.load(args.data, allow_pickle=False) as arr:
        z_np, pos_np = arr["z"].copy().reshape(-1), arr["pos"].copy()
        energy_np, force_np = arr["energy"].astype(np.float64).reshape(-1), arr["force"].copy()
        splits = {s: arr[s+"_idx"].copy().astype(int) for s in ("train","val","test")}
        frame_ids = arr["frame_idx"].copy()
    tr, va, te = splits.values()
    if tuple(len(v) for v in (tr, va, te)) not in ((32, 8, 16), (256, 32, 64)):
        raise ValueError("Expected the predeclared 32/8/16 or extended 256/32/64 split.")
    assert sorted(np.concatenate([tr,va,te]).tolist()) == list(range(len(pos_np)))
    assert pos_np.shape == force_np.shape == (len(energy_np), len(z_np), 3)
    assert np.isfinite(pos_np).all() and np.isfinite(energy_np).all() and np.isfinite(force_np).all()
    assert len(set(frame_ids.tolist())) == len(frame_ids)
    ref = float(energy_np[tr].mean())
    e_scale = float(energy_np[tr].std())
    f_scale = float(np.sqrt(np.mean(force_np[tr].astype(np.float64)**2)))
    assert min(e_scale, f_scale) > 0

    # Dataset coordinates define radius membership. All geometric model operations
    # inside each forward must use the live coordinates for conservative forces.
    graphs = []
    for p in pos_np.astype(np.float64):
        delta = p[:,None,:] - p[None,:,:]
        neighbors = np.einsum("abi,abi->ab", delta, delta) < CUTOFF**2
        np.fill_diagonal(neighbors,False)
        graphs.append(torch.tensor(np.stack(neighbors.nonzero()),device=args.device))
    edge_counts = np.array([g.shape[1] for g in graphs])
    avg_neighbors = float(edge_counts[tr].mean() / len(z_np))
    species, types = np.unique(z_np,return_inverse=True)
    z = torch.tensor(types, device=args.device)
    pos = torch.tensor(pos_np, dtype=torch.float32, device=args.device)
    target_e = torch.tensor(energy_np-ref, dtype=torch.float32, device=args.device)
    target_f = torch.tensor(force_np, dtype=torch.float32, device=args.device)

    extra = {}
    initial_linear = None
    epochs, batch_size, learning_rate = EPOCHS, 1, LR
    checkpoint_info = {"model": args.model}
    if args.model.startswith("nequip_l"):
        import e3nn
        import nequip
        from nequip.data import AtomicDataDict as Keys
        from nequip_baseline import NequIPEnergy

        ell = int(args.model[-1])
        model = NequIPEnergy(len(species), avg_neighbors, CUTOFF, l_max=ell).network
        batch = torch.zeros_like(z)
        ptr = z.new_tensor([0,len(z)])
        static = {Keys.ATOM_TYPE_KEY:z[:,None], Keys.BATCH_KEY:batch, Keys.BATCH_PTR_KEY:ptr}
        def energy(coords, graph):
            return model({**static, Keys.EDGE_INDEX_KEY:graph, Keys.POSITIONS_KEY:coords})[Keys.TOTAL_ENERGY_KEY].reshape(())
        extra = dict(lmax=ell, layers=2, features=4, nequip=nequip.__version__, e3nn=e3nn.__version__,
                     cg_instructions=[len(m.instructions) for k,m in model.named_modules() if k.endswith(".tp")])
    elif args.model == "painn":
        from importlib.metadata import version
        from painn_torsion import BondPaiNN
        model = BondPaiNN(species)
        def energy(coords, graph):
            return model(coords.unsqueeze(0),z,graph.T).reshape(())
        extra = dict(layers=2, features=4, radial_bases=20, schnetpack=version("schnetpack"))
    elif args.model == "mace":
        from mace_baseline import BATCH_SIZE, EPOCHS as MACE_EPOCHS, LEARNING_RATE, MaceEnergy

        model = MaceEnergy(species, z, avg_neighbors, CUTOFF)
        epochs, batch_size = MACE_EPOCHS, BATCH_SIZE
        learning_rate = LEARNING_RATE
        extra = model.settings
    elif args.model == "freecg":
        from freecg_baseline import BATCH_SIZE, EPOCHS as FREECG_EPOCHS, LEARNING_RATE, FreeCGEnergy

        model = FreeCGEnergy(species, z, CUTOFF, e_scale)
        epochs, batch_size = FREECG_EPOCHS, BATCH_SIZE
        learning_rate = LEARNING_RATE
        extra = model.settings
    else:
        from large_field_energy import build_large_field
        if args.model == "field_quadratic":
            from init_field_provenance import state_fingerprint

            model, initial_linear = build_joint_quadratic(len(species), args.seed)
            initial_hash = state_fingerprint(initial_linear.state_dict())
            extra.update(initial_state_sha256=initial_hash,
                         initial_field_sha256=state_fingerprint(model.base.field.state_dict()),
                         initial_quadratic_model_sha256=state_fingerprint(model.state_dict()),
                         field_precision="fp32", readout_precision="fp64",
                         quadratic_initialization="zero", quadratic_parameters=model.quadratic_weights.numel())
            checkpoint_info = dict(model="field_shared", readout="element", training_model=args.model,
                                   initial_state_sha256=initial_hash)
        else:
            model = build_large_field(len(species),args.model.removeprefix("field_"))
        model.plan_device="cpu" if args.host_topology else z.device
        extra.update(topology_storage=str(model.plan_device))
        def energy(coords, graph):
            return model(z,coords,graph).reshape(())

    model = model.to(device=args.device, dtype=None if initial_linear is not None else torch.float32)
    if hasattr(model,"prepare_topology"):
        graphs = [model.prepare_topology(z,g) for g in graphs]
    params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    optimizer = torch.optim.Adam(model.parameters(),lr=learning_rate)

    def predict(i, training):
        coords = pos[i].detach().requires_grad_(True)
        e = energy(coords,graphs[i])
        f = -torch.autograd.grad(e,coords,create_graph=training)[0]
        return e, f

    def predict_batch(indices, training):
        if args.model not in ("mace", "freecg"):
            e, f = predict(int(indices[0]), training)
            return e.unsqueeze(0), f.unsqueeze(0)
        coords = pos[indices].detach().requires_grad_(True)
        e = model(coords, [graphs[i] for i in indices])
        f = -torch.autograd.grad(e.sum(), coords, create_graph=training)[0]
        return e, f

    if initial_linear is not None:
        i = int(tr[0])
        initial_linear.to(args.device).requires_grad_(False)
        coords = pos[i].detach().requires_grad_(True)
        linear_e = initial_linear(z, coords, graphs[i])
        linear_f = -torch.autograd.grad(linear_e, coords)[0]
        quad_e, quad_f = predict(i, False)
        extra["initial_parity"] = dict(
            train_frame_id=int(frame_ids[i]), linear_energy_eV=linear_e.item(), quadratic_energy_eV=quad_e.item(),
            max_abs_energy_difference_eV=(quad_e - linear_e).abs().item(),
            max_abs_force_difference_eV_A=(quad_f - linear_f).abs().max().item())
        initial_linear.cpu()
        del linear_e, linear_f, quad_e, quad_f, coords

    def score(e, f, idx):
        abs_e = np.abs(e - (energy_np[idx]-ref))
        diff_f = f.astype(np.float64) - force_np[idx]
        metrics = dict(energy_mae_eV=float(abs_e.mean()), energy_mae_meV_per_atom=float(abs_e.mean()*1000/len(z)),
                       force_mae_eV_A=float(np.abs(diff_f).mean()), force_rmse_eV_A=float(np.sqrt(np.mean(diff_f**2))),
                       selection_score=float(abs_e.mean()/e_scale + np.abs(diff_f).mean()/f_scale))
        if initial_linear is not None:
            metrics.update(energy_rmse_eV=float(np.sqrt(np.mean(abs_e**2))),
                           joint_objective=float(np.mean((abs_e/e_scale)**2) + np.mean((diff_f/f_scale)**2)))
        return metrics

    def evaluate(idx):
        model.eval()
        e_list, f_list = [], []
        for start in range(0,len(idx),batch_size):
            e,f = predict_batch(idx[start:start+batch_size],False)
            e_list.append(e.detach()); f_list.append(f.detach())
        es,fs = torch.cat(e_list).cpu().numpy(),torch.cat(f_list).cpu().numpy()
        return score(es,fs,idx), es, fs

    history = []
    best_score = float("inf")
    order = hashlib.sha256()
    start = perf_counter()
    for epoch in range(1,epochs+1):
        model.train()
        ids = rng.permutation(tr)
        order.update(frame_ids[ids].astype("<i8").tobytes())
        losses = []
        for left in range(0,len(ids),batch_size):
            indices = ids[left:left+batch_size]
            optimizer.zero_grad(set_to_none=True)
            e, f = predict_batch(indices, True)
            loss = ((e-target_e[indices])/e_scale).square().mean() + ((f-target_f[indices])/f_scale).square().mean()
            loss.backward()
            optimizer.step()
            losses.append(loss.detach())
        mean_loss = torch.stack(losses).mean().item()
        if not np.isfinite(mean_loss):
            raise ArithmeticError(f"Nonfinite training objective, epoch {epoch}")
        val,_,_ = evaluate(va)
        history.append(dict(epoch=epoch, train_objective=mean_loss, val=val))
        if val["selection_score"] < best_score:
            best_score = val["selection_score"]
            selected = dict(state_dict=model.state_dict(),epoch=epoch,**checkpoint_info,seed=args.seed,
                            elements=species.tolist(),train_mean_eV=ref,cutoff_A=CUTOFF)
            torch.save(selected,args.output/"best.tmp")
            (args.output/"best.tmp").replace(args.output/"best.pt")
        save_json(args.output/"history.json",history)
        print(f"epoch {epoch:2} val E/F {val['energy_mae_eV']:.6g} {val['force_mae_eV_A']:.6g}",flush=True)
    fit_seconds = perf_counter()-start
    ck = torch.load(args.output/"best.pt",map_location=args.device,weights_only=True)
    model.load_state_dict(ck["state_dict"])
    if initial_linear is not None:
        reference = initial_linear.base.field.state_dict()
        field_deltas = {k: (p.detach().cpu() - reference[k]).double().norm().item()
                        for k, p in model.base.field.named_parameters()}
        extra["selected_parameter_changes"] = dict(
            field_parameter_delta_l2=field_deltas,
            field_delta_l2=float(np.linalg.norm(list(field_deltas.values()))),
            quadratic_delta_l2=model.quadratic_weights.detach().norm().item())
    train,_,_ = evaluate(tr)
    val,_,_ = evaluate(va)
    test,energies,forces = evaluate(te)
    assert abs(val["selection_score"]-best_score) < 1e-4
    baseline = score(np.zeros(len(te)),np.zeros_like(force_np[te]),te)
    np.savez_compressed(args.output/"test_predictions.npz",frame_idx=frame_ids[te],
                        energy_eV=ref+energies.astype(np.float64), force_eV_A=forces)
    result = dict(model=args.model,data=str(args.data),data_sha256=file_sha(args.data),seed=args.seed,
                  species=species.tolist(),atoms=len(z),split_size={s:len(ids) for s,ids in splits.items()},
                  train_mean_eV=ref,train_energy_std_eV=e_scale,train_force_rms_eV_A=f_scale,
                  cutoff_A=CUTOFF,edge_counts=[int(i) for i in edge_counts],
                  avg_train_neighbors=avg_neighbors,epochs=epochs,updates=((len(tr)+batch_size-1)//batch_size)*epochs,batch_size=batch_size,
                  adam_lr=learning_rate,selected_epoch=ck["epoch"],params=params,settings=extra,
                  train=train,val=val,test=test,test_mean_energy_zero_force=baseline,fit_wall_s=fit_seconds,
                  peak_tensor_MiB=torch.cuda.max_memory_allocated()/2**20,
                  torch=str(torch.__version__),device=args.device,device_name=torch.cuda.get_device_name(args.device),
                  fp32_tf32=False,cpu_affinity=sorted(os.sched_getaffinity(0)),
                  checkpoint_sha256=file_sha(args.output/"best.pt"),train_order_sha256=order.hexdigest())
    save_json(args.output/"metrics.json",result)
    print(f"Selected epoch {ck['epoch']}, test {test}",flush=True)
    # Unload scripted modules and autograd graphs before interpreter teardown.
    del ck, model, optimizer
    gc.collect()
    torch.cuda.synchronize()


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model",choices=("nequip_l1","nequip_l2","nequip_l3","painn","mace","freecg","field_shared","field_distinct","field_quadratic"),required=True)
    parser.add_argument("--data",type=Path,required=True)
    parser.add_argument("--output",type=Path,required=True)
    parser.add_argument("--device",default="cuda:0")
    parser.add_argument("--seed",type=int,default=SEED)
    parser.add_argument("--host-topology",action="store_true",help="Store field topology indices in host RAM and stream each geometry to the GPU.")
    parser.add_argument("--worker",action="store_true",help=argparse.SUPPRESS)
    args=parser.parse_args()
    args.output.mkdir(parents=True,exist_ok=True)
    if args.worker:
        worker(args)
    else:
        command=[sys.executable,str(Path(__file__).resolve()),"--worker","--model",args.model,
                 "--data",str(args.data),"--output",str(args.output),"--device",args.device,"--seed",str(args.seed)]
        if args.host_topology:
            command.append("--host-topology")
        env=dict(os.environ,OMP_NUM_THREADS="1",MKL_NUM_THREADS="1",OPENBLAS_NUM_THREADS="1")
        with (args.output/"run.log").open("w") as log:
            start=perf_counter()
            subprocess.run(command,stdout=log,stderr=subprocess.STDOUT,check=True,env=env)
            wall=perf_counter()-start
        save_json(args.output/"timing.json",dict(wall_seconds=wall,command=command,
                  scope="Fresh process start to exit: import, data loading, graph and model setup, full energy+force training, "
                        "validation per epoch, save/reload selected checkpoint, evaluate train/validation/test and write predictions."))
        print(args.model, wall,flush=True)


if __name__ == "__main__":
    main()
