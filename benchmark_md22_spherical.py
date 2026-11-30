"""Frozen four-channel MD22 control with the first-layer field spherically averaged about each sender."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
from time import perf_counter

from benchmark_large_training import CUTOFF, file_sha, save_json
from benchmark_md22_varpro import INDEPENDENT, INITIAL, NEW_PANEL, OUT as VARPRO, Panel
from run_quadratic_replication import PANELS, ROOT, SEEDS


OUT = ROOT / "results/md22_spherical"


def worker(args, out):
    import numpy as np
    import torch

    from benchmark_large_training import build_joint_quadratic
    from init_field_provenance import state_fingerprint
    from md22_spherical_field import SphericalAtomField
    from md22_varpro_fit import solve_readout

    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.manual_seed(args.seed)
    torch.cuda.set_device(args.device)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    data = Panel(args.panel,args.device)
    independent = args.panel == NEW_PANEL
    baseline_dir = (INDEPENDENT/"full"/f"seed{args.seed}" if independent
                    else INITIAL/args.panel/f"seed{args.seed}"/"quadratic")
    historical = json.loads((baseline_dir/"metrics.json").read_text())
    raw, linear_init = build_joint_quadratic(len(data.elements),args.seed)
    fingerprint = state_fingerprint(linear_init.state_dict())
    if (historical["initial_state_sha256"] != fingerprint or historical["data_sha256"] != file_sha(data.path)
            or historical["split_frame_sha256"] != data.split_sha):
        raise ValueError("Initialization, frame IDs or labels differ from the paired full-field run")

    config = dict(radial_order=args.radial_order,angular_order=args.angular_order,grid_step=args.grid_step)
    high_config = dict(radial_order=args.check_radial,angular_order=args.check_angular,grid_step=args.check_step)
    protocol_meta = {}
    if independent:
        protocol_path = INDEPENDENT/"protocol.json"
        protocol = json.loads(protocol_path.read_text())
        if (config != protocol["spherical_settings"] or
                any(protocol["quadrature_check"][k] != value for k,value in high_config.items()) or
                protocol["quadrature_check"]["val_ordinals"] != [0,16,31] or
                historical["variant"] != "full" or historical["bridge"] != "full" or
                historical["protocol_sha256"] != file_sha(protocol_path) or
                historical["manifest_sha256"] != file_sha(data.path.with_suffix(".json")) or
                protocol["subset_sha256"] != historical["data_sha256"]):
            raise ValueError("The full parent or its integration settings differ from the locked new-window protocol")
        protocol_meta = dict(protocol_sha256=historical["protocol_sha256"], manifest_sha256=historical["manifest_sha256"])
    def new_model(settings,state):
        model = SphericalAtomField(len(data.elements), **settings)
        model.load_state_dict(state, strict=True)
        return model.to(args.device).eval().requires_grad_(False)

    model = new_model(config,raw.state_dict())
    field_fingerprint = state_fingerprint(model.base.field.state_dict())
    if field_fingerprint != state_fingerprint(raw.base.field.state_dict()):
        raise ValueError("Radial projection changed the initial field parameters")
    parent_hash = None
    selected_step = None
    topology_hash = None
    if args.selected:
        selected_dir = baseline_dir if independent else VARPRO / args.panel / f"seed{args.seed}"
        selected_metrics = json.loads((selected_dir / "metrics.json").read_text())
        expected = {"initial_state_sha256": fingerprint, "data_sha256": file_sha(data.path),
                    "split_frame_sha256": data.split_sha, "panel": args.panel, "seed": args.seed}
        if any(selected_metrics[key] != value for key, value in expected.items()):
            raise ValueError("Selected VarPro field uses different labels, split, panel or initialization")
        parent_hash = file_sha(selected_dir / "best.pt")
        if parent_hash != selected_metrics["checkpoint_sha256"]:
            raise ValueError("Selected VarPro checkpoint checksum differs")
        parent = torch.load(selected_dir / "best.pt", map_location="cpu", weights_only=True)
        selected_step = selected_metrics["best_step"]
        if independent:
            history = json.loads((selected_dir/"history.json").read_text())
            if (len(history) != protocol["outer_updates"]+1 or
                    selected_step != int(np.argmin([h["val"]["selection_score"] for h in history])) or
                    parent["protocol_sha256"] != protocol_meta["protocol_sha256"] or
                    parent["variant"] != "full" or parent["bridge"] != "full"):
                raise ValueError("Full backbone must be the paired validation-selected checkpoint")
        if (parent["epoch"] != selected_step or parent["seed"] != args.seed
                or parent["initial_state_sha256"] != fingerprint
                or parent["elements"] != data.elements.tolist() or parent["cutoff_A"] != CUTOFF
                or parent["train_mean_eV"] != data.reference):
            raise ValueError("Selected checkpoint metadata differ from its paired run")
        model.load_state_dict(parent["state_dict"], strict=True)
        field_fingerprint = state_fingerprint(model.base.field.state_dict())
        if field_fingerprint != parent["field_sha256"]:
            raise ValueError("Loaded field differs from selected full-field checkpoint")
    plans = data.topology(model)
    if args.selected:
        import hashlib
        from extract_large_readout import radius_edges
        edge_hash = hashlib.sha256()
        for pos, plan in zip(data.xyz, plans):
            nbr = plan["neighbors"].cpu().numpy()
            mask = plan["mask"].cpu().numpy()
            atom, column = np.nonzero(mask[:, 1:])
            radial_edges = np.stack((atom, nbr[atom, column + 1]))
            reference_edges = radius_edges(pos, CUTOFF, "cpu").numpy()
            np.testing.assert_array_equal(radial_edges, reference_edges)
            edge_hash.update(reference_edges.astype("<i8", copy=False).tobytes())
            edge_hash.update(np.int64(reference_edges.shape[1]).tobytes())
        topology_hash = edge_hash.hexdigest()
        if independent and topology_hash != selected_metrics["radius_graph_sha256"]:
            raise ValueError("Projected graph differs from the paired full-field graph")
    train = data.splits["train"]
    inner = solve_readout(model,data.z,data.pos,plans,train,data.e,data.force,data.se,data.sf,
                          cache_pair_vjp=False,chunk_size=args.jacobian_chunk)
    if state_fingerprint(model.base.field.state_dict()) != field_fingerprint:
        raise ValueError("Frozen field parameters changed in the head solve")
    state = {k:v.detach().cpu() for k,v in model.state_dict().items()}
    torch.save(dict(model="field_shared",bridge="shell_average",readout="element",seed=args.seed,
                    elements=data.elements.tolist(),state_dict=state,initial_state_sha256=fingerprint,
                    field_sha256=field_fingerprint,parent_sha256=parent_hash,selected_step=selected_step,
                    cutoff_A=CUTOFF,train_mean_eV=data.reference,
                    spherical_settings=config,**protocol_meta),out/"refit.tmp")
    (out/"refit.tmp").replace(out/"refit.pt")
    ck=torch.load(out/"refit.pt", map_location="cpu", weights_only=True)
    model = new_model(config,ck["state_dict"])
    val_ids=data.splits["val"]
    check_series=np.asarray([0,len(val_ids)//2,len(val_ids)-1])
    fine = new_model(high_config,ck["state_dict"])
    mae_f=[]
    max_f=[]
    abs_e=[]
    # The three validation frames and both integration resolutions are fixed before any test evaluation.
    for i in val_ids[check_series]:
        ef=[]
        for m in (model,fine):
            p=data.pos[i].detach().requires_grad_()
            e=m(data.z,p,plans[i])
            f=-torch.autograd.grad(e,p)[0]
            ef.append((e.detach(),f.detach()))
        abs_e.append((ef[0][0]-ef[1][0]).abs().item())
        diff=(ef[0][1]-ef[1][1]).abs()
        mae_f.append(diff.mean().item())
        max_f.append(diff.max().item())
    check=dict(config=high_config,frame_idx=data.ids[val_ids[check_series]].tolist(),
               abs_delta_energy_eV=abs_e,mean_abs_delta_force_eV_A=mae_f,max_abs_delta_force_eV_A=max_f)
    metrics={}
    for split in ("train","val","test"):
        mt, e, f = data.evaluate(model,plans,split)
        metrics[split]=mt
        if split=="test":
            np.savez_compressed(out/"test_predictions.npz",frame_idx=data.ids[data.splits[split]],
                                energy_eV=e+data.reference,force_eV_A=f)
    same_metrics = None
    if not args.selected:
        full_ckpt = torch.load(baseline_dir/"refit.pt",map_location="cpu",weights_only=True)
        if file_sha(baseline_dir/"refit.pt") != historical["checkpoint_sha256"]:
            raise ValueError("Full-field frozen quadratic readout checksum mismatch")
        same_head = new_model(config,full_ckpt["state_dict"])
        if state_fingerprint(same_head.base.field.state_dict()) != field_fingerprint:
            raise ValueError("The held-fixed readout belongs to a different field")
        fine.load_state_dict(full_ckpt["state_dict"],strict=True)
        same_check=[]
        for i in val_ids[check_series]:
            ef=[]
            for m in (same_head,fine):
                p=data.pos[i].detach().requires_grad_()
                e=m(data.z,p,plans[i])
                ef.append((e.detach(),-torch.autograd.grad(e,p)[0]))
            same_check.append(dict(abs_delta_energy_eV=(ef[0][0]-ef[1][0]).abs().item(),
                                   mean_abs_delta_force_eV_A=(ef[0][1]-ef[1][1]).abs().mean().item()))
        check["unchanged_head_validation"]=same_check
        same_metrics,same_e,same_f = data.evaluate(same_head,plans,"test")
        np.savez_compressed(out/"same_head_test_predictions.npz",frame_idx=data.ids[data.splits["test"]],
                            energy_eV=same_e+data.reference,force_eV_A=same_f)
    discrepancy=abs(metrics["train"]["joint_loss"]-inner["objective"])
    if independent and (inner["n_train"] != len(train) or inner["stationarity"] > 1.e-7 or discrepancy > .001):
        raise ValueError("The train-only readout solve failed the stationarity or checkpoint replay check")
    torch.cuda.synchronize()
    save_json(out/"metrics.json",dict(panel=args.panel,seed=args.seed,data_sha256=file_sha(data.path),
              split_frame_sha256=data.split_sha,initial_state_sha256=fingerprint,field_sha256=field_fingerprint,
              checkpoint_sha256=file_sha(out/"refit.pt"),splits=metrics,train_mean_eV=data.reference,
              parent_sha256=parent_hash,selected_step=selected_step,radius_graph_sha256=topology_hash,
              field_source="selected_varpro" if args.selected else "archived_initialization",**protocol_meta,
              train_scales=dict(energy_eV=data.se,force_eV_A=data.sf),inner=inner,
              reloaded_objective_discrepancy=discrepancy,spherical_settings=config,
              validation_quadrature_check=check,unchanged_head_test=same_metrics,
              full_fitted_checkpoint_sha256=parent_hash or historical["checkpoint_sha256"],
              device=args.device,device_name=torch.cuda.get_device_name(),
              peak_MiB=torch.cuda.max_memory_allocated()/2**20,
              cpu_affinity=sorted(os.sched_getaffinity(0)),torch=str(torch.__version__)))
    print(args.panel,args.seed,"replay",discrepancy,"quadrature check",check,"test",metrics["test"],flush=True)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--panel",choices=(*PANELS,NEW_PANEL),required=True)
    p.add_argument("--seed",type=int,choices=SEEDS,required=True)
    p.add_argument("--device",default="cuda:1")
    p.add_argument("--radial-order",type=int,default=12)
    p.add_argument("--angular-order",type=int,default=16)
    p.add_argument("--grid-step",type=float,default=.08)
    p.add_argument("--check-radial",type=int,default=18)
    p.add_argument("--check-angular",type=int,default=24)
    p.add_argument("--check-step",type=float,default=.05)
    p.add_argument("--jacobian-chunk",type=int,default=7)
    p.add_argument("--selected",action="store_true",help="Freeze the full-field VarPro validation-selected backbone.")
    p.add_argument("--worker",action="store_true",help=argparse.SUPPRESS)
    args=p.parse_args()
    if args.panel == NEW_PANEL:
        if not args.selected:
            p.error(f"Use --selected to project the independently trained full field for {NEW_PANEL}")
        out = INDEPENDENT/"spherical_on_full"/f"seed{args.seed}"
    elif args.selected:
        out = VARPRO/args.panel/f"seed{args.seed}"/"spherical_refit"
    else:
        out = OUT/args.panel/f"seed{args.seed}"
    out.mkdir(exist_ok=True,parents=True)
    if args.worker:
        worker(args,out)
        import gc
        import torch
        from md22_spherical_field import quadrature
        quadrature.cache_clear()
        gc.collect()
        torch.cuda.synchronize(args.device)
        with torch.cuda.device(args.device):
            torch.cuda.empty_cache()
        print("completed and synchronized radial worker",flush=True)
        return
    if (out/"timing.json").is_file():
        raise FileExistsError(out/"timing.json")
    env=dict(os.environ,OMP_NUM_THREADS="1",MKL_NUM_THREADS="1",OPENBLAS_NUM_THREADS="1")
    with (out/"run.log").open("w") as log:
        start=perf_counter()
        subprocess.run([sys.executable,str(Path(__file__).resolve()),*sys.argv[1:],"--worker"],
                       env=env,stdout=log,stderr=subprocess.STDOUT,check=True)
        elapsed=perf_counter()-start
    save_json(out/"timing.json",dict(wall_seconds=elapsed,
              scope="Fresh process including field topology, train-only force/energy readout fit, checkpoint save/"
                    "reload, three higher-order validation geometry checks and evaluation of all splits."))
    print(args.panel,args.seed,elapsed,flush=True)


if __name__=="__main__":
    main()
