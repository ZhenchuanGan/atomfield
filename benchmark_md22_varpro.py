"""Optimize the molecular field against a profiled, full-training-set energy/force loss."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
from time import perf_counter

from benchmark_large_training import CUTOFF, file_sha, save_json
from prepare_large_benchmark import RMD17_FILES
from run_quadratic_replication import DATA, PANELS, ROOT, SEEDS


OUT = ROOT / "results/md22_varpro"
RMD17_OUT = ROOT / "results/rmd17_varpro"
INITIAL = ROOT / "results/initial_readout"
STEPS = 8
LR = .003
INDEPENDENT = ROOT / "results/md22_independent"
NEW_PANEL = "ala3_temporal_256"
ADDITIONAL_PANELS = ("dha_256", "atat_256", "atat_cgcg_256", "buckyball_256")
RMD17_PANELS = tuple(f"{name}_256" for name in RMD17_FILES)


class Panel:
    def __init__(self, name, device):
        import numpy as np
        import torch
        self.name, self.path, self.device = name, DATA/f"{name}.npz", device
        with np.load(self.path) as data:
            self.xyz, self.force, energy, self.ids = (data[k] for k in ("pos","force","energy","frame_idx"))
            self.elements, kinds, self.counts = np.unique(data["z"],return_inverse=True,return_counts=True)
            self.splits = {s:data[s+"_idx"] for s in ("train","val","test")}
        tr = self.splits["train"]
        assert [len(idx) for idx in self.splits.values()] == [256,32,64]
        assert np.array_equal(np.sort(np.concatenate(list(self.splits.values()))),np.arange(len(energy)))
        self.reference = float(energy[tr].mean())
        self.e = energy-self.reference
        self.se, self.sf = float(self.e[tr].std()),float(np.sqrt((self.force[tr]**2).mean()))
        self.z = torch.as_tensor(kinds,device=device)
        self.pos = torch.as_tensor(self.xyz,device=device,dtype=torch.float32)
        self.e_gpu = torch.as_tensor(self.e,device=device)
        self.f_gpu = torch.as_tensor(self.force,device=device)
        self.split_sha = {s:hashlib.sha256(self.ids[idx].astype("<i8").tobytes()).hexdigest()
                          for s,idx in self.splits.items()}

    def topology(self, model, *, record_graph=False):
        from extract_large_readout import radius_edges
        cutoff = model.base.field.cutoff
        if not record_graph:
            return [model.prepare_topology(self.z,radius_edges(p,cutoff,self.device)) for p in self.xyz]
        import numpy as np
        digest = hashlib.sha256()
        plans = []
        for pos in self.xyz:
            edges = radius_edges(pos,cutoff,"cpu")
            digest.update(edges.numpy().astype("<i8", copy=False).tobytes())
            digest.update(np.asarray([edges.shape[1]], dtype="<i8").tobytes())
            plans.append(model.prepare_topology(self.z, edges))
        self.graph_sha = digest.hexdigest()
        return plans

    def evaluate(self, model, plans, split, *, outer_gradient=False):
        import numpy as np
        import torch
        from fit_large_readout import scores
        idx = self.splits[split]
        energy, force = [], []
        for i in idx:
            p = self.pos[i].detach().requires_grad_()
            e = model(self.z,p,plans[i])
            f = -torch.autograd.grad(e,p,create_graph=outer_gradient)[0]
            if outer_gradient:
                loss = ((e-self.e_gpu[i])/self.se).square() + ((f-self.f_gpu[i])/self.sf).square().mean()
                (loss/len(idx)).backward()
            energy.append(e.detach())
            force.append(f.detach())
        energy = torch.stack(energy).double().cpu().numpy()
        force = torch.stack(force).cpu().numpy()
        metrics = scores(energy,force,self.e[idx],self.force[idx],self.se,self.sf)
        if not np.isfinite(metrics["joint_loss"]):
            raise ArithmeticError(f"Nonfinite {split} objective")
        return metrics,energy,force


def fit_profiled_field(panel, model, plans, folder, seed, original_hash, *,
                       cache_pair_vjp=True, initial_run=None, checkpoint_config=None, steps=STEPS,
                       min_updates=0, patience=None):
    """Alternate the historical quadratic fit with full-training-set field updates."""
    import numpy as np
    import torch
    from init_field_provenance import state_fingerprint
    from md22_varpro_fit import solve_readout

    if checkpoint_config is None:
        checkpoint_config = {}
    field = model.base.field
    field0 = {k:v.detach().cpu().clone() for k,v in field.named_parameters()}
    optimizer = torch.optim.Adam(field.parameters(),lr=LR)
    solves = []
    best_score = float("inf")
    for step in range(steps+1):
        if step:
            optimizer.step()
        model.requires_grad_(False)
        inner = solve_readout(model,panel.z,panel.pos,plans,panel.splits["train"],panel.e,panel.force,
                              panel.se,panel.sf,cache_pair_vjp=cache_pair_vjp)
        field_hash = state_fingerprint(field.state_dict())
        val,_,_ = panel.evaluate(model,plans,"val")
        if step == 0 and initial_run is not None:
            for k,atol in (("force_mae_eV_A",.001),("energy_mae_eV",.003)):
                np.testing.assert_allclose(val[k],initial_run["splits"]["val"][k],rtol=.002,atol=atol)
        if val["selection_score"] < best_score:
            best_score = val["selection_score"]
            best_step = step
            ck = dict(model="field_shared",readout="element",epoch=step,seed=seed,
                      training_model="profiled_quadratic",elements=panel.elements.tolist(),
                      train_mean_eV=panel.reference,cutoff_A=model.base.field.cutoff,initial_state_sha256=original_hash,
                      field_sha256=field_hash,state_dict=model.state_dict(),**checkpoint_config)
            torch.save(ck,folder/"best.tmp")
            (folder/"best.tmp").replace(folder/"best.pt")
            if step == 0:
                torch.save(ck,folder/"step0.pt")
        stopped = patience is not None and step >= min_updates and step - best_step >= patience
        update_again = step < steps and not stopped
        optimizer.zero_grad(set_to_none=True)
        field.requires_grad_(update_again)
        train,_,_ = panel.evaluate(model,plans,"train",outer_gradient=update_again)
        grad_norm = None
        if update_again:
            grad_norm = float(torch.stack([p.grad.detach().double().norm() for p in field.parameters()]).norm())
            if not np.isfinite(grad_norm):
                raise ArithmeticError("Non-finite profiled field gradient")
        distance = float(np.sqrt(sum(float((p.detach().cpu()-field0[k]).double().square().sum())
                                     for k,p in field.named_parameters())))
        solves.append(dict(step=step,inner=inner,field_sha256=field_hash,field_delta_l2=distance,
                           profiled_gradient_norm=grad_norm,train=train,val=val))
        save_json(folder/"history.json",solves)
        print(step,"joint",round(train["joint_loss"],6),"val force",round(val["force_mae_eV_A"],6),
              "gradient",grad_norm,flush=True)
        if stopped:
            break
    return best_step, best_score, solves


def worker(args, folder, *, confirmation_protocol=None):
    import numpy as np
    import torch
    from benchmark_large_training import build_joint_quadratic
    from init_field_provenance import state_fingerprint

    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.manual_seed(args.seed)
    torch.cuda.set_device(args.device)
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=False
    panel = Panel(args.panel,args.device)
    model, original = build_joint_quadratic(len(panel.elements),args.seed)
    original_hash = state_fingerprint(original.state_dict())
    checkpoint_config = {}
    run_config = {}
    initial_run = None
    steps, min_updates, patience = STEPS, 0, None
    selection = "Minimum validation E_MAE/se+F_MAE/sf among step zero and eight profiled outer updates."
    if args.variant:
        protocol_path = confirmation_protocol or INDEPENDENT / "protocol.json"
        protocol = json.loads(protocol_path.read_text())
        if confirmation_protocol:
            if args.panel not in protocol["panels"].values():
                raise ValueError("Panel is absent from the confirmation protocol")
            steps, min_updates, patience = (protocol[k] for k in ("outer_updates","min_updates","patience"))
            if not (0 <= min_updates <= steps and patience > 0):
                raise ValueError("Invalid early stopping schedule in the confirmation protocol")
            run_config.update(max_updates=steps, min_updates=min_updates, patience=patience)
            selection = "Earliest minimum validation E_MAE/se+F_MAE/sf among completed steps including initialization."
        elif args.panel != protocol["panel"] or STEPS != protocol["outer_updates"]:
            raise ValueError("Panel or training budget differs from the independent experiment protocol")
        if (args.seed not in protocol["seeds"] or args.variant not in protocol["variants"]
                or LR != protocol["adam_lr"] or CUTOFF != protocol["cutoff_A"]):
            raise ValueError("Run configuration differs from the experiment protocol")
        manifest = json.loads(panel.path.with_suffix(".json").read_text())
        locked_subset = protocol["subset_sha256"][args.panel] if confirmation_protocol else protocol["subset_sha256"]
        if (file_sha(panel.path) != manifest["subset_sha256"] or manifest["subset_sha256"] != locked_subset
                or (confirmation_protocol and manifest["name"] != args.panel)
                or panel.split_sha != manifest["split_frame_sha256"]):
            raise ValueError("New trajectory sample differs from its prepared manifest")
        expected = state_fingerprint(model.base.field.state_dict())
        expected_model = state_fingerprint(model.state_dict()) if confirmation_protocol else None
        if args.variant == "spherical":
            from md22_spherical_field import SphericalAtomField
            settings = protocol["spherical_settings"]
            projected = SphericalAtomField(len(panel.elements), **settings)
            projected.load_state_dict(model.state_dict(), strict=True)
            model = projected
            checkpoint_config.update(bridge="shell_average", spherical_settings=settings)
        else:
            checkpoint_config["bridge"] = "full"
        if state_fingerprint(model.base.field.state_dict()) != expected:
            raise ValueError("Constructing the variant changed the starting field")
        if confirmation_protocol:
            if expected_model != state_fingerprint(model.state_dict()):
                raise ValueError("Bridge changed the matched initialization")
            checkpoint_config.update(initial_field_sha256=expected, initial_model_sha256=expected_model)
        checkpoint_config.update(variant=args.variant, protocol_sha256=file_sha(protocol_path))
        run_config.update(checkpoint_config, manifest_sha256=file_sha(panel.path.with_suffix(".json")))
    elif args.panel in (*ADDITIONAL_PANELS, *RMD17_PANELS):
        manifest_path = panel.path.with_suffix(".json")
        manifest = json.loads(manifest_path.read_text())
        if manifest["subset_sha256"] != file_sha(panel.path) or manifest["name"] != args.panel:
            raise ValueError("Trajectory subset differs from its preparation manifest")
        run_config["manifest_sha256"] = file_sha(manifest_path)
    else:
        source = INITIAL/args.panel/f"seed{args.seed}"/"quadratic"
        initial_run = json.loads((source/"metrics.json").read_text())
        if (original_hash != initial_run["initial_state_sha256"] or
            file_sha(panel.path) != initial_run["data_sha256"] or panel.split_sha != initial_run["split_frame_sha256"]):
            raise ValueError("Historical comparison uses a different initialization or dataset")
        run_config["baseline_checkpoint_sha256"] = file_sha(source/"refit.pt")
    model.to(args.device).requires_grad_(False)
    plans = panel.topology(model, record_graph=bool(args.variant))
    if args.variant:
        run_config["radius_graph_sha256"] = panel.graph_sha
    if confirmation_protocol:
        checkpoint_config.update(radius_graph_sha256=panel.graph_sha, data_sha256=manifest["subset_sha256"],
                                 split_frame_sha256=panel.split_sha)
    best_step, best_score, solves = fit_profiled_field(
        panel, model, plans, folder, args.seed, original_hash, cache_pair_vjp=args.variant != "spherical",
        initial_run=initial_run, checkpoint_config=checkpoint_config,
        steps=steps, min_updates=min_updates, patience=patience,
    )
    field = model.base.field
    ck = torch.load(folder/"best.pt",map_location=args.device,weights_only=True)
    from export_large_quadratic import load_model
    model = load_model(ck,args.device)
    if confirmation_protocol and args.variant == "spherical":
        from validate_md22_spherical import compare_selected_quadrature
        run_config["validation_quadrature_check"] = compare_selected_quadrature(
            model, panel, plans, protocol["spherical_settings"], protocol["quadrature_check"])
    results = {}
    for split in panel.splits:
        results[split],pe,pf = panel.evaluate(model,plans,split)
        if split == "test":
            np.savez_compressed(folder/"test_predictions.npz",frame_idx=panel.ids[panel.splits["test"]],
                                energy_eV=pe+panel.reference,force_eV_A=pf)
    replay = results["val"]["selection_score"]
    if not np.isclose(replay,best_score,rtol=.001,atol=1e-5):
        # CUDA reductions in the FP32 field can change their summation order.
        # A large FP64 readout can amplify that field noise into energy jitter.
        if not all(torch.equal(value, model.state_dict()[key]) for key, value in ck["state_dict"].items()):
            raise ValueError("Checkpoint replay changed model tensors")
        repeated = [panel.evaluate(model,plans,"val")[0] for _ in range(5)]
        scores = [replay] + [row["selection_score"] for row in repeated]
        force = [results["val"]["force_mae_eV_A"]] + [row["force_mae_eV_A"] for row in repeated]
        # Also replay using PyTorch's deterministic reduction order. Large
        # readout weights may separate the two valid FP32 summation orders.
        torch.use_deterministic_algorithms(True)
        try:
            deterministic, _, _ = panel.evaluate(model,plans,"val")
        finally:
            torch.use_deterministic_algorithms(False)
        force.append(deterministic["force_mae_eV_A"])
        envelope = scores + [deterministic["selection_score"]]
        if not min(envelope) - 1e-5 <= best_score <= max(envelope) + 1e-5:
            nearest = min(envelope,key=lambda score:abs(score-best_score))
            np.testing.assert_allclose(nearest,best_score,rtol=.001,atol=1e-5)
        np.testing.assert_allclose(force,solves[best_step]["val"]["force_mae_eV_A"],rtol=.001,atol=1e-5)
        run_config["validation_replay"] = dict(training_selection_score=best_score,
                                               replay_selection_scores=scores, replay_force_mae_eV_A=force,
                                               deterministic_selection_score=deterministic["selection_score"])
    save_json(folder/"metrics.json",dict(panel=args.panel,seed=args.seed,splits=results,steps=len(solves)-1,
              adam_lr=LR,inner_solves=len(solves),n_train=256,n_val=32,n_test=64,
              n_field_parameters=sum(p.numel() for p in field.parameters()),n_head_weights=14*len(panel.elements),
              best_step=best_step,checkpoint_sha256=file_sha(folder/"best.pt"),
              initial_state_sha256=original_hash, **run_config,
              split_frame_sha256=panel.split_sha,data_sha256=file_sha(panel.path),device=args.device,
              device_name=torch.cuda.get_device_name(args.device),cpu_affinity=sorted(os.sched_getaffinity(0)),
              peak_MiB=torch.cuda.max_memory_allocated(args.device)/2**20,
              selection=selection))
    torch.cuda.synchronize()


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--panel",required=True,choices=(*PANELS,*ADDITIONAL_PANELS,*RMD17_PANELS,NEW_PANEL))
    p.add_argument("--seed",type=int,required=True,choices=SEEDS)
    p.add_argument("--device",default="cuda:0")
    p.add_argument("--variant", choices=("full","spherical"), help="Independently train this bridge on the new temporal split.")
    p.add_argument("--worker",action="store_true",help=argparse.SUPPRESS)
    args=p.parse_args()
    if (args.variant is not None) != (args.panel == NEW_PANEL):
        p.error(f"--variant requires --panel {NEW_PANEL}, which must specify a variant")
    benchmark = RMD17_OUT if args.panel in RMD17_PANELS else OUT
    folder = (INDEPENDENT/args.variant if args.variant else benchmark/args.panel) / f"seed{args.seed}"
    folder.mkdir(exist_ok=True,parents=True)
    if args.worker:
        import gc
        import torch

        worker(args,folder)
        if args.variant == "spherical":
            from md22_spherical_field import quadrature
            quadrature.cache_clear()
        gc.collect()
        torch.cuda.synchronize(args.device)
        with torch.cuda.device(args.device):
            torch.cuda.empty_cache()
        return
    if (folder/"timing.json").exists():
        raise FileExistsError(f"Measured result at {folder}")
    env=dict(os.environ,OMP_NUM_THREADS="1",MKL_NUM_THREADS="1",OPENBLAS_NUM_THREADS="1")
    with (folder/"run.log").open("w") as log:
        start=perf_counter()
        subprocess.run([sys.executable,str(Path(__file__).resolve()),*sys.argv[1:],"--worker"],
                       stdout=log,stderr=subprocess.STDOUT,env=env,check=True)
        elapsed=perf_counter()-start
    save_json(folder/"timing.json",dict(wall_seconds=elapsed,scope="Fresh process through exit: topology, all nine train-only solves, mixed E/F gradients, validation, save/reload, all split predictions."))
    print(args.panel,args.seed,round(elapsed,2),flush=True)


if __name__=="__main__":
    main()
