"""Time fresh backbone training and a train-only elementwise quadratic readout on an MD frame split."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
from time import perf_counter


ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data/large_benchmark/ala3_256.npz"
OUT = ROOT / "results/large_quadratic/full_cost/field_shared"


def refit(args, *, initial_field=False, readout="element", end_to_end=False):
    import hashlib
    import numpy as np
    from scipy.linalg import lstsq
    import torch

    from benchmark_large_training import CUTOFF, file_sha, save_json
    from export_large_quadratic import double_linear_head, load_model, set_head
    from extract_large_readout import radius_edges
    from fit_large_quadratic import raw_parameters, train_matrix
    from fit_large_readout import scores
    from init_field_provenance import reconstruct_initial_field, state_fingerprint
    from large_field_energy import build_large_field

    torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    device, out = args.device, args.output
    use_cuda = torch.device(device).type == "cuda"
    if use_cuda:
        torch.cuda.set_device(device)

    def synchronize():
        if use_cuda:
            torch.cuda.synchronize(device)

    with np.load(args.data) as data:
        xyz, absolute_e, force, frame = (data[k] for k in ("pos", "energy", "force", "frame_idx"))
        elements, kinds, counts = np.unique(data["z"], return_inverse=True, return_counts=True)
        splits = {s: data[s + "_idx"] for s in ("train", "val", "test")}
    tr = splits["train"]
    if initial_field:
        source = out / "initial.pt"
        original = reconstruct_initial_field(len(elements), args.seed)
        state = original.state_dict()
        ck = dict(epoch=0, model="field_shared", seed=args.seed, state_dict=state,
                  elements=elements.tolist(), cutoff_A=CUTOFF, train_mean_eV=float(absolute_e[tr].mean()),
                  initial_state_sha256=state_fingerprint(state))
        torch.save(ck, source)
    else:
        source = out / ("direct/best.pt" if end_to_end else "backbone/best.pt")
        ck = torch.load(source, map_location="cpu", weights_only=True)
    provenance = {}
    if end_to_end:
        direct = json.loads((source.parent / "metrics.json").read_text())
        original = reconstruct_initial_field(len(elements), args.seed).state_dict()
        if (ck.get("training_model") != "field_quadratic" or ck.get("readout") != "element"
                or ck.get("model") != "field_shared" or ck.get("seed") != args.seed
                or direct["model"] != ck["training_model"] or direct["selected_epoch"] != ck["epoch"]
                or direct["data_sha256"] != file_sha(args.data) or direct["checkpoint_sha256"] != file_sha(source)
                or ck.get("initial_state_sha256") != state_fingerprint(original)):
            raise ValueError("The direct quadratic checkpoint does not match this seed, initialization, dataset or selected epoch")
        def field_hash(state):
            field = {k: v for k, v in state.items() if k.startswith("base.field.")}
            if not field:
                raise ValueError("Checkpoint has no base.field tensors")
            return state_fingerprint(field)
        provenance = dict(training_model=ck["training_model"], parent_field_state_sha256=field_hash(ck["state_dict"]),
                          initial_field_state_sha256=field_hash(original), fit_split="train")
    assert ck.get("seed", 43) == args.seed
    rel_e = absolute_e - ck["train_mean_eV"]
    se, sf = rel_e[tr].std(), np.sqrt(np.mean(force[tr]**2))
    assert elements.tolist() == ck["elements"] and abs(rel_e[tr].mean()) < 1e-9
    model = build_large_field(len(elements), "shared", readout=readout)
    if readout == "linear":
        double_linear_head(model)
    missing, extra = model.load_state_dict(ck["state_dict"], strict=end_to_end)
    assert missing == (["quadratic_weights"] if readout == "element" and not end_to_end else []) and not extra
    model.to(device).eval().requires_grad_(False)
    if not use_cuda:
        model.backend = "reference"
    model.plan_device = "cpu" if args.host_topology else device
    z = torch.as_tensor(kinds, device=device)
    pos = torch.tensor(xyz, device=device, dtype=torch.float32)
    synchronize()
    start_topology = perf_counter()
    plans = [model.prepare_topology(z, radius_edges(x, ck["cutoff_A"], device)) for x in xyz]
    synchronize()
    start_center = perf_counter()
    pairs = np.column_stack(np.triu_indices(4))
    n_elem = len(counts)
    sums = torch.zeros(n_elem, 4, dtype=torch.float64, device=device)
    with torch.no_grad():
        for i in tr:
            sums.index_add_(0, z, model.atomic_channels(z, pos[i], plans[i]).double())
    mu = sums / torch.as_tensor(len(tr)*counts[:,None], device=device)
    synchronize()
    start_columns = perf_counter()

    # For a fixed composition only one intercept can be learned. Compute
    # derivatives of the centered features on the training geometries only.
    energies, forces = [], []
    for i in tr:
        p = pos[i].detach().requires_grad_()
        h = model.atomic_channels(z, p, plans[i]).double() - mu[z]
        lin = h.new_zeros(n_elem, 4).index_add(0, z, h)
        row = lin.flatten()
        if readout == "element":
            left, right = model.quadratic_pairs
            quad = h.new_zeros(n_elem, 10).index_add(0, z, h[:, left] * h[:, right])
            row = torch.cat((row, quad.flatten()))
        grads = [torch.autograd.grad(col, p, retain_graph=j < len(row)-1)[0]
                 for j,col in enumerate(row.unbind())]
        energies.append(row.detach().cpu().numpy())
        forces.append(-torch.stack(grads, dim=-1).cpu().numpy())
    # Every training row is on the host here, including its coordinate derivatives.
    start_solve = perf_counter()
    x, d = np.asarray(energies), np.asarray(forces)
    matrix, y = train_matrix(x, d, rel_e[tr], force[tr], se, sf)
    scale = np.linalg.norm(matrix, axis=0)
    active = scale > 0
    w = np.zeros(matrix.shape[1])
    rank = 0
    if active.any():
        coefficients, _, rank, _ = lstsq(matrix[:,active]/scale[active], y, lapack_driver="gelsy")
        w[active] = coefficients / scale[active]
    b = (rel_e[tr] - x @ w).mean()
    weights, intercept = raw_parameters(w, b, mu.cpu().numpy(), counts, pairs, readout)
    end_solve = perf_counter()
    set_head(model, dict(weights=weights, relative_intercept_eV=intercept), counts)
    checkpoint = {**ck, "readout":readout, "parent_sha256":file_sha(source),
                  "state_dict":{k:v.cpu() for k,v in model.state_dict().items()}}
    if end_to_end:
        provenance["train_objective_least_squares"] = float(np.sum((matrix @ w - y)**2) / len(tr))
        checkpoint.update(field_state_sha256=field_hash(checkpoint["state_dict"]), fit_split="train")
    torch.save(checkpoint, out / "refit.tmp")
    (out / "refit.tmp").replace(out / "refit.pt")
    reloaded = torch.load(out / "refit.pt", map_location="cpu", weights_only=True)
    model = load_model(reloaded, device)
    if not use_cuda:
        model.backend = "reference"
    if end_to_end:
        actual_hash = field_hash(model.state_dict())
        if actual_hash != provenance["parent_field_state_sha256"] or actual_hash != reloaded["field_state_sha256"]:
            raise ValueError("Frozen field changed between direct checkpoint and reloaded refit")
        provenance["field_state_sha256"] = actual_hash
    metrics = {}
    for name, ids in splits.items():
        pe, pf = [], []
        for i in ids:
            p = pos[i].detach().requires_grad_()
            e = model(z, p, plans[i])
            pf.append((-torch.autograd.grad(e, p)[0]).cpu().numpy())
            pe.append(e.item())
        metrics[name] = scores(np.asarray(pe), np.asarray(pf), rel_e[ids], force[ids], se, sf)
        if name == "test":
            np.savez_compressed(out / "test_predictions.npz", frame_idx=frame[ids],
                                energy_eV=np.array(pe)+ck["train_mean_eV"], force_eV_A=np.asarray(pf))
    if initial_field or end_to_end:
        provenance.update(initial_state_sha256=ck["initial_state_sha256"], parent_sha256=file_sha(source),
            phase_seconds=dict(topology=start_center-start_topology, centering=start_columns-start_center,
                               training_field_and_force_columns=start_solve-start_columns,
                               least_squares_and_conversion=end_solve-start_solve,
                               checkpoint_and_evaluation=perf_counter()-end_solve),
            readout=readout, cpu_affinity=sorted(os.sched_getaffinity(0)),
            device_name=torch.cuda.get_device_name(device) if use_cuda else "cpu", torch=str(torch.__version__),
            split_frame_sha256={s: hashlib.sha256(frame[ids].astype("<i8").tobytes()).hexdigest() for s, ids in splits.items()},
            train_scales=dict(energy_eV=float(se), force_eV_A=float(sf)),
            train_mean_eV=ck["train_mean_eV"])
    save_json(out / "metrics.json", dict(splits=metrics, parent_epoch=ck["epoch"], **provenance,
              seed=args.seed, device=device, topology_storage="cpu" if args.host_topology else device,
              data_sha256=file_sha(args.data), checkpoint_sha256=file_sha(out/"refit.pt"),
              n_train=int(len(tr)), n_head_weights=len(w), head_rank=int(rank), affine_constants=1,
              refit_peak_tensor_MiB=torch.cuda.max_memory_allocated(device)/2**20 if use_cuda else None))
    print(metrics, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=DATA)
    parser.add_argument("--output", type=Path, default=OUT)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--seed", type=int, default=43)
    parser.add_argument("--host-topology", action="store_true",
                        help="Keep per-frame topology indices in host memory during both stages.")
    parser.add_argument("--refit", action="store_true", help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.refit:
        refit(args)
    else:
        args.output.mkdir(parents=True, exist_ok=True)
        env = dict(os.environ, OMP_NUM_THREADS="1", MKL_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1")
        common = ["--data", str(args.data), "--device", args.device, "--seed", str(args.seed)]
        if args.host_topology:
            common.append("--host-topology")
        with (args.output/"run.log").open("w") as log:
            start = perf_counter()
            subprocess.run([sys.executable,str(ROOT/"benchmark_large_training.py"),"--model","field_shared",
                            *common, "--output", str(args.output/"backbone")],
                           env=env, stdout=log, stderr=subprocess.STDOUT, check=True)
            split_time = perf_counter()
            subprocess.run([sys.executable,str(Path(__file__).resolve()),"--refit",
                            *common, "--output", str(args.output)],
                           env=env, stdout=log, stderr=subprocess.STDOUT, check=True)
            end = perf_counter()
        timing = dict(wall_seconds=end-start, backbone_seconds=split_time-start, refit_seconds=end-split_time,
                      scope="Fresh backbone training, validation and checkpoint/reload; freeze, extract train-only "
                            "features and force Jacobians, solve, save/reload, evaluate all splits, write predictions.")
        (args.output/"timing.json").write_text(json.dumps(timing, indent=2) + "\n")
        print(timing, flush=True)
