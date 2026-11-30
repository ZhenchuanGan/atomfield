"""Train the original AtomField pipeline on the FreeCG rMD17 aspirin split."""
import argparse
import hashlib
import json
from time import perf_counter

import numpy as np
import torch

from benchmark_large_training import CUTOFF, build_joint_quadratic, file_sha, save_json
from benchmark_md22_field_probe import fit_head
from benchmark_md22_varpro import LR, STEPS, Panel, fit_profiled_field
from compare_md22_multiscale_probe import ARMS, VARIANCES, feature_row, multiscale_columns
from export_large_quadratic import load_model
from extract_large_readout import radius_edges
from fit_large_readout import scores
from init_field_provenance import state_fingerprint
from prepare_large_benchmark import EV_PER_KCAL_MOL

from .data import OUT, file_for, splits
from .train import digest


PARENT = OUT / "rMD17" / "aspirin"
OUT_VARPRO = PARENT / "atomfield_varpro"
SEEDS = (43, 44, 45)


class AspirinPanel(Panel):
    """Use the archived source rows and the historical eV training normalization."""

    def __init__(self, device, *, load_test=True):
        self.name, self.path, self.device = "rmd17_aspirin", file_for("rMD17", "aspirin"), device
        with np.load(self.path, allow_pickle=False) as raw:
            coords, energy, forces = (raw[key] for key in ("coords", "energies", "forces"))
            self.elements, kinds, self.counts = np.unique(
                raw["nuclear_charges"], return_inverse=True, return_counts=True,
            )
        train, val, self.test_rows = splits("rMD17", "aspirin", len(energy))
        split_path = PARENT / "splits.npz"
        with np.load(split_path, allow_pickle=False) as stored:
            for name, ids in zip(("train", "val", "test"), (train, val, self.test_rows)):
                np.testing.assert_array_equal(stored[f"idx_{name}"], ids)
        self.split_sha256 = hashlib.sha256(np.r_[train, val, self.test_rows].astype("<i8").tobytes()).hexdigest()
        self.source_sha256 = digest(self.path)
        baseline = json.loads((PARENT / "freecg" / "config.json").read_text())
        if baseline["source_sha256"] != self.source_sha256 or baseline["split_sha256"] != self.split_sha256:
            raise ValueError("Data or split differs from the archived FreeCG run")

        self.ids = np.r_[train, val]
        self.splits = {"train": np.arange(len(train)), "val": np.arange(len(train), len(self.ids))}
        self.xyz = coords[self.ids].astype(np.float64)
        energy_eV = energy.reshape(-1).astype(np.float64) * EV_PER_KCAL_MOL
        self.reference = float(energy_eV[train].mean())
        self.e = energy_eV[self.ids] - self.reference
        self.force = forces[self.ids].astype(np.float64) * EV_PER_KCAL_MOL
        self.se = float(self.e[self.splits["train"]].std())
        self.sf = float(np.sqrt((self.force[self.splits["train"]]**2).mean()))
        self.z = torch.as_tensor(kinds, device=device)
        self.pos = torch.as_tensor(self.xyz, device=device, dtype=torch.float32)
        self.e_gpu = torch.as_tensor(self.e, device=device)
        self.f_gpu = torch.as_tensor(self.force, device=device)

        # The test set stays on the host and the evaluation builds one graph at a time.
        if load_test:
            self.test_xyz = coords[self.test_rows].astype(np.float64)
            self.test_e = energy_eV[self.test_rows] - self.reference
            self.test_force = forces[self.test_rows].astype(np.float64) * EV_PER_KCAL_MOL
            self.test_e_freecg = energy.reshape(-1)[self.test_rows].astype(np.float32).astype(np.float64)
            self.test_force_freecg = forces[self.test_rows].astype(np.float32)


def deployed(model, panel, coords, plans, center, arm, head, *, report_progress=False, double_field=False):
    coef = torch.as_tensor(head["weights"], device=panel.device, dtype=torch.float64)
    energies = np.empty(len(coords), dtype=np.float64)
    forces = np.empty(coords.shape, dtype=np.float64 if double_field else np.float32)
    for i, xyz in enumerate(coords):
        if plans is None:
            graph = model.prepare_topology(panel.z, radius_edges(xyz, model.base.field.cutoff, "cpu"))
        else:
            graph = plans[i]
        p = torch.as_tensor(xyz, device=panel.device, dtype=torch.float32)
        if double_field:
            # The FP64 fits promote the same FP32 coordinates used by FreeCG.
            p = p.double()
        p = p.requires_grad_()
        energy = feature_row(model, panel, p, graph, center, arm) @ coef + head["intercept"]
        force, = torch.autograd.grad(energy, p)
        energies[i], forces[i] = energy.detach().item(), -force.detach().cpu().numpy()
        if report_progress and (i + 1) % 10000 == 0:
            print(f"TEST {i + 1}/{len(coords)}", flush=True)
    if not np.isfinite(energies).all() or not np.isfinite(forces).all():
        raise FloatingPointError("Nonfinite AtomField prediction")
    return energies, forces


def fit_readouts(model, panel, plans, *, progress_every=0, fast_columns=False):
    torch.use_deterministic_algorithms(True)
    train, val = panel.splits["train"], panel.splits["val"]
    center = torch.zeros((len(panel.elements), model.base.readout.in_features), device=panel.device, dtype=torch.float64)
    with torch.no_grad():
        for i in train:
            center.index_add_(0, panel.z, model.atomic_channels(panel.z, panel.pos[i], plans[i]).double())
    center /= len(train) * torch.bincount(panel.z)[:, None]
    values, forces, indices = multiscale_columns(model, panel, plans, center, progress_every=progress_every,
                                                 fast_columns=fast_columns)
    heads = {}
    val_plans = [plans[i] for i in val]
    for arm, cols in zip(ARMS, indices):
        if progress_every:
            print(f"Fitting {arm} ({len(cols)} coefficients)", flush=True)
        head = fit_head(panel, values[:, cols], forces[..., cols], len(cols))
        estimates = deployed(model, panel, panel.xyz[val], val_plans, center, arm, head)
        head["val_basis"] = head.pop("val")
        head["val"] = scores(*estimates, panel.e[val], panel.force[val], panel.se, panel.sf)
        heads[arm] = head
    selected = min(ARMS, key=lambda arm: heads[arm]["val"]["selection_score"])
    return center, heads, selected


def fit(panel, folder, seed, provenance):
    channels = provenance.get("channels", 4)
    start = perf_counter()
    model, initial = build_joint_quadratic(len(panel.elements), seed, channels=channels)
    initial_hash = state_fingerprint(initial.state_dict())
    model.to(panel.device).requires_grad_(False)
    plans = panel.topology(model)
    best_step, best_score, _ = fit_profiled_field(
        panel, model, plans, folder, seed, initial_hash,
        checkpoint_config={"split_sha256": panel.split_sha256, "source_sha256": panel.source_sha256},
        steps=provenance["steps"],
    )
    checkpoint = folder / "best.pt"
    model = load_model(torch.load(checkpoint, map_location=panel.device, weights_only=True), panel.device)

    center, heads, selected = fit_readouts(model, panel, plans)
    result = dict(provenance=provenance, initial_state_sha256=initial_hash,
                  best_step=best_step, field_validation_score=best_score, checkpoint_sha256=file_sha(checkpoint),
                  train_center=center.cpu().tolist(), heads=heads, selected=selected, fit_seconds=perf_counter()-start)
    save_json(folder / "fit.json", result)
    return result


def force_mae_floor(matrix, target):
    """Return the best force-only readout on the supplied frames, for diagnosis."""
    from scipy.optimize import linprog
    scale = np.linalg.norm(matrix, axis=0)
    active = scale > 0
    u, singular, vt = np.linalg.svd(matrix[:, active]/scale[active], full_matrices=False)
    rank = int(np.sum(singular > singular[0]*max(matrix.shape)*np.finfo(float).eps))
    # Dual of min ||target - U b||_1. Its equality multipliers recover b.
    oracle = linprog(-target, A_eq=u[:, :rank].T, b_eq=np.zeros(rank), bounds=(-1, 1), method="highs-ipm")
    if not oracle.success:
        raise RuntimeError(oracle.message)
    weights = np.zeros_like(scale)
    weights[active] = vt[:rank].T @ (-oracle.eqlin.marginals / singular[:rank]) / scale[active]
    floor = float(np.abs(matrix @ weights - target).mean())
    np.testing.assert_allclose(floor, -oracle.fun / len(target), rtol=1e-5, atol=1e-7)
    return weights, floor, rank


def mixed_diagnostic(panel, folder, fitted):
    """Compare deployed force errors with the fixed mixed basis' validation MAE floor."""
    from md22_varpro_fit import _fixed_field, coordinate_columns, force_columns_by_coordinate

    checkpoint = folder / "best.pt"
    if file_sha(checkpoint) != fitted["checkpoint_sha256"]:
        raise ValueError("Diagnostic checkpoint differs from fitted field")
    model = load_model(torch.load(checkpoint, map_location=panel.device, weights_only=True), panel.device)
    center = torch.as_tensor(fitted["train_center"], device=panel.device, dtype=torch.float64)
    arm = "multiscale_mixed"
    head = fitted["heads"][arm]
    plans = panel.topology(model)
    metrics = {}
    for split in ("train", "val"):
        ids = panel.splits[split]
        energies, forces = deployed(model, panel, panel.xyz[ids], [plans[i] for i in ids], center, arm, head)
        metrics[split] = scores(energies, forces, panel.e[ids], panel.force[ids], panel.se, panel.sf)
    val = panel.splits["val"]
    columns = []
    with _fixed_field(model, True):
        for i in val:
            pos = panel.pos[i].detach().requires_grad_()
            features = feature_row(model, panel, pos, plans[i], center, arm)
            if fitted["provenance"].get("column_method") == "coordinate_directions":
                jac = force_columns_by_coordinate(features, pos)
            else:
                jac = coordinate_columns(features, pos, 7)
            columns.append(jac.cpu().numpy())
    matrix = np.stack(columns).reshape(-1, head["count"]).astype(np.float64)
    target = panel.force[val].ravel()
    weights, floor, rank = force_mae_floor(matrix, target)
    _, replay = deployed(model, panel, panel.xyz[val], [plans[i] for i in val], center,
                         arm, dict(head, weights=weights))
    return dict(**metrics, val_oracle_basis_mae_eV_A=floor,
                val_oracle_deployed_mae_eV_A=float(np.abs(replay.ravel()-target).mean()),
                rank=rank, coefficients=head["count"], selected_head=fitted["selected"],
                checkpoint_sha256=fitted["checkpoint_sha256"], fit_seconds=fitted["fit_seconds"])


def compare_widths(panel, folder, fitted):
    torch.use_deterministic_algorithms(True)
    provenance = fitted["provenance"].copy()
    channels = provenance.pop("channels")
    baseline = OUT_VARPRO
    if provenance["steps"] != STEPS:
        baseline /= f"steps{provenance['steps']}"
    baseline /= f"seed{provenance['seed']}"
    runs = [(channels, folder, fitted)]
    if (baseline / "fit.json").exists():
        prior = json.loads((baseline / "fit.json").read_text())
        if prior["provenance"] != provenance:
            raise ValueError("Four-channel reference has different training settings")
        runs.insert(0, (4, baseline, prior))
    comparison = dict(provenance=provenance, readout="multiscale_mixed", widths={})
    for count, path, fit_result in runs:
        comparison["widths"][count] = mixed_diagnostic(panel, path, fit_result)
    save_json(folder / "width_comparison.json", comparison)
    print("channels   train_MAE   val_MAE   oracle_basis_MAE   oracle_deployed_MAE  (eV/A)")
    for count, metrics in comparison["widths"].items():
        print(f"{count:8d}   {metrics['train']['force_mae_eV_A']:.6f}    "
              f"{metrics['val']['force_mae_eV_A']:.6f}   {metrics['val_oracle_basis_mae_eV_A']:.6f}"
              f"           {metrics['val_oracle_deployed_mae_eV_A']:.6f}", flush=True)


def validation_comparison(folder, fitted, provenance, width_dir):
    baseline_path = width_dir / f"seed{provenance['seed']}" / "fit.json"
    if not baseline_path.exists():
        return
    baseline = json.loads(baseline_path.read_text())
    if (baseline["provenance"] != dict(provenance, steps=STEPS)
            or baseline["initial_state_sha256"] != fitted["initial_state_sha256"]):
        raise ValueError("Validation comparison requires matching data, initialization and settings")
    comparison = {}
    for run in (baseline, fitted):
        budget = str(run["provenance"]["steps"])
        arm = run["selected"]
        comparison[budget] = dict(best_step=run["best_step"], selected=arm, fit_seconds=run["fit_seconds"],
                                  val=run["heads"][arm]["val"],
                                  per_head={k: head["val"] for k, head in run["heads"].items()})
    save_json(folder / "validation_comparison.json", comparison)
    print("VALIDATION COMPARISON", comparison, flush=True)


def run(seed, device, steps=STEPS, fit_only=False, channels=4):
    start = perf_counter()
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.manual_seed(seed)
    torch.cuda.set_device(device)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    panel = AspirinPanel(device, load_test=not fit_only)
    width_dir = OUT_VARPRO if channels == 4 else OUT_VARPRO / f"channels{channels}"
    budget_dir = width_dir if steps == STEPS else width_dir / f"steps{steps}"
    folder = budget_dir / f"seed{seed}"
    folder.mkdir(parents=True, exist_ok=True)
    provenance = dict(dataset="rMD17", target="aspirin", model="atomfield_varpro",
                      seed=seed, source_sha256=panel.source_sha256, split_sha256=panel.split_sha256,
                      sizes=[len(panel.splits["train"]), len(panel.splits["val"]), len(panel.test_rows)],
                      steps=steps, adam_lr=LR, cutoff_A=CUTOFF,
                      probe_widths_A=np.sqrt(VARIANCES).tolist(),
                      energy_scale_eV=panel.se, force_scale_eV_A=panel.sf)
    if channels != 4:
        provenance["channels"] = channels
    print("BEGIN", provenance, flush=True)
    fit_path = folder / "fit.json"
    fitted = json.loads(fit_path.read_text()) if fit_path.exists() else fit(panel, folder, seed, provenance)
    checkpoint = folder / "best.pt"
    if fitted["provenance"] != provenance or fitted["checkpoint_sha256"] != file_sha(checkpoint):
        raise ValueError("Fitted model does not match this run")
    arm = fitted["selected"]
    print("SELECTED", arm, fitted["heads"][arm]["val"], flush=True)
    if steps != STEPS:
        validation_comparison(folder, fitted, provenance, width_dir)
    if channels == 8:
        compare_widths(panel, folder, fitted)
    if fit_only:
        return
    model = load_model(torch.load(checkpoint, map_location=device, weights_only=True), device)
    torch.use_deterministic_algorithms(True)
    center = torch.as_tensor(fitted["train_center"], dtype=torch.float64, device=device)
    test_start = perf_counter()
    estimates = deployed(model, panel, panel.test_xyz, None, center, arm, fitted["heads"][arm], report_progress=True)
    metrics = scores(*estimates, panel.test_e, panel.test_force, panel.se, panel.sf)
    path = folder / "test_predictions.tmp.npz"
    np.savez_compressed(path, source_row=panel.test_rows, energy_eV=estimates[0]+panel.reference,
                        force_eV_A=estimates[1])
    path.replace(folder / "test_predictions.npz")
    # The FreeCG loader rounds raw kcal labels to FP32 before centering.
    paper_energy = (estimates[0] + panel.reference) / EV_PER_KCAL_MOL
    paper_force = estimates[1].astype(np.float64) / EV_PER_KCAL_MOL
    result = dict(**provenance, selected=arm, best_step=fitted["best_step"], test=metrics,
                  test_mae=float(np.abs(paper_energy - panel.test_e_freecg).mean()),
                  test_force_mae=float(np.abs(paper_force - panel.test_force_freecg).mean()),
                  n_evaluated=len(panel.test_rows), fit_seconds=fitted["fit_seconds"],
                  test_seconds=perf_counter()-test_start, this_invocation_seconds=perf_counter()-start)
    save_json(folder / "test.json", result)
    print("TEST", result, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, choices=SEEDS, default=43)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--steps", type=int, choices=(STEPS, 32), default=STEPS)
    parser.add_argument("--fit-only", action="store_true", help="Report train and validation without evaluating the test set.")
    parser.add_argument("--channels", type=int, choices=(4, 8), default=4)
    args = parser.parse_args()
    run(args.seed, args.device, args.steps, args.fit_only, args.channels)
