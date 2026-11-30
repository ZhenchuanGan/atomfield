"""Two full-data field updates with the deployed mixed readout."""
import argparse
from copy import deepcopy
import json
from time import perf_counter

import numpy as np
import torch
from scipy.linalg import svd

from benchmark_large_training import file_sha, save_json
from benchmark_md22_varpro import LR
from compare_md22_multiscale_probe import feature_row, multiscale_columns
from fit_large_quadratic import train_matrix
from fit_large_readout import scores
from .aspirin_varpro import AspirinPanel, OUT_VARPRO, deployed, force_mae_floor, load_model

ARM = "multiscale_mixed"
UPDATES = 2


def profile(panel, values, forces, ridge, scale, penalty):
    tr = panel.splits["train"]
    x, y = train_matrix(values[tr], forces[tr], panel.e[tr], panel.force[tr], panel.se, panel.sf)
    # Fix the initial column scale and ridge penalty across field updates.
    # The ridge term then has zero partial derivative with respect to the field.
    if scale is None:
        scale = np.linalg.norm(x, axis=0)
    u, singular, vt = svd(x / scale, full_matrices=False)
    if penalty is None:
        penalty = ridge * singular[0]**2
    coef = (vt.T @ ((singular / (singular**2 + penalty)) * (u.T @ y))) / scale
    intercept = float((panel.e[tr] - values[tr] @ coef).mean())
    return dict(weights=coef.tolist(), intercept=intercept), scale, penalty


def field_gradient(model, panel, plans, center, head):
    field = model.base.field
    field.requires_grad_(True)
    coef = torch.as_tensor(head["weights"], device=panel.device, dtype=torch.float64)
    train = panel.splits["train"]
    for i in train:
        pos = panel.pos[i].detach().requires_grad_()
        energy = feature_row(model, panel, pos, plans[i], center, ARM) @ coef + head["intercept"]
        force, = torch.autograd.grad(-energy, pos, create_graph=True)
        loss_e = ((energy - panel.e_gpu[i]) / panel.se).square()
        loss_f = ((force - panel.f_gpu[i]) / panel.sf).square().mean()
        ((loss_e + loss_f) / len(train)).backward()
    norm = torch.stack([p.grad.double().norm() for p in field.parameters()]).norm().item()
    if not np.isfinite(norm):
        raise FloatingPointError("Nonfinite mixed-readout field gradient")
    field.requires_grad_(False)
    return norm


def validation(model, panel, plans, center, head, jac):
    val = panel.splits["val"]
    coords = panel.xyz[val]
    graphs = [plans[i] for i in val]
    estimates = deployed(model, panel, coords, graphs, center, ARM, head)
    metric = scores(*estimates, panel.e[val], panel.force[val], panel.se, panel.sf)
    basis_forces = jac[val] @ np.asarray(head["weights"])
    basis_mae = float(np.abs(basis_forces - panel.force[val]).mean())
    target = panel.force[val].ravel()
    weights, floor, rank = force_mae_floor(jac[val].reshape(len(target), -1).astype(np.float64), target)
    _, replay = deployed(model, panel, coords, graphs, center, ARM, dict(head, weights=weights))
    return dict(val=metric, val_basis_force_mae_eV_A=basis_mae, val_oracle_basis_mae_eV_A=floor, rank=rank,
                val_oracle_deployed_mae_eV_A=float(np.abs(replay.ravel()-target).mean()))


def dense_validation(panel, model, plans, center, head):
    """Evaluate identical coefficients and geometries with dense FP64 Gaussian sums."""
    dense = deepcopy(model).double().requires_grad_(False)
    dense.backend = "dense"
    weights = center.new_tensor(head["weights"])
    val = panel.splits["val"]
    energies, forces = [], []
    for i in val:
        pos = panel.pos[i].detach().double().requires_grad_()
        energy = feature_row(dense, panel, pos, plans[i], center, ARM) @ weights + head["intercept"]
        force, = torch.autograd.grad(-energy, pos)
        energies.append(energy.item())
        forces.append(force.cpu().numpy())
    return scores(np.asarray(energies), np.stack(forces), panel.e[val], panel.force[val], panel.se, panel.sf)


def replay_frozen(panel, model, plans, center, head, reference):
    val = panel.splits["val"]
    estimates = deployed(model, panel, panel.xyz[val], [plans[i] for i in val], center, ARM, head)
    metric = scores(*estimates, panel.e[val], panel.force[val], panel.se, panel.sf)
    for key in ("force_mae_eV_A", "energy_mae_eV"):
        np.testing.assert_allclose(metric[key], head["val"][key], atol=0.0002, rtol=0.)
    return dict(val=metric, val_basis_force_mae_eV_A=head["val_basis"]["force_mae_eV_A"],
                **{k: reference[k] for k in ("rank", "val_oracle_basis_mae_eV_A",
                                             "val_oracle_deployed_mae_eV_A")})


def run(device, channels=8, seed=43):
    torch.cuda.set_device(device)
    torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.use_deterministic_algorithms(True)
    panel = AspirinPanel(device, load_test=False)
    source = OUT_VARPRO / f"channels{channels}"
    if channels == 16:
        source /= "frozen"
    source /= f"seed{seed}"
    fitted = json.loads((source / "fit.json").read_text())
    initial = source / ("best.pt" if channels == 16 else "step0.pt")
    checkpoint = torch.load(initial, map_location=device, weights_only=True)
    base = fitted["provenance"]
    if (base["split_sha256"] != panel.split_sha256 or base["source_sha256"] != panel.source_sha256
            or base["seed"] != seed or base["channels"] != channels
            or fitted["best_step"] != 0 or checkpoint["epoch"] != 0
            or fitted["checkpoint_sha256"] != file_sha(source / "best.pt")):
        raise ValueError("Expected the archived frozen initialization on the same aspirin split")
    model = load_model(checkpoint, device)
    plans = panel.topology(model)
    center = torch.tensor(fitted["train_center"], device=device, dtype=torch.float64)
    archived_head = fitted["heads"][ARM]
    ridge = archived_head["ridge"]
    optimizer = torch.optim.Adam(model.base.field.parameters(), lr=LR)
    folder = source / "mixed_varpro"
    folder.mkdir(exist_ok=True)
    settings = dict(initial_sha256=file_sha(initial), fit_sha256=file_sha(source / "fit.json"),
                    split_sha256=panel.split_sha256, source_sha256=panel.source_sha256,
                    readout=ARM, channels=channels, seed=seed, steps=UPDATES, lr=LR, ridge=ridge)
    history = []
    scale = penalty = None
    start = perf_counter()
    for step in range(UPDATES + 1):
        path = folder / f"step{step}.pt"
        if path.exists():
            saved = torch.load(path, map_location=device, weights_only=True)
            if settings != saved["settings"]:
                raise ValueError("Existing mixed run uses different settings")
            model.load_state_dict(saved["model"])
            optimizer.load_state_dict(saved["optimizer"])
            head = saved["head"]
            row = saved["metrics"]
            scale = saved["scale"].cpu().numpy() if saved["scale"] is not None else None
            penalty = saved["penalty"]
        else:
            if step:
                optimizer.zero_grad(set_to_none=True)
                grad_norm = field_gradient(model, panel, plans, center, head)
                optimizer.step()
            if step == 0 and channels == 16 and ridge == 0:
                # With zero ridge the profiled optimum is independent of the column scaling.
                # Reuse the identical frozen solve, including its numerical diagnostics.
                prior = json.loads((source / "comparison.json").read_text())
                reference = prior["widths"][str(channels)]
                if prior["provenance"] != base or reference["checkpoint_sha256"] != fitted["checkpoint_sha256"]:
                    raise ValueError("Frozen diagnostic differs from the field or split")
                head = archived_head
                row = replay_frozen(panel, model, plans, center, head, reference)
            else:
                print(f"Step {step}: computing mixed features and force derivatives", flush=True)
                values, jac, _ = multiscale_columns(model, panel, plans, center, progress_every=25)
                head, scale, penalty = profile(panel, values, jac, ridge, scale, penalty)
                row = validation(model, panel, plans, center, head, jac)
                del values, jac
            if channels == 16:
                row["val_dense_fp64"] = dense_validation(panel, model, plans, center, head)
            row.update(step=step, preceding_gradient_norm=grad_norm if step else None)
            if step == 0:
                for k in ("force_mae_eV_A", "energy_mae_eV"):
                    np.testing.assert_allclose(row["val"][k], archived_head["val"][k], atol=0.0002, rtol=0.)
            torch.save(dict(settings=settings, model=model.state_dict(), optimizer=optimizer.state_dict(),
                            head=head, center=center, scale=None if scale is None else torch.from_numpy(scale),
                            penalty=None if penalty is None else float(penalty),
                            metrics=row), path.with_suffix(".tmp"))
            path.with_suffix(".tmp").replace(path)
        history.append(row)
        save_json(folder / "history.json", history)
        print(f"Step {step}: val force {row['val']['force_mae_eV_A']:.6f}, "
              f"basis floor {row['val_oracle_basis_mae_eV_A']:.6f}, "
              f"replayed floor {row['val_oracle_deployed_mae_eV_A']:.6f}", flush=True)
    best = min(history, key=lambda item: item["val"]["force_mae_eV_A"])
    save_json(folder / "comparison.json", dict(settings=settings, history=history,
              best_step=best["step"], invocation_seconds=perf_counter()-start))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--channels", type=int, choices=(8, 16), default=8)
    parser.add_argument("--seed", type=int, choices=(43, 44, 45), default=43)
    args = parser.parse_args()
    run(args.device, args.channels, args.seed)
