"""Fit the frozen 16-channel aspirin field, optionally paired with 8 channels."""
import argparse
import json
from time import perf_counter

import torch

from benchmark_large_training import CUTOFF, build_joint_quadratic, file_sha, save_json
from compare_md22_multiscale_probe import VARIANCES
from .aspirin_varpro import (AspirinPanel, OUT_VARPRO, SEEDS, fit_readouts,
                             mixed_diagnostic, state_fingerprint)


def fit_frozen(panel, folder, seed, provenance):
    start = perf_counter()
    model, initial = build_joint_quadratic(len(panel.elements), seed, channels=provenance["channels"])
    initial_hash = state_fingerprint(initial.state_dict())
    model.base.field.cutoff = provenance["cutoff_A"]
    model.to(panel.device).requires_grad_(False)
    plans = panel.topology(model)
    fast = provenance.get("column_method") == "coordinate_directions"
    center, heads, selected = fit_readouts(model, panel, plans, progress_every=25, fast_columns=fast)
    checkpoint = folder / "best.pt"
    tmp = checkpoint.with_suffix(".tmp")
    torch.save(dict(model="field_shared", readout="element", elements=panel.elements.tolist(),
                    state_dict=model.state_dict(), epoch=0, seed=seed, cutoff_A=model.base.field.cutoff,
                    train_mean_eV=panel.reference, initial_state_sha256=initial_hash,
                    split_sha256=panel.split_sha256, source_sha256=panel.source_sha256), tmp)
    tmp.replace(checkpoint)
    result = dict(provenance=provenance, best_step=0, heads=heads, selected=selected,
                  train_center=center.cpu().tolist(), initial_state_sha256=initial_hash,
                  checkpoint_sha256=file_sha(checkpoint), fit_seconds=perf_counter()-start)
    save_json(folder / "fit.json", result)
    return result


def run(panel, folder, seed, channels=16, *, cutoff=CUTOFF, fast_columns=False):
    provenance = dict(seed=seed, channels=channels, steps=0, cutoff_A=cutoff,
                      widths_A=[float(v**0.5) for v in VARIANCES],
                      source_sha256=panel.source_sha256, split_sha256=panel.split_sha256,
                      n_train=len(panel.splits["train"]), n_val=len(panel.splits["val"]))
    if fast_columns:
        provenance["column_method"] = "coordinate_directions"
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / "fit.json"
    fitted = json.loads(path.read_text()) if path.exists() else fit_frozen(panel, folder, seed, provenance)
    if fitted["provenance"] != provenance or fitted["checkpoint_sha256"] != file_sha(folder / "best.pt"):
        raise ValueError("Stored fit differs from requested run")
    print("Selected head:", fitted["selected"], fitted["heads"][fitted["selected"]]["val"], flush=True)
    # The fixed mixed head is the primary comparison even if validation selects another head.
    path = folder / "comparison.json"
    if path.exists():
        comparison = json.loads(path.read_text())
        if (comparison["provenance"] != provenance or
                comparison["widths"][str(channels)]["checkpoint_sha256"] != fitted["checkpoint_sha256"]):
            raise ValueError("Stored diagnostic differs from fitted field")
    else:
        print("Evaluating deployed mixed head and validation force-only floor", flush=True)
        metrics = mixed_diagnostic(panel, folder, fitted)
        widths = {str(channels): metrics}
        ref = OUT_VARPRO / "channels8" / f"seed{seed}" / "width_comparison.json"
        if channels == 16 and cutoff == CUTOFF and not fast_columns and ref.exists():
            archive = json.loads(ref.read_text())
            prior = json.loads(ref.with_name("fit.json").read_text())
            meta = prior["provenance"]
            if (prior["best_step"] == 0 and meta["split_sha256"] == panel.split_sha256
                    and meta["source_sha256"] == panel.source_sha256 and meta["seed"] == seed
                    and meta["cutoff_A"] == CUTOFF and meta["probe_widths_A"] == provenance["widths_A"]
                    and archive["widths"]["8"]["checkpoint_sha256"] == prior["checkpoint_sha256"]):
                widths["8"] = archive["widths"]["8"]
        comparison = dict(provenance=provenance, readout="multiscale_mixed", widths=widths)
        save_json(path, comparison)
    for width in sorted(comparison["widths"], key=int):
        m = comparison["widths"][width]
        print(f"{width} channels: val energy {m['val']['energy_mae_eV']:.6f} eV, "
              f"val force {m['val']['force_mae_eV_A']:.6f}, "
              f"basis floor {m['val_oracle_basis_mae_eV_A']:.6f}, "
              f"replayed floor {m['val_oracle_deployed_mae_eV_A']:.6f} eV/A", flush=True)

    return comparison["widths"][str(channels)]


def run_paired(panel, root, seed):
    widths = {}
    for channels in (8, 16):
        print(f"Frozen width comparison: seed {seed}, {channels} channels", flush=True)
        folder = root / f"channels{channels}" / "frozen" / f"seed{seed}"
        widths[str(channels)] = run(panel, folder, seed, channels)
    ref, wider = (widths[k]["val"] for k in ("8", "16"))
    delta = wider["force_mae_eV_A"] - ref["force_mae_eV_A"]
    result = dict(seed=seed, source_sha256=panel.source_sha256, split_sha256=panel.split_sha256,
                  readout="multiscale_mixed", widths=widths, force_mae_delta_16_minus_8_eV_A=delta,
                  energy_mae_delta_16_minus_8_eV=wider["energy_mae_eV"]-ref["energy_mae_eV"])
    path = root / "channels16" / "frozen" / f"seed{seed}" / "paired.json"
    save_json(path, result)
    print(f"Seed {seed} validation force MAE: {ref['force_mae_eV_A']:.6f} -> "
          f"{wider['force_mae_eV_A']:.6f} eV/A (delta {delta:+.6f})", flush=True)


def run_cutoff_pair(panel, root, seed, *, fast_columns=False):
    variant = "frozen_fast" if fast_columns else "frozen"
    baseline_dir = root / "channels16" / variant / f"seed{seed}"
    wider_dir = baseline_dir / "cutoff4"
    reference = run(panel, baseline_dir, seed, fast_columns=fast_columns)
    wider = run(panel, wider_dir, seed, cutoff=4.0, fast_columns=fast_columns)
    before = json.loads((baseline_dir / "fit.json").read_text())
    after = json.loads((wider_dir / "fit.json").read_text())
    if (before["provenance"] | {"cutoff_A": 4.0} != after["provenance"]
            or before["initial_state_sha256"] != after["initial_state_sha256"]):
        raise ValueError("Cutoff comparison requires identical initial parameters and data")
    result = dict(seed=seed, channels=16, readout="multiscale_mixed",
                  source_sha256=panel.source_sha256, split_sha256=panel.split_sha256,
                  initial_state_sha256=after["initial_state_sha256"],
                  by_cutoff_A={"3": reference, "4": wider})
    print(f"Seed {seed} validation MAE at 3 Å -> 4 Å:", flush=True)
    for label, k in (("energy", "energy_mae_eV"), ("force", "force_mae_eV_A")):
        a, b = reference["val"][k], wider["val"][k]
        result[f"{k}_delta_4_minus_3"] = b - a
        print(f"{label} {k}: {a:.6f} -> {b:.6f} (delta {b-a:+.6f})", flush=True)
    save_json(wider_dir / "cutoff_comparison.json", result)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, choices=SEEDS, default=43)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--paired", action="store_true", help="Compare frozen 8 and 16 channels on the same seed.")
    mode.add_argument("--cutoff4", action="store_true", help="Compare 3 and 4 Å cutoffs at 16 channels.")
    mode.add_argument("--fast-cutoff4", action="store_true", help="Use coordinate-direction Jacobians at both cutoffs.")
    args = parser.parse_args()
    device = "cuda:0"
    torch.cuda.set_device(device)
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.use_deterministic_algorithms(True)
    panel = AspirinPanel(device, load_test=False)
    if args.cutoff4 or args.fast_cutoff4:
        run_cutoff_pair(panel, OUT_VARPRO, args.seed, fast_columns=args.fast_cutoff4)
    elif args.paired:
        run_paired(panel, OUT_VARPRO, args.seed)
    else:
        run(panel, OUT_VARPRO / "channels16" / "frozen" / f"seed{args.seed}", args.seed)
