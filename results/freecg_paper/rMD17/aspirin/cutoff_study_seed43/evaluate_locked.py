"""Replay a saved seed-43 frozen-field fit, optionally on the 99,000 aspirin test frames."""
import argparse
import json
import sys
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[4]
sys.path.insert(0, str(ROOT))
from freecg_study.aspirin_varpro import AspirinPanel, OUT_VARPRO, deployed, load_model
from benchmark_large_training import file_sha, save_json
from fit_large_readout import scores
from prepare_large_benchmark import EV_PER_KCAL_MOL


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cutoff", type=int, choices=(3, 4), default=4)
    parser.add_argument("--force-weight", choices=("1", "10", "force_only"), default="1")
    parser.add_argument("--test", action="store_true", help="Evaluate every test frame after validating the archived fit.")
    parser.add_argument("--device", default="cuda:0")
    args = parser.parse_args()
    torch.cuda.set_device(args.device)
    torch.use_deterministic_algorithms(True)
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    fit_path = HERE / f"full_{args.cutoff}A.json"
    fit = json.loads(fit_path.read_text())
    panel = AspirinPanel(args.device, load_test=args.test)
    field_path = OUT_VARPRO / "channels16/frozen/seed43/best.pt"
    if (fit["source_sha"] != panel.source_sha256 or fit["split_sha"] != panel.split_sha256
            or fit["source_checkpoint_sha256"] != file_sha(field_path) or fit["cutoff"] != args.cutoff):
        raise ValueError("The archived data, split, field or cutoff differs from this fit.")
    model = load_model(torch.load(field_path, map_location=args.device, weights_only=True), args.device)
    model.base.field.cutoff = float(args.cutoff)
    center = torch.tensor(fit["center"], dtype=torch.float64, device=args.device)
    val = panel.splits["val"]
    arm = "multiscale_mixed"
    head = fit["head"]
    reference = fit["val"]
    tag = f"{args.cutoff}A"
    scan_hash = None
    if args.force_weight != "1":
        if args.cutoff != 4:
            raise ValueError("Alternative force weights were fitted only at 4 Å")
        scan_path = HERE / "full_4A_weight_scan.json"
        scan = json.loads(scan_path.read_text())
        if scan["base_fit_sha256"] != file_sha(fit_path):
            raise ValueError("Weight scan and base field fit differ")
        scan_hash = file_sha(scan_path)
        head = scan["candidates"][args.force_weight]
        reference = head["val"]
        tag += "_force_" + args.force_weight
    pred = deployed(model, panel, panel.xyz[val], None, center, arm, head)
    metrics = scores(*pred, panel.e[val], panel.force[val], panel.se, panel.sf)
    for key in ("energy_mae_eV", "force_mae_eV_A"):
        np.testing.assert_allclose(metrics[key], reference[key], rtol=0., atol=2e-5)
    print("Validation energy and force MAE", metrics["energy_mae_eV"], metrics["force_mae_eV_A"], flush=True)
    if not args.test:
        return
    result_path = HERE / f"test_{tag}.json"
    fit_hash = file_sha(fit_path)
    if result_path.exists():
        archived = json.loads(result_path.read_text())
        if archived.get("fit_sha256") != fit_hash or archived.get("weight_scan_sha256") != scan_hash:
            raise ValueError("Existing test result belongs to a different fit.")
        print(json.dumps(archived, indent=2))
        return
    start = perf_counter()
    energy, force = deployed(model, panel, panel.test_xyz, None, center, arm, head, report_progress=True)
    scores_ev = scores(energy, force, panel.test_e, panel.test_force, panel.se, panel.sf)
    # Compare to exactly the same absolute FP32 kcal labels as the FreeCG loader.
    energy_kcal = (energy + panel.reference) / EV_PER_KCAL_MOL
    force_kcal = force.astype(np.float64) / EV_PER_KCAL_MOL
    pred_path = HERE / f"test_{tag}_predictions.npz"
    tmp = pred_path.with_suffix(".tmp.npz")
    np.savez_compressed(tmp, source_row=panel.test_rows, energy_eV=energy+panel.reference, force_eV_A=force)
    tmp.replace(pred_path)
    result = dict(fit_sha256=fit_hash, weight_scan_sha256=scan_hash, force_weight=args.force_weight,
                  cutoff_A=args.cutoff, source_sha256=panel.source_sha256,
                  split_sha256=panel.split_sha256, n_evaluated=len(panel.test_rows), test=scores_ev,
                  test_mae=float(np.abs(energy_kcal-panel.test_e_freecg).mean()),
                  test_force_mae=float(np.abs(force_kcal-panel.test_force_freecg).mean()),
                  seconds=perf_counter()-start)
    save_json(result_path, result)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
