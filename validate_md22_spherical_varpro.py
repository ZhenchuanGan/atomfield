"""Check the profiled spherical field gradient with independent width and amplitude perturbations."""
import argparse
from functools import partial
import json
from pathlib import Path

import torch

from md22_spherical_field import SphericalAtomField
from validate_md22_varpro import check


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    result = {
        "method": "At each signed perturbation re-solve the train-only quadratic energy/force readout.",
        "quadrature": {"radial_order": 12, "angular_order": 16, "grid_step_A": .08},
        "directions": {group: check(SphericalAtomField, group, steps=(1.e-4,3.e-5,1.e-5,1.e-6))
                       for group in ("first_width", "second_width", "embedding_and_mixing")},
    }
    fine = {"radial_order": 18, "angular_order": 24, "grid_step": .05}
    result["refined_second_width"] = {
        "quadrature": fine,
        "check": check(partial(SphericalAtomField, **fine), "second_width",
                       steps=(1.e-4, 3.e-5, 1.e-5, 1.e-6)),
    }
    report = json.dumps(result, indent=2, allow_nan=False) + "\n"
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(report)
    print(report, end="")
