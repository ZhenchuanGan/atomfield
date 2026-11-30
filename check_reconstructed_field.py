"""Replay the original worker through epoch one; compare its unmodified training trajectory with the archived log."""
import argparse
import hashlib
import json
from pathlib import Path
from types import SimpleNamespace
import tempfile
from unittest.mock import patch

import numpy as np
import torch

import benchmark_large_training as training
import large_field_energy as fields
from init_field_provenance import reconstruct_initial_field, state_fingerprint
from run_quadratic_replication import DATA, OLD, OUT, PANELS, SEEDS

RESULT = Path(__file__).resolve().parent / "results/field_training_ablation/provenance"


class CapturedEpoch(Exception):
    pass


def check_one(panel, seed):
    folder = (OLD if (panel, seed) == ("ala3_256", 43) else OUT / panel / f"seed{seed}") / "field_shared/backbone"
    original = json.loads((folder / "metrics.json").read_text())
    historical = json.loads((folder / "history.json").read_text())[0]
    data = DATA / f"{panel}.npz"
    assert training.file_sha(data) == original["data_sha256"]
    assert original["seed"] == seed and original["torch"] == str(torch.__version__)
    with np.load(data) as sample:
        elements = np.unique(sample["z"])
        frames, tr = sample["frame_idx"], sample["train_idx"]
    assert elements.tolist() == original["species"]
    order = hashlib.sha256()
    rng = np.random.default_rng(seed)
    for _ in range(original["epochs"]):
        order.update(frames[rng.permutation(tr)].astype("<i8").tobytes())
    assert order.hexdigest() == original["train_order_sha256"]
    direct = fields.build_large_field
    expected = state_fingerprint(reconstruct_initial_field(len(elements), seed).state_dict())
    record = {}

    def capture_model(n, width):
        model = direct(n, width)
        record["worker_initial_sha256"] = state_fingerprint(model.state_dict())
        assert record["worker_initial_sha256"] == expected
        return model

    def capture_history(path, value):
        assert path.name == "history.json" and [x["epoch"] for x in value] == [1]
        record["replay"] = value[0]
        raise CapturedEpoch()

    with tempfile.TemporaryDirectory(prefix="af-initial-replay-") as scratch:
        args = SimpleNamespace(model="field_shared", device="cuda:0", host_topology=False,
                               data=data, output=Path(scratch), seed=seed)
        with patch.object(fields, "build_large_field", capture_model), patch.object(training, "save_json", capture_history):
            try:
                training.worker(args)
            except CapturedEpoch:
                pass
    assert "replay" in record
    old = [historical["train_objective"], *historical["val"].values()]
    new = [record["replay"]["train_objective"], *(record["replay"]["val"][k] for k in historical["val"])]
    np.testing.assert_allclose(new, old, rtol=1e-4, atol=1e-5)
    record.update(panel=panel, seed=seed, species=elements.tolist(), historical=historical,
                  reconstructed_initial_sha256=expected, data_sha256=original["data_sha256"],
                  trained_checkpoint_sha256=original["checkpoint_sha256"], train_order_sha256=order.hexdigest(),
                  history_sha256=training.file_sha(folder/"history.json"), torch=str(torch.__version__),
                  max_abs_delta_val_energy_eV=abs(record["replay"]["val"]["energy_mae_eV"]-historical["val"]["energy_mae_eV"]),
                  max_abs_delta_val_force_eV_A=abs(record["replay"]["val"]["force_mae_eV_A"]-historical["val"]["force_mae_eV_A"]))
    RESULT.mkdir(exist_ok=True, parents=True)
    training.save_json(RESULT / f"{panel}_seed{seed}.json", record)
    print(panel, seed, expected, "first epoch verified", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--panel", choices=PANELS, required=True)
    parser.add_argument("--seed", choices=SEEDS, type=int, required=True)
    args = parser.parse_args()
    check_one(args.panel, args.seed)
