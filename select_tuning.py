"""Lock validation-selected learning rates and the prespecified AtomField controls."""

import hashlib
import json
from pathlib import Path


def select(root):
    selected = {}
    for model in ("field", "nequip"):
        names = [f"{model}_lr{lr}" for lr in ("0.0003", "0.001", "0.003")]
        records = {name: json.loads((root / name / "history.json").read_text()) for name in names}
        if not all(record["complete"] for record in records.values()):
            raise ValueError(f"{model} learning rate sweep is still running")
        selected[f"{model}_selected"] = min(names, key=lambda name: records[name]["best_val"]["mae_eV"])
    for name in ("field_lr0.001", "field_zero", "field_no_square", "field_depth1"):
        selected[name] = name

    locked = {}
    for name, run in selected.items():
        record = json.loads((root / run / "history.json").read_text())
        if not record["complete"]:
            raise ValueError(f"{run} is still running")
        checkpoint = root / run / "best.pt"
        locked[name] = dict(run=run, checkpoint=str(checkpoint), config=record["config"],
                            best_epoch=record["best_epoch"], val_mae_eV=record["best_val"]["mae_eV"],
                            sha256=hashlib.sha256(checkpoint.read_bytes()).hexdigest())
    return locked


if __name__ == "__main__":
    root = Path("results/tuning")
    locked = select(root)
    (root / "selection.json").write_text(json.dumps(locked, indent=2) + "\n")
    print("\n".join(f"{label}: {entry['run']} @ epoch {entry['best_epoch']}"
                    for label, entry in locked.items()))
