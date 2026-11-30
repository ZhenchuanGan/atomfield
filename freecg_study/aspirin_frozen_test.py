"""Evaluate one locked mixed-readout AtomField on the shared full rMD17 aspirin test split."""
import argparse
import fcntl
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

from benchmark_large_training import file_sha, save_json
from prepare_large_benchmark import EV_PER_KCAL_MOL
from .aspirin_varpro import AspirinPanel, PARENT, deployed, load_model


ARM = "multiscale_mixed"
CHUNK = 500


def completed_comparison(result, reference_file, folder):
    if not reference_file.is_file():
        print("FreeCG full test result pending. Rerun the same command after it finishes.", flush=True)
        return
    reference = json.loads(reference_file.read_text())
    for key in ("dataset", "target", "source_sha256", "split_sha256", "sizes", "n_evaluated"):
        if result[key] != reference[key]:
            raise ValueError(f"FreeCG full test has different {key}")
    if reference["model"] != "freecg":
        raise ValueError("Expected a FreeCG reference")
    methods = {}
    for record in (result, reference):
        methods[record["model"]] = dict(energy_mae_eV=record["test_mae"]*EV_PER_KCAL_MOL,
                                        force_mae_eV_A=record["test_force_mae"]*EV_PER_KCAL_MOL)
    delta = {key:methods[result["model"]][key]-methods["freecg"][key] for key in methods["freecg"]}
    comparison = dict(n_evaluated=result["n_evaluated"], methods=methods, atomfield_minus_freecg=delta,
                      freecg_test_sha256=file_sha(reference_file), atomfield_test_sha256=file_sha(folder/"test.json"))
    save_json(folder / "comparison.json", comparison)
    print("FULL TEST COMPARISON", json.dumps(comparison), flush=True)


def validated_lock(panel, archive, fitted):
    meta = fitted["provenance"]
    if (meta["channels"] not in (16, 32) or meta["source_sha256"] != panel.source_sha256
            or meta["split_sha256"] != panel.split_sha256):
        raise ValueError("Expected a frozen 16- or 32-channel fit on the archived aspirin data and split")
    double_field = (archive/"locked.pt").is_file()
    source = archive/("locked.pt" if double_field else "best.pt")
    if file_sha(source) != fitted["checkpoint_sha256"]:
        raise ValueError("Checkpoint checksum differs from fit.json")
    state = torch.load(source, map_location=panel.device, weights_only=True)
    info = {}
    if double_field:
        if state["provenance"] != meta or meta["readout"] != ARM:
            raise ValueError("FP64 model and fitted readout metadata differ")
        for split in ("train", "val"):
            np.testing.assert_array_equal(meta[f"{split}_rows"], panel.ids[panel.splits[split]])
        ck = state["field"]
        selected = state["selected_force_weight"]
        if selected != fitted["selected_force_weight"] or ck["state_dict"]["base.readout.weight"].dtype != torch.float64:
            raise ValueError("FP64 field or locked head differs from fit")
        center, head = state["center"], state["heads"][selected]
        info = dict(dtype="float64", selected_force_weight=selected)
    else:
        ck = state
        if meta["steps"] != 0 or fitted["best_step"] != 0:
            raise ValueError("Expected the frozen initialization")
        center = torch.as_tensor(fitted["train_center"], dtype=torch.float64, device=panel.device)
        head = fitted["heads"][ARM]
    epoch = fitted["best_step"] if double_field and "learning" in meta else 0
    if ck["epoch"] != epoch or ck["state_dict"]["base.readout.weight"].shape[1] != meta["channels"]:
        raise ValueError("Unexpected field epoch or width")
    for key in ("source_sha256", "split_sha256", "cutoff_A", "seed"):
        if ck[key] != meta[key]:
            raise ValueError(f"Fit and model differ in {key}")
    model = load_model(ck, panel.device)
    if double_field:
        model = model.double()
        model.load_state_dict(ck["state_dict"])
    if double_field or torch.device(panel.device).type == "cpu":
        model.backend = "dense"
    if model.base.field.cutoff != meta["cutoff_A"]:
        raise ValueError("Deployment cutoff differs from fit")
    return model, center, head, double_field, info


def evaluate(panel, archive, reference_file):
    fitted = json.loads((archive/"fit.json").read_text())
    meta = fitted["provenance"]
    model, center, head, double_field, info = validated_lock(panel, archive, fitted)
    sizes = [len(panel.splits["train"]), len(panel.splits["val"]), len(panel.test_rows)]
    variant = "learned" if "learning" in meta else "frozen"
    settings = dict(dataset="rMD17", target="aspirin", model=f"atomfield_{variant}{meta['channels']}", sizes=sizes,
                    readout=ARM, channels=meta["channels"], cutoff_A=meta["cutoff_A"], seed=meta["seed"],
                    checkpoint_sha256=fitted["checkpoint_sha256"], fit_sha256=file_sha(archive/"fit.json"),
                    source_sha256=panel.source_sha256, split_sha256=panel.split_sha256, **info)
    folder = archive/"full_test"
    state_file = folder/"progress.json"
    final = folder/"test.json"
    if final.is_file():
        result = json.loads(final.read_text())
        if any(result.get(k) != v for k, v in settings.items()) or result["n_evaluated"] != sizes[-1]:
            raise ValueError("Completed test has different provenance or sample count")
    else:
        state = dict(settings=settings, next_frame=0, energy_sum=0., frame_force_mae_sum=0., seconds=0.)
        if state_file.exists():
            state = json.loads(state_file.read_text())
            if state["settings"] != settings or not 0 <= state["next_frame"] <= sizes[-1]:
                raise ValueError("Partial test has different provenance or invalid sample count")
        else:
            save_json(state_file, state)
        for start in range(state["next_frame"], sizes[-1], CHUNK):
            clock = perf_counter()
            end = min(start+CHUNK, sizes[-1])
            E, F = deployed(model, panel, panel.test_xyz[start:end], None, center, ARM, head, double_field=double_field)
            # Restore the absolute energy and compare to the uncentered FP32 kcal/mol labels
            # supplied by FreeCG. Every aspirin frame has the same 21 atoms.
            energy = (E+panel.reference)/EV_PER_KCAL_MOL
            force = F.astype(np.float64)/EV_PER_KCAL_MOL
            state["energy_sum"] += float(np.abs(energy-panel.test_e_freecg[start:end]).sum())
            state["frame_force_mae_sum"] += float(np.abs(force-panel.test_force_freecg[start:end]).mean(axis=(1,2)).sum())
            state["seconds"] += perf_counter()-clock
            state["next_frame"] = end
            save_json(state_file, state)
            print(f"TEST {end}/{sizes[-1]}", flush=True)
        n = sizes[-1]
        e = state["energy_sum"]/n
        f = state["frame_force_mae_sum"]/n
        result = dict(**settings, n_evaluated=n, test_mae=e, test_force_mae=f,
                      energy_mae_eV=e*EV_PER_KCAL_MOL, force_mae_eV_A=f*EV_PER_KCAL_MOL,
                      test_seconds=state["seconds"],
                      fit_seconds=fitted["elapsed_seconds"] if double_field else fitted["fit_seconds"])
        save_json(final, result)
    print("ATOMFIELD FULL TEST", json.dumps(result), flush=True)
    completed_comparison(result, reference_file, folder)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path, help="Frozen field directory containing fit.json and a locked checkpoint")
    args = parser.parse_args()
    if not (args.archive/"fit.json").is_file() or not any((args.archive/s).is_file() for s in ("best.pt","locked.pt")):
        parser.error("archive must contain a completed fit.json and best.pt or locked.pt")
    torch.cuda.set_device("cuda:0")
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=False
    torch.use_deterministic_algorithms(True)
    folder = args.archive/"full_test"
    folder.mkdir(exist_ok=True)
    with (folder/"job.lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX|fcntl.LOCK_NB)
        except BlockingIOError:
            parser.exit(1, "This archive is already being evaluated.\n")
        panel = AspirinPanel("cuda:0", load_test=True)
        if len(panel.test_rows) != 99000:
            raise ValueError("Expected the complete 99,000-frame aspirin test split")
        evaluate(panel, args.archive, PARENT/"freecg"/"test.json")


if __name__ == "__main__":
    main()
