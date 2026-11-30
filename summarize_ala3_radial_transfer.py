"""Audit the projected, readout-refitted full backbone against both independently trained models."""
import numpy as np
import torch

from benchmark_large_training import file_sha, save_json
from init_field_provenance import state_fingerprint
from summarize_field_training_ablation import predict_errors, write_csv
from summarize_md22_independent import OUT, PANEL, SEEDS, data_for_audit, read, replay_three, state_field
from summarize_md22_varpro import frame_interval


def main():
    torch.set_num_threads(1)
    data = data_for_audit()
    protocol_hash = file_sha(OUT/"protocol.json")
    protocol = read(OUT/"protocol.json")
    rows = []
    per_seed_adaptation = []
    for seed in SEEDS:
        folders = {method: OUT/method/f"seed{seed}" for method in ("full", "spherical", "spherical_on_full")}
        metrics = {method: read(folder/"metrics.json") for method, folder in folders.items()}
        parent = torch.load(folders["full"]/"best.pt", weights_only=True, map_location="cpu")
        cross = torch.load(folders["spherical_on_full"]/"refit.pt", weights_only=True, map_location="cpu")
        transferred = metrics["spherical_on_full"]
        frozen = state_field(cross)
        assert state_fingerprint(frozen) == transferred["field_sha256"] == parent["field_sha256"]
        assert all(torch.equal(value, frozen[name]) for name, value in state_field(parent).items())
        assert cross["protocol_sha256"] == protocol_hash and cross["manifest_sha256"] == data["manifest_sha"]
        assert cross["spherical_settings"] == transferred["spherical_settings"] == protocol["spherical_settings"]
        assert cross["parent_sha256"] == transferred["parent_sha256"] == file_sha(folders["full"]/"best.pt")
        assert transferred["checkpoint_sha256"] == file_sha(folders["spherical_on_full"]/"refit.pt")
        assert transferred["selected_step"] == metrics["full"]["best_step"] == parent["epoch"]
        for info in metrics.values():
            assert info["data_sha256"] == data["sha"] and info["split_frame_sha256"] == data["split_hash"]
            assert info["radius_graph_sha256"] == data["graph"] and info["protocol_sha256"] == protocol_hash
            assert info["panel"] == PANEL and info["seed"] == seed
        assert transferred["inner"]["n_train"] == len(data["tr"])
        assert transferred["inner"]["stationarity"] < 1e-7 and transferred["reloaded_objective_discrepancy"] < .001
        checks = transferred["validation_quadrature_check"]
        assert len(checks["frame_idx"]) == 3
        for key, value in checks["config"].items():
            assert protocol["quadrature_check"][key] == value
        with np.load(folders["spherical_on_full"]/"test_predictions.npz") as pred:
            replay_force, replay_energy = replay_three(cross, "spherical", pred)
        assert replay_force < .001 and replay_energy < .05
        row = dict(seed=seed, full_step=parent["epoch"], spherical_step=metrics["spherical"]["best_step"],
                   refinement_max_mean_force_eV_A=max(checks["mean_abs_delta_force_eV_A"]),
                   refinement_max_energy_eV=max(checks["abs_delta_energy_eV"]), replay_max_mean_force_eV_A=replay_force)
        frames = {}
        for method, folder in folders.items():
            scores, frames[method] = predict_errors(folder,data,metrics[method]["splits"]["test"])
            row[method+"_force"] = scores["force_mae_eV_A"]
            row[method+"_energy"] = scores["energy_mae_eV"]
        projected_gap = frames["spherical_on_full"] - frames["full"]
        independent_gap = frames["spherical"] - frames["full"]
        adaptation = frames["spherical_on_full"] - frames["spherical"]
        np.testing.assert_allclose(projected_gap, independent_gap + adaptation, atol=1.e-12)
        row.update(projected_minus_full_force=float(projected_gap.mean()),
                   independent_spherical_minus_full_force=float(independent_gap.mean()),
                   adaptation_gain_force=float(adaptation.mean()))
        per_seed_adaptation.append(adaptation)
        rows.append(row)
    means = {k:float(np.mean([r[k] for r in rows])) for k in rows[0] if k not in ("seed","full_step","spherical_step")}
    out = OUT/"spherical_on_full"
    write_csv(out/"paired.csv",rows)
    save_json(out/"summary.json",dict(panel=PANEL, protocol_sha256=protocol_hash,
              comparison="Spherically average a validation-selected full backbone; refit its per-element quadratic "
                         "readout on training data. Compare with the independently optimized spherical and full models.",
              adaptation_gain_definition="Spherical-on-full test force MAE minus independently trained spherical test force MAE.",
              units={"energy":"eV/molecule","force":"eV/angstrom per Cartesian component"}, means=means, seeds=rows,
              adaptation_gain_conditional_frame_interval_95=frame_interval(per_seed_adaptation)))
    print(rows)


if __name__ == "__main__":
    main()
