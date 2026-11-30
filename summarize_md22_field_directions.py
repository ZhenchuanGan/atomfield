"""Compare field learning and the interlayer spherical projection on matched MD22 frames."""
import csv
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

from benchmark_md22_varpro import OUT, PANELS, SEEDS
from benchmark_md22_spherical import OUT as SPHERICAL
from benchmark_large_training import file_sha
from summarize_field_training_ablation import labels, predict_errors
from summarize_md22_varpro import frame_interval


SYSTEMS = {"ala3_256": "短肽", "stachyose_256": "水苏糖", "nanotube_256": "碳纳米管"}
CONTRASTS = {
    "learn_full": ("initial_full", "selected_full"),
    "orientation_initial": ("initial_spherical", "initial_full"),
    "orientation_selected": ("selected_spherical", "selected_full"),
}


def read(path):
    return json.loads(path.read_text())


def seed_errors(panel, seed, data):
    full = OUT / panel / f"seed{seed}"
    selected = read(full / "metrics.json")
    step0 = read(full / "step0_replay.json")
    shell0 = SPHERICAL / panel / f"seed{seed}"
    shell0_meta = read(shell0 / "metrics.json")
    shell = full / "spherical_refit"
    refit = read(shell / "metrics.json")
    switch = full / "spherical_switch"
    frozen = read(switch / "metrics.json")
    assert selected["checkpoint_sha256"] == refit["parent_sha256"] == frozen["parent_sha256"] == file_sha(full/"best.pt")
    assert selected["best_step"] == refit["selected_step"] == frozen["epoch"]
    assert selected["initial_state_sha256"] == shell0_meta["initial_state_sha256"] == refit["initial_state_sha256"]
    for record in (selected, shell0_meta, refit, frozen):
        assert record["data_sha256"] == data["sha"] and record["split_frame_sha256"] == data["split_hashes"]
    parent = torch.load(full/"best.pt", map_location="cpu", weights_only=True)
    fitted = torch.load(shell/"refit.pt", map_location="cpu", weights_only=True)
    for key, value in parent["state_dict"].items():
        if key.startswith("base.field."):
            assert torch.equal(value, fitted["state_dict"][key])
    assert refit["inner"]["n_train"] == 256 and refit["inner"]["stationarity"] < 1.e-7
    splits = {
        "initial_full": (full, step0["scores"], "step0_test_predictions.npz"),
        "initial_spherical": (shell0, shell0_meta["splits"]["test"], "test_predictions.npz"),
        "selected_full": (full, selected["splits"]["test"], "test_predictions.npz"),
        "selected_spherical": (shell, refit["splits"]["test"], "test_predictions.npz"),
        "selected_switch_only": (switch, frozen["spherical"], "test_predictions.npz"),
    }
    row = dict(panel=panel, seed=seed, best_step=selected["best_step"])
    errors = {}
    for name, (folder, reference, filename) in splits.items():
        metrics, errors[name] = predict_errors(folder, data, reference, filename)
        row[name + "_force"] = metrics["force_mae_eV_A"]
        row[name + "_energy"] = metrics["energy_mae_eV"]
    changes = {name: errors[a]-errors[b] for name, (a,b) in CONTRASTS.items()}
    if selected["best_step"] == 0:
        # This is one checkpoint. A repeated FP32 evaluation can differ in its last few digits.
        np.testing.assert_allclose(changes["learn_full"], 0., atol=1.e-4)
        changes["learn_full"][:] = 0.
    for name, values in changes.items():
        row[name] = float(values.mean())
    row["switch_change_in_force_prediction"] = frozen["spherical_minus_original"]["force_mean_abs_change_eV_A"]
    return row, changes


def plot(rows, panels):
    plt.rcParams.update({"font.family": ["Noto Sans CJK JP", "DejaVu Sans"], "font.size": 10})
    fig, axes = plt.subplots(1, 3, figsize=(10.8, 3.5), sharey=True, layout="constrained")
    titles = ("学习完整场的收益", "初始场保留朝向的收益", "训练后场保留朝向的收益")
    for ax, color, title, name in zip(axes, ("#0d666b", "#985524", "#66568b"), titles, CONTRASTS):
        ax.axvline(0, color="#878787", linewidth=.9)
        for i, panel in enumerate(PANELS):
            group = [r for r in rows if r["panel"] == panel]
            scores = [r[name] for r in group]
            ax.scatter(scores, i+np.array([-.12,0,.12]), color=color, s=20, alpha=.65)
            effect = panels[panel]["effects"][name]
            lo, hi = effect["conditional_frame_interval"]
            ax.hlines(i, lo, hi, color=color, lw=2.5)
            ax.scatter(effect["mean"], i, marker="D", color=color, s=30, zorder=3)
        ax.set_title(title, fontsize=12, loc="left")
        ax.spines[["top","right"]].set_visible(False)
        ax.grid(axis="x", alpha=.17)
        ax.set_yticks(range(len(PANELS)), [SYSTEMS[p] for p in PANELS])
        ax.set_xlabel("力 MAE 的减少量（eV/Å）")
    axes[0].invert_yaxis()
    limits = [ax.get_xlim() for ax in axes]
    for ax in axes:
        ax.set_xlim(min(lo for lo, _ in limits), max(hi for _, hi in limits))
    fig.suptitle("MD22 留出构型上的配对比较", fontsize=16)
    fig.supxlabel("圆点为三个种子，菱形为均值。线段为对同一组测试帧做时间块重采样的 95% 区间。", fontsize=9)
    fig.savefig(OUT / "field_directions.png", dpi=180, facecolor="white")
    plt.close(fig)


def main():
    panels, rows = {}, []
    for panel in PANELS:
        data = labels(panel)
        by_effect = {key: [] for key in CONTRASTS}
        group = []
        for seed in SEEDS:
            row, changes = seed_errors(panel, seed, data)
            group.append(row)
            for key, values in changes.items():
                by_effect[key].append(values)
        rows.extend(group)
        effects = {}
        for key, frames in by_effect.items():
            gains = [float(np.mean(values)) for values in frames]
            effects[key] = dict(by_seed=gains, mean=float(np.mean(gains)), conditional_frame_interval=frame_interval(frames))
        averages = {key:float(np.mean([r[key] for r in group])) for key in group[0] if key not in {"panel","seed","best_step"}}
        panels[panel] = dict(means=averages, effects=effects)
    with (OUT / "field_directions.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)
    (OUT / "field_directions.json").write_text(json.dumps(dict(panels=panels, seeds=SEEDS,
        contrasts=CONTRASTS,units={"force":"eV/angstrom per component","energy":"eV/molecule"},
        protocol="Each frozen feature map has its train-only least-squares-optimal quadratic head. The selected backbone was optimized and selected with the full interlayer field; selected_switch_only keeps its full-field head fixed."),indent=2, allow_nan=False)+"\n")
    plot(rows, panels)


if __name__ == "__main__":
    main()
