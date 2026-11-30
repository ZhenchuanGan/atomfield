"""Evaluate six completed, validation-selected cross-layer ablation checkpoints."""

import argparse
import csv
import hashlib
import json
from pathlib import Path

import numpy as np

from evaluate_holdout import evaluate


SEEDS = (43, 44, 45)
VARIANTS = ("full", "center_gaussian")
SPLITS = ("old_test", "fresh", "pooled")


def freeze(root, original):
    fingerprint = hashlib.sha256(original.read_bytes()).hexdigest()
    histories, selection = {}, {}
    for seed in SEEDS:
        paired = []
        for variant in VARIANTS:
            run = f"{variant}_seed{seed}"
            history = json.loads((root / run / "history.json").read_text())
            config = history["config"]
            if not (history["complete"] and history["epochs_run"] == len(history["history"]) == 200
                    and history["data_sha256"] == fingerprint and history["parameters"] == 103
                    and config["seed"] == seed and config["interlayer"] == variant
                    and config["lr"] == 0.003 and config["patience"] == 0 and config["depth"] == 2):
                raise ValueError(f"Incomplete or unexpected paired run: {run}")
            best = min(history["history"], key=lambda item: item["val"]["mae_eV"])
            if history["best_epoch"] != best["epoch"]:
                raise ValueError(f"{run}: checkpoint epoch was not selected by validation MAE")
            paired.append(({k: v for k, v in config.items() if k != "interlayer"},
                           history["initial_state_sha256"], history["cumulative_order_sha256"]))
            ckpt = root / run / "best.pt"
            selection[run] = dict(checkpoint=str(ckpt), sha256=hashlib.sha256(ckpt.read_bytes()).hexdigest(),
                                  best_epoch=best["epoch"], best_val_mae_eV=best["val"]["mae_eV"])
            histories[run] = history
        if paired[0] != paired[1]:
            raise ValueError(f"Configuration, initialization or batch order differs for seed {seed}")
    return histories, selection


def mae_contrast(rows):
    full = np.mean([r["full_abs_error_eV"] for r in rows])
    reset = np.mean([r["center_gaussian_abs_error_eV"] for r in rows])
    delta = np.array([r["advantage_full_eV"] for r in rows])
    return dict(n_molecules=len(rows), full_mae_eV=float(full), center_gaussian_mae_eV=float(reset),
                advantage_full_eV=float(reset - full), full_wins=int((delta > 0).sum()),
                center_gaussian_wins=int((delta < 0).sum()), ties=int((delta == 0).sum()))


def compare(out):
    with (out / "predictions.csv").open() as fh:
        raw = {(r["model"], int(r["qm9_id"])): r for r in csv.DictReader(fh)}
    ids = [qm9_id for name, qm9_id in raw if name == "composition"]
    pairs, scores = [], {}
    for seed in SEEDS:
        group = []
        for qm9_id in ids:
            left, right = (raw[f"{variant}_seed{seed}", qm9_id] for variant in VARIANTS)
            error_full = abs(float(left["error_eV"]))
            error_reset = abs(float(right["error_eV"]))
            group.append(dict(seed=seed, split=left["split"], qm9_id=qm9_id, formula=left["formula"],
                              full_abs_error_eV=error_full, center_gaussian_abs_error_eV=error_reset,
                              advantage_full_eV=error_reset - error_full))
        pairs.extend(group)
        scores[seed] = {s: mae_contrast([r for r in group if s == "pooled" or r["split"] == s]) for s in SPLITS}

    with (out / "paired_errors.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=pairs[0].keys())
        writer.writeheader()
        writer.writerows(pairs)
    mean_by_molecule = []
    for qm9_id in ids:
        rows = [r for r in pairs if r["qm9_id"] == qm9_id]
        avg = {k: float(np.mean([r[k] for r in rows]))
               for k in ("full_abs_error_eV", "center_gaussian_abs_error_eV", "advantage_full_eV")}
        mean_by_molecule.append(dict(split=rows[0]["split"], qm9_id=qm9_id, **avg))
    mean_scores = {s: mae_contrast([r for r in mean_by_molecule if s == "pooled" or r["split"] == s])
                   for s in SPLITS}
    (out / "paired_summary.json").write_text(json.dumps(dict(per_seed=scores, seed_mean=mean_scores),
                                                        indent=2, allow_nan=False) + "\n")
    return scores, mean_scores


def make_plot(histories, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 3, figsize=(11, 3.2), sharex=True, sharey=True, layout="constrained")
    for seed, ax in zip(SEEDS, axes):
        for variant, label, color in zip(VARIANTS, ("Full field", "Center Gaussian"), ("#007689", "#bb5226")):
            h = histories[f"{variant}_seed{seed}"]
            x = [r["epoch"] for r in h["history"]]
            y = [r["val"]["mae_eV"] for r in h["history"]]
            ax.plot(x, y, label=label, lw=1.35, color=color)
            ax.scatter(h["best_epoch"], h["best_val"]["mae_eV"], s=28, color=color, ec="white", lw=0.5)
        ax.set_title(f"Seed {seed}")
        ax.set_xlabel("Epoch")
        ax.set_ylim(bottom=0)
        ax.grid(axis="y", alpha=0.2)
    axes[0].set_ylabel("Validation energy MAE (eV/molecule)")
    axes[0].legend(frameon=False, fontsize=9)
    fig.savefig(path, dpi=170)
    plt.close(fig)


def make_report(root, histories, scores, means, out):
    raw = json.loads((out / "metrics.json").read_text())["scores"]
    consistent = sum(all(scores[s][k]["advantage_full_eV"] > 0 for k in ("old_test", "fresh"))
                     for s in SEEDS)
    pooled = means["pooled"]
    lines = [
        "# 第一层场的跨层传递对照",
        "",
        f"三个配对种子中，完整场在两组测试分子上同时领先的有 {consistent} 个。先按种子求 MAE，再取平均，"
        f"28 个测试分子上的完整场误差为 {pooled['full_mae_eV']:.4f} eV/分子，"
        f"中心重建误差为 {pooled['center_gaussian_mae_eV']:.4f} eV/分子。",
        "",
        "两个独立训练的模型均为四通道、两层、103 个可学习参数。完整模型传递逐原子的第一层场。对照在第一层之后取四个中心值，作为一个局部原点处、宽度为 0.6 Å 的各向同性高斯的幅度，再交给相同的第二层。两版都能利用第一层中心值中的几何信息，第二层也都能重新使用邻居相对位移。",
        "",
        "每个配对使用相同的种子、初始参数、每轮批次顺序、训练与验证数据。Adam 学习率统一取先前实验为完整模型选出的 0.003，batch size 8，每个模型训练 200 轮，仅按 16 个验证分子上的最低分子能量 MAE 选当前版本自己的权重。这个比较限定于共同的学习率。两组测试分子在之前的实验中都已评估过。所有能量误差单位为 eV/分子。",
        "",
        "| 种子 | 跨层状态 | 最佳轮次 | 训练 MAE | 验证 MAE | 原测试 16 | 补充测试 12 | 合并 28 |",
        "|---:|---|---:|---:|---:|---:|---:|---:|",
    ]
    for seed in SEEDS:
        for v, label in zip(VARIANTS, ("完整场", "中心重建")):
            name = f"{v}_seed{seed}"
            h = histories[name]
            s = raw[name]
            key = f"{v}_mae_eV"
            lines.append(f"| {seed} | {label} | {h['best_epoch']} | {h['best_train']['mae_eV']:.4f} | "
                         f"{h['best_val']['mae_eV']:.4f} | {s['old_test']['mae_eV']:.4f} | "
                         f"{s['fresh']['mae_eV']:.4f} | {scores[seed]['pooled'][key]:.4f} |")
    lines.extend(["", "## 配对差值", "",
                  "差值 Δ 为中心重建 MAE 减去完整场 MAE，正值表示完整场误差更小。最后一列是合并测试集上完整场绝对误差更小的分子数。均值行先对每个分子的绝对误差取种子均值，再统计分子数。", "",
                  "| 种子 | 验证 Δ | 原测试 Δ | 补充测试 Δ | 合并 Δ | 完整场胜出分子数 / 28 |",
                  "|---|---:|---:|---:|---:|---:|"])
    val_deltas = []
    for seed in SEEDS:
        diff = histories[f"center_gaussian_seed{seed}"]["best_val"]["mae_eV"] - histories[f"full_seed{seed}"]["best_val"]["mae_eV"]
        val_deltas.append(diff)
        vals = [scores[seed][s]["advantage_full_eV"] for s in SPLITS]
        lines.append(f"| {seed} | {diff:+.4f} | " + " | ".join(f"{v:+.4f}" for v in vals)
                     + f" | {scores[seed]['pooled']['full_wins']} |")
    lines.append(f"| 均值 | {np.mean(val_deltas):+.4f} | "
                 + " | ".join(f"{means[s]['advantage_full_eV']:+.4f}" for s in SPLITS)
                 + f" | {means['pooled']['full_wins']} |")
    lines.extend(["", "![三个种子的验证学习曲线](validation.png)", "", "## 异构体能量差", ""])
    pair = raw["composition"]["pooled_isomers"]["pairs"][0]
    lines.extend([f"28 个分子中只有一对同分子式异构体，{pair['formula']} 的 QM9 ID "
                  f"{pair['id_j']} 相对 {pair['id_i']} 的标签能量差为 {pair['true_j_minus_i_eV']:+.4f} eV。"
                  "元素计数给出的差为零。下表是按相同方向计算的预测差。", "",
                  "| 种子 | 完整场 (eV) | 中心重建 (eV) |", "|---|---:|---:|"])
    for seed in SEEDS:
        gaps = [raw[f"{v}_seed{seed}"]["pooled_isomers"]["pairs"][0]["pred_j_minus_i_eV"] for v in VARIANTS]
        lines.append(f"| {seed} | {gaps[0]:+.4f} | {gaps[1]:+.4f} |")
    lines.extend(["", "训练样本为 64 个含氢至多 8 原子的 QM9 分子。28 个测试分子在三个种子间复用。"
                  "保留完整场同时保留了离中心的方向结构和径向形状，这个对照只能估计它们合在一起的作用。",
                  "", "[每个分子的预测](evaluation/predictions.csv) · [配对误差](evaluation/paired_errors.csv) · "
                  "[验证选模与权重哈希](selection.json) · [对照协议](protocol.md) · [学习率敏感性](learning_rates.md)"])
    (root / "REPORT.md").write_text("\n".join(lines) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("results/bridge"))
    parser.add_argument("--original", type=Path, default=Path("data/qm9_small.npz"))
    parser.add_argument("--supplement", type=Path, default=Path("data/qm9_fresh.npz"))
    args = parser.parse_args()
    histories, selection = freeze(args.root, args.original)
    (args.root / "selection.json").write_text(json.dumps(selection, indent=2) + "\n")
    out = args.root / "evaluation"
    evaluate([Path(row["checkpoint"]) for row in selection.values()],
             args.original, args.supplement, out, selection)
    scores, means = compare(out)
    make_plot(histories, args.root / "validation.png")
    make_report(args.root, histories, scores, means, out)


if __name__ == "__main__":
    main()
