"""Evaluate the paired QM9 width choices after every run has selected its weights."""

import argparse
import csv
import hashlib
import json
from pathlib import Path

import numpy as np
import torch

from atom_field import AtomFieldPotential
from benchmark import metrics


MODES = ("fixed", "shared", "per_channel")
SEEDS = (43, 44, 45)


def summary(rows):
    scores = {}
    for mode in MODES:
        for seed in SEEDS:
            group = [r for r in rows if r["mode"] == mode and r["seed"] == seed]
            assert len(group) == 28 and len({r["qm9_id"] for r in group}) == 28
            by_split = {}
            for split in ("test16", "test12", "pooled"):
                chosen = [r for r in group if split == "pooled" or r["split"] == split]
                by_split[split] = metrics(np.array([r["error_eV"] for r in chosen]),
                                          np.array([r["n_atoms"] for r in chosen]))
            scores[f"{mode}_seed{seed}"] = by_split
    return scores


def write_outputs(root, rows, locks):
    with (root / "predictions.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    scores = summary(rows)
    (root / "scores.json").write_text(json.dumps(scores, indent=2) + "\n")
    lines = ["# 初始场宽度的配对对照", "",
             "三版均为四通道、两层完整场模型。固定共享宽度 103 个参数，可学习共享宽度 104 个参数，各通道可学习宽度 107 个参数。所有宽度初始均为 0.6 Å。共享学习与独立学习之间只相差 3 个宽度自由度，传播核仍每层共享。", "",
             "按各自最低的验证集分子能量 MAE 锁定权重，再统一对之前用过的两个留出集评分。合并 MAE 在 28 个分子上等权计算。同一种子三版使用相同训练划分、批次和初始公共参数。单位为 eV/分子。", "",
             "| 种子 | 模型 | 最佳轮次 | 验证 MAE | 测试 16 | 测试 12 | 合并 28 | 最佳权重的初始场宽度 σ（Å） |",
             "|---:|---|---:|---:|---:|---:|---:|---|"]
    labels = {"fixed":"固定", "shared":"共享学习", "per_channel":"独立学习"}
    for seed in SEEDS:
        for mode in MODES:
            key = f"{mode}_seed{seed}"
            lock = locks[key]
            sc = scores[key]
            widths = lock["widths_A"]
            if mode != "per_channel":
                widths = widths[:1]
            parts = [f"{sc[s]['mae_eV']:.4f}" for s in ("test16", "test12", "pooled")]
            lines.append(f"| {seed} | {labels[mode]} | {lock['epoch']} | {lock['val_mae_eV']:.4f} | "
                         + " | ".join(parts) + " | " + ", ".join(f"{w:.3f}" for w in widths) + " |")
    lines.extend(["", "| 跨种子均值 | 验证 | 测试 16 | 测试 12 | 合并 28 |", "|---|---:|---:|---:|---:|"])
    for mode in MODES:
        keys = [f"{mode}_seed{s}" for s in SEEDS]
        values = [np.mean([locks[k]["val_mae_eV"] for k in keys])]
        values.extend(np.mean([scores[k][s]["mae_eV"] for k in keys]) for s in ("test16","test12","pooled"))
        lines.append("| " + labels[mode] + " | " + " | ".join(f"{v:.4f}" for v in values) + " |")
    differences = [scores[f"per_channel_seed{s}"]["pooled"]["mae_eV"] -
                   scores[f"shared_seed{s}"]["pooled"]["mae_eV"] for s in SEEDS]
    lines.extend(["", "独立宽度 MAE 减共享宽度 MAE，在三个配对种子的 28 分子合并测试集上分别为 "
                  + "、".join(f"{v:+.4f}" for v in differences)
                  + f" eV/分子，平均为 {np.mean(differences):+.4f}。同一批分子在三个种子间复用。",
                  "", "各通道学出了不同的宽度。图中按实际选中的 σ 绘制等长键（1 Å）的单个同宽源高斯对的峰值曲线；"
                  "经过通道混合、卷积和能量读出之后，整网的角度响应还受到其他参数影响。"])
    lines.extend(["", "[实验协议](protocol.md) · [逐分子结果](predictions.csv) · [权重与验证选模](selection.json)", "", "![验证所选宽度下的归一化峰值角度响应](learned_angles.png)"])
    (root / "REPORT.md").write_text("\n".join(lines) + "\n")


@torch.no_grad()
def evaluate(root, device):
    from width_train import load_data

    # Freeze every run before opening held-out labels.
    locks = {}
    for seed in SEEDS:
        paired = []
        for mode in MODES:
            key = f"{mode}_seed{seed}"
            hp = root/key/"history.json"
            h = json.loads(hp.read_text())
            ck = root/key/"best.pt"
            config = h["config"]
            if not (h["complete"] and h["epochs_run"] == len(h["history"]) == 200
                    and config["seed"] == seed and config["width_mode"] == mode and config["lr"] == 0.003
                    and config["batch_size"] == 8 and h["parameters"] == {"fixed":103,"shared":104,"per_channel":107}[mode]):
                raise ValueError(f"unexpected or unfinished training: {key}")
            if min(h["history"], key=lambda row: row["val_mae_eV"])["epoch"] != h["best_epoch"]:
                raise ValueError(f"incorrect best epoch: {key}")
            paired.append((h["shared_init_sha256"],h["cumulative_order_sha256"],h["reference_eV"]))
            locks[key] = dict(path=str(ck), sha256=hashlib.sha256(ck.read_bytes()).hexdigest(),
                              epoch=h["best_epoch"], val_mae_eV=h["best_val_mae_eV"],
                              widths_A=h["best_widths_A"])
        if any(x != paired[0] for x in paired[1:]):
            raise ValueError(f"mismatched paired initialization, order or reference for seed {seed}")
    (root/"selection.json").write_text(json.dumps(locks, indent=2) + "\n")
    ds = load_data(device, include_holdouts=True)
    rows, verification = [], {}
    for seed in SEEDS:
        for mode in MODES:
            key = f"{mode}_seed{seed}"
            ck = torch.load(locks[key]["path"], weights_only=True, map_location=device)
            if ck["epoch"] != locks[key]["epoch"] or ck["config"]["width_mode"] != mode:
                raise ValueError(f"wrong checkpoint: {key}")
            model = AtomFieldPotential(5, width_mode=mode).to(device)
            model.load_state_dict(ck["state_dict"])
            model.eval()
            def predict(ids):
                return torch.cat([ds.predict(model, batch).double() for batch in ids.split(8)])

            val = predict(ds.val)
            val_mae = float((val-ds.residual[ds.val]).abs().mean())
            if abs(val_mae - locks[key]["val_mae_eV"]) > 2e-4:
                raise ValueError(f"{key}: checkpoint and selected validation error disagree")
            # Independent check on a validation molecule with the trained widths.
            i = int(ds.val[0])
            keep = ds.mask[i]
            precise = AtomFieldPotential(5, width_mode=mode).to(device=device, dtype=torch.float64)
            precise.load_state_dict(ck["state_dict"])
            reference = precise(ds.z[i][keep], ds.pos[i][keep].double()).item()
            verification[key] = abs(val[0].item() - reference)
            torch.testing.assert_close(val[0], val.new_tensor(reference), rtol=2e-4, atol=1e-4)
            for split, ids in (("test16", ds.test), ("test12", ds.extra)):
                err = (predict(ids) - ds.residual[ids]).cpu().numpy()
                energies = ds.full_energy[ids].cpu().numpy()
                sizes = ds.mask[ids].sum(-1).cpu().numpy()
                qids = torch.as_tensor(ds.qm9_id,device=ids.device)[ids].cpu().numpy()
                for mol, n_atoms, y, delta in zip(qids, sizes, energies, err):
                    rows.append(dict(seed=seed,mode=mode,split=split,qm9_id=int(mol),n_atoms=int(n_atoms),
                                     target_eV=float(y),prediction_eV=float(y+delta),error_eV=float(delta)))
    write_outputs(root, rows, locks)
    (root/"verification.json").write_text(json.dumps(verification, indent=2) + "\n")
    print((root/"REPORT.md").read_text())


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("results/widths"))
    parser.add_argument("--device", default="cuda:0")
    args = parser.parse_args()
    evaluate(args.root, args.device)
