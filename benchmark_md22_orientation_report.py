"""Report the paired full/spherical MD22 orientation confirmation from completed predictions."""
import argparse
import csv
import hashlib
from pathlib import Path

import numpy as np

from benchmark_large_training import file_sha, save_json
from extract_large_readout import radius_edges
from run_md22_orientation_fit import ARTIFACTS, MATCHED_KEYS
from summarize_field_training_ablation import predict_errors
from summarize_md22_varpro import frame_interval
from summarize_quadratic_replication import read


ROOT = Path(__file__).resolve().parent
VARIANTS = ("full", "spherical")
METRICS = ("force_mae_eV_A", "energy_mae_eV")
SPLITS = ("train", "val", "test")
PRIMARY = ("dha", "stachyose", "atat", "atat_cgcg", "buckyball", "nanotube")


def check_equal(label, actual, expected):
    if actual != expected:
        raise ValueError(f"{label} differs: got {actual!r}, expected {expected!r}")


def read_reference(data_dir, panel, cutoff):
    path = data_dir / f"{panel}.npz"
    manifest = read(path.with_suffix(".json"))
    data_hash = file_sha(path)
    check_equal(f"{panel} subset hash", data_hash, manifest["subset_sha256"])
    with np.load(path, allow_pickle=False) as src:
        tr, va, te = (src[s + "_idx"] for s in SPLITS)
        frame = src["frame_idx"]
        np.testing.assert_array_equal(np.sort(np.r_[tr, va, te]), np.arange(len(frame)))
        check_equal(f"{panel} split sizes", (len(tr), len(va), len(te)), (256, 32, 64))
        if not np.all(np.diff(frame[np.r_[tr, va, te]]) > 0):
            raise ValueError(f"{panel} split timestamps must be unique and chronological")
        split_hash = {s: hashlib.sha256(frame[idx].astype("<i8").tobytes()).hexdigest()
                      for s, idx in zip(SPLITS, (tr, va, te))}
        check_equal(f"{panel} split hashes", split_hash, manifest["split_frame_sha256"])
        graph = hashlib.sha256()
        for pos in src["pos"]:
            edges = radius_edges(pos, cutoff, "cpu").numpy().astype("<i8", copy=False)
            graph.update(edges.tobytes())
            graph.update(np.asarray(edges.shape[1], dtype="<i8").tobytes())
        hashes = dict(data_sha256=data_hash, manifest_sha256=file_sha(path.with_suffix(".json")),
                      split_frame_sha256=split_hash, radius_graph_sha256=graph.hexdigest())
        energy = src["energy"]
        return dict(frame=frame, te=te, va=va, energy=energy[te], force=src["force"][te],
                    e_scale=float(energy[tr].std())), hashes


def read_variant(folder, expected, reference):
    scores = read(folder / "metrics.json")
    for key, value in expected.items():
        check_equal(f"{folder} {key}", scores[key], value)
    timing = read(folder / "timing.json")
    artifact_hashes = {name: file_sha(folder / name) for name in ARTIFACTS}
    check_equal(f"{folder} completed outputs", artifact_hashes, timing["artifacts_sha256"])
    check_equal(f"{folder} selected checkpoint", scores["checkpoint_sha256"], artifact_hashes["best.pt"])
    if not np.isfinite(timing["wall_seconds"]) or timing["wall_seconds"] <= 0:
        raise ValueError(f"{folder} has invalid elapsed time")
    test, force_error = predict_errors(folder, reference, scores["splits"]["test"])
    path = folder / "test_predictions.npz"
    with np.load(path, allow_pickle=False) as pred:
        energy_error = np.abs(pred["energy_eV"] - reference["energy"])
    if not all(np.isfinite(e).all() for e in (energy_error, force_error)):
        raise ValueError(f"{folder} contains non-finite test errors")
    return dict(test=test, frame_errors=(force_error, energy_error), step=scores["best_step"],
                last_step=scores["steps"], wall_seconds=timing["wall_seconds"],
                matched={key: scores[key] for key in MATCHED_KEYS},
                quadrature=scores.get("validation_quadrature_check"), predictions_sha256=artifact_hashes[path.name])


def read_pair(out, molecule, panel, group, seed, reference, hashes, protocol):
    runs = [read_variant(out/panel/v/f"seed{seed}", dict(variant=v, panel=panel, seed=seed, **hashes), reference)
            for v in VARIANTS]
    full, spherical = runs
    check_equal(f"{panel} seed{seed} paired inputs", full["matched"], spherical["matched"])
    row = dict(group=group, molecule=molecule, panel=panel, seed=seed, full_step=full["step"],
               spherical_step=spherical["step"], initial_state_sha256=full["matched"]["initial_state_sha256"])
    for variant, run in zip(VARIANTS, runs):
        row.update({f"{variant}_{m}": run["test"][m] for m in METRICS})
        row[f"{variant}_predictions_sha256"] = run["predictions_sha256"]
        row[f"{variant}_last_step"] = run["last_step"]
        row[f"{variant}_wall_seconds"] = run["wall_seconds"]
    quadrature = spherical["quadrature"]
    check = protocol["quadrature_check"]
    check_equal("spherical quadrature validation frames", quadrature["frame_idx"],
                reference["frame"][reference["va"]][check["val_ordinals"]].tolist())
    check_equal("standard quadrature", quadrature["standard"], protocol["spherical_settings"])
    check_equal("refined quadrature", quadrature["refined"], {k: check[k] for k in quadrature["standard"]})
    for key in ("abs_delta_energy_eV", "mean_abs_delta_force_eV_A", "max_abs_delta_force_eV_A"):
        values = np.asarray(quadrature[key])
        if values.shape != (len(check["val_ordinals"]),) or not np.isfinite(values).all() or np.any(values < 0):
            raise ValueError(f"{panel} seed{seed} invalid quadrature check {key}")
        row["spherical_quadrature_max_frame_" + key] = float(values.max())
    delta = np.array(spherical["frame_errors"]) - np.array(full["frame_errors"])
    for metric, values in zip(METRICS, delta):
        row["delta_" + metric] = float(values.mean())
    return row, delta


def summarize_molecule(molecule, group, rows, deltas):
    row = dict(group=group, molecule=molecule, seeds=len(rows),
               full_force_winning_seeds=sum(r["delta_force_mae_eV_A"] > 0 for r in rows))
    for k, metric in enumerate(METRICS):
        for variant in VARIANTS:
            key = f"{variant}_{metric}"
            row[key] = float(np.mean([r[key] for r in rows]))
        row["delta_" + metric] = float(deltas[:, k].mean())
        low, high = frame_interval(deltas[:, k])
        row[f"delta_{metric}_lo95"] = low
        row[f"delta_{metric}_hi95"] = high
    denominator = row["spherical_force_mae_eV_A"]
    row["force_improvement_pct"] = 100 * row["delta_force_mae_eV_A"] / denominator if denominator else None
    return row


def macro_summary(rows):
    keys = [f"{method}_{metric}" for method in (*VARIANTS, "delta") for metric in METRICS]
    result = {key: float(np.mean([r[key] for r in rows])) for key in keys}
    rates = [r["force_improvement_pct"] for r in rows]
    result.update(molecules=len(rows),
                  full_force_winning_molecules=sum(r["delta_force_mae_eV_A"] > 0 for r in rows),
                  molecules_with_two_or_more_full_force_seed_wins=sum(r["full_force_winning_seeds"] >= 2 for r in rows),
                  mean_molecule_force_improvement_pct=float(np.mean(rates)) if None not in rates else None)
    both = sum(r["delta_force_mae_eV_A"] > 0 and r["full_force_winning_seeds"] >= 2 for r in rows)
    result["molecules_meeting_both_force_conditions"] = both
    result["registered_force_advantage_criterion_met"] = (
        None if None in rates else bool(result["mean_molecule_force_improvement_pct"] > 0 and both >= 4))
    return result


def write_table(path, rows, fields):
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]) if rows else fields)
        writer.writeheader()
        writer.writerows(rows)


def write_report(out, result):
    pairs = result["paired"]
    lines = ["# MD22 完整场与球面平均场的独立训练对照", "",
             f"预定 {result['expected_pairs']} 对，已取得 {len(pairs)} 对。每对共用体系、数据窗口、半径图及初始化，分别训练并用验证集选模。",
             "", "主指标为全原子笛卡尔力分量的测试 MAE（eV/Å）。能量为每构型总能量 MAE（eV/分子）。差值取球面平均场减完整场，正数表示完整场误差更低。",
             "", "| 分子 | 组别 | 种子 | 完整场力 | 球面平均力 | 力差值 | 完整场能量 | 球面平均能量 |",
             "|---|---|---:|---:|---:|---:|---:|---:|"]
    groups = {"primary": "主检验", "replication": "复核"}
    for r in pairs:
        lines.append(f"| {r['molecule']} | {groups[r['group']]} | {r['seed']} | {r['full_force_mae_eV_A']:.5f} | "
                     f"{r['spherical_force_mae_eV_A']:.5f} | {r['delta_force_mae_eV_A']:+.5f} | "
                     f"{r['full_energy_mae_eV']:.5f} | {r['spherical_energy_mae_eV']:.5f} |")
    if result["molecules"]:
        lines += ["", "## 三个种子齐全的分子", "",
                  "| 分子 | 组别 | 平均力差值 | 配对时间块 95% 区间 | 完整场力获胜种子 | 平均能量差值 |",
                  "|---|---|---:|---|---:|---:|"]
        for r in result["molecules"]:
            lines.append(f"| {r['molecule']} | {groups[r['group']]} | {r['delta_force_mae_eV_A']:+.5f} | "
                         f"[{r['delta_force_mae_eV_A_lo95']:+.5f}, {r['delta_force_mae_eV_A_hi95']:+.5f}] | "
                         f"{r['full_force_winning_seeds']}/3 | {r['delta_energy_mae_eV']:+.5f} |")
        lines += ["", "区间在固定体系、时间窗口及三个初始化的条件下，按原轨迹顺序对四个连续测试时点作循环分块重采样，共 4096 次。两种模型、三个种子使用相同的抽样帧。"]
    macro = result["primary_macro"]
    if macro:
        pct = macro["mean_molecule_force_improvement_pct"]
        lines += ["", "## 六个主检验分子的等权结果", "",
                  f"完整场和球面平均场的平均力 MAE 分别为 {macro['full_force_mae_eV_A']:.5f} 和 "
                  f"{macro['spherical_force_mae_eV_A']:.5f} eV/Å，差值 {macro['delta_force_mae_eV_A']:+.5f} eV/Å。"
                  f"按三种子均值，完整场在 {macro['full_force_winning_molecules']}/6 个体系力误差更低。"
                  f"有 {macro['molecules_with_two_or_more_full_force_seed_wins']}/6 个体系至少在两个种子上改善。"]
        if pct is not None:
            lines.append(f"以各分子球面平均场的三种子平均误差作分母，完整场对力 MAE 的相对改善等权平均为 {pct:+.2f}%。")
            outcome = "达到" if macro["registered_force_advantage_criterion_met"] else "未达到"
            lines.append(f"六个体系中有 {macro['molecules_meeting_both_force_conditions']} 个同时满足种子均值改善、至少两种子改善。"
                         f"按事先规定的两个条件（平均相对改善为正，同时至少四个体系满足上述要求），本次{outcome}可重复力优势的判据。")
    else:
        lines += ["", "六个主检验分子的全部配对完成后计算分子等权均值。"]
    if pairs:
        lines += ["", "## 验证选模与计算量", "",
                  "| 分子 | 种子 | 完整场最佳/末步 | 球面平均最佳/末步 | 完整场秒 | 球面平均秒 | 球面加密后最大的单帧平均力变化 (eV/Å) |",
                  "|---|---:|---:|---:|---:|---:|---:|"]
        for r in pairs:
            lines.append(f"| {r['molecule']} | {r['seed']} | {r['full_step']}/{r['full_last_step']} | "
                         f"{r['spherical_step']}/{r['spherical_last_step']} | {r['full_wall_seconds']:.1f} | "
                         f"{r['spherical_wall_seconds']:.1f} | {r['spherical_quadrature_max_frame_mean_abs_delta_force_eV_A']:.2g} |")
        cap = result["step_cap"]
        lines += ["", f"在已完成的配对中，完整场有 {sum(r['full_step'] == cap for r in pairs)}/{len(pairs)} 次、"
                  f"球面平均场有 {sum(r['spherical_step'] == cap for r in pairs)}/{len(pairs)} 次恰在第 {cap} 步上限选中检查点。"
                  "耗时包括训练、选模和评估，球面平均场的计时包括三个验证构型的加密积分检查。"]
    lines += ["", "Ala3 复用了已研究的训练与验证时间窗口，使用独立测试窗口，结果单列。"]
    (out / "REPORT.md").write_text("\n".join(lines) + "\n")


def report(out, data_dir):
    protocol_path = out / "protocol.json"
    protocol = read(protocol_path)
    primary = protocol["primary_molecules"]
    replication = protocol["replication_molecules"]
    check_equal("primary molecules", tuple(primary), PRIMARY)
    check_equal("replication molecules", replication, ["ala3"])
    check_equal("registered panel keys", set(protocol["panels"]), set(primary + replication))
    check_equal("distinct panels", len(set(protocol["panels"].values())), len(primary + replication))
    seeds = protocol["seeds"]
    check_equal("paired seeds", seeds, [43, 44, 45])
    protocol_hash = file_sha(protocol_path)
    pairs, molecules, frame_rows, missing = [], [], [], []
    for molecule in primary + replication:
        panel = protocol["panels"][molecule]
        group = "primary" if molecule in primary else "replication"
        rows, deltas = [], []
        reference = None
        for seed in seeds:
            absent = [v for v in VARIANTS if not (out/panel/v/f"seed{seed}"/"timing.json").is_file()]
            if absent:
                missing.append(dict(molecule=molecule, panel=panel, seed=seed, missing_variants=absent))
                continue
            if reference is None:
                reference, hashes = read_reference(data_dir, panel, protocol["cutoff_A"])
                check_equal(f"{panel} registered subset hash", hashes["data_sha256"], protocol["subset_sha256"][panel])
                hashes["protocol_sha256"] = protocol_hash
            row, delta = read_pair(out, molecule, panel, group, seed, reference, hashes, protocol)
            rows.append(row)
            deltas.append(delta)
            frames = reference["frame"][reference["te"]]
            for frame, force_delta, energy_delta in zip(frames, *delta):
                frame_rows.append(dict(molecule=molecule, group=group, seed=seed, frame_idx=int(frame),
                                       delta_force_mae_eV_A=float(force_delta), delta_energy_mae_eV=float(energy_delta)))
        pairs.extend(rows)
        if len(rows) == len(seeds):
            molecules.append(summarize_molecule(molecule, group, rows, np.array(deltas)))
    primary_rows = [r for r in molecules if r["group"] == "primary"]
    macro = macro_summary(primary_rows) if len(primary_rows) == len(primary) else None
    result = dict(protocol_sha256=protocol_hash, expected_pairs=len(seeds) * len(protocol["panels"]),
                  complete=not missing, step_cap=protocol["outer_updates"], missing=missing,
                  paired=pairs, molecules=molecules, primary_macro=macro)
    write_table(out/"paired.csv", pairs, ["group", "molecule", "panel", "seed"])
    write_table(out/"molecules.csv", molecules, ["group", "molecule", "seeds"])
    write_table(out/"paired_frames.csv", frame_rows, ["molecule", "group", "seed", "frame_idx", "delta_force_mae_eV_A", "delta_energy_mae_eV"])
    save_json(out/"summary.json", result)
    write_report(out, result)
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=ROOT/"results/md22_orientation_confirmation")
    parser.add_argument("--data", type=Path, default=ROOT/"data/large_benchmark")
    parser.add_argument("--require-complete", action="store_true", help="Return a nonzero exit code when any pair is pending.")
    args = parser.parse_args()
    summary = report(args.out, args.data)
    print(f"{len(summary['paired'])}/{summary['expected_pairs']} matched pairs. {args.out / 'REPORT.md'}")
    if args.require_complete and not summary["complete"]:
        raise SystemExit(1)
