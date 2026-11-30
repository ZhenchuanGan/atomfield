"""Score a frozen first-layer rotation assay on a chronological MD22 test window."""
import argparse
from pathlib import Path

import numpy as np

from benchmark_large_training import file_sha, save_json


ROOT = Path(__file__).resolve().parent
N_FRAMES = 64
N_DRAWS = 16
BLOCK = 4
N_RESAMPLES = 4096
RESAMPLE_SEED = 20261128


def read_predictions(path, ids, targets):
    with np.load(path, allow_pickle=False) as src:
        np.testing.assert_array_equal(src["frame_idx"], ids, err_msg=str(path))
        values = [src[key].astype(np.float64) for key in ("energy_eV", "force_eV_A")]
    for value, target in zip(values, targets):
        if value.shape != target.shape or not np.isfinite(value).all():
            raise ValueError(f"Unexpected prediction shape or nonfinite prediction in {path}")
    return values


def by_frame(value):
    return np.abs(value).reshape(*value.shape[:2], -1).mean(axis=2)


def remove_rigid_components(vectors, pos, inverse_inertia):
    """Ordinary Cartesian projection, with pos centered at the unweighted atom centroid."""
    centered = vectors - vectors.mean(axis=-2, keepdims=True)
    torque = np.cross(pos, centered).sum(axis=-2)
    omega = np.einsum("tij,...tj->...ti", inverse_inertia, torque)
    return centered - np.cross(omega[..., None, :], pos)


def intervals(values, frame_samples):
    means = values[frame_samples].mean(axis=1)
    return np.quantile(means, [0.025, 0.975]).tolist()


def summarize_quantity(target, baseline, identity, rotated, frame_samples):
    # Keep the draw and frame dimensions until all paired deltas have been computed.
    base_error = by_frame((baseline - target)[None])[0]
    ident_error = by_frame((identity - target)[None])[0]
    rot_error = by_frame(rotated - target)
    change = rot_error - base_error
    change_identity = rot_error - ident_error
    shift = by_frame(rotated - baseline)
    identity_shift = by_frame((identity - baseline)[None])[0]
    mean_change = change.mean(axis=0)
    draw_change = change.mean(axis=1)
    return {
        "baseline_mae": float(base_error.mean()), "identity_mae": float(ident_error.mean()),
        "rotated_mae": float(rot_error.mean()), "delta_mae": float(mean_change.mean()),
        "delta_mae_pct_baseline": float(100 * mean_change.mean() / base_error.mean()) if base_error.mean() else None,
        "delta_mae_frame_block_ci95": intervals(mean_change, frame_samples),
        "delta_mae_vs_identity": float(change_identity.mean()),
        "delta_mae_vs_identity_frame_block_ci95": intervals(change_identity.mean(axis=0), frame_samples),
        "prediction_mean_abs_shift": float(shift.mean()),
        "identity_prediction_mean_abs_shift": float(identity_shift.mean()),
        "identity_prediction_max_abs_shift": float(np.abs(identity - baseline).max()),
        "frames_with_positive_draw_mean_delta": int(np.sum(mean_change > 0)),
        "draws_with_positive_frame_mean_delta": int(np.sum(draw_change > 0)),
        "fraction_draw_frame_pairs_increasing_error": float(np.mean(change > 0)),
        "baseline_error_by_frame": base_error.tolist(), "identity_error_by_frame": ident_error.tolist(),
        "delta_mae_by_draw": draw_change.tolist(), "delta_mae_by_frame": mean_change.tolist(),
        "delta_mae_by_draw_and_frame": change.tolist(),
        "prediction_mean_abs_shift_by_draw_and_frame": shift.tolist(),
    }


def write_report(folder, result):
    lines = [f"# {result['panel']} 冻结场旋转对照", "",
             f"结果组 `{result['group']}`。同一批 {N_FRAMES} 个测试构型。每次干预固定检查点和分子坐标，"
             f"对原子第一层场施加独立旋转，共 {N_DRAWS} 轮。表中旋转后的误差先逐轮求绝对值，再对构型和旋转轮次取平均。", "",
             "| 指标 | 原模型 MAE | 恒等旋转 MAE | 随机旋转 MAE | 随机旋转减原模型 | 配对时间块 95% 区间 |",
             "|---|---:|---:|---:|---:|---:|"]
    quantities = [("全原子力分量（eV/Å）", result["force_eV_A"]),
                  ("扣除刚体分量的力（eV/Å）", result["internal_force_eV_A"]),
                  ("分子能量（eV）", result["energy_eV"])]
    for label, q in quantities:
        lo, hi = q["delta_mae_frame_block_ci95"]
        lines.append(f"| {label} | {q['baseline_mae']:.6f} | {q['identity_mae']:.6f} | {q['rotated_mae']:.6f} | "
                     f"{q['delta_mae']:+.6f} | [{lo:+.6f}, {hi:+.6f}] |")
    lines += ["", "| 指标 | 随机旋转的平均预测绝对变化 | 恒等旋转的平均预测绝对变化 | 误差升高的构型数¹ | 误差升高的旋转轮数² |",
              "|---|---:|---:|---:|---:|"]
    for label, q in quantities:
        lines.append(f"| {label} | {q['prediction_mean_abs_shift']:.6f} | {q['identity_prediction_mean_abs_shift']:.3g} | "
                     f"{q['frames_with_positive_draw_mean_delta']}/{N_FRAMES} | {q['draws_with_positive_frame_mean_delta']}/{N_DRAWS} |")
    lines += ["", "¹ 每个构型先对旋转轮次取平均。² 每轮旋转先对构型取平均。", "",
              "内部力指标按每个构型的等权原子坐标作笛卡尔正交投影，从预测和参考力中扣除整体平移和绕几何中心刚体转动的分量。",
              f"对每帧的 {N_DRAWS} 个旋转预测先取平均力，再与参考力比较，MAE 为 "
              f"{result['mean_rotation_prediction_force_mae_eV_A']:.6f} eV/Å。", "",
              f"区间估计以该检查点和这 {N_DRAWS} 轮旋转为条件，按原轨迹次序对连续 {BLOCK} 个测试时点循环分块，"
              f"配对重采样 {N_RESAMPLES} 次。预测绝对变化衡量对朝向的敏感性。相对量化学标签的配对误差变化衡量该干预对预测精度的影响。"]
    (folder / "REPORT.md").write_text("\n".join(lines) + "\n")


def summarize(folder, panel, data_dir):
    panel_path = data_dir / f"{panel}.npz"
    with np.load(panel_path, allow_pickle=False) as src:
        test = src["test_idx"]
        ids = src["frame_idx"][test]
        targets = [src[key][test].astype(np.float64) for key in ("energy", "force")]
        pos = src["pos"][test].astype(np.float64)
        n_atoms = len(src["z"])
    if ids.shape != (N_FRAMES,) or not np.all(np.diff(ids) > 0):
        raise ValueError("Expected 64 unique chronological test-frame IDs")
    if targets[0].shape != (N_FRAMES,) or targets[1].shape != (N_FRAMES, n_atoms, 3):
        raise ValueError("Expected a molecular energy and a Cartesian force per atom in each test frame")
    if pos.shape != targets[1].shape or not all(np.isfinite(x).all() for x in (*targets, pos)):
        raise ValueError("Expected finite positions, reference energies and forces")
    files = [folder / "baseline.npz", folder / "identity.npz"]
    files += [folder / f"rotated_{draw:02}.npz" for draw in range(N_DRAWS)]
    baseline, identity, *rotated = [read_predictions(path, ids, targets) for path in files]
    rng = np.random.default_rng(RESAMPLE_SEED)
    starts = rng.integers(0, N_FRAMES, (N_RESAMPLES, N_FRAMES // BLOCK))
    samples = ((starts[..., None] + np.arange(BLOCK)) % N_FRAMES).reshape(N_RESAMPLES, N_FRAMES)
    result = dict(panel=panel, group=folder.name, panel_sha256=file_sha(panel_path), n_atoms=n_atoms, n_draws=N_DRAWS,
                  frame_idx=ids.tolist(), bootstrap_block=BLOCK, bootstrap_draws=N_RESAMPLES,
                  bootstrap_seed=RESAMPLE_SEED, hashes={p.name: file_sha(p) for p in files})
    energy, forces = (np.stack(draws) for draws in zip(*rotated))
    for i, (key, value) in enumerate((("energy_eV", energy), ("force_eV_A", forces))):
        result[key] = summarize_quantity(targets[i], baseline[i], identity[i],
                                         value, samples)
    result["mean_rotation_prediction_force_mae_eV_A"] = float(np.abs(forces.mean(axis=0) - targets[1]).mean())
    pos -= pos.mean(axis=1, keepdims=True)
    moment = np.einsum("tai,taj->tij", pos, pos)
    inertia = np.trace(moment, axis1=1, axis2=2)[:, None, None] * np.eye(3) - moment
    inverse_inertia = np.linalg.pinv(inertia, hermitian=True)
    projected = [remove_rigid_components(v, pos, inverse_inertia)
                 for v in (targets[1], baseline[1], identity[1], forces)]
    result["internal_force_eV_A"] = summarize_quantity(*projected, samples)
    save_json(folder / "summary.json", result)
    write_report(folder, result)
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--panel", required=True)
    parser.add_argument("--data-dir", type=Path, default=ROOT / "data/large_benchmark")
    args = parser.parse_args()
    summarize(args.folder, args.panel, args.data_dir)
    print(args.folder / "REPORT.md")
