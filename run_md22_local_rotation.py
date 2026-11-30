"""Apply matched sender-local rotations to frozen MD22 fields and measure energy gradients."""
import argparse
import fcntl
import hashlib
import json
from pathlib import Path
import subprocess
import sys

import numpy as np
from scipy.spatial.transform import Rotation
import torch

from benchmark_large_training import file_sha, save_json
from export_large_quadratic import load_model
from extract_large_readout import radius_edges
from md22_rotated_bridge import prepare_rotated_topology, rotated_energy


ROOT = Path(__file__).resolve().parent
PANEL = "stachyose_orientation_256"
ARCHIVE = ROOT / "results/md22_orientation_confirmation" / PANEL
OUT = ROOT / "results/md22_local_rotation" / PANEL


def generate_bank(ids, n_atoms, spec):
    haar, small = [], []
    for frame in ids:
        rng = np.random.default_rng(np.random.SeedSequence([spec["bank_seed"], int(frame)]))
        q = rng.normal(size=(spec["draws"] * n_atoms, 4))
        so3 = Rotation.from_quat(q)
        axes = so3.as_rotvec()
        axes /= np.linalg.norm(axes, axis=1, keepdims=True)
        shape = (spec["draws"], n_atoms, 3, 3)
        haar.append(so3.as_matrix().reshape(shape))
        small.append(Rotation.from_rotvec(axes * np.deg2rad(10)).as_matrix().reshape(shape))
    return {"haar": np.stack(haar), "10deg": np.stack(small)}


def predict(model, z, xyz, plan, rotation=None):
    pos = xyz.detach().requires_grad_()
    energy = model(z, pos, plan) if rotation is None else rotated_energy(model, z, pos, plan, rotation)
    force, = torch.autograd.grad(-energy, pos)
    return energy.detach(), force.detach()


def pack(values, reference):
    return (torch.stack([v[0] for v in values]).cpu().double().numpy() + reference,
            torch.stack([v[1] for v in values]).cpu().numpy())


def store_prediction(path, ids, prediction):
    e, f = prediction
    if not (np.isfinite(e).all() and np.isfinite(f).all()):
        raise ArithmeticError(f"Nonfinite prediction at {path}")
    tmp = path.with_suffix(".tmp.npz")
    np.savez_compressed(tmp, frame_idx=ids, energy_eV=e, force_eV_A=f)
    tmp.replace(path)


def difference(a, b):
    return dict(max_abs_energy_eV=float(np.abs(a[0] - b[0]).max()),
                max_frame_mean_abs_force_eV_A=float(np.abs(a[1] - b[1]).mean(axis=(-1, -2)).max()))


def check_identity(delta, name):
    if delta["max_abs_energy_eV"] > .02 or delta["max_frame_mean_abs_force_eV_A"] > .001:
        raise ArithmeticError(f"{name} failed: {delta}")


def run_seed(seed, xyz, z, ids, banks, spec, device):
    src = ARCHIVE / "full" / f"seed{seed}"
    meta = json.loads((src / "metrics.json").read_text())
    hashes = json.loads((src / "timing.json").read_text())["artifacts_sha256"]
    for name in ("best.pt", "test_predictions.npz", "metrics.json"):
        if file_sha(src / name) != hashes[name]:
            raise ValueError(f"Archive checksum mismatch for {name}")
    if (meta["variant"] != "full" or meta["seed"] != seed or meta["data_sha256"] != spec["subset_sha256"]
            or meta["checkpoint_sha256"] != spec["checkpoint_sha256"][str(seed)]
            or hashes["best.pt"] != meta["checkpoint_sha256"]):
        raise ValueError("Mismatch in registered frozen checkpoint")
    ck = torch.load(src / "best.pt", map_location="cpu", weights_only=True)
    model = load_model(ck, device)
    plans = [prepare_rotated_topology(model, z, radius_edges(p, ck["cutoff_A"], "cpu")) for p in xyz]
    pos = torch.as_tensor(xyz, dtype=torch.float32, device=device)
    ident = torch.eye(3, device=device).expand(len(z), 3, 3)
    ref = ck["train_mean_eV"]
    baseline = pack([predict(model,z,p,plan) for p,plan in zip(pos,plans)], ref)
    identity = pack([predict(model,z,p,plan,ident) for p,plan in zip(pos,plans)], ref)
    with np.load(src / "test_predictions.npz") as archived:
        np.testing.assert_array_equal(ids, archived["frame_idx"])
        prior = difference(baseline, (archived["energy_eV"], archived["force_eV_A"]))
    same = difference(identity, baseline)
    check_identity(prior, "Replaying original prediction")
    check_identity(same, "Identity field rotation")
    dst = OUT / f"seed{seed}"
    dst.mkdir(exist_ok=True)
    controls = dict(identity_vs_original=same, original_vs_archive=prior,
                    protocol_sha256=file_sha(OUT / "protocol.json"), checkpoint_sha256=hashes["best.pt"],
                    rotation_bank_sha256={k:hashlib.sha256(v.tobytes()).hexdigest() for k,v in banks.items()})
    banks_t = {k:torch.as_tensor(v, dtype=pos.dtype, device=device) for k,v in banks.items()}
    rigid = torch.eye(3, device=device)[[1,2,0]]
    translation = pos.new_tensor([.125,-.5,.25])
    checks = []
    for k in (0,31,63):
        q = banks_t["haar"][k, 0]
        e,f = predict(model,z,pos[k],plans[k],q)
        eg,fg = predict(model,z,pos[k] @ rigid.T + translation,plans[k],rigid @ q @ rigid.T)
        checks.append(dict(frame_idx=int(ids[k]), abs_energy_eV=abs(float(eg-e)),
                           mean_abs_force_eV_A=float((fg-f @ rigid.T).abs().mean())))
        check_identity(dict(max_abs_energy_eV=checks[-1]["abs_energy_eV"],
                            max_frame_mean_abs_force_eV_A=checks[-1]["mean_abs_force_eV_A"]), "Rigid covariance")
    controls["co_rotated_geometry_and_axes"] = checks
    save_json(dst / "controls.json", controls)
    print(f"seed {seed} identity and covariance checks passed", flush=True)
    for name in spec["variants"]:
        folder = dst / name
        folder.mkdir(exist_ok=True)
        store_prediction(folder / "baseline.npz", ids, baseline)
        store_prediction(folder / "identity.npz", ids, identity)
        rotations = banks_t[name]
        for d in range(spec["draws"]):
            values = [predict(model,z,p,plan,q) for p,plan,q in zip(pos,plans,rotations[:,d])]
            store_prediction(folder / f"rotated_{d:02}.npz", ids, pack(values,ref))
        subprocess.run([sys.executable, str(ROOT / "summarize_md22_local_rotation.py"), str(folder),
                        "--panel", PANEL], check=True)
        print(f"seed {seed} {name} complete", flush=True)


def write_overview(spec):
    lines = [
        "# 水苏糖的层间场旋转干预", "",
        "使用此前同一时间窗口的 64 个测试构型，以及实验开始时已有的两个完整场检查点。权重和原子坐标保持固定。"
        "每次给每个发送原子独立指定一根随机轴，对其第一层所有高斯中心绕原子一起旋转，四个通道共用该旋转。"
        "每个检查点和构型均作 16 次均匀随机三维旋转，并沿相应的轴另作 16 次固定 10° 旋转。两个训练种子使用同一组旋转。", "",
        "| 训练种子 | 干预 | 原模型力 MAE | 干预力 MAE | 差值的配对 95% 区间 | 去除刚体分量后的干预力 MAE |",
        "|---|---|---:|---:|---|---:|",
    ]
    for seed in spec["seeds"]:
        for name, label in (("10deg", "10°"), ("haar", "均匀随机")):
            rel = Path(f"seed{seed}") / name
            s = json.loads((OUT / rel / "summary.json").read_text())
            f = s["force_eV_A"]
            lo, hi = f["delta_mae_frame_block_ci95"]
            lines.append(f"| {seed} | [{label}]({rel}/REPORT.md) | {f['baseline_mae']:.5f} | "
                         f"{f['rotated_mae']:.5f} | [{lo:+.5f}, {hi:+.5f}] | "
                         f"{s['internal_force_eV_A']['rotated_mae']:.5f} |")
    lines += ["", "力的单位为 eV/Å。对原子坐标求负梯度时，旋转矩阵固定，梯度经过场中心、幅度、邻居截断和完整能量读出。"
              "区间以给定检查点、旋转样本和测试时间窗口为条件，使用长度为 4 的循环时间块重采样。", "",
              "恒等旋转用于检查新求值路径能否复现原模型。给几何构型和旋转轴同时施加刚体变换，另行检验能量与力的协变性。"
              "同一场中的半径、幅度、宽度以及场本身的强弱形状在这次干预中保留。", "",
              "水苏糖是根据此前的球面平均对照选出的体系。本诊断检验这些冻结模型如何使用已训练的场，"
              "独立训练的球面平均模型仍能利用径向轮廓和邻居位置。",
              "", "[实验协议](protocol.json) · [种子 43 数值复核](seed43/controls.json) · "
              "[种子 44 数值复核](seed44/controls.json)"]
    tmp = OUT / "REPORT.tmp.md"
    tmp.write_text("\n".join(lines) + "\n")
    tmp.replace(OUT / "REPORT.md")


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--device", default="cuda:1")
    args = cli.parse_args()
    torch.set_num_threads(1)
    torch.cuda.set_device(args.device)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    spec = json.loads((OUT / "protocol.json").read_text())
    panel = ROOT / "data/large_benchmark" / f"{PANEL}.npz"
    if file_sha(panel) != spec["subset_sha256"]:
        raise ValueError("Panel differs from registered subset")
    with np.load(panel) as data:
        idx = data["test_idx"]
        xyz, ids = data["pos"][idx], data["frame_idx"][idx]
        z = torch.as_tensor(np.unique(data["z"], return_inverse=True)[1], device=args.device)
    if hashlib.sha256(ids.astype("<i8").tobytes()).hexdigest() != spec["test_ids_sha256"]:
        raise ValueError("Test rows differ from the registered split")
    banks = generate_bank(ids, len(z), spec)
    with (OUT / "run.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        for seed in spec["seeds"]:
            run_seed(seed, xyz, z, ids, banks, spec, args.device)
        write_overview(spec)


if __name__ == "__main__":
    main()
