#!/usr/bin/env python3
"""Evaluate completed paired exports and build an incremental Chinese report."""

import argparse
import csv
import datetime
import fcntl
import json
import time
from pathlib import Path

import numpy as np

from evaluate_trajectories import (align_se3, convert_platform_trajectory,
                                   independent_se3_rmse, interpolate_truth, quaternion_rotation, read_truth,
                                   read_tum, right_transform_trajectory)
from export_trajectories import iter_csv


FRONT = "fastlio_frontend_lidar.tum"
BACK = "pgo_final_lidar.tum"
POSE_FIELDS = ("x", "y", "z", "qx", "qy", "qz", "qw")
METRICS_VERSION = 4


def imu_trajectory(folder, front, back):
    rows = {}
    for row in iter_csv(folder / "raw_logs/keyframes.csv"):
        values = [float(row["imu_T_lidar_" + field]) for field in POSE_FIELDS]
        index = int(row["id"])
        if index in rows and not np.allclose(rows[index][1], values, rtol=0, atol=1e-9):
            raise ValueError("duplicate keyframe has different LiDAR-to-IMU calibration")
        rows[index] = (float(row["t"]), values)
    if len(rows) != len(front):
        raise ValueError("missing keyframe extrinsics")
    transforms = []
    for stamp, (logged_stamp, pose) in zip(front[:, 0], (rows[k] for k in sorted(rows))):
        if abs(stamp - logged_stamp) > 1e-6 or not np.isfinite(pose).all():
            raise ValueError("invalid keyframe extrinsic timestamp or pose")
        r = quaternion_rotation(*pose[3:])
        transform = np.eye(4)
        transform[:3, :3] = r.T
        transform[:3, 3] = -(r.T @ pose[:3])
        transforms.append(transform)
    return tuple(right_transform_trajectory(track, transforms) for track in (front, back))


def associate(front, back, truth, gap, sparse):
    if front.shape != back.shape or not np.array_equal(front[:, 0], back[:, 0]):
        raise ValueError("exported trajectories do not have identical timestamps")
    if sparse:
        valid, front_xyz = interpolate_truth(front, truth[:, 0], gap)
        back_valid, back_xyz = interpolate_truth(back, truth[:, 0], gap)
        valid &= back_valid
        return truth[valid, 0], front_xyz[valid], back_xyz[valid], truth[valid, 1:4], len(truth)
    valid, truth_xyz = interpolate_truth(truth, front[:, 0], gap)
    return front[valid, 0], front[valid, 1:4], back[valid, 1:4], truth_xyz[valid], len(front)


def stats(errors):
    return dict(rmse=float(np.sqrt(np.mean(errors ** 2))), median=float(np.median(errors)),
                p95=float(np.percentile(errors, 95)), max=float(np.max(errors)))


def evaluate_pair(front, back, truth, gap, sparse):
    t, front_xyz, back_xyz, truth_xyz, eligible = associate(front, back, truth, gap, sparse)
    if len(t) < 3:
        raise ValueError(f"only {len(t)}/{eligible} timestamps matched")
    rotation, translation = align_se3(front_xyz, truth_xyz)
    front_xyz = front_xyz @ rotation + translation
    back_xyz = back_xyz @ rotation + translation
    front_err = np.linalg.norm(front_xyz - truth_xyz, axis=1)
    back_err = np.linalg.norm(back_xyz - truth_xyz, axis=1)
    f, b = stats(front_err), stats(back_err)
    singular = np.linalg.svd(truth_xyz - truth_xyz.mean(axis=0), compute_uv=False)
    truth_extent = float(np.linalg.norm(np.ptp(truth_xyz, axis=0)))
    front_extent = float(np.linalg.norm(np.ptp(front_xyz, axis=0)))
    back_extent = float(np.linalg.norm(np.ptp(back_xyz, axis=0)))
    extent_anomalies = []
    if max(front_extent, back_extent) > 10 * max(truth_extent, 1.):
        extent_anomalies.append("inflated")
    if truth_extent >= 10. and min(front_extent, back_extent) < .2 * truth_extent:
        extent_anomalies.append("compressed")
    metrics = {"matched": len(t), "eligible": eligible, "coverage": len(t) / eligible,
               "match_start": t[0], "match_end": t[-1],
               "front": f, "back": b, "delta": b["rmse"] - f["rmse"],
               "back_independent_rmse_m": independent_se3_rmse(back_xyz, truth_xyz),
               "delta_percent": (100 * (b["rmse"] / f["rmse"] - 1)) if f["rmse"] > 1e-12 else None,
               "paired_displacement_rmse_m": stats(np.linalg.norm(front_xyz - back_xyz, axis=1))["rmse"],
               "truth_extent_m": truth_extent, "frontend_extent_m": front_extent,
               "pgo_extent_m": back_extent, "gross_divergence": bool(extent_anomalies),
               "extent_anomalies": extent_anomalies,
               "truth_shape_ratio": float(singular[1] / singular[0]) if singular[0] > 0 else 0.0,
               "rotation_row_vector": rotation.tolist(), "translation_m": translation.tolist()}
    return metrics, (t, front_xyz, back_xyz, truth_xyz, front_err, back_err)


def save_plots(folder, name, data, metrics, sparse, gap):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    t, front_xyz, back_xyz, truth_xyz, front_err, back_err = data
    t_relative = t - t[0]
    origin = truth_xyz[0]
    # Do not visually join distant stretches across missing truth.
    splits = np.flatnonzero(np.diff(t) > max(3.0, 2 * gap)) + 1
    groups = [np.arange(len(t))] if sparse else np.split(np.arange(len(t)), splits)
    fig, (xy, z) = plt.subplots(1, 2, figsize=(11, 4.7))
    for tag, xyz, color in (("Ground truth", truth_xyz, "#252525"),
                            ("FAST-LIO frontend", front_xyz, "#0072b2"),
                            ("PGO backend", back_xyz, "#d55e00")):
        points = xyz - origin
        for i, idx in enumerate(groups):
            style = dict(color=color, label=tag if not i else None, linewidth=1.3,
                         marker="o" if sparse or len(idx) == 1 else None, markersize=3,
                         linestyle="none" if sparse else "-")
            xy.plot(points[idx, 0], points[idx, 1], **style)
            z.plot(t_relative[idx], points[idx, 2], **style)
    xy.set(xlabel="X (m)", ylabel="Y (m)", aspect="equal", title="Matched positions (XY)")
    z.set(xlabel="Time from first match (s)", ylabel="Z (m)", title="Height")
    xy.legend(loc="best", fontsize=8)
    for axis in (xy, z):
        axis.grid(alpha=.25)
    fig.suptitle(name)
    fig.tight_layout()
    fig.savefig(folder / "trajectory.png", dpi=145)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(9, 3.8))
    for i, idx in enumerate(groups):
        style = dict(marker="o" if sparse or len(idx) == 1 else None, markersize=3,
                     linestyle="none" if sparse else "-")
        ax.plot(t_relative[idx], front_err[idx], color="#0072b2", label="FAST-LIO" if not i else None, **style)
        ax.plot(t_relative[idx], back_err[idx], color="#d55e00", label="PGO" if not i else None, **style)
    ax.set(xlabel="Time from first match (s)", ylabel="3D position error (m)",
           title=f"{name} | {metrics['matched']}/{metrics['eligible']} matched")
    ax.grid(alpha=.25)
    ax.legend(loc="best")
    fig.tight_layout()
    fig.savefig(folder / "error_vs_time.png", dpi=145)
    plt.close(fig)


def atomic_text(path, text):
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(text, encoding="utf-8")
    temporary.replace(path)


def analyze(folder, state):
    out = folder / "evaluation"
    cached = out / "metrics.json"
    if cached.is_file() and cached.stat().st_mtime >= (folder / "status.json").stat().st_mtime:
        previous = json.loads(cached.read_text())
        if previous.get("metrics_version") == METRICS_VERSION:
            return previous
        if previous.get("metrics_version") == 3 and (out / "matched_errors.csv").is_file():
            # A rigid refit only needs the saved matched coordinates, not the original world frame.
            data = np.loadtxt(out / "matched_errors.csv", delimiter=",", skiprows=1, ndmin=2)
            if data.shape != (previous["matched"], 12) or not np.isfinite(data).all():
                raise ValueError("invalid cached matched error rows")
            previous.update(metrics_version=METRICS_VERSION,
                            back_independent_rmse_m=independent_se3_rmse(data[:, 4:7], data[:, 7:10]))
            atomic_text(cached, json.dumps(previous, indent=2, allow_nan=False) + "\n")
            return previous
    sparse = state["platform"] == "hesai"
    reference, pos_only = read_truth(state["truth"])
    lidar = tuple(read_tum(folder / "trajectories" / name) for name in (FRONT, BACK))
    # Official FAST-LIO baseline publishes body/IMU poses; retain a LiDAR-origin sensitivity check.
    body = imu_trajectory(folder, *lidar)
    transform = state["transform"]
    if transform != "none":
        body = tuple(convert_platform_trajectory(track, transform) for track in body)
        lidar = tuple(convert_platform_trajectory(track, transform) for track in lidar)
    metrics, data = evaluate_pair(*body, reference, state["gap"], sparse)
    metrics.update(metrics_version=METRICS_VERSION, mode="sparse_checkpoints" if sparse else "continuous_truth",
                   evaluation_frame="imu" if transform == "none" else "imu_then_" + transform,
                   truth_position_only=sparse or pos_only, truth_samples=len(reference),
                   truth_start=reference[0, 0], truth_end=reference[-1, 0],
                   estimate_start=body[0][0, 0], estimate_end=body[0][-1, 0],
                   gap_s=state["gap"])
    if not sparse:
        alternate, _ = evaluate_pair(*lidar, reference, state["gap"], sparse)
        metrics["alternate_lidar_origin"] = {k: alternate[k] for k in ("front", "back", "delta")}
    out.mkdir(exist_ok=True)
    t, f, b, gt, fe, be = data
    with (out / "matched_errors.csv").open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(("t", "frontend_x", "frontend_y", "frontend_z", "pgo_x", "pgo_y", "pgo_z",
                         "truth_x", "truth_y", "truth_z", "frontend_error_m", "pgo_error_m"))
        writer.writerows((f"{stamp:.9f}", *p, *q, *r, e, d) for stamp, p, q, r, e, d in zip(t, f, b, gt, fe, be))
    save_plots(out, state["sequence"], data, metrics, sparse, state["gap"])
    atomic_text(cached, json.dumps(metrics, indent=2, allow_nan=False) + "\n")
    return metrics


def summary(root):
    manifest = json.loads((root / "batch_metadata.json").read_text())["manifest"]
    states = []
    for platform, name, _, _, _ in manifest:
        folder = root / name
        status_file = folder / "status.json"
        state = {"sequence": name, "platform": platform, "status": "pending"}
        if status_file.is_file():
            state.update(json.loads(status_file.read_text()))
        if state["status"] in ("exported", "partial"):
            try:
                state["metrics"] = analyze(folder, state)
            except Exception as exc:
                state["evaluation_error"] = f"{type(exc).__name__}: {exc}"
        states.append(state)
    return states


def algorithm_notes(root, states):
    evaluated = [s for s in states if "metrics" in s]
    if not evaluated:
        return []
    lines = ["", "## 算法诊断", "",
             "1. **后端缺少独立的位移约束。** 里程计边直接使用相邻前端位姿之差，自适应协方差只能改变权重，不能纠正测量本身。关闭回环后，重力方向只直接约束倾角，不观测平移或航向。若前端在弱可观测方向上已经把位移估短，后端没有独立测量来补回；独立 SE(3) 也不会补偿尺度或沿途漂移。",
             "2. **先定位前端首次失效的时段。** 发散或严重缩短已出现在前端轨迹，不能归因于 PGO。建议从 `degeneracy_log.csv` 找到首次异常增量，对照有效特征数、退化方向、IMU 初始化、点时间单位、去畸变和外参；目前的数据不足以区分这些根因。关闭前端退化投影、仅在后端调整协方差，并不等于修复了前端估计。"]
    by_name = {s["sequence"]: s["metrics"] for s in evaluated}
    if (bridge := by_name.get("bridge01")) and bridge["gross_divergence"]:
        lines.append(f"   `bridge01` 的匹配位置包围盒对角线为真值 {bridge['truth_extent_m']:.0f} m、"
                     f"前端 {bridge['frontend_extent_m']:.0f} m、PGO {bridge['pgo_extent_m']:.0f} m；独立对齐后 RMSE 的小幅变化不代表运动距离已恢复。")
    lines.append("3. **检查重力方向的质量和权重。** 地图重力参考由首个通过门限的加速度方向和当时的估计姿态建立。模长接近 g、方差较小并不能排除持续线加速度导致的方向偏差；倾角调整也可能通过里程计链改变位置。")
    counts = []
    for name in ("Inland_Waterways_Long_Alpha", "Offroad1_alpha", "flat_surfaces_aggressive"):
        path = root / name / "raw_logs/gravity.csv"
        if name in by_name and path.is_file():
            with path.open(newline="") as stream:
                flags = [row.get("inserted") for row in csv.DictReader(stream)]
            if flags and all(flag in ("0", "1") for flag in flags):
                counts.append(f"`{name}` {flags.count('1')}/{len(flags)}")
    if counts:
        lines.append(f"   实际入图重力因子数 / 关键帧数：{'、'.join(counts)}。数量本身不能判定因子是否有效。")
    if offroad := by_name.get("Offroad1_alpha"):
        lines.append(f"   `Offroad1_alpha` 前端 RMSE 为 {offroad['front']['rmse']:.4f} m，PGO 独立对齐后为 "
                     f"{offroad['back_independent_rmse_m']:.4f} m。可先对照 `gravity.csv`、`factor_residuals.csv` "
                     "和逐点误差定位修正窗口，再用已记录的因子做保留/关闭重力的离线对照；本批未做该消融，不能把误差差值归因于重力因子。")
    shifts = []
    for s in evaluated:
        folder = root / s["sequence"] / "trajectories"
        if not all((folder / name).is_file() for name in (FRONT, BACK)):
            continue
        front, back = (np.loadtxt(folder / name, max_rows=1) for name in (FRONT, BACK))
        if front.shape != (8,) or back.shape != (8,) or front[0] != back[0]:
            continue
        q, r = (pose[4:] / np.linalg.norm(pose[4:]) for pose in (front, back))
        if np.dot(q, r) < 0:
            r = -r
        angle = np.degrees(4 * np.arctan2(np.linalg.norm(q - r), np.linalg.norm(q + r)))
        shifts.append((np.linalg.norm(front[1:4] - back[1:4]), angle))
    if shifts:
        translation, angle = np.max(shifts, axis=0)
        lines.append(f"4. **首帧和轨迹几何分开看。** 核对了 {len(shifts)}/{len(evaluated)} 条最终 LiDAR 轨迹："
                     f"前后端首帧最大平移差 {translation:.3g} m、最大转角 {angle:.3g}°。"
                     "此检查只覆盖最终批次，不能替代优化过程中的首帧监测，也不是先验 sigma 消融。")
    return lines


def make_report(root, states, done, active):
    evaluated = sum("metrics" in state for state in states)
    labels = dict(exported="已导出", partial="前端处理不完整", failed="失败",
                  running="回放中", draining="收尾中", pending="待回放")
    lines = ["# FAST-LIO 与 PGO 轨迹真值对比", "",
             f"运行状态：{'回放任务已结束' if done else '批量回放进行中' if active else '未检测到运行中的批任务'}。已评估 **{evaluated}/{len(states)}** 个序列。",
             f"更新时间：{datetime.datetime.now().astimezone().isoformat(timespec='seconds')}", "",
             "## 方法", "",
             "- 前端和后端使用同一组 LiDAR 关键帧；后端只取正常退出后最后一个成功批次。导出仍保留 LiDAR 原点。",
             "- 两条轨迹均按运行中记录的 `T_IMU_LiDAR` 右乘其逆，转换到对应 IMU 原点。GEODE 的 GNSS 共采序列和 Leica 隧道再应用官方平台变换；其脚本未逐项明确输入原点，主结果采用公开 FAST-LIO 基线的 `body`（IMU）约定，并给出直接用 LiDAR 原点的敏感性结果。Flat 的 Vicon 刚体原点未独立确认。",
             "- 主指标用前端拟合一次 SE(3)，前后端共用变换。独立 RMSE 在同一组匹配点上为 PGO 另拟合一次 SE(3)，前端列无需重算。两种口径都不拟合尺度或时移，只评估三维位置。",
             "- 共用对齐保留 PGO 相对前端的整体位姿变化；独立对齐去掉整体平移和旋转，用于比较轨迹几何。独立 RMSE 应与前端 RMSE 比较，两种 PGO 指标之差不能当作算法收益。图、逐点误差、median、P95、最大值及范围筛查仍用共用对齐。",
             "- GEODE 在估计关键帧时刻插值真值；Hilti 在真值检查点时刻插值估计。超出范围或超过每序列最大间隔不匹配，不跨真值空缺。Hilti 的检查点也参与拟合，不是留出验证，不与连续 ATE 合并。",
             "- 自适应协方差和重力因子开启，回环候选与因子关闭。差值为 PGO 减前端，负值表示误差降低。", ""]
    for sparse in (False, True):
        lines.extend(["## Hilti 稀疏检查点" if sparse else "## GEODE 连续轨迹", "",
                      "| 序列 | 回放与评估状态 | 前端帧/输入帧 | 匹配 | 前端 / PGO 共用 RMSE (m) | PGO 独立 RMSE (m) | 共用 Δ (m) | 前端 / PGO median (m) | 前端 / PGO p95 (m) | 前端 / PGO 最大值 (m) | gap (s) |",
                      "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|"])
        for s in states:
            if (s["platform"] == "hesai") != sparse:
                continue
            name, m = s["sequence"], s.get("metrics")
            status = labels[s["status"]]
            if name == "bridge02":
                status += "（源包截断）"
            if "evaluation_error" in s:
                status += "，评估失败"
            if m and "inflated" in m["extent_anomalies"]:
                status += "，轨迹发散"
            if m and "compressed" in m["extent_anomalies"]:
                status += "，轨迹严重缩短"
            count = f"{s['frontend_frames']}/{s['input_lidar_count']}" if "frontend_frames" in s else "—"
            cells = [f"[{name}]({name}/evaluation/trajectory.png)" if m else name, status, count]
            if m:
                f, b = m["front"], m["back"]
                pair = lambda k: f"{f[k]:.4f} / {b[k]:.4f}"
                cells.extend((f"{m['matched']}/{m['eligible']} ({m['coverage']:.1%})", pair("rmse"),
                              f"{m['back_independent_rmse_m']:.4f}", f"{m['delta']:+.4f}",
                              pair("median"), pair("p95"), pair("max"), str(m["gap_s"])))
            else:
                cells.extend(["—"] * 8)
            lines.append("| " + " | ".join(cells) + " |")
        lines.append("")
    lines.extend(["## 结果解读", ""])
    valid = [s for s in states if "metrics" in s and s["status"] == "exported" and
             s["platform"] != "hesai" and s["sequence"] != "bridge02" and not s["metrics"]["gross_divergence"]]
    if valid:
        threshold = .001
        better = [s for s in valid if s["metrics"]["delta"] < -threshold]
        worse = [s for s in valid if s["metrics"]["delta"] > threshold]
        lines.append(f"- 已导出且未触发范围异常筛查的 {len(valid)} 个非截断 GEODE 序列中，共用对齐下 PGO 的 RMSE 有 {len(better)} 个降低、{len(worse)} 个升高、"
                     f"{len(valid) - len(better) - len(worse)} 个变化不超过 1 mm。各序列不做混合平均。")
        independent = [s["metrics"]["back_independent_rmse_m"] - s["metrics"]["front"]["rmse"] for s in valid]
        lines.append(f"- 对同一批序列，独立对齐后相对前端有 {sum(d < -threshold for d in independent)} 个降低、"
                     f"{sum(d > threshold for d in independent)} 个升高、"
                     f"{sum(abs(d) <= threshold for d in independent)} 个变化不超过 1 mm。该阈值只用于计数，不代表定位精度达标。")
        for subset, word, key in ((better, "最大降低", min), (worse, "最大升高", max)):
            if subset:
                s = key(subset, key=lambda item: item["metrics"]["delta"])
                lines.append(f"- RMSE {word}：`{s['sequence']}`，变化 {s['metrics']['delta']:+.4f} m。")
    else:
        lines.append("- 当前还没有可用于归纳的非截断 GEODE 结果。")
    lines.append("- 明显失败的筛查规则：任一估计的匹配位置包围盒对角线超过真值范围（下限 1 m）的 10 倍，"
                 "或真值范围至少 10 m 而任一估计不足其 20%。这是粗筛，不是官方通过标准；此类结果保留，但不计入正常精度对比。")
    for s in states:
        m = s.get("metrics", {})
        if m.get("gross_divergence"):
            lines.append(f"- `{s['sequence']}`：匹配位置的包围盒对角线，真值 {m['truth_extent_m']:.2f} m、"
                         f"前端 {m['frontend_extent_m']:.2f} m、PGO {m['pgo_extent_m']:.2f} m。")
    shield = next((s.get("metrics") for s in states if s["sequence"] == "Shield_tunnel1_gamma"), None)
    if shield:
        lines.append(f"- `Shield_tunnel1_gamma`：即使未触发范围异常筛查，前端和 PGO 的 RMSE 仍分别为 "
                     f"{shield['front']['rmse']:.2f} m 和 {shield['back']['rmse']:.2f} m。"
                     f"独立对齐相对前端变化 {(shield['back_independent_rmse_m'] - shield['front']['rmse']) * 1000:+.1f} mm；"
                     "在这一误差量级上，毫米级差异不能说明定位有实质改善。")
    lines.extend(["- `bridge02` 副本重建索引后仅有 311.7 秒；官方序列约 472 秒。该行只代表本地可恢复段。",
                  "- `Urban_Tunnel01` 的真值有约 71 秒空缺；两条隧道 Leica 真值仅含位置。匹配比例不等同于回放完整率。",
                  "- 直线或近直线轨迹绕主运动轴的对齐不稳定。逐序列 JSON 保存真值中心化位置前两奇异值之比、匹配时间区间和共用对齐矩阵。"])
    lines.extend(algorithm_notes(root, states))
    lines.extend(["", "## 原点敏感性（GEODE，共用对齐）", "",
                  "| 序列 | IMU 原点模型前端 / PGO RMSE (m) | LiDAR 原点模型前端 / PGO RMSE (m) |", "|---|---:|---:|"])
    for s in states:
        m = s.get("metrics", {})
        alternate = m.get("alternate_lidar_origin")
        if alternate:
            lines.append(f"| {s['sequence']} | {m['front']['rmse']:.4f} / {m['back']['rmse']:.4f} | "
                         f"{alternate['front']['rmse']:.4f} / {alternate['back']['rmse']:.4f} |")
    problems = [s for s in states if "error" in s or "evaluation_error" in s or
                ("drain_warning" in s and s.get("lidar_tail_gap_s", 1.) > .65)]
    if problems:
        lines.extend(["", "## 异常记录", ""])
        for s in problems:
            reason = s.get("evaluation_error") or s.get("error") or s["drain_warning"]
            lines.append(f"- `{s['sequence']}`：{reason}")
    lines.extend(["", "## 复查与复现", "", "- [指标 CSV](metrics.csv) · [回放日志](replay.log) · [二进制与清单](batch_metadata.json) · [bridge02 索引修复](repair/reindex.log)",
                  "- 各序列目录保存 `parameters.yaml`、`status.json`、`raw_logs`、`trajectories/*.tum`、`evaluation/matched_errors.csv`、`evaluation/metrics.json` 和两张 PNG。",
                  "- 依据：[GEODE 第 4.4–4.5 节](https://arxiv.org/html/2409.04961v2)、[官方外参脚本](https://github.com/PengYu-Team/GEODE_dataset/tree/main/script)、[GEODE FAST-LIO 基线](https://github.com/thisparticle/GEODE_Evaluation/blob/master/FAST_LIO/src/laserMapping.cpp)、[Hilti 2022 真值说明](https://www.hilti-challenge.com/dataset-2022.html)。", ""])
    atomic_text(root / "REPORT.md", "\n".join(lines))


def make_csv(root, states):
    keys = ("sequence", "platform", "status", "playback_rate", "keyframes", "frontend_frames", "input_lidar_count", "frontend_fraction",
            "lidar_tail_gap_s", "bag_start", "bag_end", "error", "evaluation_error")
    mk = ("mode", "evaluation_frame", "truth_samples", "truth_start", "truth_end", "match_start", "match_end",
          "matched", "eligible", "coverage", "gap_s", "delta", "delta_percent", "paired_displacement_rmse_m",
          "truth_shape_ratio", "gross_divergence", "truth_extent_m", "frontend_extent_m", "pgo_extent_m",
          "extent_anomalies")
    statkeys = ("rmse", "median", "p95", "max")
    tmp = root / "metrics.csv.tmp"
    with tmp.open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow((*keys, *mk, *(f"{leg}_{k}_m" for leg in ("front", "back") for k in statkeys),
                         "back_independent_rmse_m"))
        for s in states:
            m = s.get("metrics", {})
            writer.writerow((*(s.get(k) for k in keys),
                             *(";".join(m.get(k, [])) if k == "extent_anomalies" else m.get(k) for k in mk),
                             *(m.get(leg, {}).get(k) for leg in ("front", "back") for k in statkeys),
                             m.get("back_independent_rmse_m")))
    tmp.replace(root / "metrics.csv")


def replay_active(root):
    with (root / "batch.lock").open("rb") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            return True
        return False


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--watch", action="store_true", help="update until the replay job releases its lock")
    args = parser.parse_args()
    root = args.output.resolve()
    while True:
        log = root / "replay.log"
        active = replay_active(root)
        done = not active and log.exists() and "REPLAY FINISHED" in log.read_text()
        states = summary(root)
        make_csv(root, states)
        make_report(root, states, done, active)
        print(f"{datetime.datetime.now().isoformat(timespec='seconds')} evaluated "
              f"{sum('metrics' in s for s in states)}/{len(states)}; replay_active={active}", flush=True)
        if not args.watch or not active:
            break
        time.sleep(30)


if __name__ == "__main__":
    main()