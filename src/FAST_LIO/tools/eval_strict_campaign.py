#!/usr/bin/env python3
"""Strict hard-assertion benchmark & ablation runner for FAST_LIO_SAM.

Enforces first-class health & completeness gates on every single run:
  - event_failed_count == 0
  - indeterminant_count == 0
  - reset_count == 0
  - kf_coverage_ratio >= 0.99 (vs sequence reference keyframe/frame count)
  - duration_coverage_ratio >= 0.98 (vs bag duration)
Invalid runs are explicitly flagged valid=False and excluded from summary means.
"""

import argparse
import csv
import gzip
import hashlib
import json
import math
import os
import re
import shutil
import signal
import socket
import subprocess
import sys
import time
from collections import Counter
from pathlib import Path
from xmlrpc.client import ServerProxy

import genpy
import numpy as np
import rosbag
import yaml

WS_ROOT = Path(__file__).resolve().parents[3]
FASTLIO_DIR = WS_ROOT / "src/FAST_LIO"
TOOLS_DIR = FASTLIO_DIR / "tools/geode"
CONFIG_DIR = FASTLIO_DIR / "config"
MAPPER = WS_ROOT / "devel/lib/fast_lio/fastlio_mapping"
TIME_LOG_SRC = FASTLIO_DIR / "Log/fast_lio_time_log.csv"
sys.path.insert(0, str(TOOLS_DIR))

from batch_report import associate, evaluate_pair, imu_trajectory  # noqa: E402
from eval_map_entropy import evaluate_mme, load_pcd_xyz  # noqa: E402
from evaluate_trajectories import (  # noqa: E402
    GEODE_DEVICE_TO_EVAL,
    align_se3,
    convert_platform_trajectory,
    independent_se3_rmse,
    interpolate_truth,
    quaternion_rotation,
    read_truth,
    read_tum,
    right_transform_trajectory,
)
from export_trajectories import export_run, read_csv  # noqa: E402

DEFAULT_BAGS_ROOT = Path(os.environ.get("FASTLIO_BAGS_ROOT", "/path/to/bags"))


def sha256_file(path, fast_bag=False):
    p = Path(path)
    if not p.is_file():
        return None
    h = hashlib.sha256()
    size = p.stat().st_size
    if fast_bag and size > 5 * 1024 * 1024:
        h.update(f"size:{size}:".encode("utf-8"))
        with p.open("rb") as f:
            h.update(f.read(4 * 1024 * 1024))
            f.seek(size - 1024 * 1024)
            h.update(f.read(1024 * 1024))
        return h.hexdigest()
    with p.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def git_commit_and_dirty(ws_root):
    try:
        sha = subprocess.check_output(
            ["git", "-C", str(ws_root), "rev-parse", "HEAD"],
            stderr=subprocess.DEVNULL, text=True, timeout=5,
        ).strip()
        st = subprocess.check_output(
            ["git", "-C", str(ws_root), "status", "--porcelain", "--untracked-files=no"],
            stderr=subprocess.DEVNULL, text=True, timeout=5,
        ).strip()
        return sha, bool(st)
    except Exception:
        return "unknown", True


def compute_run_id(commit, binary_sha, config_sha, bag_sha, eval_sha, rate, repeat, campaign, gt_sha=None):
    payload = "|".join([
        str(commit), str(binary_sha), str(config_sha), str(bag_sha),
        str(eval_sha), f"{float(rate):.6f}", str(repeat), str(campaign), str(gt_sha),
    ])
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:24]


def evaluate_track_on_reference_timestamps(track_imu, ref_timestamps, truth, gap, sparse):
    """Evaluate any IMU-frame trajectory on the exact reference timestamps (F24 fix)."""
    ref_ts = np.asarray(ref_timestamps, dtype=float)
    valid_t, interp_xyz = interpolate_truth(track_imu, ref_ts, max(gap, 0.25))
    if not np.any(valid_t):
        return None, 0
    sampled = np.zeros((int(np.count_nonzero(valid_t)), 8), dtype=float)
    sampled[:, 0] = ref_ts[valid_t]
    sampled[:, 1:4] = interp_xyz[valid_t]
    sampled[:, 7] = 1.0
    if sparse:
        valid_m, est_xyz = interpolate_truth(sampled, truth[:, 0], gap)
        if not np.any(valid_m):
            return None, 0
        rmse = independent_se3_rmse(est_xyz[valid_m], truth[valid_m, 1:4])
        return float(rmse), int(np.count_nonzero(valid_m))
    valid_m, truth_xyz = interpolate_truth(truth, sampled[:, 0], gap)
    if not np.any(valid_m):
        return None, 0
    rmse = independent_se3_rmse(sampled[valid_m, 1:4], truth_xyz[valid_m])
    return float(rmse), int(np.count_nonzero(valid_m))


def compute_kinematic_and_empty_stats(tum_path, kf_csv_path=None):
    """N02: GT-free physical kinematic sanity & empty-cloud starvation diagnostics."""
    stats = {
        "vel_max_mps": None,
        "vel_p95_mps": None,
        "vel_p99_mps": None,
        "time_over_30mps_s": 0.0,
        "time_over_100mps_s": 0.0,
        "endpoint_disp_m": None,
        "path_len_m": None,
        "empty_cloud_kf_count": 0,
        "empty_cloud_kf_ratio": 0.0,
        "max_consec_empty_kf": 0,
        "valid_lidar_update_dur_ratio": None,
        "kinematic_diverged": False,
        "kinematic_diverge_reasons": [],
    }
    try:
        if tum_path is not None and Path(tum_path).is_file():
            traj = read_tum(Path(tum_path))
            if traj is not None and len(traj) >= 2:
                ts = traj[:, 0]
                xyz = traj[:, 1:4]
                dt = np.diff(ts)
                dp = np.linalg.norm(np.diff(xyz, axis=0), axis=1)
                valid_dt = dt > 1e-4
                if np.any(valid_dt):
                    speeds = dp[valid_dt] / dt[valid_dt]
                    dts = dt[valid_dt]
                    stats["vel_max_mps"] = round(float(np.max(speeds)), 3)
                    stats["vel_p95_mps"] = round(float(np.percentile(speeds, 95)), 3)
                    stats["vel_p99_mps"] = round(float(np.percentile(speeds, 99)), 3)
                    stats["time_over_30mps_s"] = round(float(np.sum(dts[speeds > 30.0])), 3)
                    stats["time_over_100mps_s"] = round(float(np.sum(dts[speeds > 100.0])), 3)
                    stats["endpoint_disp_m"] = round(float(np.linalg.norm(xyz[-1] - xyz[0])), 3)
                    stats["path_len_m"] = round(float(np.sum(dp)), 3)
    except Exception:
        pass

    try:
        if kf_csv_path is not None and Path(kf_csv_path).is_file():
            rows = read_csv(Path(kf_csv_path))
            # Deduplicate by keyframe id keeping latest entry (stable across batches).
            by_id = {}
            for row in rows:
                try:
                    by_id[int(row["id"])] = row
                except (KeyError, ValueError):
                    continue
            ordered = [by_id[k] for k in sorted(by_id.keys())]
            total_kf = len(ordered)
            empty_cnt = 0
            consec = 0
            max_consec = 0
            total_dur = 0.0
            valid_dur = 0.0
            for idx_k, row in enumerate(ordered):
                cp = int(float(row.get("cloud_points", 1) or 0))
                sb = int(float(row.get("starvation_imu_fallback", 0) or 0))
                is_empty = (cp <= 0) or (sb != 0)
                if is_empty:
                    empty_cnt += 1
                    consec += 1
                    if consec > max_consec:
                        max_consec = consec
                else:
                    consec = 0
                if idx_k > 0:
                    try:
                        dt_k = max(0.0, float(row["t"]) - float(ordered[idx_k - 1]["t"]))
                        total_dur += dt_k
                        if not is_empty:
                            valid_dur += dt_k
                    except (KeyError, ValueError):
                        pass
            if total_kf > 0:
                stats["empty_cloud_kf_count"] = empty_cnt
                stats["empty_cloud_kf_ratio"] = round(empty_cnt / float(total_kf), 4)
                stats["max_consec_empty_kf"] = max_consec
            if total_dur > 1e-6:
                stats["valid_lidar_update_dur_ratio"] = round(valid_dur / total_dur, 4)
    except Exception:
        pass

    div_reasons = []
    if stats["vel_p95_mps"] is not None and stats["vel_p95_mps"] > 30.0:
        div_reasons.append(f"vel_p95={stats['vel_p95_mps']}mps")
    if stats["vel_max_mps"] is not None and stats["vel_max_mps"] > 80.0:
        div_reasons.append(f"vel_max={stats['vel_max_mps']}mps")
    if stats["time_over_30mps_s"] > 2.0:
        div_reasons.append(f"t_over_30mps={stats['time_over_30mps_s']}s")
    if stats["empty_cloud_kf_ratio"] > 0.30:
        div_reasons.append(f"empty_kf_ratio={stats['empty_cloud_kf_ratio']}")
    if stats["max_consec_empty_kf"] > 20:
        div_reasons.append(f"max_consec_empty_kf={stats['max_consec_empty_kf']}")
    stats["kinematic_diverged"] = bool(div_reasons)
    stats["kinematic_diverge_reasons"] = div_reasons
    return stats


def compute_integrity_metrics(integrity_csv_path, truth=None, gap=0.1, sparse=False,
                              alert_limits=(0.2, 0.5, 1.0, 2.0, 5.0, 10.0), kin_vel_thresh_mps=30.0):
    """N03/N18: Compute GT-free availability/outage/recovery & GT-based HMI/MAR/FAR/lead-time."""
    out = {
        "integrity_scans": 0,
        "nominal_ratio": None,
        "degraded_ratio": None,
        "coasting_ratio": None,
        "unavailable_ratio": None,
        "recovering_ratio": None,
        "trusted_availability_ratio": None,
        "outage_total_s": 0.0,
        "max_cont_outage_s": 0.0,
        "unavail_episodes": 0,
        "recovered_episodes": 0,
        "recovery_rate": None,
        "first_alert_t": None,
        "first_unavail_t": None,
        "kinematic_warning_lead_time_s": None,
        "integrity_declared_unavailable": False,
        "pl_3d_mean_m": None,
        "pl_3d_p95_m": None,
        "pl_weak_mean_m": None,
        "risk_availability_curve": [],
    }
    if integrity_csv_path is None or not Path(integrity_csv_path).is_file():
        return out
    try:
        rows = read_csv(Path(integrity_csv_path))
    except Exception:
        return out
    if not rows:
        return out

    n = len(rows)
    ts = np.array([float(r["t"]) for r in rows], dtype=float)
    states = np.array([int(float(r["state"])) for r in rows], dtype=int)
    trusted = np.array([int(float(r["trusted"])) != 0 for r in rows], dtype=bool)
    speeds = np.array([float(r["speed_mps"]) for r in rows], dtype=float)
    pl_3d = np.array([float(r["pl_3d"]) for r in rows], dtype=float)
    pl_weak = np.array([float(r["pl_weak"]) for r in rows], dtype=float)

    out["integrity_scans"] = n
    out["nominal_ratio"] = round(float(np.mean(states == 0)), 4)
    out["degraded_ratio"] = round(float(np.mean(states == 1)), 4)
    out["coasting_ratio"] = round(float(np.mean(states == 2)), 4)
    out["unavailable_ratio"] = round(float(np.mean(states == 3)), 4)
    out["recovering_ratio"] = round(float(np.mean(states == 4)), 4)
    out["trusted_availability_ratio"] = round(float(np.mean(trusted)), 4)
    out["pl_3d_mean_m"] = round(float(np.nanmean(pl_3d)), 4) if np.any(np.isfinite(pl_3d)) else None
    out["pl_3d_p95_m"] = round(float(np.nanpercentile(pl_3d[np.isfinite(pl_3d)], 95)), 4) if np.any(np.isfinite(pl_3d)) else None
    out["pl_weak_mean_m"] = round(float(np.nanmean(pl_weak)), 4) if np.any(np.isfinite(pl_weak)) else None

    outage_total = 0.0
    cur_outage = 0.0
    max_outage = 0.0
    episodes = 0
    recovered = 0
    in_ep = False
    for i in range(n):
        dt = max(0.0, ts[i] - ts[i - 1]) if i > 0 else 0.0
        if not trusted[i]:
            outage_total += dt
            cur_outage += dt
            if cur_outage > max_outage:
                max_outage = cur_outage
            if not in_ep and states[i] == 3:
                episodes += 1
                in_ep = True
        else:
            if in_ep:
                recovered += 1
                in_ep = False
            cur_outage = 0.0
    out["outage_total_s"] = round(float(outage_total), 3)
    out["max_cont_outage_s"] = round(float(max_outage), 3)
    out["unavail_episodes"] = episodes
    out["recovered_episodes"] = recovered
    out["recovery_rate"] = round(float(recovered / episodes), 4) if episodes > 0 else None

    alert_idxs = np.where(states != 0)[0]
    unavail_idxs = np.where(states == 3)[0]
    first_alert = float(ts[alert_idxs[0]]) if len(alert_idxs) > 0 else None
    first_unavail = float(ts[unavail_idxs[0]]) if len(unavail_idxs) > 0 else None
    out["first_alert_t"] = round(first_alert, 3) if first_alert is not None else None
    out["first_unavail_t"] = round(first_unavail, 3) if first_unavail is not None else None

    fast_idxs = np.where(speeds > kin_vel_thresh_mps)[0]
    if len(fast_idxs) > 0 and first_alert is not None:
        out["kinematic_warning_lead_time_s"] = round(float(ts[fast_idxs[0]] - first_alert), 3)

    out["integrity_declared_unavailable"] = bool(
        out["unavailable_ratio"] > 0.05 or out["trusted_availability_ratio"] < 0.80
    )

    if truth is not None and len(truth) >= 2:
        try:
            pos_w = np.array([[float(r["x"]), float(r["y"]), float(r["z"])] for r in rows], dtype=float)
            if sparse:
                est_arr = np.column_stack([ts, pos_w])
                valid_gt, est_interp = interpolate_truth(est_arr, truth[:, 0], gap)
                gt_ts = truth[valid_gt, 0]
                est_idx = np.array([int(np.argmin(np.abs(ts - tg))) for tg in gt_ts], dtype=int)
                est_xyz = est_interp[valid_gt]
                gt_xyz = truth[valid_gt, 1:4]
            else:
                valid_m, truth_xyz = interpolate_truth(truth, ts, gap)
                est_idx = np.where(valid_m)[0]
                est_xyz = pos_w[valid_m]
                gt_xyz = truth_xyz[valid_m]
            if len(est_idx) >= 5 and np.all(np.isfinite(est_xyz)):
                R_aln, t_aln = align_se3(est_xyz, gt_xyz)
                est_aln_g = est_xyz @ R_aln + t_aln
                global_rmse = float(np.sqrt(np.mean(np.sum((est_aln_g - gt_xyz) ** 2, axis=1))))
                if global_rmse <= 5.0:
                    est_aln = est_aln_g
                    out["integrity_align_mode"] = "global_se3"
                else:
                    # Avoid global Umeyama distortion on grossly divergent trajectories:
                    # align strictly to the healthy initial committed prefix.
                    n_init = max(20, min(150, int(0.20 * len(est_idx))))
                    committed_m = np.array(
                        [int(float(rows[int(ri)].get("ieskf_committed", 1))) != 0 for ri in est_idx],
                        dtype=bool,
                    )
                    plausible_m = committed_m & (speeds[est_idx] <= 15.0)
                    init_cand = np.where(plausible_m)[0][:n_init]
                    if len(init_cand) < 10:
                        init_cand = np.arange(min(30, len(est_idx)))
                    R_aln, t_aln = align_se3(est_xyz[init_cand], gt_xyz[init_cand])
                    est_aln = est_xyz @ R_aln + t_aln
                    out["integrity_align_mode"] = "initial_prefix_se3"
                err_gt = est_aln - gt_xyz
                err_w = err_gt @ R_aln.T
                e_3d = np.linalg.norm(err_gt, axis=1)
                e_weak = np.empty(len(est_idx), dtype=float)
                for li, ri in enumerate(est_idx):
                    r = rows[int(ri)]
                    uw = np.array([float(r["uw_x"]), float(r["uw_y"]), float(r["uw_z"])])
                    uw = uw / max(float(np.linalg.norm(uw)), 1e-6)
                    e_weak[li] = abs(float(np.dot(uw, err_w[li])))
                t_m = ts[est_idx]
                tr_m = trusted[est_idx]
                st_m = states[est_idx]
                pl3_m = pl_3d[est_idx]
                plw_m = pl_weak[est_idx]

                curve = []
                for al in alert_limits:
                    al_f = float(al)
                    # Operational event: system claims trusted AND PL <= AL
                    claimed_safe_3d = tr_m & (pl3_m <= al_f)
                    exceed_3d = e_3d > al_f
                    hmi_3d = float(np.mean(exceed_3d & claimed_safe_3d))
                    mar_3d = float(np.mean(claimed_safe_3d[exceed_3d])) if np.any(exceed_3d) else 0.0
                    far_3d = float(np.mean((~claimed_safe_3d)[~exceed_3d])) if np.any(~exceed_3d) else 0.0
                    avail_3d = float(np.mean(claimed_safe_3d))
                    pl_exc_3d = float(np.mean(e_3d > pl3_m))

                    claimed_safe_w = tr_m & (plw_m <= al_f)
                    exceed_w = e_weak > al_f
                    hmi_w = float(np.mean(exceed_w & claimed_safe_w))
                    pl_exc_w = float(np.mean(e_weak > plw_m))

                    lead_s = None
                    if np.any(exceed_3d):
                        t_fail = float(t_m[np.where(exceed_3d)[0][0]])
                        warn_mask = (st_m != 0) | (pl3_m > al_f)
                        if np.any(warn_mask):
                            t_warn = float(t_m[np.where(warn_mask)[0][0]])
                            lead_s = round(t_fail - t_warn, 3)

                    entry = {
                        "alert_limit_m": al_f,
                        "hmi_3d": round(hmi_3d, 5),
                        "mar_3d": round(mar_3d, 5),
                        "far_3d": round(far_3d, 5),
                        "trusted_avail_3d": round(avail_3d, 5),
                        "pl_exceed_3d": round(pl_exc_3d, 5),
                        "hmi_weak": round(hmi_w, 5),
                        "pl_exceed_weak": round(pl_exc_w, 5),
                        "warning_lead_time_s": lead_s,
                    }
                    curve.append(entry)
                    if abs(al_f - 2.0) < 1e-6:
                        out["hmi_rate_2m"] = entry["hmi_3d"]
                        out["missed_alarm_rate_2m"] = entry["mar_3d"]
                        out["false_alarm_rate_2m"] = entry["far_3d"]
                        out["trusted_avail_2m"] = entry["trusted_avail_3d"]
                        out["pl_exceed_3d_rate"] = entry["pl_exceed_3d"]
                        out["pl_exceed_weak_rate"] = entry["pl_exceed_weak"]
                        out["warning_lead_time_2m_s"] = entry["warning_lead_time_s"]
                    elif abs(al_f - 5.0) < 1e-6:
                        out["hmi_rate_5m"] = entry["hmi_3d"]
                        out["false_alarm_rate_5m"] = entry["far_3d"]
                        out["trusted_avail_5m"] = entry["trusted_avail_3d"]
                out["risk_availability_curve"] = curve
        except Exception:
            pass
    return out


def compute_rpe_and_weak_axis(est_imu, truth, gap=0.1, sparse=False, pose_cov6_csv=None):
    """Compute 1 s / 10 m translational RPE and weak-axis RMSE."""
    res = {"rpe_1s_m": None, "rpe_10m_m": None, "weak_axis_rmse_m": None}
    if est_imu is None or len(est_imu) < 4 or truth is None or len(truth) < 4:
        return res
    try:
        ts = est_imu[:, 0]
        if sparse:
            valid_gt, est_interp = interpolate_truth(est_imu, truth[:, 0], gap)
            if int(np.count_nonzero(valid_gt)) < 4:
                return res
            e_xyz = est_interp[valid_gt]
            g_xyz = truth[valid_gt, 1:4]
            t_m = truth[valid_gt, 0]
        else:
            vm, txyz = interpolate_truth(truth, ts, gap)
            if int(np.count_nonzero(vm)) < 4:
                return res
            e_xyz = est_imu[vm, 1:4]
            g_xyz = txyz[vm]
            t_m = ts[vm]
        R_aln, t_aln = align_se3(e_xyz, g_xyz)
        ea = e_xyz @ R_aln + t_aln

        # 1-second relative translational error (| ||d_est|| - ||d_gt|| |? Better: || (R d_est) - d_gt || = || d_ea - d_gt ||!)
        errs_1s = []
        j = 0
        for i in range(len(t_m)):
            while j < len(t_m) and t_m[j] - t_m[i] < 1.0:
                j += 1
            if j < len(t_m) and abs((t_m[j] - t_m[i]) - 1.0) <= 0.5:
                de = ea[j] - ea[i]
                dg = g_xyz[j] - g_xyz[i]
                errs_1s.append(float(np.linalg.norm(de - dg)))
        if errs_1s:
            res["rpe_1s_m"] = round(float(np.sqrt(np.mean(np.square(errs_1s)))), 4)

        # 10-meter path-length relative translational error.
        arc = np.concatenate(([0.0], np.cumsum(np.linalg.norm(np.diff(g_xyz, axis=0), axis=1))))
        errs_10m = []
        j = 0
        for i in range(len(arc)):
            while j < len(arc) and arc[j] - arc[i] < 10.0:
                j += 1
            if j < len(arc) and abs((arc[j] - arc[i]) - 10.0) <= 2.5:
                de = ea[j] - ea[i]
                dg = g_xyz[j] - g_xyz[i]
                errs_10m.append(float(np.linalg.norm(de - dg)))
        if errs_10m:
            res["rpe_10m_m"] = round(float(np.sqrt(np.mean(np.square(errs_10m)))), 4)

        if pose_cov6_csv is not None and Path(pose_cov6_csv).is_file():
            crows = read_csv(Path(pose_cov6_csv))
            if crows:
                ct = np.array([float(r["t"]) for r in crows], dtype=float)
                vw = np.array([[float(r["vt0_wx"]), float(r["vt0_wy"]), float(r["vt0_wz"])] for r in crows], dtype=float)
                err_w = (ea - g_xyz) @ R_aln.T
                w_errs = []
                for k, tk in enumerate(t_m):
                    idx = int(np.argmin(np.abs(ct - tk)))
                    if abs(ct[idx] - tk) <= 0.5:
                        u = vw[idx]
                        nrm = float(np.linalg.norm(u))
                        if nrm > 1e-6:
                            w_errs.append(float(np.dot(u / nrm, err_w[k])))
                if w_errs:
                    res["weak_axis_rmse_m"] = round(float(np.sqrt(np.mean(np.square(w_errs)))), 4)
    except Exception:
        pass
    return res


def lidar_tum_to_imu_with_kf_extrinsic(kf_csv_path, lidar_track):
    """Convert any LiDAR-frame TUM subset/superset to IMU frame using keyframes.csv extrinsics."""
    if lidar_track is None or len(lidar_track) == 0 or not Path(kf_csv_path).is_file():
        return None
    pose_fields = ("x", "y", "z", "qx", "qy", "qz", "qw")
    rows = []
    for row in read_csv(Path(kf_csv_path)):
        try:
            t_kf = float(row["t"])
            pose = [float(row["imu_T_lidar_" + f]) for f in pose_fields]
            if not np.isfinite(pose).all():
                continue
            rows.append((t_kf, pose))
        except (KeyError, ValueError):
            continue
    if not rows:
        return None
    rows.sort(key=lambda item: item[0])
    kf_ts = np.asarray([item[0] for item in rows], dtype=float)
    transforms = []
    for stamp in lidar_track[:, 0]:
        idx = int(np.searchsorted(kf_ts, float(stamp), side="left"))
        if idx >= len(kf_ts):
            idx = len(kf_ts) - 1
        elif idx > 0 and abs(kf_ts[idx - 1] - float(stamp)) <= abs(kf_ts[idx] - float(stamp)):
            idx = idx - 1
        pose = rows[idx][1]
        r = quaternion_rotation(*pose[3:])
        tf = np.eye(4)
        tf[:3, :3] = r.T
        tf[:3, 3] = -(r.T @ np.asarray(pose[:3], dtype=float))
        transforms.append(tf)
    return right_transform_trajectory(lidar_track, transforms)


def _is_baseline_mode(mode_name):
    if not mode_name:
        return False
    return (
        mode_name in ("baseline", "u0_upstream")
        or mode_name.endswith("_b0")
        or mode_name.endswith("_u0")
        or "u0_matched" in mode_name
    )


def build_common_timestamp_comparison(results, out_root, sequences):
    """Compare B0/U0 / FE / PGO_online_published / PGO_online_batchsync / PGO_final on exact common keyframe timestamps (N08/N12)."""
    by_seq_b0 = {}
    by_seq_pgo = {}
    for r in results:
        if r.get("status") != "ok":
            continue
        seq = r.get("sequence")
        mode = r.get("mode", "")
        spath = r.get("provenance", {}).get("summary_path")
        if not spath:
            continue
        run_dir = out_root / Path(spath).parent
        role = r.get("mode_role", "")
        if role in ("b0_local", "u0_upstream") or _is_baseline_mode(mode):
            by_seq_b0[seq] = (r, run_dir)
        else:
            # Prefer default/full modes if multiple PGO modes exist for the same sequence.
            prev = by_seq_pgo.get(seq)
            is_preferred = ("default" in mode or "full" in mode or role == "target_pgo")
            if prev is None or is_preferred:
                by_seq_pgo[seq] = (r, run_dir)
    rows = []
    for seq, (rpgo, pgo_dir) in sorted(by_seq_pgo.items()):
        platform, _, gt_path, transform_name, gap, sparse, _ = sequences[seq]
        if gt_path is None:
            continue
        front_tum = pgo_dir / "trajectories/fastlio_frontend_lidar.tum"
        back_tum = pgo_dir / "trajectories/pgo_final_lidar.tum"
        online_batch_tum = pgo_dir / "trajectories/pgo_online_batchsync_lidar.tum"
        if not online_batch_tum.is_file():
            online_batch_tum = pgo_dir / "trajectories/pgo_online_lidar.tum"
        online_pub_tum = pgo_dir / "trajectories/pgo_online_published_lidar.tum"
        if not front_tum.is_file() or not back_tum.is_file():
            continue
        truth, _ = read_truth(gt_path)
        front = read_tum(front_tum)
        back = read_tum(back_tum)
        kf_csv = pgo_dir / "keyframes.csv"
        tmp_raw = pgo_dir / "raw_logs"
        created_link = False
        try:
            if not tmp_raw.exists() and kf_csv.is_file():
                tmp_raw.symlink_to(pgo_dir)
                created_link = True
            front_imu, back_imu = imu_trajectory(pgo_dir, front, back)
            online_batch_imu = None
            if online_batch_tum.is_file():
                _, online_batch_imu = imu_trajectory(pgo_dir, front, read_tum(online_batch_tum))
        finally:
            if created_link and tmp_raw.is_symlink():
                tmp_raw.unlink()
        if transform_name != "none":
            front_imu = convert_platform_trajectory(front_imu, transform_name)
            back_imu = convert_platform_trajectory(back_imu, transform_name)
            if online_batch_imu is not None:
                online_batch_imu = convert_platform_trajectory(online_batch_imu, transform_name)
        m_final, _ = evaluate_pair(front_imu, back_imu, truth, gap, sparse)
        fe_rmse = float(m_final["front"]["rmse"])
        final_rmse = float(m_final["back_independent_rmse_m"])
        online_batch_rmse = None
        if online_batch_imu is not None:
            m_on, _ = evaluate_pair(front_imu, online_batch_imu, truth, gap, sparse)
            online_batch_rmse = float(m_on["back_independent_rmse_m"])

        online_pub_rmse = None
        online_pub_matched = 0
        if online_pub_tum.is_file() and kf_csv.is_file():
            pub_track = read_tum(online_pub_tum)
            pub_imu = lidar_tum_to_imu_with_kf_extrinsic(kf_csv, pub_track)
            if pub_imu is not None and len(pub_imu) >= 2:
                if transform_name != "none":
                    pub_imu = convert_platform_trajectory(pub_imu, transform_name)
                online_pub_rmse, online_pub_matched = evaluate_track_on_reference_timestamps(
                    pub_imu, front_imu[:, 0], truth, gap, sparse
                )

        b0_full_rmse = None
        b0_common_rmse = None
        b0_common_matched = 0
        if seq in by_seq_b0:
            rb0, b0_dir = by_seq_b0[seq]
            b0_full_rmse = rb0.get("back_indep_rmse_m")
            b0_tum = b0_dir / "trajectories/baseline_imu.tum"
            if b0_tum.is_file():
                b0_track = read_tum(b0_tum)
                if transform_name != "none":
                    b0_track = convert_platform_trajectory(b0_track, transform_name)
                b0_common_rmse, b0_common_matched = evaluate_track_on_reference_timestamps(
                    b0_track, front_imu[:, 0], truth, gap, sparse
                )
        diff_b0_fe = round(fe_rmse - b0_common_rmse, 6) if b0_common_rmse is not None else None
        delta_on_batch_pct = round(100.0 * (online_batch_rmse - fe_rmse) / fe_rmse, 3) if (online_batch_rmse is not None and fe_rmse > 1e-9) else None
        delta_on_pub_pct = round(100.0 * (online_pub_rmse - fe_rmse) / fe_rmse, 3) if (online_pub_rmse is not None and fe_rmse > 1e-9) else None
        delta_fin_pct = round(100.0 * (final_rmse - fe_rmse) / fe_rmse, 3) if fe_rmse > 1e-9 else None
        rows.append({
            "sequence": seq,
            "mode": rpgo.get("mode"),
            "b0_full_rmse_m": b0_full_rmse,
            "b0_common_kf_rmse_m": round(b0_common_rmse, 6) if b0_common_rmse is not None else None,
            "b0_common_matched": b0_common_matched,
            "fe_kf_rmse_m": round(fe_rmse, 6),
            "pgo_online_kf_rmse_m": round(online_batch_rmse, 6) if online_batch_rmse is not None else None,
            "pgo_online_batchsync_kf_rmse_m": round(online_batch_rmse, 6) if online_batch_rmse is not None else None,
            "pgo_online_published_kf_rmse_m": round(online_pub_rmse, 6) if online_pub_rmse is not None else None,
            "pgo_online_published_matched": online_pub_matched,
            "pgo_final_kf_rmse_m": round(final_rmse, 6),
            "diff_fe_minus_b0_kf_m": diff_b0_fe,
            "delta_online_vs_fe_pct": delta_on_batch_pct,
            "delta_online_published_vs_fe_pct": delta_on_pub_pct,
            "delta_final_vs_fe_pct": delta_fin_pct,
            "non_odom_interventions": rpgo.get("non_odom_interventions"),
            "verified_loops": rpgo.get("verified_loops"),
            "grav_inserted": rpgo.get("grav_inserted"),
        })
    return rows


def verify_campaign_manifest(out_dir, part):
    out_dir = Path(out_dir)
    results_path = out_dir / f"results_{part}.json"
    manifest_path = out_dir / "manifest.json"
    if not results_path.is_file() or not manifest_path.is_file():
        raise RuntimeError(f"missing results or manifest in {out_dir}")
    results = json.loads(results_path.read_text())
    manifest = json.loads(manifest_path.read_text())
    m_runs = {entry["run_id"]: entry for entry in manifest.get("runs", [])}
    check_keys = (
        "valid", "tim_failed", "program_failed", "integrity_failed", "accuracy_failed",
        "back_indep_rmse_m", "online_indep_rmse_m",
        "hallway_outbound_bend_pp_m", "verified_loops", "grav_inserted",
    )
    if len(manifest.get("runs", [])) != len(results):
        raise RuntimeError(f"manifest count mismatch: {len(manifest.get('runs', []))} != {len(results)}")
    for r in results:
        prov = r.get("provenance", {})
        rid = prov.get("run_id")
        if not rid or rid not in m_runs:
            raise RuntimeError(f"run_id missing from manifest: {r.get('sequence')} {r.get('mode')}")
        me = m_runs[rid]
        spath = out_dir / me["summary_path"]
        if not spath.is_file():
            raise RuntimeError(f"summary file missing: {spath}")
        sdata = json.loads(spath.read_text())
        srid = sdata.get("provenance", {}).get("run_id")
        if srid != rid:
            raise RuntimeError(f"run_id mismatch for {spath}: {srid} != {rid}")
        for k in check_keys:
            if r.get(k) != sdata.get(k) or r.get(k) != me.get(k):
                raise RuntimeError(
                    f"consistency failure on {r.get('sequence')}/{r.get('mode')} key={k}: "
                    f"results={r.get(k)} summary={sdata.get(k)} manifest={me.get(k)}"
                )
    return True


def build_sequences(bags_root):
    geode_traj = bags_root / "GEODE/traj-20261118T020737Z-1-001/traj"
    # (platform, bag_path, gt_path, transform_name, gap, sparse, rate)
    return {
        "Shield_tunnel1_gamma": (
            "gamma", bags_root / "GEODE/Shield_tunnel1_gamma.bag",
            geode_traj / "metro_tunnel/Shield_tunnel1.txt", "gamma-leica", 0.75, False, 2.5,
        ),
        "Shield_tunnel6_gamma": (
            "gamma", bags_root / "GEODE/Shield_tunnel6_gamma.bag",
            geode_traj / "metro_tunnel/Shield_tunnel6.txt", "gamma-leica", 0.75, False, 2.5,
        ),
        "Tunneling_tunnel1_gamma": (
            "gamma", bags_root / "GEODE/Tunneling_tunnel1_gamma.bag",
            geode_traj / "metro_tunnel/Tunneling_tunnel1.txt", "gamma-leica", 0.75, False, 2.5,
        ),
        "Tunneling_tunnel4_gamma": (
            "gamma", bags_root / "GEODE/Tunneling_tunnel4_gamma.bag",
            geode_traj / "metro_tunnel/Tunneling_tunnel4.txt", "gamma-leica", 0.75, False, 2.5,
        ),
        "Tunneling_tunnel5_gamma": (
            "gamma", bags_root / "GEODE/Tunneling_tunnel5_gamma.bag",
            geode_traj / "metro_tunnel/Tunneling_tunnel5.txt", "gamma-leica", 0.75, False, 2.5,
        ),
        "exp07_long_corridor": (
            "hesai", bags_root / "exp/exp07_long_corridor.bag",
            bags_root / "exp/exp07_long_corridor.txt", "none", 2.2, True, 2.0,
        ),
        "hallway": (
            "mid360", bags_root / "hallway.bag",
            None, "none", 0.1, False, 2.5,
        ),
        "exp01_construction_ground_level": (
            "hesai", bags_root / "exp/exp01_construction_ground_level.bag",
            bags_root / "exp/exp01_construction_ground_level.txt", "none", 2.2, True, 2.0,
        ),
        "exp06_construction_upper_level_3": (
            "hesai", bags_root / "exp/exp06_construction_upper_level_3.bag",
            bags_root / "exp/exp06_construction_upper_level_3.txt", "none", 2.2, True, 2.0,
        ),
        "Offroad1_alpha": (
            "alpha", bags_root / "GEODE/Offroad1_alpha.bag",
            geode_traj / "offroad/Offroad1.txt", "alpha-gnss", 0.1, False, 2.5,
        ),
        "Offroad7_gamma": (
            "gamma", bags_root / "GEODE/Offroad7_gamma.bag",
            geode_traj / "offroad/Offroad7.txt", "gamma-gnss", 0.1, False, 2.5,
        ),
        "exp16_attic_to_upper_gallery_2": (
            "hesai", bags_root / "exp/exp16_attic_to_upper_gallery_2.bag",
            bags_root / "exp/exp16_attic_to_upper_gallery_2_imu.txt", "none", 0.1, False, 2.0,
        ),
        "bridge01": (
            "alpha", bags_root / "GEODE/bridge01.bag",
            bags_root / "GEODE/bridge01.txt", "none", 0.1, False, 2.5,
        ),
        # Note: bridge02.bag on disk is unindexed/corrupt (ROSBagUnindexedException) and excluded to match slam_bench_ws.
        "flat_surfaces_smooth": (
            "gamma", bags_root / "GEODE/flat_surfaces_smooth.bag",
            geode_traj / "Flat_Surfaces/flat_surfaces_smooth.txt", "none", 0.1, False, 2.5,
        ),
        "flat_surfaces_aggressive": (
            "gamma", bags_root / "GEODE/flat_surfaces_aggressive.bag",
            geode_traj / "Flat_Surfaces/flat_surfaces_aggressive.txt", "none", 0.1, False, 2.5,
        ),
        "Urban_Tunnel01": (
            "alpha", bags_root / "GEODE/Urban_Tunnel01.bag",
            geode_traj / "Urban_tunnel/Urban_Tunnel01.txt", "none", 0.1, False, 2.5,
        ),
        "Urban_Tunnel03": (
            "alpha", bags_root / "GEODE/Urban_Tunnel03.bag",
            geode_traj / "Urban_tunnel/Urban_Tunnel03.txt", "none", 0.1, False, 2.5,
        ),
        "Inland_Waterways_Long_Alpha": (
            "alpha", bags_root / "GEODE/Inland_Waterways_Long_Alpha.bag",
            geode_traj / "Inland_Waterways/Inland_Waterways_Long_beta.txt", "alpha-gnss", 0.1, False, 3.5,
        ),
        "stairs_gamma": (
            "gamma", bags_root / "GEODE/stairs_gamma.bag",
            None, "none", 0.1, False, 2.5,
        ),
    }

TIM_EXTENDED_SEQS = [
    "Offroad7_gamma",
    "exp16_attic_to_upper_gallery_2",
    "bridge01",
    "flat_surfaces_smooth",
    "flat_surfaces_aggressive",
    "Urban_Tunnel01",
    "Urban_Tunnel03",
    "Inland_Waterways_Long_Alpha",
    "stairs_gamma",
]
TIM_RUNTIME_SEQS = [
    "exp01_construction_ground_level",
    "exp07_long_corridor",
    "Tunneling_tunnel5_gamma",
    "Shield_tunnel1_gamma",
    "Offroad1_alpha",
    "hallway",
    "stairs_gamma",
    "Inland_Waterways_Long_Alpha",
]
TIM_LADDER_SEQS = [
    "Tunneling_tunnel1_gamma",
    "Tunneling_tunnel4_gamma",
    "Tunneling_tunnel5_gamma",
    "Offroad1_alpha",
    "exp01_construction_ground_level",
    "exp07_long_corridor",
    "hallway",
    "exp16_attic_to_upper_gallery_2",
]
TIM_T3_GEODE_SEQS = [
    "Tunneling_tunnel5_gamma",
    "Tunneling_tunnel4_gamma",
    "Tunneling_tunnel1_gamma",
]
TIM_T6_PARITY_SEQS = [
    "exp01_construction_ground_level",
    "exp07_long_corridor",
    "Offroad1_alpha",
    "Tunneling_tunnel5_gamma",
    "Shield_tunnel1_gamma",
    "hallway",
]
TIM_V058_VERIFY_SEQS = [
    "exp07_long_corridor",
    "hallway",
    "Tunneling_tunnel4_gamma",
    "Tunneling_tunnel1_gamma",
    "Tunneling_tunnel5_gamma",
    "exp06_construction_upper_level_3",
]
P0_EQUIV_SEQS = [
    "exp01_construction_ground_level",
    "exp07_long_corridor",
    "Offroad1_alpha",
    "Tunneling_tunnel4_gamma",
    "Tunneling_tunnel5_gamma",
    "exp16_attic_to_upper_gallery_2",
]
P0_ORTH_CAL_SEQS = [
    "exp01_construction_ground_level",
    "Offroad1_alpha",
    "Tunneling_tunnel4_gamma",
    "Tunneling_tunnel5_gamma",
]

E1_CORE_SEQS = [
    "Shield_tunnel1_gamma",
    "Shield_tunnel6_gamma",
    "Tunneling_tunnel1_gamma",
    "Tunneling_tunnel4_gamma",
    "Tunneling_tunnel5_gamma",
    "exp07_long_corridor",
    "hallway",
]
E1_CTRL_SEQS = [
    "exp01_construction_ground_level",
    "exp06_construction_upper_level_3",
    "Offroad1_alpha",
]
E2_SEQS = [
    "Shield_tunnel6_gamma",
    "Tunneling_tunnel1_gamma",
    "Tunneling_tunnel4_gamma",
    "Tunneling_tunnel5_gamma",
    "exp07_long_corridor",
    "hallway",
]

MODE_OVERRIDES = {
    "baseline": {
        "pgo_enable": False,
        "subspace": False,
        "mu_decouple": False,
        "diag": False,
        "pgo": {},
    },
    "ikd_noloop_nostruct": {
        "pgo_enable": True,
        "pgo": {
            "enable_loop_factors": False,
            "enable_plane_priors": False,
            "enable_cylinder_priors": False,
        },
    },
    "ikd_noloop": {
        "pgo_enable": True,
        "pgo": {
            "enable_loop_factors": False,
        },
    },
    "ikd_loop": {
        "pgo_enable": True,
        "pgo": {
            "enable_loop_factors": True,
            "enable_plane_priors": False,
            "enable_cylinder_priors": False,
        },
    },
    "ikd_full": {
        "pgo_enable": True,
        "pgo": {},
    },
    "vox_full": {
        "pgo_enable": True,
        "backend": "voxel_map",
        "pgo": {},
    },
    "e2_arb_off": {
        "pgo_enable": True,
        "pgo": {"enable_prior_arbitration": False},
    },
    "e2_inv_off": {
        "pgo_enable": True,
        "pgo": {"enable_plane_gravity_invariance": False},
    },
    "e2_dcs_0": {
        "pgo_enable": True,
        "pgo": {"plane_dcs_c": 0.0},
    },
    "e2_dcs_3": {
        "pgo_enable": True,
        "pgo": {"plane_dcs_c": 3.0},
    },
    "p3_bridge_off": {
        "pgo_enable": True,
        "pgo": {"enable_inter_segment_plane_bridge": False},
    },
    "e2_bidir_off": {
        "pgo_enable": True,
        "pgo": {"enable_bidirectional_plane_downweight": False},
    },
    "e3_bridge_fixed_sigma": {
        "pgo_enable": True,
        "pgo": {
            "plane_bridge_use_uncertainty_scale": False,
            "plane_bridge_require_multi_obs": False,
        },
    },
    "e4_centroid_off": {
        "pgo_enable": True,
        "pgo": {"plane_use_centroid_dist_matching": False},
    },
    "e4_noloop_centroid_off": {
        "pgo_enable": True,
        "pgo": {
            "enable_loop_factors": False,
            "plane_use_centroid_dist_matching": False,
        },
    },
    "e2_span_off": {
        "pgo_enable": True,
        "pgo": {
            "gravity_arb_min_chain_span_m": 0.0,
            "gravity_arb_min_consistent_frames": 1,
        },
    },
    "e2_huber_fixed": {
        "pgo_enable": True,
        "pgo": {"gravity_huber_k_drift": 1.345},
    },
    "e2_cliff_15": {
        "pgo_enable": True,
        "pgo": {"gravity_max_att_res_deg": 15.0},
    },
    "e3_bridge_no_chain_guard": {
        "pgo_enable": True,
        "pgo": {
            "plane_bridge_max_chain_angle_deg": 0.0,
            "plane_bridge_max_parent_norm_res": 0.0,
            "plane_bridge_max_angle_deg": 3.5,
            "plane_bridge_max_dist_m": 0.10,
        },
    },
    "e3_bridge_ang_25": {
        "pgo_enable": True,
        "pgo": {"plane_bridge_max_angle_deg": 2.5},
    },
    "e3_bridge_ang_35": {
        "pgo_enable": True,
        "pgo": {"plane_bridge_max_angle_deg": 3.5},
    },
    "m0_unmixed_both": {
        "pgo_enable": True,
        "pgo": {
            "enable_bidirectional_plane_downweight": False,
            "gravity_huber_k_drift": 1.345,
        },
    },
    "m2_gauge_free_nobridge": {
        "pgo_enable": True,
        "pgo": {
            "structural_backend_mode": "gauge_free",
            "enable_inter_segment_plane_bridge": False,
            "enable_bidirectional_plane_downweight": False,
            "gravity_huber_k_drift": 1.345,
        },
    },
    "m3_gauge_free_full": {
        "pgo_enable": True,
        "pgo": {
            "structural_backend_mode": "gauge_free",
            "enable_inter_segment_plane_bridge": True,
            "enable_bidirectional_plane_downweight": False,
            "gravity_huber_k_drift": 1.345,
            "reg_min_structural_gain": 0.0,
        },
    },
    "m3_gain_gated": {
        "pgo_enable": True,
        "pgo": {
            "structural_backend_mode": "gauge_free",
            "enable_inter_segment_plane_bridge": True,
            "enable_bidirectional_plane_downweight": False,
            "gravity_huber_k_drift": 1.345,
            "reg_min_rank": 5,
            "reg_min_structural_gain": 0.05,
            "reg_gain_window_pad_kfs": 8,
            "reg_prune_redundant_modes": False,
        },
    },
    "m4_lite_v056": {
        "pgo_enable": True,
        "pgo": {},
    },
    "tim_baseline": {
        "pgo_enable": False,
        "subspace": False,
        "mu_decouple": False,
        "diag": False,
        "collect_timing": True,
        "pgo": {},
    },
    "tim_default": {
        "pgo_enable": True,
        "collect_timing": True,
        "pgo": {},
    },
    "tim_noloop": {
        "pgo_enable": True,
        "collect_timing": True,
        "pgo": {"enable_loop_factors": False},
    },
    "tim_a1_nostruct": {
        "pgo_enable": True,
        "collect_timing": True,
        "pgo": {"enable_plane_priors": False, "enable_cylinder_priors": False},
    },
    "tim_a2_legacy": {
        "pgo_enable": True,
        "collect_timing": True,
        "pgo": {"structural_backend_mode": "legacy_anchored"},
    },
    "tim_a3_nobridge": {
        "pgo_enable": True,
        "collect_timing": True,
        "pgo": {"enable_inter_segment_plane_bridge": False},
    },
    "tim_a4_rank1": {
        "pgo_enable": True,
        "collect_timing": True,
        "pgo": {"reg_min_rank": 1},
    },
    "tim_a5_noloop": {
        "pgo_enable": True,
        "collect_timing": True,
        "pgo": {"enable_loop_factors": False},
    },
    "tim_a6_old_s8": {
        "pgo_enable": True,
        "collect_timing": True,
        "pgo": {
            "enable_bidirectional_plane_downweight": True,
            "enable_legacy_u_struct_cap": True,
            "gravity_huber_k_drift": 4.5,
        },
    },
    "tim_a7_nomucov": {
        "pgo_enable": True,
        "collect_timing": True,
        "pgo": {"enable_mu_coupled_covariance": False},
    },
    "tim_a8_gaingate": {
        "pgo_enable": True,
        "collect_timing": True,
        "pgo": {"reg_min_structural_gain": 0.05},
    },
    # T2 Feature Ladder (steps 1=tim_baseline, 6=tim_a5_noloop, 7=tim_default)
    "lad_s2_fe_mu": {
        "pgo_enable": False,
        "subspace": False,
        "mu_decouple": True,
        "diag": True,
        "collect_timing": True,
        "pgo": {},
    },
    "lad_s3_pgo_dkf": {
        "pgo_enable": True,
        "collect_timing": True,
        "pgo": {
            "dynamic_keyframe_en": True,
            "enable_gravity_factors": False,
            "enable_mu_coupled_covariance": False,
            "enable_adaptive_covariance": False,
            "enable_plane_priors": False,
            "enable_cylinder_priors": False,
            "enable_loop_factors": False,
        },
    },
    "lad_s4_pgo_grav": {
        "pgo_enable": True,
        "collect_timing": True,
        "pgo": {
            "dynamic_keyframe_en": True,
            "enable_gravity_factors": True,
            "enable_mu_coupled_covariance": False,
            "enable_adaptive_covariance": False,
            "enable_plane_priors": False,
            "enable_cylinder_priors": False,
            "enable_loop_factors": False,
        },
    },
    "lad_s5_pgo_mucov": {
        "pgo_enable": True,
        "collect_timing": True,
        "pgo": {
            "dynamic_keyframe_en": True,
            "enable_gravity_factors": True,
            "enable_mu_coupled_covariance": True,
            "enable_adaptive_covariance": True,
            "enable_plane_priors": False,
            "enable_cylinder_priors": False,
            "enable_loop_factors": False,
        },
    },
    # T3 GEODE Official Table 5 Controls (baseline-only)
    "t3_bl_1x": {
        "pgo_enable": False,
        "subspace": False,
        "mu_decouple": False,
        "diag": False,
        "collect_timing": True,
        "rate_override": 1.0,
        "pgo": {},
    },
    "t3_bl_upstream_avia": {
        "pgo_enable": False,
        "subspace": False,
        "mu_decouple": False,
        "diag": False,
        "collect_timing": True,
        "rate_override": 1.0,
        "top_overrides": {"point_filter_num": 3, "max_iteration": 4},
        "mapping_overrides": {"fov_degree": 180},
        "pgo": {},
    },
    "t3_bl_pfn1": {
        "pgo_enable": False,
        "subspace": False,
        "mu_decouple": False,
        "diag": False,
        "collect_timing": True,
        "rate_override": 1.0,
        "top_overrides": {"point_filter_num": 1},
        "mapping_overrides": {"fov_degree": 180},
        "pgo": {},
    },
    "t3_def_upstream_avia": {
        "pgo_enable": True,
        "collect_timing": True,
        "rate_override": 1.0,
        "top_overrides": {"point_filter_num": 3, "max_iteration": 4},
        "mapping_overrides": {"fov_degree": 180},
        "pgo": {},
    },
    "tim_baseline_1x": {
        "pgo_enable": False,
        "subspace": False,
        "mu_decouple": False,
        "diag": False,
        "collect_timing": True,
        "rate_override": 1.0,
        "pgo": {},
    },
    # v0.6.0 P0.1 equivalence modes (1.0x, zero PGO, pinned pfn=2/it=3 for U0 comparison)
    "p0_b0_clean": {
        "pgo_enable": False,
        "subspace": False,
        "mu_decouple": False,
        "diag": False,
        "collect_timing": True,
        "rate_override": 1.0,
        "top_overrides": {"point_filter_num": 2, "max_iteration": 3},
        "pgo": {},
    },
    "p0_b1_diag": {
        "pgo_enable": False,
        "subspace": False,
        "mu_decouple": False,
        "diag": True,
        "collect_timing": True,
        "rate_override": 1.0,
        "top_overrides": {"point_filter_num": 2, "max_iteration": 3},
        "pgo": {},
    },
    "p0_b2_bias": {
        "pgo_enable": False,
        "subspace": False,
        "mu_decouple": True,
        "diag": True,
        "collect_timing": True,
        "rate_override": 1.0,
        "top_overrides": {"point_filter_num": 2, "max_iteration": 3},
        "pgo": {},
    },
    # v0.6.1 P0.2-P0.5 stop-bleeding verification modes (1.0x, YAML pfn=3/it=4, deterministic loop)
    "p0_v061_b0": {
        "pgo_enable": False,
        "subspace": False,
        "mu_decouple": False,
        "diag": False,
        "collect_timing": True,
        "rate_override": 1.0,
        "pgo": {},
    },
    "p0_v061_b1": {
        "pgo_enable": False,
        "subspace": False,
        "mu_decouple": False,
        "diag": True,
        "collect_timing": True,
        "rate_override": 1.0,
        "pgo": {},
    },
    "p0_v061_grav": {
        "pgo_enable": True,
        "mu_decouple": False,
        "collect_timing": True,
        "rate_override": 1.0,
        "pgo": {
            "deterministic_loop_mode": True,
            "dynamic_keyframe_en": True,
            "enable_gravity_factors": True,
            "enable_mu_coupled_covariance": False,
            "enable_adaptive_covariance": False,
            "enable_plane_priors": False,
            "enable_cylinder_priors": False,
            "enable_loop_factors": False,
        },
    },
    "p0_v061_noloop": {
        "pgo_enable": True,
        "mu_decouple": False,
        "collect_timing": True,
        "rate_override": 1.0,
        "pgo": {
            "deterministic_loop_mode": True,
            "enable_loop_factors": False,
        },
    },
    "p0_v061_default": {
        "pgo_enable": True,
        "mu_decouple": False,
        "collect_timing": True,
        "rate_override": 1.0,
        "pgo": {
            "deterministic_loop_mode": True,
        },
    },
    # v0.6.2 P1.1 three-quantity supervision + P1.2 4-arm bridge ablation (1.0x)
    "p1_v062_nobridge": {
        "pgo_enable": True,
        "mu_decouple": False,
        "collect_timing": True,
        "rate_override": 1.0,
        "pgo": {
            "enable_loop_factors": False,
            "enable_inter_segment_plane_bridge": False,
        },
    },
    "p1_v062_rank_only": {
        "pgo_enable": True,
        "mu_decouple": False,
        "collect_timing": True,
        "rate_override": 1.0,
        "pgo": {
            "enable_loop_factors": False,
            "reg_min_rank": 5,
            "reg_min_structural_gain": 0.0,
            "reg_enable_consistency_gate": False,
        },
    },
    "p1_v062_rank_gain": {
        "pgo_enable": True,
        "mu_decouple": False,
        "collect_timing": True,
        "rate_override": 1.0,
        "pgo": {
            "enable_loop_factors": False,
            "reg_min_rank": 5,
            "reg_min_structural_gain": 0.05,
            "reg_enable_consistency_gate": False,
        },
    },
    "p1_v062_noloop": {
        "pgo_enable": True,
        "mu_decouple": False,
        "collect_timing": True,
        "rate_override": 1.0,
        "pgo": {
            "enable_loop_factors": False,
        },
    },
    "p1_v062_default": {
        "pgo_enable": True,
        "mu_decouple": False,
        "collect_timing": True,
        "rate_override": 1.0,
        "pgo": {
            "deterministic_loop_mode": True,
        },
    },
    # v0.6.3 P1.3 credible gravity models: G-off vs G-static vs G-dynamic (1.0x, noloop)
    "p1_v063_goff": {
        "pgo_enable": True,
        "mu_decouple": False,
        "collect_timing": True,
        "rate_override": 1.0,
        "pgo": {
            "deterministic_loop_mode": True,
            "enable_loop_factors": False,
            "gravity_model_mode": "off",
        },
    },
    "p1_v063_gstatic": {
        "pgo_enable": True,
        "mu_decouple": False,
        "collect_timing": True,
        "rate_override": 1.0,
        "pgo": {
            "deterministic_loop_mode": True,
            "enable_loop_factors": False,
            "gravity_model_mode": "static",
        },
    },
    "p1_v063_gdyn": {
        "pgo_enable": True,
        "mu_decouple": False,
        "collect_timing": True,
        "rate_override": 1.0,
        "pgo": {
            "deterministic_loop_mode": True,
            "enable_loop_factors": False,
            "gravity_model_mode": "dynamic",
        },
    },
    # v0.6.4 P1.4 Adjoint + D_L loop covariance & consistency/degeneracy gates (1.0x)
    "p1_v064_default": {
        "pgo_enable": True,
        "mu_decouple": False,
        "collect_timing": True,
        "rate_override": 1.0,
        "pgo": {
            "deterministic_loop_mode": True,
        },
    },
    "p1_v064_legacy_loop": {
        "pgo_enable": True,
        "mu_decouple": False,
        "collect_timing": True,
        "rate_override": 1.0,
        "pgo": {
            "deterministic_loop_mode": True,
            "enable_adjoint_loop_covariance": False,
            "loop_enable_consistency_gate": False,
            "loop_min_norm_eig_ratio": 0.0,
            "loop_cosource_sigma_scale": 1.0,
        },
    },
    # v0.6.5 P1.5 sync ikd-Tree rebuild audit modes (1.0x, zero PGO)
    "p1_v065_sync_b0": {
        "pgo_enable": False,
        "subspace": False,
        "mu_decouple": False,
        "diag": False,
        "collect_timing": True,
        "rate_override": 1.0,
        "mapping_overrides": {"ikdtree_sync_rebuild_en": True},
        "pgo": {},
    },
    "p1_v065_sync_b1": {
        "pgo_enable": False,
        "subspace": False,
        "mu_decouple": False,
        "diag": True,
        "collect_timing": True,
        "rate_override": 1.0,
        "mapping_overrides": {"ikdtree_sync_rebuild_en": True},
        "pgo": {},
    },
    # v0.6.6 P2.2 frozen 12-sequence gate modes (1.0x, sync ikd-Tree rebuild + FIFO loop worker)
    "p2_v066_b0": {
        "pgo_enable": False,
        "subspace": False,
        "mu_decouple": False,
        "diag": False,
        "collect_timing": True,
        "rate_override": 1.0,
        "mapping_overrides": {"ikdtree_sync_rebuild_en": True},
        "pgo": {},
    },
    "p2_v066_noloop": {
        "pgo_enable": True,
        "mu_decouple": False,
        "collect_timing": True,
        "rate_override": 1.0,
        "mapping_overrides": {"ikdtree_sync_rebuild_en": True},
        "pgo": {
            "deterministic_loop_mode": True,
            "enable_loop_factors": False,
        },
    },
    "p2_v066_default": {
        "pgo_enable": True,
        "mu_decouple": False,
        "collect_timing": True,
        "rate_override": 1.0,
        "mapping_overrides": {"ikdtree_sync_rebuild_en": True},
        "pgo": {
            "deterministic_loop_mode": True,
        },
    },
    # v0.6.7 Stage A frozen-frontend G0/G1/S1/S2 causal ablation (1.0x, sync ikd-Tree + FIFO loop worker)
    "p2_v067_g0": {
        "pgo_enable": True,
        "mu_decouple": False,
        "collect_timing": True,
        "rate_override": 1.0,
        "mapping_overrides": {"ikdtree_sync_rebuild_en": True},
        "pgo": {
            "deterministic_loop_mode": True,
            "enable_gravity_factors": False,
            "enable_plane_priors": False,
            "enable_inter_segment_plane_bridge": False,
            "enable_cylinder_priors": False,
            "enable_loop_factors": False,
        },
    },
    "p2_v067_g1": {
        "pgo_enable": True,
        "mu_decouple": False,
        "collect_timing": True,
        "rate_override": 1.0,
        "mapping_overrides": {"ikdtree_sync_rebuild_en": True},
        "pgo": {
            "deterministic_loop_mode": True,
            "enable_gravity_factors": True,
            "gravity_model_mode": "static",
            "enable_plane_priors": False,
            "enable_inter_segment_plane_bridge": False,
            "enable_cylinder_priors": False,
            "enable_loop_factors": False,
        },
    },
    "p2_v067_s1": {
        "pgo_enable": True,
        "mu_decouple": False,
        "collect_timing": True,
        "rate_override": 1.0,
        "mapping_overrides": {"ikdtree_sync_rebuild_en": True},
        "pgo": {
            "deterministic_loop_mode": True,
            "enable_gravity_factors": True,
            "gravity_model_mode": "static",
            "enable_plane_priors": True,
            "enable_inter_segment_plane_bridge": False,
            "enable_cylinder_priors": False,
            "enable_loop_factors": False,
        },
    },
    "p2_v067_s2": {
        "pgo_enable": True,
        "mu_decouple": False,
        "collect_timing": True,
        "rate_override": 1.0,
        "mapping_overrides": {"ikdtree_sync_rebuild_en": True},
        "pgo": {
            "deterministic_loop_mode": True,
            "enable_gravity_factors": True,
            "gravity_model_mode": "static",
            "enable_plane_priors": True,
            "enable_inter_segment_plane_bridge": True,
            "enable_cylinder_priors": False,
            "enable_loop_factors": False,
        },
    },
    # v0.6.7 Stage B frozen 12-sequence gate mode (1.0x, sync ikd-Tree + FIFO loop worker)
    "p2_v067_default": {
        "pgo_enable": True,
        "mu_decouple": False,
        "collect_timing": True,
        "rate_override": 1.0,
        "mapping_overrides": {"ikdtree_sync_rebuild_en": True},
        "pgo": {
            "deterministic_loop_mode": True,
        },
    },
    # v0.6.8 frozen 12-sequence gate mode (1.0x, sync ikd-Tree + FIFO loop worker)
    "p2_v068_default": {
        "pgo_enable": True,
        "mu_decouple": False,
        "collect_timing": True,
        "rate_override": 1.0,
        "mapping_overrides": {"ikdtree_sync_rebuild_en": True},
        "pgo": {
            "deterministic_loop_mode": True,
        },
    },
    # v0.6.9 sub-voxel GICP loop fitness gate (1.0x, sync ikd-Tree + FIFO loop worker)
    "p2_v069_default": {
        "pgo_enable": True,
        "mu_decouple": False,
        "collect_timing": True,
        "rate_override": 1.0,
        "mapping_overrides": {"ikdtree_sync_rebuild_en": True},
        "pgo": {
            "deterministic_loop_mode": True,
        },
    },
    # v0.6.10 P2.2-R YAML-native baseline and default PGO (1.0x, sync ikd-Tree + FIFO loop worker)
    "p2_v0610_b0": {
        "pgo_enable": False,
        "subspace": False,
        "mu_decouple": False,
        "diag": False,
        "collect_timing": True,
        "rate_override": 1.0,
        "mapping_overrides": {"ikdtree_sync_rebuild_en": True},
        "pgo": {},
    },
    "p2_v0610_default": {
        "pgo_enable": True,
        "mu_decouple": False,
        "collect_timing": True,
        "rate_override": 1.0,
        "mapping_overrides": {"ikdtree_sync_rebuild_en": True},
        "pgo": {
            "deterministic_loop_mode": True,
        },
    },
    # v0.6.11 calibrated YAML defaults (1.0x, sync ikd-Tree + FIFO loop worker)
    "p2_v0611_default": {
        "pgo_enable": True,
        "mu_decouple": False,
        "collect_timing": True,
        "rate_override": 1.0,
        "mapping_overrides": {"ikdtree_sync_rebuild_en": True},
        "pgo": {
            "deterministic_loop_mode": True,
        },
    },
    # v0.6.11 P2.2-G covariance calibration sweep & clean orthogonal ablations (1.0x)
    "p2g_cal_a": {
        "pgo_enable": True,
        "mu_decouple": False,
        "collect_timing": True,
        "rate_override": 1.0,
        "mapping_overrides": {"ikdtree_sync_rebuild_en": True},
        "pgo": {
            "deterministic_loop_mode": True,
            "odom_translation_sigma": 0.008,
            "odom_rotation_sigma": 0.0016,
            "loop_fitness_var_divisor": 25.0,
            "loop_sigma_min": 0.02,
            "loop_sigma_max": 0.50,
            "loop_cosource_sigma_scale": 1.5,
        },
    },
    "p2g_cal_b": {
        "pgo_enable": True,
        "mu_decouple": False,
        "collect_timing": True,
        "rate_override": 1.0,
        "mapping_overrides": {"ikdtree_sync_rebuild_en": True},
        "pgo": {
            "deterministic_loop_mode": True,
            "odom_translation_sigma": 0.006,
            "odom_rotation_sigma": 0.0012,
            "loop_fitness_var_divisor": 36.0,
            "loop_sigma_min": 0.015,
            "loop_sigma_max": 0.50,
            "loop_cosource_sigma_scale": 1.5,
        },
    },
    "p2g_g0": {
        "pgo_enable": True,
        "mu_decouple": False,
        "collect_timing": True,
        "rate_override": 1.0,
        "mapping_overrides": {"ikdtree_sync_rebuild_en": True},
        "pgo": {
            "deterministic_loop_mode": True,
            "enable_gravity_factors": False,
            "enable_loop_factors": False,
            "enable_plane_priors": False,
            "enable_inter_segment_plane_bridge": False,
            "enable_cylinder_priors": False,
        },
    },
    "p2g_g1_static": {
        "pgo_enable": True,
        "mu_decouple": False,
        "collect_timing": True,
        "rate_override": 1.0,
        "mapping_overrides": {"ikdtree_sync_rebuild_en": True},
        "pgo": {
            "deterministic_loop_mode": True,
            "enable_gravity_factors": True,
            "gravity_model_mode": "static",
            "enable_loop_factors": False,
            "enable_plane_priors": False,
            "enable_inter_segment_plane_bridge": False,
            "enable_cylinder_priors": False,
        },
    },
    "p2g_g1_dyn": {
        "pgo_enable": True,
        "mu_decouple": False,
        "collect_timing": True,
        "rate_override": 1.0,
        "mapping_overrides": {"ikdtree_sync_rebuild_en": True},
        "pgo": {
            "deterministic_loop_mode": True,
            "enable_gravity_factors": True,
            "gravity_model_mode": "dynamic",
            "enable_loop_factors": False,
            "enable_plane_priors": False,
            "enable_inter_segment_plane_bridge": False,
            "enable_cylinder_priors": False,
        },
    },
    "p2g_s1_nograv": {
        "pgo_enable": True,
        "mu_decouple": False,
        "collect_timing": True,
        "rate_override": 1.0,
        "mapping_overrides": {"ikdtree_sync_rebuild_en": True},
        "pgo": {
            "deterministic_loop_mode": True,
            "enable_gravity_factors": False,
            "enable_loop_factors": False,
            "enable_plane_priors": True,
            "enable_inter_segment_plane_bridge": False,
            "enable_cylinder_priors": False,
        },
    },
    "p2g_l_only": {
        "pgo_enable": True,
        "mu_decouple": False,
        "collect_timing": True,
        "rate_override": 1.0,
        "mapping_overrides": {"ikdtree_sync_rebuild_en": True},
        "pgo": {
            "deterministic_loop_mode": True,
            "enable_gravity_factors": False,
            "enable_loop_factors": True,
            "enable_plane_priors": False,
            "enable_inter_segment_plane_bridge": False,
            "enable_cylinder_priors": False,
        },
    },
    # v0.6.13 Stage 1 plane & gravity covariance co-recalibration sweep (1.0x, dev-only)
    "p2_v0613_s1_cal4x": {
        "pgo_enable": True,
        "mu_decouple": False,
        "collect_timing": True,
        "rate_override": 1.0,
        "mapping_overrides": {"ikdtree_sync_rebuild_en": True},
        "pgo": {
            "deterministic_loop_mode": True,
            "enable_gravity_factors": False,
            "enable_loop_factors": False,
            "enable_plane_priors": True,
            "enable_inter_segment_plane_bridge": False,
            "enable_cylinder_priors": False,
            "plane_normal_sigma_deg": 0.5,
            "plane_dist_sigma_m": 0.01,
            "plane_cosource_sigma_scale": 1.25,
            "plane_max_obs_norm_res": 2.60,
            "plane_dcs_c": 2.5,
            "enable_plane_subspace_mu_gate": True,
        },
    },
    "p2_v0613_s1_cal8x": {
        "pgo_enable": True,
        "mu_decouple": False,
        "collect_timing": True,
        "rate_override": 1.0,
        "mapping_overrides": {"ikdtree_sync_rebuild_en": True},
        "pgo": {
            "deterministic_loop_mode": True,
            "enable_gravity_factors": False,
            "enable_loop_factors": False,
            "enable_plane_priors": True,
            "enable_inter_segment_plane_bridge": False,
            "enable_cylinder_priors": False,
            "plane_normal_sigma_deg": 0.25,
            "plane_dist_sigma_m": 0.005,
            "plane_cosource_sigma_scale": 1.0,
            "plane_max_obs_norm_res": 5.20,
            "plane_dcs_c": 3.0,
            "enable_plane_subspace_mu_gate": True,
        },
    },
    "p2_v0613_s1_cal4x_nosubmu": {
        "pgo_enable": True,
        "mu_decouple": False,
        "collect_timing": True,
        "rate_override": 1.0,
        "mapping_overrides": {"ikdtree_sync_rebuild_en": True},
        "pgo": {
            "deterministic_loop_mode": True,
            "enable_gravity_factors": False,
            "enable_loop_factors": False,
            "enable_plane_priors": True,
            "enable_inter_segment_plane_bridge": False,
            "enable_cylinder_priors": False,
            "plane_normal_sigma_deg": 0.5,
            "plane_dist_sigma_m": 0.01,
            "plane_cosource_sigma_scale": 1.25,
            "plane_max_obs_norm_res": 2.60,
            "plane_dcs_c": 2.5,
            "enable_plane_subspace_mu_gate": False,
        },
    },
    "p2_v0613_g1_cal": {
        "pgo_enable": True,
        "mu_decouple": False,
        "collect_timing": True,
        "rate_override": 1.0,
        "mapping_overrides": {"ikdtree_sync_rebuild_en": True},
        "pgo": {
            "deterministic_loop_mode": True,
            "enable_gravity_factors": True,
            "gravity_model_mode": "static",
            "gravity_factor_sigma_deg": 1.0,
            "gravity_mu_thresh": 5.0,
            "gravity_mu_hard_cutoff": 15.0,
            "enable_loop_factors": False,
            "enable_plane_priors": False,
            "enable_inter_segment_plane_bridge": False,
            "enable_cylinder_priors": False,
        },
    },
    "p2_v0613_gs_cal": {
        "pgo_enable": True,
        "mu_decouple": False,
        "collect_timing": True,
        "rate_override": 1.0,
        "mapping_overrides": {"ikdtree_sync_rebuild_en": True},
        "pgo": {
            "deterministic_loop_mode": True,
            "enable_gravity_factors": True,
            "gravity_model_mode": "static",
            "gravity_factor_sigma_deg": 1.0,
            "gravity_mu_thresh": 5.0,
            "gravity_mu_hard_cutoff": 15.0,
            "gravity_arb_max_struct_norm_res": 3.2,
            "enable_loop_factors": False,
            "enable_plane_priors": True,
            "enable_inter_segment_plane_bridge": False,
            "enable_cylinder_priors": False,
            "plane_normal_sigma_deg": 0.5,
            "plane_dist_sigma_m": 0.01,
            "plane_cosource_sigma_scale": 1.25,
            "plane_max_obs_norm_res": 2.60,
            "plane_dcs_c": 2.5,
            "enable_plane_subspace_mu_gate": True,
        },
    },
    # v0.6.13 Stage 2 YAML-native gate & clean orthogonal ablation modes (1.0x)
    "p2_v0613_default": {
        "pgo_enable": True,
        "mu_decouple": False,
        "collect_timing": True,
        "rate_override": 1.0,
        "mapping_overrides": {"ikdtree_sync_rebuild_en": True},
        "pgo": {
            "deterministic_loop_mode": True,
        },
    },
    "p2_v0613_s1_nograv": {
        "pgo_enable": True,
        "mu_decouple": False,
        "collect_timing": True,
        "rate_override": 1.0,
        "mapping_overrides": {"ikdtree_sync_rebuild_en": True},
        "pgo": {
            "deterministic_loop_mode": True,
            "enable_gravity_factors": False,
            "enable_loop_factors": False,
            "enable_plane_priors": True,
            "enable_inter_segment_plane_bridge": False,
            "enable_cylinder_priors": False,
        },
    },
    "p2_v0613_noloop": {
        "pgo_enable": True,
        "mu_decouple": False,
        "collect_timing": True,
        "rate_override": 1.0,
        "mapping_overrides": {"ikdtree_sync_rebuild_en": True},
        "pgo": {
            "deterministic_loop_mode": True,
            "enable_loop_factors": False,
        },
    },
    # v0.6.14 M1 first-principles relative stochastic odometry propagator (1.0x)
    "p2_v0614_default": {
        "pgo_enable": True,
        "mu_decouple": False,
        "collect_timing": True,
        "rate_override": 1.0,
        "mapping_overrides": {"ikdtree_sync_rebuild_en": True},
        "pgo": {
            "deterministic_loop_mode": True,
        },
    },
    "p2_v0614_loewner": {
        "pgo_enable": True,
        "mu_decouple": False,
        "collect_timing": True,
        "rate_override": 1.0,
        "mapping_overrides": {"ikdtree_sync_rebuild_en": True},
        "pgo": {
            "deterministic_loop_mode": True,
            "odom_cov_mode": "loewner_envelope",
        },
    },
    # v0.6.15 M2 S^2 tangent-space bias-decoupled gravity factor (1.0x)
    "p2_v0615_default": {
        "pgo_enable": True,
        "mu_decouple": False,
        "collect_timing": True,
        "rate_override": 1.0,
        "mapping_overrides": {"ikdtree_sync_rebuild_en": True},
        "pgo": {
            "deterministic_loop_mode": True,
        },
    },
    "p2_v0615_g_off": {
        "pgo_enable": True,
        "mu_decouple": False,
        "collect_timing": True,
        "rate_override": 1.0,
        "mapping_overrides": {"ikdtree_sync_rebuild_en": True},
        "pgo": {
            "deterministic_loop_mode": True,
            "enable_gravity_factors": False,
            "enable_loop_factors": False,
            "enable_plane_priors": False,
            "enable_inter_segment_plane_bridge": False,
            "enable_cylinder_priors": False,
        },
    },
    "p2_v0615_g_static_old": {
        "pgo_enable": True,
        "mu_decouple": False,
        "collect_timing": True,
        "rate_override": 1.0,
        "mapping_overrides": {"ikdtree_sync_rebuild_en": True},
        "pgo": {
            "deterministic_loop_mode": True,
            "enable_gravity_factors": True,
            "gravity_bias_decouple_en": False,
            "gravity_factor_sigma_deg": 3.0,
            "enable_loop_factors": False,
            "enable_plane_priors": False,
            "enable_inter_segment_plane_bridge": False,
            "enable_cylinder_priors": False,
        },
    },
    "p2_v0615_g_decoupled": {
        "pgo_enable": True,
        "mu_decouple": False,
        "collect_timing": True,
        "rate_override": 1.0,
        "mapping_overrides": {"ikdtree_sync_rebuild_en": True},
        "pgo": {
            "deterministic_loop_mode": True,
            "enable_gravity_factors": True,
            "gravity_bias_decouple_en": True,
            "enable_loop_factors": False,
            "enable_plane_priors": False,
            "enable_inter_segment_plane_bridge": False,
            "enable_cylinder_priors": False,
        },
    },
    # v0.6.16 M3 starvation multi-scale retry + long-horizon strided SmartPlaneTrackFactor (1.0x)
    "p2_v0616_default": {
        "pgo_enable": True,
        "mu_decouple": False,
        "collect_timing": True,
        "rate_override": 1.0,
        "mapping_overrides": {"ikdtree_sync_rebuild_en": True},
        "pgo": {
            "deterministic_loop_mode": True,
        },
    },
    # v0.6.17 zero-loss loop perf (travel-arc gate, sparse windows, LRU submap cache) + S2 macro-patch loop cov
    "p2_v0617_default": {
        "pgo_enable": True,
        "mu_decouple": False,
        "collect_timing": True,
        "rate_override": 1.0,
        "mapping_overrides": {"ikdtree_sync_rebuild_en": True},
        "pgo": {
            "deterministic_loop_mode": True,
        },
    },
    "p2_v0617_const_div": {
        "pgo_enable": True,
        "mu_decouple": False,
        "collect_timing": True,
        "rate_override": 1.0,
        "mapping_overrides": {"ikdtree_sync_rebuild_en": True},
        "pgo": {
            "deterministic_loop_mode": True,
            "loop_use_macro_patch_divisor": False,
        },
    },
    # v0.6.19a: N01 macro-patch fix + N06 safe fallback + N12 published online pose + N13 provenance
    "v0619a_det": {
        "pgo_enable": True,
        "mu_decouple": False,
        "collect_timing": True,
        "rate_override": 1.0,
        "mapping_overrides": {"ikdtree_sync_rebuild_en": True},
        "pgo": {
            "deterministic_loop_mode": True,
        },
    },
    "v0619a_async": {
        "pgo_enable": True,
        "mu_decouple": False,
        "collect_timing": True,
        "rate_override": 1.0,
        "mapping_overrides": {"ikdtree_sync_rebuild_en": False},
        "pgo": {
            "deterministic_loop_mode": False,
        },
    },
    # v0.6.19b: N15 pure-frontend parity & variance audit vs upstream U0
    "v0619b_fe_sync": {
        "pgo_enable": False,
        "mu_decouple": False,
        "collect_timing": True,
        "rate_override": 1.0,
        "mapping_overrides": {"ikdtree_sync_rebuild_en": True},
    },
    "v0619b_fe_async": {
        "pgo_enable": False,
        "mu_decouple": False,
        "collect_timing": True,
        "rate_override": 1.0,
        "mapping_overrides": {"ikdtree_sync_rebuild_en": False},
    },
    "v0619b_fe_pfn2_it3": {
        "pgo_enable": False,
        "mu_decouple": False,
        "collect_timing": True,
        "rate_override": 1.0,
        "top_overrides": {"point_filter_num": 2, "max_iteration": 3},
        "mapping_overrides": {"ikdtree_sync_rebuild_en": True},
    },
    # v0.7.0 M1.5: correlation-preserving relative odom covariance propagation
    "v070_m15_det": {
        "pgo_enable": True,
        "mu_decouple": False,
        "collect_timing": True,
        "rate_override": 1.0,
        "mapping_overrides": {"ikdtree_sync_rebuild_en": True},
        "pgo": {
            "deterministic_loop_mode": True,
            "use_correlated_chain_cov": True,
        },
    },
    "v070_m15_indep": {
        "pgo_enable": True,
        "mu_decouple": False,
        "collect_timing": True,
        "rate_override": 1.0,
        "mapping_overrides": {"ikdtree_sync_rebuild_en": True},
        "pgo": {
            "deterministic_loop_mode": True,
            "use_correlated_chain_cov": False,
        },
    },
    # v0.7.1 M4: spatially correlated directional measurement info (C0-C4)
    "v071_c0": {
        "pgo_enable": True, "mu_decouple": False, "collect_timing": True, "rate_override": 1.0,
        "mapping_overrides": {"ikdtree_sync_rebuild_en": True},
        "pgo": {"deterministic_loop_mode": True, "use_correlated_chain_cov": True,
                "spatial_info_mode": "c0_independent", "loop_use_equal_solid_angle_patch": False},
    },
    "v071_c1": {
        "pgo_enable": True, "mu_decouple": False, "collect_timing": True, "rate_override": 1.0,
        "mapping_overrides": {"ikdtree_sync_rebuild_en": True},
        "pgo": {"deterministic_loop_mode": True, "use_correlated_chain_cov": True,
                "spatial_info_mode": "c1_fixed_angle", "loop_use_equal_solid_angle_patch": False},
    },
    "v071_c2": {
        "pgo_enable": True, "mu_decouple": False, "collect_timing": True, "rate_override": 1.0,
        "mapping_overrides": {"ikdtree_sync_rebuild_en": True},
        "pgo": {"deterministic_loop_mode": True, "use_correlated_chain_cov": True,
                "spatial_info_mode": "c2_equal_solid_angle", "loop_use_equal_solid_angle_patch": True},
    },
    "v071_c3": {
        "pgo_enable": True, "mu_decouple": False, "collect_timing": True, "rate_override": 1.0,
        "mapping_overrides": {"ikdtree_sync_rebuild_en": True},
        "pgo": {"deterministic_loop_mode": True, "use_correlated_chain_cov": True,
                "spatial_info_mode": "c3_woodbury", "loop_use_equal_solid_angle_patch": True},
    },
    "v071_c4": {
        "pgo_enable": True, "mu_decouple": False, "collect_timing": True, "rate_override": 1.0,
        "mapping_overrides": {"ikdtree_sync_rebuild_en": True},
        "pgo": {"deterministic_loop_mode": True, "use_correlated_chain_cov": True,
                "spatial_info_mode": "c4_woodbury_cross", "loop_use_equal_solid_angle_patch": True},
    },
    # v0.7.2 M5: weak-subspace plane thinning policies A-E (budget <= 10 obs)
    "v072_m5_a": {
        "pgo_enable": True, "mu_decouple": False, "collect_timing": True, "rate_override": 1.0,
        "mapping_overrides": {"ikdtree_sync_rebuild_en": True},
        "pgo": {"deterministic_loop_mode": True, "plane_long_horizon_striding_en": True,
                "max_obs_per_track": 10, "plane_thinning_policy": "recent_only"},
    },
    "v072_m5_b": {
        "pgo_enable": True, "mu_decouple": False, "collect_timing": True, "rate_override": 1.0,
        "mapping_overrides": {"ikdtree_sync_rebuild_en": True},
        "pgo": {"deterministic_loop_mode": True, "plane_long_horizon_striding_en": True,
                "max_obs_per_track": 10, "plane_thinning_policy": "uniform_time"},
    },
    "v072_m5_c": {
        "pgo_enable": True, "mu_decouple": False, "collect_timing": True, "rate_override": 1.0,
        "mapping_overrides": {"ikdtree_sync_rebuild_en": True},
        "pgo": {"deterministic_loop_mode": True, "plane_long_horizon_striding_en": True,
                "max_obs_per_track": 10, "plane_thinning_policy": "arc_length"},
    },
    "v072_m5_d": {
        "pgo_enable": True, "mu_decouple": False, "collect_timing": True, "rate_override": 1.0,
        "mapping_overrides": {"ikdtree_sync_rebuild_en": True},
        "pgo": {"deterministic_loop_mode": True, "plane_long_horizon_striding_en": True,
                "max_obs_per_track": 10, "plane_thinning_policy": "full_info"},
    },
    "v072_m5_e": {
        "pgo_enable": True, "mu_decouple": False, "collect_timing": True, "rate_override": 1.0,
        "mapping_overrides": {"ikdtree_sync_rebuild_en": True},
        "pgo": {"deterministic_loop_mode": True, "plane_long_horizon_striding_en": True,
                "max_obs_per_track": 10, "plane_thinning_policy": "weak_subspace_info"},
    },
    "v072_m5_a_noloop": {
        "pgo_enable": True, "mu_decouple": False, "collect_timing": True, "rate_override": 1.0,
        "mapping_overrides": {"ikdtree_sync_rebuild_en": True},
        "pgo": {"deterministic_loop_mode": True, "enable_loop_factors": False,
                "plane_long_horizon_striding_en": True, "max_obs_per_track": 10,
                "plane_thinning_policy": "recent_only"},
    },
    "v072_m5_b_noloop": {
        "pgo_enable": True, "mu_decouple": False, "collect_timing": True, "rate_override": 1.0,
        "mapping_overrides": {"ikdtree_sync_rebuild_en": True},
        "pgo": {"deterministic_loop_mode": True, "enable_loop_factors": False,
                "plane_long_horizon_striding_en": True, "max_obs_per_track": 10,
                "plane_thinning_policy": "uniform_time"},
    },
    "v072_m5_c_noloop": {
        "pgo_enable": True, "mu_decouple": False, "collect_timing": True, "rate_override": 1.0,
        "mapping_overrides": {"ikdtree_sync_rebuild_en": True},
        "pgo": {"deterministic_loop_mode": True, "enable_loop_factors": False,
                "plane_long_horizon_striding_en": True, "max_obs_per_track": 10,
                "plane_thinning_policy": "arc_length"},
    },
    "v072_m5_d_noloop": {
        "pgo_enable": True, "mu_decouple": False, "collect_timing": True, "rate_override": 1.0,
        "mapping_overrides": {"ikdtree_sync_rebuild_en": True},
        "pgo": {"deterministic_loop_mode": True, "enable_loop_factors": False,
                "plane_long_horizon_striding_en": True, "max_obs_per_track": 10,
                "plane_thinning_policy": "full_info"},
    },
    "v072_m5_e_noloop": {
        "pgo_enable": True, "mu_decouple": False, "collect_timing": True, "rate_override": 1.0,
        "mapping_overrides": {"ikdtree_sync_rebuild_en": True},
        "pgo": {"deterministic_loop_mode": True, "enable_loop_factors": False,
                "plane_long_horizon_striding_en": True, "max_obs_per_track": 10,
                "plane_thinning_policy": "weak_subspace_info"},
    },
    "v073_default": {
        "pgo_enable": True, "mu_decouple": False, "collect_timing": True, "rate_override": 1.0,
        "mapping_overrides": {"ikdtree_sync_rebuild_en": True},
        "pgo": {"deterministic_loop_mode": True},
    },
    "v073_risk_off": {
        "pgo_enable": True, "mu_decouple": False, "collect_timing": True, "rate_override": 1.0,
        "mapping_overrides": {"ikdtree_sync_rebuild_en": True},
        "pgo": {"deterministic_loop_mode": True, "risk_limited_enabled": False},
    },
    "v074_calib_raw": {
        "pgo_enable": True, "mu_decouple": False, "collect_timing": True, "rate_override": 1.0,
        "mapping_overrides": {"ikdtree_sync_rebuild_en": True},
        "pgo": {
            "deterministic_loop_mode": True,
            "integrity_enabled": True,
            "integrity_k_alpha": 3.0,
            "integrity_bias_weak_m": 0.05,
            "integrity_bias_vert_m": 0.05,
            "integrity_bias_along_m": 0.05,
            "integrity_bias_lat_m": 0.05,
            "integrity_bias_3d_m": 0.05,
            "integrity_alert_limit_m": 1000.0,
        },
    },
    "v074_default": {
        "pgo_enable": True, "mu_decouple": False, "collect_timing": True, "rate_override": 1.0,
        "mapping_overrides": {"ikdtree_sync_rebuild_en": True},
        "pgo": {"deterministic_loop_mode": True, "integrity_enabled": True},
    },
    "v075_default": {
        "pgo_enable": True, "mu_decouple": False, "collect_timing": True, "rate_override": 1.0,
        "mapping_overrides": {"ikdtree_sync_rebuild_en": True},
        "pgo": {"deterministic_loop_mode": True, "integrity_enabled": True},
    },
    "v075_a0_v0618": {
        "pgo_enable": True, "mu_decouple": False, "collect_timing": True, "rate_override": 1.0,
        "mapping_overrides": {"ikdtree_sync_rebuild_en": True},
        "pgo": {
            "deterministic_loop_mode": True,
            "use_correlated_chain_cov": False,
            "spatial_info_mode": "c1_fixed_angle",
            "loop_use_equal_solid_angle_patch": False,
            "plane_thinning_policy": "arc_length",
            "risk_limited_enabled": False,
            "bypass_exit_window_kfs": 1000000,
            "integrity_enabled": False,
        },
    },
    "v075_a1_m15": {
        "pgo_enable": True, "mu_decouple": False, "collect_timing": True, "rate_override": 1.0,
        "mapping_overrides": {"ikdtree_sync_rebuild_en": True},
        "pgo": {
            "deterministic_loop_mode": True,
            "use_correlated_chain_cov": True,
            "spatial_info_mode": "c1_fixed_angle",
            "loop_use_equal_solid_angle_patch": False,
            "plane_thinning_policy": "arc_length",
            "risk_limited_enabled": False,
            "bypass_exit_window_kfs": 1000000,
            "integrity_enabled": False,
        },
    },
    "v075_a2_m4": {
        "pgo_enable": True, "mu_decouple": False, "collect_timing": True, "rate_override": 1.0,
        "mapping_overrides": {"ikdtree_sync_rebuild_en": True},
        "pgo": {
            "deterministic_loop_mode": True,
            "use_correlated_chain_cov": True,
            "spatial_info_mode": "c2_equal_solid_angle",
            "loop_use_equal_solid_angle_patch": True,
            "plane_thinning_policy": "arc_length",
            "risk_limited_enabled": False,
            "bypass_exit_window_kfs": 1000000,
            "integrity_enabled": False,
        },
    },
    "v075_a3_m5": {
        "pgo_enable": True, "mu_decouple": False, "collect_timing": True, "rate_override": 1.0,
        "mapping_overrides": {"ikdtree_sync_rebuild_en": True},
        "pgo": {
            "deterministic_loop_mode": True,
            "use_correlated_chain_cov": True,
            "spatial_info_mode": "c2_equal_solid_angle",
            "loop_use_equal_solid_angle_patch": True,
            "plane_thinning_policy": "weak_subspace_info",
            "risk_limited_enabled": False,
            "bypass_exit_window_kfs": 1000000,
            "integrity_enabled": False,
        },
    },
    "v075_a4_m6": {
        "pgo_enable": True, "mu_decouple": False, "collect_timing": True, "rate_override": 1.0,
        "mapping_overrides": {"ikdtree_sync_rebuild_en": True},
        "pgo": {
            "deterministic_loop_mode": True,
            "use_correlated_chain_cov": True,
            "spatial_info_mode": "c2_equal_solid_angle",
            "loop_use_equal_solid_angle_patch": True,
            "plane_thinning_policy": "weak_subspace_info",
            "risk_limited_enabled": True,
            "bypass_exit_window_kfs": 10,
            "integrity_enabled": False,
        },
    },
    "p2_v0616_noloop": {
        "pgo_enable": True,
        "mu_decouple": False,
        "collect_timing": True,
        "rate_override": 1.0,
        "mapping_overrides": {"ikdtree_sync_rebuild_en": True},
        "pgo": {
            "deterministic_loop_mode": True,
            "enable_loop_factors": False,
            "enable_gravity_factors": False,
            "plane_long_horizon_striding_en": True,
        },
    },
    "p2_v0616_striding_off": {
        "pgo_enable": True,
        "mu_decouple": False,
        "collect_timing": True,
        "rate_override": 1.0,
        "mapping_overrides": {"ikdtree_sync_rebuild_en": True},
        "pgo": {
            "deterministic_loop_mode": True,
            "enable_loop_factors": False,
            "enable_gravity_factors": False,
            "plane_long_horizon_striding_en": False,
        },
    },
    # v0.6.0 P0.1 platform-level orthogonal sampling calibration (1.0x, B0 baseline)
    "p0_cal_pfn1_it3_s05": {
        "pgo_enable": False, "subspace": False, "mu_decouple": False, "diag": False,
        "collect_timing": True, "rate_override": 1.0,
        "top_overrides": {"point_filter_num": 1, "max_iteration": 3, "filter_size_surf": 0.5, "filter_size_map": 0.5},
        "pgo": {},
    },
    "p0_cal_pfn3_it3_s05": {
        "pgo_enable": False, "subspace": False, "mu_decouple": False, "diag": False,
        "collect_timing": True, "rate_override": 1.0,
        "top_overrides": {"point_filter_num": 3, "max_iteration": 3, "filter_size_surf": 0.5, "filter_size_map": 0.5},
        "pgo": {},
    },
    "p0_cal_pfn2_it4_s05": {
        "pgo_enable": False, "subspace": False, "mu_decouple": False, "diag": False,
        "collect_timing": True, "rate_override": 1.0,
        "top_overrides": {"point_filter_num": 2, "max_iteration": 4, "filter_size_surf": 0.5, "filter_size_map": 0.5},
        "pgo": {},
    },
    "p0_cal_pfn3_it4_s05": {
        "pgo_enable": False, "subspace": False, "mu_decouple": False, "diag": False,
        "collect_timing": True, "rate_override": 1.0,
        "top_overrides": {"point_filter_num": 3, "max_iteration": 4, "filter_size_surf": 0.5, "filter_size_map": 0.5},
        "pgo": {},
    },
    "p0_cal_pfn2_it3_s03": {
        "pgo_enable": False, "subspace": False, "mu_decouple": False, "diag": False,
        "collect_timing": True, "rate_override": 1.0,
        "top_overrides": {"point_filter_num": 2, "max_iteration": 3, "filter_size_surf": 0.3, "filter_size_map": 0.3},
        "pgo": {},
    },
    "p0_cal_pfn3_it4_s03": {
        "pgo_enable": False, "subspace": False, "mu_decouple": False, "diag": False,
        "collect_timing": True, "rate_override": 1.0,
        "top_overrides": {"point_filter_num": 3, "max_iteration": 4, "filter_size_surf": 0.3, "filter_size_map": 0.3},
        "pgo": {},
    },
    "p0_cal_pfn3_it4_s05_fov180": {
        "pgo_enable": False, "subspace": False, "mu_decouple": False, "diag": False,
        "collect_timing": True, "rate_override": 1.0,
        "top_overrides": {"point_filter_num": 3, "max_iteration": 4, "filter_size_surf": 0.5, "filter_size_map": 0.5},
        "mapping_overrides": {"fov_degree": 180},
        "pgo": {},
    },
}

# Fixed nominal PGO keyframe references (only checked with loose floor; dur_cov >= 0.98 is primary completeness gate)
FIXED_NOMINAL_KFS = {
    "Shield_tunnel1_gamma": 1510,
    "Shield_tunnel6_gamma": 583,
    "Tunneling_tunnel1_gamma": 478,
    "Tunneling_tunnel4_gamma": 490,
    "Tunneling_tunnel5_gamma": 455,
    "exp07_long_corridor": 303,
    "hallway": 904,
    "exp01_construction_ground_level": 530,
    "exp06_construction_upper_level_3": 348,
    "Offroad1_alpha": 957,
    "Offroad7_gamma": 475,
    "exp16_attic_to_upper_gallery_2": 397,
    "bridge01": 444,
    "flat_surfaces_smooth": 198,
    "flat_surfaces_aggressive": 198,
    "Urban_Tunnel01": 452,
    "Urban_Tunnel03": 769,
    "Inland_Waterways_Long_Alpha": 1945,
    "stairs_gamma": 973,
}


def stop_proc(proc):
    if proc is None or proc.poll() is not None:
        return
    for sig, grace in ((signal.SIGINT, 8), (signal.SIGTERM, 3), (signal.SIGKILL, 3)):
        try:
            os.killpg(proc.pid, sig)
            proc.wait(timeout=grace)
            return
        except subprocess.TimeoutExpired:
            continue
        except ProcessLookupError:
            return


def wait_for(pred, timeout, msg):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        res = pred()
        if res:
            return res
        time.sleep(0.25)
    raise RuntimeError(msg)


def _try_pid(srv):
    try:
        return srv.getPid("/strict_runner")[0] == 1
    except Exception:
        return False


def last_frame(path):
    if not path.is_file():
        return None
    with path.open("rb") as stream:
        header = stream.readline().decode().strip().split(",")
        data_start = stream.tell()
        stream.seek(max(data_start, path.stat().st_size - 8192))
        if stream.tell() != data_start:
            stream.readline()
        lines = stream.read().splitlines(keepends=True)
    for line in reversed(lines):
        if not line.endswith(b"\n"):
            continue
        fields = line.decode().strip().split(",")
        if len(fields) == len(header):
            return int(fields[header.index("frame_id")]), float(fields[header.index("t")])
    return None


def hallway_bend_metrics(xyz):
    x, y, z = xyz[:, 0], xyz[:, 1], xyz[:, 2]
    out = {}
    for label, y_lo, y_hi in (("outbound", -18.0, 10.0), ("return", -50.0, -18.0)):
        m = (y >= y_lo) & (y < y_hi)
        if np.count_nonzero(m) < 1000:
            continue
        xs, zs = x[m], z[m]
        bins = np.linspace(-180.0, 0.0, 10)
        vals, ctrs = [], []
        for i in range(9):
            bm = (xs >= bins[i]) & (xs < bins[i + 1])
            if np.count_nonzero(bm) > 200:
                vals.append(float(np.percentile(zs[bm], 10)))
                ctrs.append(0.5 * (bins[i] + bins[i + 1]))
        if len(vals) >= 4:
            coef = np.polyfit(ctrs, vals, 1)
            resid = np.asarray(vals) - np.polyval(coef, ctrs)
            out[f"hallway_{label}_slope_deg"] = round(float(math.degrees(math.atan(coef[0]))), 2)
            out[f"hallway_{label}_bend_pp_m"] = round(float(resid.max() - resid.min()), 2)
    return out


def analyze_mapper_log(log_path):
    if not log_path.is_file():
        return {
            "event_failed_count": 999999,
            "indeterminant_count": 999999,
            "reset_count": 999999,
            "starvation_retries": 0,
            "starvation_recovered": 0,
        }
    txt = re.sub(r"\x1b\[[0-9;]*m", "", log_path.read_text(errors="replace"))
    m_ret = re.findall(r"starvation_retries=(\d+)", txt)
    m_rec = re.findall(r"starvation_recovered=(\d+)", txt)
    return {
        "event_failed_count": len(re.findall(r"event=failed", txt)),
        "indeterminant_count": len(re.findall(r"IndeterminantLinearSystem", txt)),
        "reset_count": len(re.findall(r"event=(?:reset|hot_reset|takeover_triggered)", txt)),
        "starvation_retries": int(m_ret[-1]) if m_ret else 0,
        "starvation_recovered": int(m_rec[-1]) if m_rec else 0,
    }


def analyze_gravity_csv(gp):
    if not gp.is_file():
        return {}
    rows = list(csv.DictReader(gp.open()))
    ins = [r for r in rows if r.get("inserted") == "1"]
    comp_ins = [r for r in ins if r.get("used_comp") == "1"]
    arb_us = [
        float(r["arb_u"]) for r in rows
        if r.get("arb_u") not in (None, "", "nan", "-nan") and float(r["arb_u"]) > 0.0
    ]
    capped = [r for r in rows if r.get("arb_capped") == "1"]
    emas = [
        float(r["att_res_ema_deg"]) for r in rows
        if r.get("att_res_ema_deg") not in (None, "", "nan", "-nan")
    ]
    sigmas = [
        math.degrees(float(r["sigma_rad"])) for r in ins
        if r.get("sigma_rad") and np.isfinite(float(r["sigma_rad"]))
    ]
    def _col_vals(key):
        out_v = []
        for r in rows:
            s = r.get(key)
            if s not in (None, "", "nan", "-nan", "NaN"):
                try:
                    v = float(s)
                    if np.isfinite(v):
                        out_v.append(v)
                except ValueError:
                    pass
        return out_v

    struct_res = _col_vals("struct_norm_res")
    bridge_res = _col_vals("bridge_norm_res")
    plane_arb = _col_vals("plane_arb_scale")
    chain_spans = _col_vals("mean_chain_span_m")

    out = {
        "grav_inserted": len(ins),
        "grav_comp_inserted": len(comp_ins),
        "arb_u_gt0_cnt": len(arb_us),
        "arb_u_max": round(max(arb_us), 3) if arb_us else 0.0,
        "arb_capped_cnt": len(capped),
    }
    if emas:
        out["att_res_ema_deg_p50_p90_max"] = [round(float(np.percentile(emas, p)), 2) for p in (50, 90, 100)]
    if sigmas:
        out["grav_sigma_deg_p10_p50_p90"] = [round(float(np.percentile(sigmas, p)), 2) for p in (10, 50, 90)]
    if struct_res:
        out["struct_norm_res_p50_p90"] = [round(float(np.percentile(struct_res, p)), 3) for p in (50, 90)]
    if bridge_res:
        out["bridge_norm_res_p50_p90"] = [round(float(np.percentile(bridge_res, p)), 3) for p in (50, 90)]
    if plane_arb:
        out["plane_arb_scale_p50_max"] = [round(float(np.percentile(plane_arb, 50)), 3), round(float(max(plane_arb)), 3)]
    if chain_spans:
        out["chain_span_m_p50_max"] = [round(float(np.percentile(chain_spans, 50)), 2), round(float(max(chain_spans)), 2)]
    return out


def analyze_plane_residuals(fp):
    if not fp.is_file():
        return {}
    seen = set()
    w_bef, ang_bef, dist_bef = [], [], []
    for r in csv.DictReader(fp.open()):
        if r.get("phase") != "before" or r.get("type") != "plane":
            continue
        try:
            fidx = int(r["factor_index"])
            if fidx in seen:
                continue
            seen.add(fidx)
            e0, e1 = float(r["e0"]), float(r["e1"])
            e2 = float(r["e2"]) if r["e2"] not in ("", "nan", "NaN") else 0.0
            w2 = float(r["whitened_squared_norm"])
            if np.isfinite(e0) and np.isfinite(e1) and np.isfinite(w2):
                ang_bef.append(math.degrees(math.hypot(e0, e1)))
                dist_bef.append(abs(e2))
                w_bef.append(math.sqrt(max(0.0, w2)))
        except (KeyError, ValueError):
            continue
    out = {"plane_inc_factors": len(w_bef)}
    if w_bef:
        out["plane_w_before_p50_p90"] = [round(float(np.percentile(w_bef, p)), 4) for p in (50, 90)]
        out["plane_ang_deg_before_p50_p90"] = [round(float(np.percentile(ang_bef, p)), 3) for p in (50, 90)]
    return out


def export_baseline_odom_tum(bag_path, out_tum):
    rows = []
    with rosbag.Bag(str(bag_path)) as bag:
        for _, msg, _ in bag.read_messages(topics=["/Odometry"]):
            t = msg.header.stamp.to_sec()
            p = msg.pose.pose.position
            q = msg.pose.pose.orientation
            rows.append([t, p.x, p.y, p.z, q.x, q.y, q.z, q.w])
    if not rows:
        raise RuntimeError("No /Odometry messages recorded for baseline")
    with out_tum.open("w") as f:
        for row in rows:
            f.write(" ".join(f"{v:.12f}" for v in row) + "\n")
    return len(rows), float(rows[0][0]), float(rows[-1][0])


def read_proc_metrics(pid):
    peak_rss_mb = None
    cpu_s = None
    if pid is None:
        return peak_rss_mb, cpu_s
    try:
        status_txt = Path(f"/proc/{pid}/status").read_text()
        m = re.search(r"^VmHWM:\s+(\d+)\s+kB", status_txt, re.M)
        if not m:
            m = re.search(r"^VmRSS:\s+(\d+)\s+kB", status_txt, re.M)
        if m:
            peak_rss_mb = round(int(m.group(1)) / 1024.0, 1)
    except OSError:
        pass
    try:
        stat_parts = Path(f"/proc/{pid}/stat").read_text().split(")")[-1].split()
        hz = os.sysconf(os.sysconf_names["SC_CLK_TCK"])
        cpu_s = round((int(stat_parts[11]) + int(stat_parts[12])) / float(hz), 2)
    except (OSError, ValueError, IndexError, KeyError):
        pass
    return peak_rss_mb, cpu_s


def parse_frontend_time_log(path):
    if not path.is_file():
        return {}
    totals, preprocs, tree_ends = [], [], []
    try:
        with path.open(newline="") as f:
            reader = csv.reader(f)
            header = next(reader, None)
            if not header:
                return {}
            for row in reader:
                if len(row) < 11:
                    continue
                tot_s = float(row[1])
                pre_s = float(row[10])
                if math.isfinite(tot_s) and tot_s >= 0.0:
                    totals.append(tot_s * 1000.0)
                if math.isfinite(pre_s) and pre_s >= 0.0:
                    preprocs.append(pre_s * 1000.0)
                tree_ends.append(int(float(row[8])))
    except (OSError, ValueError):
        return {}
    if not totals:
        return {}
    ta = np.asarray(totals, dtype=float)
    pa = np.asarray(preprocs, dtype=float) if preprocs else np.asarray([0.0])
    return {
        "fe_frames": int(len(totals)),
        "fe_total_p50_ms": round(float(np.percentile(ta, 50)), 3),
        "fe_total_p90_ms": round(float(np.percentile(ta, 90)), 3),
        "fe_total_p99_ms": round(float(np.percentile(ta, 99)), 3),
        "fe_preprocess_p50_ms": round(float(np.percentile(pa, 50)), 3),
        "fe_tree_size_end": int(tree_ends[-1]) if tree_ends else None,
    }


def prepare_run_spec(seq_name, mode_name, run_idx, out_root, sequences, rate_override=None):
    platform, bag_path, gt_path, transform_name, gap, sparse, rate = sequences[seq_name]
    mode_spec = MODE_OVERRIDES[mode_name]
    if rate_override is not None:
        rate = float(rate_override)
    elif mode_spec.get("rate_override") is not None:
        rate = float(mode_spec["rate_override"])
    backend = mode_spec.get("backend", "ikdtree")
    pgo_enable = mode_spec.get("pgo_enable", True)
    collect_timing = bool(mode_spec.get("collect_timing", False))

    cfg_map = {
        "hesai": "hesai.yaml",
        "alpha": "geode_alpha.yaml",
        "gamma": "geode_gamma.yaml",
        "mid360": "mid360.yaml",
    }
    params = yaml.safe_load((CONFIG_DIR / cfg_map[platform]).read_text())
    params.setdefault("point_filter_num", 3)
    params.setdefault("max_iteration", 4)
    params.setdefault("filter_size_surf", 0.5)
    params.setdefault("filter_size_map", 0.5)
    params.update(
        use_sim_time=(platform != "hesai"),
        feature_extract_enable=False,
        cube_side_length=1000,
        runtime_pos_log_enable=collect_timing,
    )
    if mode_spec.get("top_overrides"):
        params.update(mode_spec["top_overrides"])
    params["mapping"]["map_backend"] = backend
    if mode_spec.get("mapping_overrides"):
        params["mapping"].update(mode_spec["mapping_overrides"])
    params["publish"].update(path_en=False, scan_publish_en=False, dense_publish_en=False, scan_bodyframe_pub_en=False)
    params["logging"].update(verbose_en=False, color_en=False)

    tmp_pcd = Path(f"/tmp/strict_mme_{seq_name}_{mode_name}_r{run_idx}.pcd") if seq_name == "hallway" else None
    pcd_target = (FASTLIO_DIR / "PCD/scans.pcd") if (seq_name == "hallway" and not pgo_enable) else tmp_pcd
    params["pcd_save"].update(
        pcd_save_en=(pcd_target is not None and not pgo_enable),
        pgo_pcd_save_en=(pcd_target is not None and pgo_enable),
        pgo_pcd_save_path=str(pcd_target) if pcd_target else "/tmp/unused_strict.pcd",
    )
    if not pgo_enable:
        params["degeneracy_aware_feature"].update(
            diagnostics_en=mode_spec.get("diag", False),
            debug_en=False,
            mu_ieskf_decouple_en=mode_spec.get("mu_decouple", False),
            degeneracy_aware_subspace_projection=mode_spec.get("subspace", False),
        )
        params["pgo_backend"].update(enable=False)
    else:
        mu_decouple_en = bool(mode_spec.get("mu_decouple", False))
        params["degeneracy_aware_feature"].update(
            diagnostics_en=True,
            debug_en=False,
            mu_ieskf_decouple_en=mu_decouple_en,
            mu_bias_thresh=0.20 if mu_decouple_en else 0.0,
            mu_pose_thresh=0.0,
        )
        params["pgo_backend"].update(enable=True, publish_global_map=False, **mode_spec.get("pgo", {}))

    params_text = yaml.safe_dump(params, sort_keys=False)
    commit_sha, is_dirty = git_commit_and_dirty(WS_ROOT)
    bin_sha = sha256_file(MAPPER)
    cfg_sha = hashlib.sha256(params_text.encode("utf-8")).hexdigest()
    bag_sha = sha256_file(bag_path, fast_bag=True)
    gt_sha = sha256_file(gt_path) if gt_path is not None else None
    eval_sha = sha256_file(Path(__file__).resolve())
    campaign_name = out_root.name
    rid = compute_run_id(commit_sha, bin_sha, cfg_sha, bag_sha, eval_sha, rate, run_idx, campaign_name, gt_sha)
    if mode_name.startswith("p0_"):
        rate_tag = f"r{rate:.2f}x".replace(".", "p")
        out_dir = out_root / f"{seq_name}__{backend}__{mode_name}__{rate_tag}__run{run_idx}__{rid[:8]}"
    else:
        out_dir = out_root / f"{seq_name}__{backend}__{mode_name}__r{run_idx}__{rid[:8]}"
    provenance = {
        "run_id": rid,
        "git_commit": commit_sha,
        "git_dirty": is_dirty,
        "binary_sha256": bin_sha,
        "config_sha256": cfg_sha,
        "bag_sha256": bag_sha,
        "gt_sha256": gt_sha,
        "eval_script_sha256": eval_sha,
        "campaign": campaign_name,
        "summary_path": f"{out_dir.name}/summary.json",
    }
    return {
        "platform": platform,
        "bag_path": bag_path,
        "gt_path": gt_path,
        "transform_name": transform_name,
        "gap": gap,
        "sparse": sparse,
        "rate": rate,
        "backend": backend,
        "pgo_enable": pgo_enable,
        "collect_timing": collect_timing,
        "params": params,
        "params_text": params_text,
        "pcd_target": pcd_target,
        "out_dir": out_dir,
        "provenance": provenance,
    }


def run_single(seq_name, mode_name, run_idx, out_root, ref_kf_map, sequences, rate_override=None, spec=None):
    if spec is None:
        spec = prepare_run_spec(seq_name, mode_name, run_idx, out_root, sequences, rate_override=rate_override)
    bag_path = spec["bag_path"]
    gt_path = spec["gt_path"]
    transform_name = spec["transform_name"]
    gap = spec["gap"]
    sparse = spec["sparse"]
    rate = spec["rate"]
    backend = spec["backend"]
    pgo_enable = spec["pgo_enable"]
    collect_timing = spec["collect_timing"]
    params = spec["params"]
    params_text = spec["params_text"]
    pcd_target = spec["pcd_target"]
    out_dir = spec["out_dir"]
    platform = spec["platform"]
    if out_dir.exists():
        # Only replace an incomplete/failed dir matching this exact RunID.
        shutil.rmtree(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    if pcd_target and pcd_target.exists():
        pcd_target.unlink()

    lidar_topic = params["common"]["lid_topic"]
    imu_topic = params["common"]["imu_topic"]
    with rosbag.Bag(str(bag_path)) as bag:
        bag_start, bag_end = bag.get_start_time(), bag.get_end_time()
        bag_dur = round(bag_end - bag_start, 2)
        final_lidar = None
        for _, msg, _ in bag.read_messages(topics=[lidar_topic], start_time=genpy.Time.from_sec(bag_end - 2.0)):
            final_lidar = msg
        target_t = final_lidar.header.stamp.to_sec()

    (out_dir / "parameters.yaml").write_text(params_text)
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    env = dict(
        os.environ,
        ROS_MASTER_URI=f"http://127.0.0.1:{port}",
        ROS_IP="127.0.0.1",
        ROS_HOSTNAME="127.0.0.1",
        ROS_LOG_DIR=str(out_dir / "ros"),
    )

    core = recorder = mapper = player = None
    run_dir = None
    odom_bag = out_dir / "baseline_odom.bag"
    try:
        with (out_dir / "master.log").open("wb") as ml:
            core = subprocess.Popen(
                ["roscore", "-p", str(port)],
                env=env, stdin=subprocess.DEVNULL, stdout=ml, stderr=subprocess.STDOUT, start_new_session=True,
            )
        srv = ServerProxy(env["ROS_MASTER_URI"])
        wait_for(lambda: _try_pid(srv), 15, "roscore failed")
        subprocess.run(["rosparam", "load", str(out_dir / "parameters.yaml")], env=env, check=True, timeout=20)

        if not pgo_enable:
            with (out_dir / "recorder.log").open("wb") as rl:
                recorder = subprocess.Popen(
                    ["rosbag", "record", "-O", str(odom_bag), "/Odometry"],
                    env=env, stdin=subprocess.DEVNULL, stdout=rl, stderr=subprocess.STDOUT, start_new_session=True,
                )
            time.sleep(1.0)

        with (out_dir / "mapper.log").open("wb") as mpl:
            mapper = subprocess.Popen(
                ["stdbuf", "-oL", "-eL", str(MAPPER)],
                env=env, stdin=subprocess.DEVNULL, stdout=mpl, stderr=subprocess.STDOUT, start_new_session=True,
            )

        if pgo_enable:
            def find_started():
                if mapper.poll() is not None:
                    raise RuntimeError(f"mapper exited early: {mapper.returncode}")
                txt = re.sub(r"\x1b\[[0-9;]*m", "", (out_dir / "mapper.log").read_text(errors="replace"))
                m = re.search(r"event=run_created\s+directory=([^\s]+)", txt)
                return Path(m[1]) if m else None

            run_dir = wait_for(find_started, 20, "mapper did not start")
        else:
            time.sleep(1.5)

        with (out_dir / "player.log").open("wb") as pl:
            player = subprocess.Popen(
                ["rosbag", "play", "--quiet", "--clock", "--wait-for-subscribers", "-r", str(rate),
                 "--bags", str(bag_path), "--topics", lidar_topic, imu_topic],
                env=env, stdin=subprocess.DEVNULL, stdout=pl, stderr=subprocess.STDOUT, start_new_session=True,
            )
        deadline = time.monotonic() + max(180, 2.5 * bag_dur / rate + 90)
        peak_rss_mb = None
        mapper_cpu_s = None
        while player.poll() is None:
            if mapper.poll() is not None:
                raise RuntimeError(f"mapper crashed: {mapper.returncode}")
            if time.monotonic() > deadline:
                raise RuntimeError("playback timeout")
            rss_now, cpu_now = read_proc_metrics(mapper.pid)
            if rss_now is not None:
                peak_rss_mb = rss_now if peak_rss_mb is None else max(peak_rss_mb, rss_now)
            if cpu_now is not None:
                mapper_cpu_s = cpu_now
            time.sleep(0.5)

        if pgo_enable:
            last_seen = None
            idle_since = None
            drain_deadline = time.monotonic() + 25.0
            while time.monotonic() < drain_deadline:
                cur = last_frame(run_dir / "degeneracy_log.csv")
                if cur and cur[1] >= target_t - 0.65:
                    break
                if cur != last_seen:
                    last_seen = cur
                    idle_since = time.monotonic()
                elif last_seen is not None and (time.monotonic() - idle_since) >= 2.5:
                    break
                time.sleep(0.25)
        else:
            time.sleep(3.0)

        rss_now, cpu_now = read_proc_metrics(mapper.pid)
        if rss_now is not None:
            peak_rss_mb = rss_now if peak_rss_mb is None else max(peak_rss_mb, rss_now)
        if cpu_now is not None:
            mapper_cpu_s = cpu_now

        subprocess.run(
            ["rosnode", "kill", "/laserMapping"], env=env, check=True,
            timeout=30, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
        )
        mapper.wait(timeout=180)
        fe_timing = parse_frontend_time_log(TIME_LOG_SRC) if collect_timing else {}
        if recorder is not None:
            stop_proc(recorder)
            recorder = None
            wait_for(lambda: odom_bag.is_file() and not odom_bag.with_suffix(".bag.active").exists(), 15, "baseline_odom.bag not flushed")

        health = analyze_mapper_log(out_dir / "mapper.log")
        traj_dir = out_dir / "trajectories"
        traj_dir.mkdir(parents=True, exist_ok=True)

        if pgo_enable:
            batch, kf_count = export_run(run_dir, traj_dir)
            marker = read_csv(run_dir / "pgo_final.csv")[0]
            if (run_dir / "gravity.csv").is_file():
                shutil.copy2(run_dir / "gravity.csv", out_dir / "gravity.csv")
            if (run_dir / "pgo_final.csv").is_file():
                shutil.copy2(run_dir / "pgo_final.csv", out_dir / "pgo_final.csv")
            if (run_dir / "pgo_final_pos_cov.csv").is_file():
                shutil.copy2(run_dir / "pgo_final_pos_cov.csv", out_dir / "pgo_final_pos_cov.csv")
            if (run_dir / "pgo_final_pose_cov6.csv").is_file():
                shutil.copy2(run_dir / "pgo_final_pose_cov6.csv", out_dir / "pgo_final_pose_cov6.csv")
            if (run_dir / "keyframes.csv").is_file():
                shutil.copy2(run_dir / "keyframes.csv", out_dir / "keyframes.csv")
            if (run_dir / "loop_candidates.csv").is_file():
                shutil.copy2(run_dir / "loop_candidates.csv", out_dir / "loop_candidates.csv")
            if (run_dir / "online_published_poses.csv").is_file():
                shutil.copy2(run_dir / "online_published_poses.csv", out_dir / "online_published_poses.csv")
            if (run_dir / "integrity_log.csv").is_file():
                shutil.copy2(run_dir / "integrity_log.csv", out_dir / "integrity_log.csv")
            if (run_dir / "integrity_summary.csv").is_file():
                shutil.copy2(run_dir / "integrity_summary.csv", out_dir / "integrity_summary.csv")
            pgo_timing = {}
            if (run_dir / "pgo_timing_summary.csv").is_file():
                shutil.copy2(run_dir / "pgo_timing_summary.csv", out_dir / "pgo_timing_summary.csv")
                trows = read_csv(run_dir / "pgo_timing_summary.csv")
                if trows:
                    tr = trows[0]
                    def _opt_float(k):
                        if k not in tr or tr[k] in ("", "nan", "-nan", "NaN"):
                            return None
                        v = float(tr[k])
                        return round(v, 4) if math.isfinite(v) else None
                    pgo_timing = {
                        "pgo_kf_p50_ms": round(float(tr["kf_total_p50_ms"]), 3),
                        "pgo_kf_p90_ms": round(float(tr["kf_total_p90_ms"]), 3),
                        "pgo_kf_p99_ms": round(float(tr["kf_total_p99_ms"]), 3),
                        "pgo_struct_p50_ms": round(float(tr["structural_p50_ms"]), 3),
                        "pgo_struct_p90_ms": round(float(tr["structural_p90_ms"]), 3),
                        "pgo_isam_p50_ms": round(float(tr["isam_p50_ms"]), 3),
                        "pgo_isam_p90_ms": round(float(tr["isam_p90_ms"]), 3),
                        "loop_jobs": int(tr["loop_jobs"]),
                        "loop_p50_ms": round(float(tr["loop_p50_ms"]), 3),
                        "loop_p90_ms": round(float(tr["loop_p90_ms"]), 3),
                        "final_factors": int(tr["final_factors"]),
                        "stop_cov_export_ms": round(float(tr["stop_cov_export_ms"]), 2),
                        "stop_total_ms": round(float(tr["stop_total_ms"]), 2),
                        "gicp_calls": int(tr["gicp_calls"]) if "gicp_calls" in tr else None,
                        "dropped_loop_jobs": int(tr["dropped_loop_jobs"]) if "dropped_loop_jobs" in tr else None,
                        "non_odom_interventions": int(tr["non_odom_interventions"]) if "non_odom_interventions" in tr else None,
                        "loop_rejected_low_mu": int(tr["loop_rejected_low_mu"]) if "loop_rejected_low_mu" in tr else None,
                        "loop_rejected_consistency": int(tr["loop_rejected_consistency"]) if "loop_rejected_consistency" in tr else None,
                        "loop_rejected_degenerate": int(tr["loop_rejected_degenerate"]) if "loop_rejected_degenerate" in tr else None,
                        "pre_nis_count": int(tr["pre_nis_count"]) if "pre_nis_count" in tr else None,
                        "pre_nis_norm_mean": _opt_float("pre_nis_norm_mean"),
                        "pre_nis_norm_p90": _opt_float("pre_nis_norm_p90"),
                        "pre_nis_in99_ratio": _opt_float("pre_nis_in99_ratio"),
                        "loop_nis_count": int(tr["loop_nis_count"]) if "loop_nis_count" in tr else None,
                        "loop_nis_mean": _opt_float("loop_nis_mean"),
                        "loop_nis_in99_ratio": _opt_float("loop_nis_in99_ratio"),
                        "grav_nis_count": int(tr["grav_nis_count"]) if "grav_nis_count" in tr else None,
                        "grav_nis_mean": _opt_float("grav_nis_mean"),
                        "grav_nis_in99_ratio": _opt_float("grav_nis_in99_ratio"),
                        "loop_nis_all_count": int(tr["loop_nis_all_count"]) if "loop_nis_all_count" in tr else None,
                        "loop_nis_all_mean": _opt_float("loop_nis_all_mean"),
                        "loop_nis_all_in99_ratio": _opt_float("loop_nis_all_in99_ratio"),
                        "loop_nis_rej_count": int(tr["loop_nis_rej_count"]) if "loop_nis_rej_count" in tr else None,
                        "loop_nis_rej_mean": _opt_float("loop_nis_rej_mean"),
                        "loop_rejected_risk": int(tr["loop_rejected_risk"]) if "loop_rejected_risk" in tr else None,
                        "loop_rolled_back": int(tr["loop_rolled_back"]) if "loop_rolled_back" in tr else None,
                        "plane_rejected_risk": int(tr["plane_rejected_risk"]) if "plane_rejected_risk" in tr else None,
                        "fidelity_mode": int(tr["fidelity_mode"]) if "fidelity_mode" in tr else None,
                        "fidelity_enter_count": int(tr["fidelity_enter_count"]) if "fidelity_enter_count" in tr else None,
                        "fidelity_exit_count": int(tr["fidelity_exit_count"]) if "fidelity_exit_count" in tr else None,
                    }
            grav_stats = analyze_gravity_csv(out_dir / "gravity.csv")
            pln_stats = analyze_plane_residuals(run_dir / "factor_residuals.csv")
            back_tum = read_tum(traj_dir / "pgo_final_lidar.tum")
            first_stamp, last_stamp = float(back_tum[0, 0]), float(back_tum[-1, 0])
            verified_loops = int(marker["verified_loops"])
            inv_checks = int(marker.get("grav_inv_checks", 0))
            inv_inflated = int(marker.get("grav_inv_inflated", 0))
            plane_bridges = int(marker.get("plane_bridges", 0))
            bridge_final_norm_res = float(marker.get("plane_bridge_median_norm_res", 0.0))
            bridge_dcs_downweight_ratio = float(marker.get("plane_bridge_dcs_downweighted_ratio", 0.0))
            if mode_name in ("ikd_noloop_nostruct", "ikd_loop") and health["event_failed_count"] == 0:
                key = (seq_name, backend)
                if key not in ref_kf_map:
                    ref_kf_map[key] = FIXED_NOMINAL_KFS.get(seq_name, kf_count)
        else:
            tum_path = traj_dir / "baseline_imu.tum"
            kf_count, first_stamp, last_stamp = export_baseline_odom_tum(odom_bag, tum_path)
            if odom_bag.exists():
                odom_bag.unlink()
            grav_stats, pln_stats, marker, pgo_timing = {}, {}, {}, {}
            verified_loops = 0
            inv_checks = inv_inflated = plane_bridges = 0
            bridge_final_norm_res = bridge_dcs_downweight_ratio = 0.0

        dur_cov = round((last_stamp - first_stamp) / max(1e-3, bag_dur), 4)
        fixed_ref = FIXED_NOMINAL_KFS.get(seq_name)
        ref_kf = (fixed_ref if fixed_ref is not None else ref_kf_map.get((seq_name, backend))) if pgo_enable else kf_count
        kf_cov = round(kf_count / ref_kf, 4) if ref_kf else None

        res = {
            "sequence": seq_name,
            "backend": backend,
            "mode": mode_name,
            "run": run_idx,
            "status": "ok",
            "keyframes": kf_count,
            "ref_keyframes": ref_kf,
            "kf_coverage_ratio": kf_cov,
            "bag_dur_s": bag_dur,
            "traj_dur_s": round(last_stamp - first_stamp, 2),
            "duration_coverage_ratio": dur_cov,
            "verified_loops": verified_loops,
            "grav_inv_checks": inv_checks,
            "grav_inv_inflated": inv_inflated,
            "plane_bridges": plane_bridges,
            "bridge_final_norm_res": round(bridge_final_norm_res, 3),
            "bridge_dcs_downweighted_ratio": round(bridge_dcs_downweight_ratio, 3),
            "p_landmarks": int(marker["p_landmarks"]) if "p_landmarks" in marker else None,
            "reg_attempted": int(marker["reg_attempted"]) if "reg_attempted" in marker else None,
            "reg_accepted": int(marker["reg_accepted"]) if "reg_accepted" in marker else None,
            "reg_rejected_chi2": int(marker["reg_rejected_chi2"]) if "reg_rejected_chi2" in marker else None,
            "reg_rejected_low_rank": int(marker["reg_rejected_low_rank"]) if "reg_rejected_low_rank" in marker else None,
            "reg_rejected_low_gain": int(marker["reg_rejected_low_gain"]) if "reg_rejected_low_gain" in marker else None,
            "reg_rejected_consistency": int(marker["reg_rejected_consistency"]) if "reg_rejected_consistency" in marker else None,
            "reg_rank_mean": round(float(marker["reg_rank_mean"]), 2) if "reg_rank_mean" in marker else None,
            "reg_gain_min_mean": round(float(marker["reg_gain_min_mean"]), 4) if "reg_gain_min_mean" in marker else None,
            "reg_gain_weak_mean": round(float(marker["reg_gain_weak_mean"]), 4) if "reg_gain_weak_mean" in marker else None,
            "marg_info_loss_mean": round(float(marker["marg_info_loss_mean"]), 4) if "marg_info_loss_mean" in marker else None,
            "max_active_tracks": int(marker["max_active_tracks"]) if "max_active_tracks" in marker else None,
            "odom_nis_count": int(marker["odom_nis_count"]) if "odom_nis_count" in marker else None,
            "odom_nis_mean": round(float(marker["odom_nis_mean"]), 4) if "odom_nis_mean" in marker else None,
            "odom_post_res_mean": round(float(marker["odom_nis_mean"]), 4) if "odom_nis_mean" in marker else None,
            "odom_nis_p90": round(float(marker["odom_nis_p90"]), 4) if "odom_nis_p90" in marker else None,
            "odom_nis_in99_ratio": round(float(marker["odom_nis_in99_ratio"]), 4) if "odom_nis_in99_ratio" in marker else None,
            "deterministic_loop_mode": bool(int(marker["deterministic_loop_mode"])) if "deterministic_loop_mode" in marker else None,
            "ikdtree_sync_rebuild_en": bool(int(marker["ikdtree_sync_rebuild_en"])) if "ikdtree_sync_rebuild_en" in marker else None,
            "valid_lidar_update_cov_ratio": round(float(marker["valid_lidar_update_cov_ratio"]), 4) if "valid_lidar_update_cov_ratio" in marker else None,
            "replay_rate": rate,
            "peak_rss_mb": peak_rss_mb,
            "mapper_cpu_s": mapper_cpu_s,
            **fe_timing,
            **pgo_timing,
            **health,
            **grav_stats,
            **pln_stats,
        }

        if pcd_target and pcd_target.is_file():
            xyz = load_pcd_xyz(pcd_target)
            mme_res = evaluate_mme(xyz)
            res.update({"mme_mean": mme_res["mme_mean"], "thickness_median_m": mme_res["thickness_median_m"]})
            if seq_name == "hallway":
                res.update(hallway_bend_metrics(xyz))

        if gt_path is not None:
            truth, _ = read_truth(gt_path)
            if pgo_enable:
                front = read_tum(traj_dir / "fastlio_frontend_lidar.tum")
                back = read_tum(traj_dir / "pgo_final_lidar.tum")
                online_path = traj_dir / "pgo_online_lidar.tum"
                online_tum = read_tum(online_path) if online_path.is_file() else None
                raw_link = out_dir / "raw_logs"
                raw_link.symlink_to(run_dir)
                try:
                    front_imu, back_imu = imu_trajectory(out_dir, front, back)
                    online_imu = None
                    if online_tum is not None:
                        _, online_imu = imu_trajectory(out_dir, front, online_tum)
                finally:
                    raw_link.unlink(missing_ok=True)
                if transform_name != "none":
                    front_imu = convert_platform_trajectory(front_imu, transform_name)
                    back_imu = convert_platform_trajectory(back_imu, transform_name)
                    if online_imu is not None:
                        online_imu = convert_platform_trajectory(online_imu, transform_name)
                metrics, pair_data = evaluate_pair(front_imu, back_imu, truth, gap, sparse)
                online_rmse = None
                if online_imu is not None:
                    on_metrics, _ = evaluate_pair(front_imu, online_imu, truth, gap, sparse)
                    online_rmse = round(on_metrics["back_independent_rmse_m"], 4)
                online_pub_rmse = None
                online_pub_path = traj_dir / "pgo_online_published_lidar.tum"
                if online_pub_path.is_file() and (out_dir / "keyframes.csv").is_file():
                    pub_imu = lidar_tum_to_imu_with_kf_extrinsic(
                        out_dir / "keyframes.csv", read_tum(online_pub_path))
                    if pub_imu is not None and len(pub_imu) >= 2:
                        if transform_name != "none":
                            pub_imu = convert_platform_trajectory(pub_imu, transform_name)
                        pub_v, _ = evaluate_track_on_reference_timestamps(
                            pub_imu, front_imu[:, 0], truth, gap, sparse)
                        if pub_v is not None:
                            online_pub_rmse = round(float(pub_v), 4)
                t_matched, front_xyz, back_xyz, truth_xyz, _ = associate(front_imu, back_imu, truth, gap, sparse)
                r_fe, _ = align_se3(front_xyz, truth_xyz)
                r_be, t_be = align_se3(back_xyz, truth_xyz)
                cos_ang = np.clip(0.5 * (np.trace(r_fe.T @ r_be) - 1.0), -1.0, 1.0)
                res.update({
                    "matched": f"{metrics['matched']}/{metrics['eligible']}",
                    "front_rmse_m": round(metrics["front"]["rmse"], 4),
                    "online_indep_rmse_m": online_rmse,
                    "online_published_indep_rmse_m": online_pub_rmse,
                    "back_indep_rmse_m": round(metrics["back_independent_rmse_m"], 4),
                    "map_tilt_deg": round(float(math.degrees(math.acos(cos_ang))), 2),
                })
                pos_cov_csv = out_dir / "pgo_final_pos_cov.csv"
                if pos_cov_csv.is_file():
                    cov_t_list, cov_mat_list = [], []
                    for row in read_csv(pos_cov_csv):
                        cmat = np.array([
                            [float(row["c_xx"]), float(row["c_xy"]), float(row["c_xz"])],
                            [float(row["c_xy"]), float(row["c_yy"]), float(row["c_yz"])],
                            [float(row["c_xz"]), float(row["c_yz"]), float(row["c_zz"])],
                        ], dtype=float)
                        if np.isfinite(cmat).all():
                            cov_t_list.append(float(row["t"]))
                            cov_mat_list.append(0.5 * (cmat + cmat.T))
                    if len(cov_t_list) >= 2:
                        cov_t = np.asarray(cov_t_list, dtype=float)
                        cov_mats = np.asarray(cov_mat_list, dtype=float)
                        order = np.argsort(cov_t, kind="stable")
                        cov_t = cov_t[order]
                        cov_mats = cov_mats[order]
                        aligned_back = back_xyz @ r_be + t_be
                        err_xyz = aligned_back - truth_xyz
                        err_unaligned = (back_xyz + (truth_xyz[0] - back_xyz[0])) - truth_xyz
                        r_mt = r_be.T
                        cov_max_dt = max(gap, 2.5)
                        nees_vals = []
                        nees_unaligned_vals = []
                        for idx_m, (tm, ev, ev_u) in enumerate(zip(t_matched, err_xyz, err_unaligned)):
                            pos = int(np.searchsorted(cov_t, tm, side="right"))
                            cmat = None
                            if pos > 0 and abs(cov_t[pos - 1] - tm) <= 1e-6:
                                cmat = cov_mats[pos - 1]
                            elif pos < len(cov_t) and abs(cov_t[pos] - tm) <= 1e-6:
                                cmat = cov_mats[pos]
                            elif 0 < pos < len(cov_t):
                                dt_c = cov_t[pos] - cov_t[pos - 1]
                                if 0.0 < dt_c <= cov_max_dt:
                                    alpha = (tm - cov_t[pos - 1]) / dt_c
                                    cmat = (1.0 - alpha) * cov_mats[pos - 1] + alpha * cov_mats[pos]
                            if cmat is None:
                                continue
                            c_truth = 0.5 * ((r_mt @ cmat @ r_mt.T) + (r_mt @ cmat @ r_mt.T).T)
                            if float(np.trace(c_truth)) < 1e-6:
                                continue
                            eigs = np.linalg.eigvalsh(c_truth)
                            if float(eigs[0]) < 1e-7:
                                continue
                            val = float(ev @ np.linalg.solve(c_truth, ev))
                            if np.isfinite(val) and val >= 0.0:
                                nees_vals.append(val)
                            if idx_m > 0:
                                eigs_u = np.linalg.eigvalsh(cmat)
                                if float(np.trace(cmat)) >= 1e-6 and float(eigs_u[0]) >= 1e-7:
                                    val_u = float(ev_u @ np.linalg.solve(cmat, ev_u))
                                    if np.isfinite(val_u) and val_u >= 0.0:
                                        nees_unaligned_vals.append(val_u)
                        n_elig = len(t_matched)
                        res["gt_trans_nees_eligible"] = n_elig
                        res["gt_trans_nees_filtered_ratio"] = round(
                            1.0 - len(nees_vals) / max(1, n_elig), 4)
                        if nees_vals:
                            narr = np.asarray(nees_vals, dtype=float)
                            res.update({
                                "gt_trans_nees_count": len(nees_vals),
                                "gt_trans_nees_mean": round(float(np.mean(narr)), 4),
                                "gt_trans_nees_p50": round(float(np.percentile(narr, 50)), 4),
                                "gt_trans_nees_in99_ratio": round(float(np.mean(narr <= 11.344867)), 4),
                            })
                        if nees_unaligned_vals:
                            nu = np.asarray(nees_unaligned_vals, dtype=float)
                            res.update({
                                "gt_trans_nees_unaligned_count": len(nees_unaligned_vals),
                                "gt_trans_nees_unaligned_mean": round(float(np.mean(nu)), 4),
                                "gt_trans_nees_unaligned_p50": round(float(np.percentile(nu, 50)), 4),
                                "gt_trans_nees_unaligned_in99_ratio": round(float(np.mean(nu <= 11.344867)), 4),
                            })
                pose_cov6_csv = out_dir / "pgo_final_pose_cov6.csv"
                kf_csv = out_dir / "keyframes.csv"
                if pose_cov6_csv.is_file() and kf_csv.is_file():
                    kf_ext = {}
                    for kr in read_csv(kf_csv):
                        vals = [float(kr["imu_T_lidar_" + f]) for f in ("x", "y", "z", "qx", "qy", "qz", "qw")]
                        if np.isfinite(vals).all():
                            r_il = quaternion_rotation(*vals[3:])
                            t_il = np.array(vals[:3], dtype=float)
                            T_il = np.eye(4)
                            T_il[:3, :3] = r_il
                            T_il[:3, 3] = t_il
                            kf_ext[int(kr["id"])] = np.linalg.inv(T_il)
                    T_ie = np.eye(4)
                    if transform_name != "none":
                        tr_t, tr_q = GEODE_DEVICE_TO_EVAL[transform_name]
                        T_de = np.eye(4)
                        T_de[:3, :3] = quaternion_rotation(*tr_q)
                        T_de[:3, 3] = tr_t
                        T_ie = np.linalg.inv(T_de)

                    def _skew(v):
                        return np.array([
                            [0.0, -v[2], v[1]],
                            [v[2], 0.0, -v[0]],
                            [-v[1], v[0], 0.0],
                        ], dtype=float)

                    c6_t, c6_pe, c6_vt0 = [], [], []
                    for row in read_csv(pose_cov6_csv):
                        kid = int(row["id"])
                        if kid not in kf_ext:
                            continue
                        T_le = kf_ext[kid] @ T_ie
                        l_lidar = T_le[:3, 3]
                        q_ml = [float(row["qx"]), float(row["qy"]), float(row["qz"]), float(row["qw"])]
                        R_wl = quaternion_rotation(*q_ml)
                        P6 = np.zeros((6, 6), dtype=float)
                        idx_p = 0
                        for r_i in range(6):
                            for c_i in range(r_i, 6):
                                val = float(row[f"p{r_i}{c_i}"])
                                P6[r_i, c_i] = val
                                P6[c_i, r_i] = val
                                idx_p += 1
                        if not np.isfinite(P6).all():
                            continue
                        J_E = np.hstack([-R_wl @ _skew(l_lidar), R_wl])
                        P_E = J_E @ (0.5 * (P6 + P6.T)) @ J_E.T
                        P_E = 0.5 * (P_E + P_E.T)
                        vt_s = [row.get("vt0_wx", "nan"), row.get("vt0_wy", "nan"), row.get("vt0_wz", "nan")]
                        try:
                            vt0 = np.array([float(x) for x in vt_s], dtype=float)
                            if not np.isfinite(vt0).all() or np.linalg.norm(vt0) < 1e-6:
                                vt0 = None
                            else:
                                vt0 = vt0 / np.linalg.norm(vt0)
                        except ValueError:
                            vt0 = None
                        c6_t.append(float(row["t"]))
                        c6_pe.append(P_E)
                        c6_vt0.append(vt0)

                    if len(c6_t) >= 2:
                        c6_t_arr = np.asarray(c6_t, dtype=float)
                        ord6 = np.argsort(c6_t_arr, kind="stable")
                        c6_t_arr = c6_t_arr[ord6]
                        c6_pe = [c6_pe[i] for i in ord6]
                        c6_vt0 = [c6_vt0[i] for i in ord6]
                        aligned_back = back_xyz @ r_be + t_be
                        err_xyz = aligned_back - truth_xyz
                        r_mt = r_be.T
                        cov_max_dt = max(gap, 2.5)
                        lev_vals, wk_vals = [], []
                        lev_nll_vals, wk_nll_vals = [], []
                        for tm, ev in zip(t_matched, err_xyz):
                            pos = int(np.searchsorted(c6_t_arr, tm, side="right"))
                            pmat = None
                            vt0_w = None
                            if pos > 0 and abs(c6_t_arr[pos - 1] - tm) <= 1e-6:
                                pmat = c6_pe[pos - 1]
                                vt0_w = c6_vt0[pos - 1]
                            elif pos < len(c6_t_arr) and abs(c6_t_arr[pos] - tm) <= 1e-6:
                                pmat = c6_pe[pos]
                                vt0_w = c6_vt0[pos]
                            elif 0 < pos < len(c6_t_arr):
                                dt_c = c6_t_arr[pos] - c6_t_arr[pos - 1]
                                if 0.0 < dt_c <= cov_max_dt:
                                    alpha = (tm - c6_t_arr[pos - 1]) / dt_c
                                    pmat = (1.0 - alpha) * c6_pe[pos - 1] + alpha * c6_pe[pos]
                                    vt0_w = c6_vt0[pos - 1] if alpha < 0.5 else c6_vt0[pos]
                            if pmat is None:
                                continue
                            c_truth = 0.5 * ((r_mt @ pmat @ r_mt.T) + (r_mt @ pmat @ r_mt.T).T)
                            eigs = np.linalg.eigvalsh(c_truth)
                            if float(np.trace(c_truth)) >= 1e-6 and float(eigs[0]) >= 1e-7:
                                lv = float(ev @ np.linalg.solve(c_truth, ev))
                                sign_d, logdet = np.linalg.slogdet(2.0 * math.pi * c_truth)
                                if np.isfinite(lv) and lv >= 0.0:
                                    lev_vals.append(lv)
                                    if sign_d > 0 and np.isfinite(logdet):
                                        lev_nll_vals.append(0.5 * (logdet + lv))
                            if vt0_w is not None and float(np.trace(c_truth)) >= 1e-6 and float(eigs[0]) >= 1e-7:
                                u_t = r_mt @ vt0_w
                                u_t = u_t / np.linalg.norm(u_t)
                                var_w = float(u_t @ c_truth @ u_t)
                                if np.isfinite(var_w) and var_w > 1e-9:
                                    ew = float(u_t @ ev)
                                    wv = (ew * ew) / var_w
                                    wk_vals.append(wv)
                                    wk_nll_vals.append(0.5 * (math.log(2.0 * math.pi * var_w) + wv))
                        if lev_vals:
                            la = np.asarray(lev_vals, dtype=float)
                            res.update({
                                "gt_leverarm_nees_count": len(lev_vals),
                                "gt_leverarm_nees_mean": round(float(np.mean(la)), 4),
                                "gt_leverarm_nees_p50": round(float(np.percentile(la, 50)), 4),
                                "gt_leverarm_nees_in99_ratio": round(float(np.mean(la <= 11.344867)), 4),
                                "gt_leverarm_nees_in95_two_sided": round(float(np.mean((la >= 0.2158) & (la <= 9.3484))), 4),
                                "gt_leverarm_nees_in99_two_sided": round(float(np.mean((la >= 0.0717) & (la <= 12.8382))), 4),
                                "gt_leverarm_nll_mean": round(float(np.mean(lev_nll_vals)), 4) if lev_nll_vals else None,
                            })
                        if wk_vals:
                            wa = np.asarray(wk_vals, dtype=float)
                            res.update({
                                "gt_weak_axis_nees_count": len(wk_vals),
                                "gt_weak_axis_nees_mean": round(float(np.mean(wa)), 4),
                                "gt_weak_axis_nees_p50": round(float(np.percentile(wa, 50)), 4),
                                "gt_weak_axis_nees_in99_ratio": round(float(np.mean(wa <= 6.634897)), 4),
                                "gt_weak_axis_nees_in95_two_sided": round(float(np.mean((wa >= 0.000982) & (wa <= 5.0239))), 4),
                                "gt_weak_axis_nll_mean": round(float(np.mean(wk_nll_vals)), 4) if wk_nll_vals else None,
                            })
            else:
                imu_track = read_tum(traj_dir / "baseline_imu.tum")
                if transform_name != "none":
                    imu_track = convert_platform_trajectory(imu_track, transform_name)
                valid_m, est_xyz = interpolate_truth(imu_track, truth[:, 0], gap) if sparse else (None, None)
                if sparse:
                    truth_xyz = truth[valid_m, 1:4]
                    est_xyz = est_xyz[valid_m]
                    eligible = len(truth)
                else:
                    valid_m, truth_xyz = interpolate_truth(truth, imu_track[:, 0], gap)
                    est_xyz = imu_track[valid_m, 1:4]
                    truth_xyz = truth_xyz[valid_m]
                    eligible = len(imu_track)
                rmse = independent_se3_rmse(est_xyz, truth_xyz)
                res.update({
                    "matched": f"{int(np.count_nonzero(valid_m))}/{eligible}",
                    "front_rmse_m": round(float(rmse), 4),
                    "back_indep_rmse_m": round(float(rmse), 4),
                    "map_tilt_deg": 0.0,
                })

        # N02: GT-free kinematic & empty-cloud starvation hard gate (runs for ALL sequences, GT or no-GT).
        eval_tum_for_kin = (traj_dir / "pgo_final_lidar.tum") if pgo_enable else (traj_dir / "baseline_imu.tum")
        kf_csv_for_kin = (out_dir / "keyframes.csv") if pgo_enable else None
        kin_stats = compute_kinematic_and_empty_stats(eval_tum_for_kin, kf_csv_for_kin)
        res.update(kin_stats)

        # N03/N18: Localization integrity & directional protection level metrics.
        truth_for_integ = None
        if gt_path is not None:
            try:
                truth_for_integ, _ = read_truth(gt_path)
            except Exception:
                truth_for_integ = None
        integ_csv = out_dir / "integrity_log.csv"
        if integ_csv.is_file():
            integ_stats = compute_integrity_metrics(integ_csv, truth_for_integ, gap=gap, sparse=sparse)
            res.update(integ_stats)
        else:
            integ_stats = {"integrity_declared_unavailable": False}

        # v0.7.5: RPE (1s / 10m) & weak-axis RMSE.
        if truth_for_integ is not None and pgo_enable:
            raw_link2 = out_dir / "raw_logs"
            created_link2 = False
            try:
                front_t = read_tum(traj_dir / "fastlio_frontend_lidar.tum")
                back_t = read_tum(traj_dir / "pgo_final_lidar.tum")
                if not raw_link2.exists() and (out_dir / "keyframes.csv").is_file():
                    raw_link2.symlink_to(out_dir)
                    created_link2 = True
                _, back_imu_rpe = imu_trajectory(out_dir, front_t, back_t)
                if transform_name != "none":
                    back_imu_rpe = convert_platform_trajectory(back_imu_rpe, transform_name)
                res.update(compute_rpe_and_weak_axis(
                    back_imu_rpe, truth_for_integ, gap=gap, sparse=sparse,
                    pose_cov6_csv=out_dir / "pgo_final_pose_cov6.csv"))
            except Exception as exc:
                print(f"[WARN] RPE/weak-axis computation failed for {seq_name}/{mode_name}: {exc}")
            finally:
                if created_link2 and raw_link2.is_symlink():
                    raw_link2.unlink()

        reasons = []
        program_failed = bool(
            res["event_failed_count"] != 0
            or res["indeterminant_count"] != 0
            or res["reset_count"] != 0
        )
        integrity_failed = bool(
            res["duration_coverage_ratio"] < 0.98
            or kin_stats["kinematic_diverged"]
            or integ_stats.get("integrity_declared_unavailable", False)
        )
        if res["event_failed_count"] != 0:
            reasons.append(f"event_failed={res['event_failed_count']}")
        if res["indeterminant_count"] != 0:
            reasons.append(f"indeterminant={res['indeterminant_count']}")
        if res["reset_count"] != 0:
            reasons.append(f"reset={res['reset_count']}")
        if res["duration_coverage_ratio"] < 0.98:
            reasons.append(f"dur_cov={res['duration_coverage_ratio']}")
        for dr_item in kin_stats["kinematic_diverge_reasons"]:
            reasons.append(f"kin:{dr_item}")
        if integ_stats.get("integrity_declared_unavailable", False):
            reasons.append(
                f"integrity_unavailable(u={integ_stats.get('unavailable_ratio')},t={integ_stats.get('trusted_availability_ratio')})"
            )
        rmse_val = res.get("back_indep_rmse_m")
        accuracy_failed = bool(rmse_val is not None and rmse_val > 10.0)
        res["program_failed"] = program_failed
        res["integrity_failed"] = integrity_failed
        res["accuracy_failed"] = accuracy_failed
        res["valid"] = (not program_failed) and (not integrity_failed)
        res["invalid_reasons"] = reasons
        res["tim_failed"] = bool(program_failed or integrity_failed or accuracy_failed)
    except Exception as exc:
        res = {
            "sequence": seq_name,
            "backend": backend,
            "mode": mode_name,
            "run": run_idx,
            "status": f"failed: {exc}",
            "program_failed": True,
            "integrity_failed": False,
            "accuracy_failed": False,
            "valid": False,
            "tim_failed": True,
            "invalid_reasons": [str(exc)],
        }
    finally:
        for p in (player, recorder, mapper, core):
            stop_proc(p)
        if TIME_LOG_SRC.exists():
            TIME_LOG_SRC.unlink()
        if pcd_target and pcd_target.exists():
            pcd_target.unlink()
        if isinstance(run_dir, Path) and run_dir.exists():
            shutil.rmtree(run_dir, ignore_errors=True)
        elif mode_name.startswith("p0_") and (out_dir / "mapper.log").is_file():
            try:
                mtxt = re.sub(r"\x1b\[[0-9;]*m", "", (out_dir / "mapper.log").read_text(errors="replace"))
                mm = re.search(r"event=run_created\s+directory=([^\s]+)", mtxt)
                if mm:
                    diag_dir = Path(mm[1])
                    dcsv = diag_dir / "degeneracy_log.csv"
                    if dcsv.is_file():
                        with dcsv.open("rb") as fi, gzip.open(out_dir / "degeneracy_log.csv.gz", "wb") as fo:
                            shutil.copyfileobj(fi, fo)
                    if diag_dir.exists():
                        shutil.rmtree(diag_dir, ignore_errors=True)
            except OSError:
                pass
        shutil.rmtree(out_dir / "ros", ignore_errors=True)
    # Attach pre-computed P2.1/P2.2-R RunID provenance block
    res["provenance"] = dict(spec["provenance"])
    (out_dir / "summary.json").write_text(json.dumps(res, indent=2) + "\n")
    return res


def build_jobs(part):
    jobs = []
    if part in ("e1_core", "e1_ctrl", "e1"):
        seqs = []
        if part in ("e1_core", "e1"):
            seqs.extend(E1_CORE_SEQS)
        if part in ("e1_ctrl", "e1"):
            seqs.extend(E1_CTRL_SEQS)
        for seq in seqs:
            jobs.append((seq, "ikd_noloop_nostruct", 1))
            jobs.append((seq, "baseline", 1))
            jobs.append((seq, "ikd_noloop", 1))
            for r in (1, 2):
                jobs.append((seq, "ikd_loop", r))
            for r in (1, 2):
                jobs.append((seq, "ikd_full", r))
            if seq == "hallway":
                jobs.append((seq, "vox_full", 1))
    elif part == "e2":
        for seq in E2_SEQS:
            for m in ("e2_arb_off", "e2_inv_off", "e2_dcs_0", "e2_dcs_3"):
                jobs.append((seq, m, 1))
    elif part in ("p3_core", "p3_ctrl", "p3"):
        seqs = []
        if part in ("p3_core", "p3"):
            seqs.extend(E1_CORE_SEQS)
        if part in ("p3_ctrl", "p3"):
            seqs.extend(E1_CTRL_SEQS)
        for seq in seqs:
            jobs.append((seq, "ikd_noloop_nostruct", 1))
            jobs.append((seq, "ikd_loop", 1))
            jobs.append((seq, "ikd_noloop", 1))
            jobs.append((seq, "p3_bridge_off", 1))
            for r in (1, 2):
                jobs.append((seq, "ikd_full", r))
    elif part == "diag_e4":
        for seq in ("Tunneling_tunnel1_gamma", "Tunneling_tunnel4_gamma", "Tunneling_tunnel5_gamma",
                    "exp07_long_corridor", "hallway"):
            for m in ("ikd_noloop", "e4_noloop_centroid_off", "p3_bridge_off", "e4_centroid_off"):
                jobs.append((seq, m, 1))
    elif part == "diag_v060":
        for seq in ("Tunneling_tunnel1_gamma", "Tunneling_tunnel4_gamma", "Tunneling_tunnel5_gamma",
                    "exp07_long_corridor", "hallway", "Shield_tunnel1_gamma"):
            modes = ["ikd_noloop", "ikd_loop", "p3_bridge_off", "e2_bidir_off", "ikd_full"]
            if seq == "Shield_tunnel1_gamma":
                modes = ["ikd_loop", "p3_bridge_off", "e2_bidir_off", "ikd_full"]
            for m in modes:
                jobs.append((seq, m, 1))
    elif part == "v054_e1_core":
        for seq in E1_CORE_SEQS:
            jobs.append((seq, "baseline", 1))
            jobs.append((seq, "ikd_noloop_nostruct", 1))
            jobs.append((seq, "ikd_noloop", 1))
            for m in ("ikd_loop", "p3_bridge_off", "ikd_full"):
                for r in (1, 2, 3):
                    jobs.append((seq, m, r))
    elif part == "v054_e1_ctrl":
        for seq in E1_CTRL_SEQS:
            jobs.append((seq, "baseline", 1))
            jobs.append((seq, "ikd_noloop_nostruct", 1))
            jobs.append((seq, "ikd_noloop", 1))
            for r in (1, 2, 3):
                jobs.append((seq, "ikd_loop", r))
            for r in (1, 2):
                jobs.append((seq, "p3_bridge_off", r))
            for r in (1, 2, 3):
                jobs.append((seq, "ikd_full", r))
    elif part == "v054_e2":
        for seq in ("Tunneling_tunnel1_gamma", "Tunneling_tunnel4_gamma", "Tunneling_tunnel5_gamma",
                    "exp07_long_corridor", "hallway"):
            for m in ("e2_arb_off", "e2_bidir_off", "e2_inv_off", "e2_dcs_0", "e2_dcs_3",
                      "e2_span_off", "e2_huber_fixed", "e2_cliff_15"):
                jobs.append((seq, m, 1))
    elif part == "v054_e3":
        for seq in ("Tunneling_tunnel1_gamma", "Tunneling_tunnel4_gamma", "Tunneling_tunnel5_gamma",
                    "exp07_long_corridor", "hallway"):
            for m in ("e3_bridge_fixed_sigma", "e3_bridge_no_chain_guard", "e3_bridge_ang_25", "e3_bridge_ang_35"):
                jobs.append((seq, m, 1))
    elif part == "v054_e4":
        for seq in ("Tunneling_tunnel1_gamma", "Tunneling_tunnel4_gamma", "Tunneling_tunnel5_gamma",
                    "exp07_long_corridor", "hallway"):
            for m in ("e4_noloop_centroid_off", "e4_centroid_off"):
                jobs.append((seq, m, 1))
    elif part == "tro_m0":
        for seq in ("Tunneling_tunnel1_gamma", "Tunneling_tunnel4_gamma", "Tunneling_tunnel5_gamma",
                    "exp07_long_corridor", "hallway", "exp06_construction_upper_level_3"):
            for m in ("e2_bidir_off", "e2_huber_fixed", "m0_unmixed_both"):
                for r in (1, 2, 3):
                    jobs.append((seq, m, r))
    elif part == "tro_m2":
        for seq in ("exp07_long_corridor", "hallway", "Tunneling_tunnel1_gamma",
                    "Tunneling_tunnel4_gamma", "Tunneling_tunnel5_gamma",
                    "exp06_construction_upper_level_3"):
            for r in (1, 2, 3):
                jobs.append((seq, "m2_gauge_free_nobridge", r))
    elif part == "tro_m3":
        for seq in E1_CORE_SEQS + E1_CTRL_SEQS:
            for r in (1, 2, 3):
                jobs.append((seq, "m3_gauge_free_full", r))
        for seq in ("Shield_tunnel1_gamma", "Shield_tunnel6_gamma",
                    "exp01_construction_ground_level", "Offroad1_alpha"):
            for r in (1, 2, 3):
                jobs.append((seq, "m2_gauge_free_nobridge", r))
    elif part == "tro_m35_fast":
        for seq in ("exp06_construction_upper_level_3", "exp07_long_corridor", "hallway", "Tunneling_tunnel4_gamma"):
            jobs.append((seq, "m3_gain_gated", 1))
    elif part == "tro_m35_diag":
        for seq in ("exp06_construction_upper_level_3", "exp07_long_corridor", "hallway",
                    "Tunneling_tunnel1_gamma", "Tunneling_tunnel4_gamma", "Tunneling_tunnel5_gamma"):
            jobs.append((seq, "m3_gain_gated", 1))
    elif part == "tro_m35":
        for seq in E1_CORE_SEQS + E1_CTRL_SEQS:
            for r in (1, 2, 3):
                jobs.append((seq, "m3_gain_gated", r))
    elif part == "tro_m4_lite":
        for seq in E1_CORE_SEQS + E1_CTRL_SEQS:
            for r in (1, 2, 3):
                jobs.append((seq, "m4_lite_v056", r))
    elif part == "tim_smoke":
        jobs.append(("Shield_tunnel1_gamma", "tim_default", 1))
        for seq in TIM_EXTENDED_SEQS:
            jobs.append((seq, "tim_default", 1))
    elif part == "tim_main":
        for seq in E1_CORE_SEQS + E1_CTRL_SEQS:
            for r in (1, 2, 3, 4, 5):
                jobs.append((seq, "tim_default", r))
    elif part == "tim_noloop":
        for seq in E1_CORE_SEQS + E1_CTRL_SEQS:
            for r in (1, 2, 3):
                jobs.append((seq, "tim_noloop", r))
    elif part == "tim_ablation":
        abl_modes = [
            "tim_a1_nostruct", "tim_a2_legacy", "tim_a3_nobridge", "tim_a4_rank1",
            "tim_a5_noloop", "tim_a6_old_s8", "tim_a7_nomucov", "tim_a8_gaingate",
        ]
        for seq in E1_CORE_SEQS + E1_CTRL_SEQS:
            for m in abl_modes:
                for r in (1, 2, 3):
                    jobs.append((seq, m, r))
    elif part == "tim_baseline":
        for seq in E1_CORE_SEQS + E1_CTRL_SEQS:
            for r in (1, 2, 3):
                jobs.append((seq, "tim_baseline", r))
        for seq in TIM_EXTENDED_SEQS:
            jobs.append((seq, "tim_baseline", 1))
    elif part == "tim_noloop_ext":
        for seq in TIM_EXTENDED_SEQS:
            jobs.append((seq, "tim_noloop", 1))
    elif part == "tim_runtime":
        for seq in TIM_RUNTIME_SEQS:
            jobs.append((seq, "tim_default", 1))
    elif part == "tim_ladder":
        for seq in TIM_LADDER_SEQS:
            for m in ("lad_s2_fe_mu", "lad_s3_pgo_dkf", "lad_s4_pgo_grav", "lad_s5_pgo_mucov"):
                jobs.append((seq, m, 1))
    elif part == "tim_t3_geode":
        for seq in TIM_T3_GEODE_SEQS:
            for m in ("t3_bl_1x", "t3_bl_upstream_avia", "t3_bl_pfn1"):
                jobs.append((seq, m, 1))
    elif part == "tim_ext_default":
        for seq in TIM_EXTENDED_SEQS:
            jobs.append((seq, "tim_default", 1))
    elif part == "tim_t3_ours_avia":
        for seq in TIM_T3_GEODE_SEQS:
            jobs.append((seq, "t3_def_upstream_avia", 1))
    elif part == "tim_baseline_1x":
        for seq in TIM_T6_PARITY_SEQS:
            jobs.append((seq, "tim_baseline_1x", 1))
    elif part == "tim_v058_verify":
        for seq in TIM_V058_VERIFY_SEQS:
            jobs.append((seq, "tim_default", 1))
    elif part == "p0_equiv":
        for seq in P0_EQUIV_SEQS:
            for m in ("p0_b0_clean", "p0_b1_diag", "p0_b2_bias"):
                jobs.append((seq, m, 1))
    elif part == "p0_orth_cal":
        for seq in P0_ORTH_CAL_SEQS:
            for m in (
                "p0_cal_pfn1_it3_s05", "p0_cal_pfn3_it3_s05",
                "p0_cal_pfn2_it4_s05", "p0_cal_pfn3_it4_s05",
                "p0_cal_pfn2_it3_s03", "p0_cal_pfn3_it4_s03",
                "p0_cal_pfn3_it4_s05_fov180",
            ):
                jobs.append((seq, m, 1))
    elif part == "p0_v061_fe":
        for seq in ("exp01_construction_ground_level", "Offroad1_alpha",
                    "Tunneling_tunnel4_gamma", "Tunneling_tunnel5_gamma",
                    "exp16_attic_to_upper_gallery_2"):
            for m in ("p0_b0_clean", "p0_v061_b0", "p0_v061_b1"):
                jobs.append((seq, m, 1))
    elif part == "p0_v061_be":
        jobs.append(("Offroad1_alpha", "p0_v061_grav", 1))
        for seq in ("Offroad1_alpha", "exp01_construction_ground_level",
                    "exp06_construction_upper_level_3", "Tunneling_tunnel4_gamma",
                    "Tunneling_tunnel5_gamma", "exp16_attic_to_upper_gallery_2",
                    "exp07_long_corridor", "hallway"):
            if seq in ("exp06_construction_upper_level_3", "exp07_long_corridor", "hallway"):
                jobs.append((seq, "p0_v061_b0", 1))
            jobs.append((seq, "p0_v061_noloop", 1))
            jobs.append((seq, "p0_v061_default", 1))
    elif part == "p0_v061_be_loopfix":
        for seq in ("Offroad1_alpha", "exp01_construction_ground_level",
                    "exp06_construction_upper_level_3", "Tunneling_tunnel4_gamma",
                    "Tunneling_tunnel5_gamma", "exp16_attic_to_upper_gallery_2"):
            jobs.append((seq, "p0_v061_default", 1))
    elif part == "p1_v062_core":
        for seq in ("exp07_long_corridor", "Tunneling_tunnel4_gamma", "hallway"):
            for m in ("p1_v062_nobridge", "p1_v062_rank_only", "p1_v062_rank_gain", "p1_v062_noloop"):
                jobs.append((seq, m, 1))
        for seq in ("exp01_construction_ground_level", "exp06_construction_upper_level_3",
                    "Offroad1_alpha", "Tunneling_tunnel5_gamma"):
            jobs.append((seq, "p1_v062_noloop", 1))
        for seq in ("exp06_construction_upper_level_3", "Tunneling_tunnel5_gamma"):
            jobs.append((seq, "p1_v062_nobridge", 1))
    elif part == "p1_v063_core":
        for seq in ("exp06_construction_upper_level_3", "exp07_long_corridor",
                    "Tunneling_tunnel4_gamma", "Tunneling_tunnel5_gamma", "hallway"):
            for m in ("p1_v063_goff", "p1_v063_gstatic", "p1_v063_gdyn"):
                jobs.append((seq, m, 1))
        for seq in ("exp01_construction_ground_level", "Offroad1_alpha"):
            for m in ("p1_v063_gstatic", "p1_v063_gdyn"):
                jobs.append((seq, m, 1))
    elif part == "p1_v064_core":
        for seq in ("Offroad1_alpha", "exp01_construction_ground_level",
                    "exp06_construction_upper_level_3", "exp07_long_corridor",
                    "Tunneling_tunnel4_gamma", "Tunneling_tunnel5_gamma", "hallway"):
            jobs.append((seq, "p1_v064_default", 1))
        for seq in ("Offroad1_alpha", "exp01_construction_ground_level",
                    "exp06_construction_upper_level_3", "Tunneling_tunnel4_gamma",
                    "Tunneling_tunnel5_gamma", "hallway"):
            jobs.append((seq, "p1_v064_legacy_loop", 1))
    elif part == "p1_v065_core":
        for seq in ("Offroad1_alpha", "exp01_construction_ground_level",
                    "exp06_construction_upper_level_3", "exp07_long_corridor",
                    "Tunneling_tunnel4_gamma", "Tunneling_tunnel5_gamma", "hallway"):
            jobs.append((seq, "p1_v064_default", 1))
        for seq in ("Offroad1_alpha", "exp16_attic_to_upper_gallery_2"):
            jobs.append((seq, "p1_v065_sync_b0", 1))
            jobs.append((seq, "p1_v065_sync_b1", 1))
    elif part == "p2_v066_gate":
        p2_seqs = (
            "exp01_construction_ground_level",
            "exp06_construction_upper_level_3",
            "Offroad1_alpha",
            "Offroad7_gamma",
            "exp07_long_corridor",
            "hallway",
            "Tunneling_tunnel1_gamma",
            "Tunneling_tunnel4_gamma",
            "Tunneling_tunnel5_gamma",
            "Shield_tunnel1_gamma",
            "Shield_tunnel6_gamma",
            "exp16_attic_to_upper_gallery_2",
        )
        for seq in p2_seqs:
            jobs.append((seq, "p2_v066_b0", 1))
            jobs.append((seq, "p2_v066_default", 1))
        for seq in ("Offroad7_gamma", "Tunneling_tunnel1_gamma",
                    "Shield_tunnel1_gamma", "Shield_tunnel6_gamma",
                    "exp16_attic_to_upper_gallery_2"):
            jobs.append((seq, "p2_v066_noloop", 1))
    elif part == "p2_v067_ablation":
        for seq in ("exp06_construction_upper_level_3", "Offroad7_gamma",
                    "exp07_long_corridor", "Tunneling_tunnel1_gamma",
                    "Tunneling_tunnel4_gamma", "Tunneling_tunnel5_gamma"):
            jobs.append((seq, "p2_v067_g0", 1))
        for seq in ("exp06_construction_upper_level_3", "exp07_long_corridor",
                    "hallway", "Tunneling_tunnel1_gamma",
                    "Tunneling_tunnel4_gamma", "Tunneling_tunnel5_gamma"):
            jobs.append((seq, "p2_v067_g1", 1))
        for seq in ("exp06_construction_upper_level_3", "Offroad7_gamma",
                    "exp07_long_corridor", "hallway", "Tunneling_tunnel1_gamma",
                    "Tunneling_tunnel4_gamma", "Tunneling_tunnel5_gamma"):
            jobs.append((seq, "p2_v067_s1", 1))
        for seq in ("Offroad7_gamma", "exp07_long_corridor", "hallway",
                    "Tunneling_tunnel1_gamma", "Tunneling_tunnel4_gamma",
                    "Tunneling_tunnel5_gamma"):
            jobs.append((seq, "p2_v067_s2", 1))
    elif part == "p2_v067_gate":
        p2_seqs = (
            "exp01_construction_ground_level",
            "exp06_construction_upper_level_3",
            "Offroad1_alpha",
            "Offroad7_gamma",
            "exp07_long_corridor",
            "hallway",
            "Tunneling_tunnel1_gamma",
            "Tunneling_tunnel4_gamma",
            "Tunneling_tunnel5_gamma",
            "Shield_tunnel1_gamma",
            "Shield_tunnel6_gamma",
            "exp16_attic_to_upper_gallery_2",
        )
        for seq in p2_seqs:
            jobs.append((seq, "p2_v067_default", 1))
        for seq in ("exp06_construction_upper_level_3", "exp07_long_corridor"):
            jobs.append((seq, "p2_v067_g0", 1))
    elif part == "p2_v068_gate":
        p2_seqs = (
            "exp01_construction_ground_level",
            "exp06_construction_upper_level_3",
            "Offroad1_alpha",
            "Offroad7_gamma",
            "exp07_long_corridor",
            "hallway",
            "Tunneling_tunnel1_gamma",
            "Tunneling_tunnel4_gamma",
            "Tunneling_tunnel5_gamma",
            "Shield_tunnel1_gamma",
            "Shield_tunnel6_gamma",
            "exp16_attic_to_upper_gallery_2",
        )
        for seq in p2_seqs:
            jobs.append((seq, "p2_v068_default", 1))
    elif part == "p2_v069_gate":
        p2_seqs = (
            "exp01_construction_ground_level",
            "exp06_construction_upper_level_3",
            "Offroad1_alpha",
            "Offroad7_gamma",
            "exp07_long_corridor",
            "hallway",
            "Tunneling_tunnel1_gamma",
            "Tunneling_tunnel4_gamma",
            "Tunneling_tunnel5_gamma",
            "Shield_tunnel1_gamma",
            "Shield_tunnel6_gamma",
            "exp16_attic_to_upper_gallery_2",
        )
        for seq in p2_seqs:
            jobs.append((seq, "p2_v069_default", 1))
    elif part == "p2_v0610_gate":
        p2_seqs = (
            "exp01_construction_ground_level",
            "exp06_construction_upper_level_3",
            "Offroad1_alpha",
            "Offroad7_gamma",
            "exp07_long_corridor",
            "hallway",
            "Tunneling_tunnel1_gamma",
            "Tunneling_tunnel4_gamma",
            "Tunneling_tunnel5_gamma",
            "Shield_tunnel1_gamma",
            "Shield_tunnel6_gamma",
            "exp16_attic_to_upper_gallery_2",
        )
        for seq in p2_seqs:
            jobs.append((seq, "p2_v0610_b0", 1))
            jobs.append((seq, "p2_v0610_default", 1))
    elif part == "p2g_profile_dev":
        # Permitted dev degraded sequences ONLY (hold-out sequences permanently locked).
        for seq in ("Urban_Tunnel01", "bridge01", "flat_surfaces_smooth"):
            jobs.append((seq, "p2_v0610_b0", 1))
            jobs.append((seq, "p2_v0610_default", 1))
    elif part == "p2g_cal_sweep":
        for seq in (
            "exp01_construction_ground_level",
            "exp06_construction_upper_level_3",
            "Offroad1_alpha",
            "Offroad7_gamma",
            "exp07_long_corridor",
            "hallway",
            "exp16_attic_to_upper_gallery_2",
        ):
            jobs.append((seq, "p2g_cal_a", 1))
            jobs.append((seq, "p2g_cal_b", 1))
    elif part == "p2_v0611_gate":
        p2_seqs = (
            "exp01_construction_ground_level",
            "exp06_construction_upper_level_3",
            "Offroad1_alpha",
            "Offroad7_gamma",
            "exp07_long_corridor",
            "hallway",
            "Tunneling_tunnel1_gamma",
            "Tunneling_tunnel4_gamma",
            "Tunneling_tunnel5_gamma",
            "Shield_tunnel1_gamma",
            "Shield_tunnel6_gamma",
            "exp16_attic_to_upper_gallery_2",
        )
        for seq in p2_seqs:
            jobs.append((seq, "p2_v0611_default", 1))
    elif part == "p2_v0611_ablation":
        # Clean orthogonal ablation (strictly zero gravity mixing in s1_nograv / l_only).
        abl_seqs = (
            "exp01_construction_ground_level",
            "exp06_construction_upper_level_3",
            "exp07_long_corridor",
            "hallway",
            "Tunneling_tunnel1_gamma",
        )
        for seq in abl_seqs:
            if seq in ("exp06_construction_upper_level_3", "hallway"):
                jobs.append((seq, "p2g_g0", 1))
            for m in ("p2g_g1_static", "p2g_g1_dyn", "p2g_s1_nograv", "p2g_l_only"):
                jobs.append((seq, m, 1))
    elif part == "p2_v0611_holdout":
        # One-shot blind Hold-out evaluation on frozen v0.6.11 binary & YAMLs.
        for seq in ("Urban_Tunnel03", "flat_surfaces_aggressive", "Inland_Waterways_Long_Alpha", "stairs_gamma"):
            jobs.append((seq, "p2_v0610_b0", 1))
            jobs.append((seq, "p2_v0611_default", 1))
    elif part == "p2_v0613_sweep":
        # Dev-only co-recalibration sweep (17 runs, strictly zero Hold-out sequences).
        for seq in (
            "exp07_long_corridor",
            "exp06_construction_upper_level_3",
            "Tunneling_tunnel1_gamma",
            "hallway",
        ):
            jobs.append((seq, "p2_v0613_s1_cal4x", 1))
        for seq in (
            "exp07_long_corridor",
            "exp06_construction_upper_level_3",
        ):
            jobs.append((seq, "p2_v0613_s1_cal8x", 1))
        for seq in (
            "exp07_long_corridor",
            "exp06_construction_upper_level_3",
            "Tunneling_tunnel1_gamma",
            "hallway",
            "Offroad7_gamma",
        ):
            jobs.append((seq, "p2_v0613_s1_cal4x_nosubmu", 1))
        for seq in (
            "exp07_long_corridor",
            "exp06_construction_upper_level_3",
            "hallway",
        ):
            jobs.append((seq, "p2_v0613_g1_cal", 1))
            jobs.append((seq, "p2_v0613_gs_cal", 1))
    elif part == "p2_v0613_gate":
        p2_seqs = (
            "exp01_construction_ground_level",
            "exp06_construction_upper_level_3",
            "Offroad1_alpha",
            "Offroad7_gamma",
            "exp07_long_corridor",
            "hallway",
            "Tunneling_tunnel1_gamma",
            "Tunneling_tunnel4_gamma",
            "Tunneling_tunnel5_gamma",
            "Shield_tunnel1_gamma",
            "Shield_tunnel6_gamma",
            "exp16_attic_to_upper_gallery_2",
        )
        for seq in p2_seqs:
            jobs.append((seq, "p2_v0613_default", 1))
    elif part == "p2_v0613_ablation":
        for seq in (
            "exp07_long_corridor",
            "exp06_construction_upper_level_3",
            "exp01_construction_ground_level",
            "Offroad7_gamma",
            "Tunneling_tunnel1_gamma",
            "hallway",
        ):
            jobs.append((seq, "p2_v0613_s1_nograv", 1))
        for seq in (
            "exp07_long_corridor",
            "exp06_construction_upper_level_3",
            "hallway",
        ):
            jobs.append((seq, "p2_v0613_noloop", 1))
    elif part == "p2_v0614_dev_check":
        for seq in (
            "exp01_construction_ground_level",
            "Offroad1_alpha",
            "exp07_long_corridor",
            "Tunneling_tunnel4_gamma",
        ):
            jobs.append((seq, "p2_v0614_default", 1))
    elif part == "p2_v0614_gate":
        p2_seqs = (
            "exp01_construction_ground_level",
            "exp06_construction_upper_level_3",
            "Offroad1_alpha",
            "Offroad7_gamma",
            "exp07_long_corridor",
            "hallway",
            "Tunneling_tunnel1_gamma",
            "Tunneling_tunnel4_gamma",
            "Tunneling_tunnel5_gamma",
            "Shield_tunnel1_gamma",
            "Shield_tunnel6_gamma",
            "exp16_attic_to_upper_gallery_2",
        )
        for seq in p2_seqs:
            jobs.append((seq, "p2_v0614_default", 1))
    elif part == "p2_v0614_ablation":
        for seq in (
            "exp01_construction_ground_level",
            "exp06_construction_upper_level_3",
            "Offroad1_alpha",
            "exp07_long_corridor",
            "Tunneling_tunnel4_gamma",
            "hallway",
        ):
            jobs.append((seq, "p2_v0614_loewner", 1))
            jobs.append((seq, "p2_v0614_default", 1))
    elif part == "p2_v0615_ablation":
        for seq in (
            "exp01_construction_ground_level",
            "exp06_construction_upper_level_3",
            "exp07_long_corridor",
            "Offroad1_alpha",
            "hallway",
        ):
            jobs.append((seq, "p2_v0615_g_off", 1))
            jobs.append((seq, "p2_v0615_g_static_old", 1))
            jobs.append((seq, "p2_v0615_g_decoupled", 1))
    elif part == "p2_v0615_gate":
        p2_seqs = (
            "exp01_construction_ground_level",
            "exp06_construction_upper_level_3",
            "Offroad1_alpha",
            "Offroad7_gamma",
            "exp07_long_corridor",
            "hallway",
            "Tunneling_tunnel1_gamma",
            "Tunneling_tunnel4_gamma",
            "Tunneling_tunnel5_gamma",
            "Shield_tunnel1_gamma",
            "Shield_tunnel6_gamma",
            "exp16_attic_to_upper_gallery_2",
        )
        for seq in p2_seqs:
            jobs.append((seq, "p2_v0615_default", 1))
    elif part == "p2_v0616_profile_dev":
        # Strictly dev-only degraded sequences (ZERO Hold-out!)
        for seq in ("flat_surfaces_smooth", "Urban_Tunnel01", "bridge01"):
            jobs.append((seq, "p2_v0616_default", 1))
    elif part == "p2_v0616_ablation":
        for seq in ("exp06_construction_upper_level_3", "exp07_long_corridor", "hallway"):
            jobs.append((seq, "p2_v0616_striding_off", 1))
            jobs.append((seq, "p2_v0616_noloop", 1))
    elif part == "p2_v0616_gate":
        p2_seqs = (
            "exp01_construction_ground_level",
            "exp06_construction_upper_level_3",
            "Offroad1_alpha",
            "Offroad7_gamma",
            "exp07_long_corridor",
            "hallway",
            "Tunneling_tunnel1_gamma",
            "Tunneling_tunnel4_gamma",
            "Tunneling_tunnel5_gamma",
            "Shield_tunnel1_gamma",
            "Shield_tunnel6_gamma",
            "exp16_attic_to_upper_gallery_2",
        )
        for seq in p2_seqs:
            jobs.append((seq, "p2_v0616_default", 1))
    elif part == "p2_v0617_profile_dev":
        # Strictly dev-only degraded sequences (ZERO Hold-out!)
        for seq in ("flat_surfaces_smooth", "Urban_Tunnel01", "bridge01"):
            jobs.append((seq, "p2_v0617_default", 1))
    elif part == "p2_v0617_gate":
        p2_seqs = (
            "exp01_construction_ground_level",
            "exp06_construction_upper_level_3",
            "Offroad1_alpha",
            "Offroad7_gamma",
            "exp07_long_corridor",
            "hallway",
            "Tunneling_tunnel1_gamma",
            "Tunneling_tunnel4_gamma",
            "Tunneling_tunnel5_gamma",
            "Shield_tunnel1_gamma",
            "Shield_tunnel6_gamma",
            "exp16_attic_to_upper_gallery_2",
        )
        for seq in p2_seqs:
            jobs.append((seq, "p2_v0617_default", 1))
    elif part == "p2_v0618_repeat3x":
        rep_seqs = (
            "exp01_construction_ground_level",
            "exp06_construction_upper_level_3",
            "Offroad1_alpha",
            "Offroad7_gamma",
            "exp07_long_corridor",
            "hallway",
            "Tunneling_tunnel4_gamma",
            "exp16_attic_to_upper_gallery_2",
        )
        for r in (1, 2, 3):
            for seq in rep_seqs:
                jobs.append((seq, "p2_v0617_default", r))
    elif part == "p2_v0618_holdout":
        # Final frozen one-shot Hold-out evaluation (run ONLY after v0.6.17 gate approval & freeze!)
        for seq in ("Urban_Tunnel03", "flat_surfaces_aggressive", "Inland_Waterways_Long_Alpha", "stairs_gamma"):
            jobs.append((seq, "p2_v0617_default", 1))
    elif part == "v0619a_regression":
        # Exact 10-sequence regression required by gpt6_1.md §8
        for seq in (
            "exp01_construction_ground_level",
            "exp06_construction_upper_level_3",
            "Offroad1_alpha",
            "Offroad7_gamma",
            "exp07_long_corridor",
            "hallway",
            "Tunneling_tunnel4_gamma",
            "exp16_attic_to_upper_gallery_2",
            "stairs_gamma",
            "Urban_Tunnel03",
        ):
            jobs.append((seq, "v0619a_det", 1))
    elif part == "v0619a_exp01_det_vs_async":
        # N13: compare deterministic vs production async run-to-run variance on exp01 (3x each)
        for r in (1, 2, 3):
            jobs.append(("exp01_construction_ground_level", "v0619a_det", r))
        for r in (1, 2, 3):
            jobs.append(("exp01_construction_ground_level", "v0619a_async", r))
    elif part == "v0619b_n15_audit":
        # Gamma: isolate async ikd-Tree rebuild variance (sync 1x + async 3x)
        for seq in ("Offroad7_gamma", "Tunneling_tunnel1_gamma", "Tunneling_tunnel5_gamma"):
            jobs.append((seq, "v0619b_fe_sync", 1))
            for r in (1, 2, 3):
                jobs.append((seq, "v0619b_fe_async", r))
        # Hesai: isolate pfn/it protocol diff (pfn=3/it=4 vs pfn=2/it=3) including exp16 sensitivity
        for seq in ("exp01_construction_ground_level", "exp06_construction_upper_level_3", "exp07_long_corridor", "exp16_attic_to_upper_gallery_2"):
            jobs.append((seq, "v0619b_fe_sync", 1))
            jobs.append((seq, "v0619b_fe_pfn2_it3", 1))
    elif part == "v070_m15_check":
        for seq in (
            "exp01_construction_ground_level",
            "exp07_long_corridor",
            "Offroad1_alpha",
            "Tunneling_tunnel4_gamma",
            "Shield_tunnel1_gamma",
        ):
            jobs.append((seq, "v070_m15_det", 1))
            jobs.append((seq, "v070_m15_indep", 1))
    elif part == "v071_m4_ablation":
        for seq in (
            "exp01_construction_ground_level",
            "exp07_long_corridor",
            "Offroad1_alpha",
            "Tunneling_tunnel4_gamma",
        ):
            for m in ("v071_c0", "v071_c1", "v071_c2", "v071_c3", "v071_c4"):
                jobs.append((seq, m, 1))
        for m in ("v071_c1", "v071_c4"):
            jobs.append(("Shield_tunnel6_gamma", m, 1))
    elif part == "v071_m4_c3c4_recheck":
        for seq in (
            "exp01_construction_ground_level",
            "exp07_long_corridor",
            "Offroad1_alpha",
            "Tunneling_tunnel4_gamma",
        ):
            jobs.append((seq, "v071_c3", 1))
            jobs.append((seq, "v071_c4", 1))
        jobs.append(("Shield_tunnel6_gamma", "v071_c4", 1))
    elif part == "v071_m4_density":
        # Reuse pfn=3 from v071_m4_ablation; sweep pfn in {1, 2, 6}
        for seq in ("exp01_construction_ground_level", "exp07_long_corridor"):
            for pfn in (1, 2, 6):
                for mname in ("v071_c0", "v071_c1", "v071_c4"):
                    mode_key = f"{mname}_pfn{pfn}"
                    if mode_key not in MODE_OVERRIDES:
                        base = dict(MODE_OVERRIDES[mname])
                        base["top_overrides"] = {"point_filter_num": pfn}
                        MODE_OVERRIDES[mode_key] = base
                    jobs.append((seq, mode_key, 1))
    elif part == "v072_m5_ablation":
        # Tightened 19 high-signal runs (budget <= 10 obs):
        for m in ("v072_m5_a", "v072_m5_b", "v072_m5_c", "v072_m5_d", "v072_m5_e"):
            jobs.append(("exp07_long_corridor", m, 1))
        for m in ("v072_m5_a_noloop", "v072_m5_b_noloop", "v072_m5_c_noloop",
                  "v072_m5_d_noloop", "v072_m5_e_noloop"):
            jobs.append(("hallway", m, 1))
        for m in ("v072_m5_a", "v072_m5_b", "v072_m5_c", "v072_m5_d", "v072_m5_e"):
            jobs.append(("exp06_construction_upper_level_3", m, 1))
        for seq in ("exp01_construction_ground_level", "Tunneling_tunnel5_gamma"):
            jobs.append((seq, "v072_m5_c", 1))
            jobs.append((seq, "v072_m5_e", 1))
    elif part == "v073_risk_check":
        for seq in (
            "Offroad1_alpha",
            "exp01_construction_ground_level",
            "exp06_construction_upper_level_3",
            "exp07_long_corridor",
            "Offroad7_gamma",
            "Tunneling_tunnel4_gamma",
            "hallway",
        ):
            jobs.append((seq, "v073_default", 1))
        for seq in ("Offroad1_alpha", "exp01_construction_ground_level"):
            jobs.append((seq, "v073_risk_off", 1))
    elif part == "v074_calib":
        for seq in (
            "exp01_construction_ground_level",
            "exp07_long_corridor",
            "Offroad1_alpha",
            "Tunneling_tunnel4_gamma",
        ):
            jobs.append((seq, "v074_calib_raw", 1))
    elif part == "v074_integrity_eval":
        for seq in (
            "exp06_construction_upper_level_3",
            "Offroad7_gamma",
            "Tunneling_tunnel1_gamma",
            "Tunneling_tunnel5_gamma",
            "stairs_gamma",
            "Urban_Tunnel03",
            "flat_surfaces_aggressive",
            "Shield_tunnel1_gamma",
            "Shield_tunnel6_gamma",
            "exp16_attic_to_upper_gallery_2",
        ):
            jobs.append((seq, "v074_default", 1))
    elif part == "v075_full19":
        for seq in (
            "exp01_construction_ground_level",
            "exp06_construction_upper_level_3",
            "exp07_long_corridor",
            "Offroad1_alpha",
            "Offroad7_gamma",
            "Tunneling_tunnel1_gamma",
            "Tunneling_tunnel4_gamma",
            "Tunneling_tunnel5_gamma",
            "Shield_tunnel6_gamma",
            "Shield_tunnel1_gamma",
            "hallway",
            "exp16_attic_to_upper_gallery_2",
            "bridge01",
            "flat_surfaces_smooth",
            "flat_surfaces_aggressive",
            "Urban_Tunnel01",
            "Urban_Tunnel03",
            "Inland_Waterways_Long_Alpha",
            "stairs_gamma",
        ):
            jobs.append((seq, "v075_default", 1))
    elif part == "v075_ablation":
        # Orthogonal ladder A0..A4 on high-signal 8-seq subset (+ stairs for A4 vs A5);
        # A5 (v075_default) is reused directly from v075_full19.
        abl_seqs = (
            "exp01_construction_ground_level",
            "exp06_construction_upper_level_3",
            "exp07_long_corridor",
            "Offroad1_alpha",
            "Tunneling_tunnel4_gamma",
            "hallway",
            "Shield_tunnel6_gamma",
            "Urban_Tunnel03",
        )
        for m in ("v075_a0_v0618", "v075_a1_m15", "v075_a2_m4", "v075_a3_m5", "v075_a4_m6"):
            for seq in abl_seqs:
                jobs.append((seq, m, 1))
        jobs.append(("stairs_gamma", "v075_a4_m6", 1))
    return jobs


def load_lockbox_manifest(manifest_path):
    """Load external unseen Lock-box sequences from JSON without modifying source code (N09)."""
    data = json.loads(Path(manifest_path).read_text(encoding="utf-8"))
    entries = data.get("sequences", [])
    seqs = {}
    jobs = []
    for e in entries:
        name = str(e["name"])
        platform = str(e.get("platform", "hesai"))
        bag = Path(e["bag"])
        gt_raw = e.get("gt_path") or ""
        gt_path = Path(gt_raw) if gt_raw else None
        gt_tf = str(e.get("gt_transform", "none"))
        gap = float(e.get("max_gap_s", 0.2))
        sparse = bool(e.get("sparse", False))
        rate = float(e.get("replay_rate", 1.0))
        seqs[name] = (platform, bag, gt_path, gt_tf, gap, sparse, rate)
        jobs.append((name, "v075_default", 1))
    return seqs, jobs


def write_lockbox_summary_table(results, out_md):
    lines = [
        "# External Unseen Lock-box Evaluation (`v0.7.5` frozen)",
        "",
        "| Sequence | FE (m) | ON_pub (m) | BK (m) | RPE 1s/10m | L-NEES | Trusted Avail | HMI (2m) | Status |",
        "| :--- | ---: | ---: | ---: | :---: | ---: | ---: | ---: | :---: |",
    ]
    for r in results:
        def _fv(k, n=4):
            v = r.get(k)
            return f"{float(v):.{n}f}" if isinstance(v, (int, float)) else "-"
        def _pv(k):
            v = r.get(k)
            return f"{100.0*float(v):.1f}%" if isinstance(v, (int, float)) else "-"
        st = "PASS" if not r.get("tim_failed", True) else ("UNAVAIL" if r.get("integrity_declared_unavailable") else "FAIL")
        lines.append(
            f"| `{r['sequence']}` | {_fv('front_rmse_m')} | {_fv('online_published_indep_rmse_m')} "
            f"| {_fv('back_indep_rmse_m')} | {_fv('rpe_1s_m',3)}/{_fv('rpe_10m_m',3)} "
            f"| {_fv('gt_leverarm_nees_mean',2)} | {_pv('trusted_availability_ratio')} | {_pv('hmi_rate_2m')} | {st} |"
        )
    Path(out_md).write_text("\n".join(lines) + "\n", encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--part",
        choices=[
            "e1_core", "e1_ctrl", "e1", "e2", "p3_core", "p3_ctrl", "p3",
            "diag_e4", "diag_v060",
            "v054_e1_core", "v054_e1_ctrl", "v054_e2", "v054_e3", "v054_e4",
            "tro_m0", "tro_m2", "tro_m3", "tro_m35_fast", "tro_m35_diag", "tro_m35", "tro_m4_lite",
            "tim_smoke", "tim_main", "tim_noloop", "tim_noloop_ext", "tim_baseline", "tim_ablation", "tim_runtime",
            "tim_ladder", "tim_t3_geode", "tim_ext_default", "tim_t3_ours_avia", "tim_baseline_1x", "tim_v058_verify",
            "p0_equiv", "p0_orth_cal", "p0_v061_fe", "p0_v061_be", "p0_v061_be_loopfix", "p1_v062_core", "p1_v063_core", "p1_v064_core", "p1_v065_core", "p2_v066_gate", "p2_v067_ablation", "p2_v067_gate", "p2_v068_gate", "p2_v069_gate", "p2_v0610_gate", "p2g_profile_dev", "p2g_cal_sweep", "p2_v0611_gate", "p2_v0611_ablation", "p2_v0611_holdout", "p2_v0613_sweep", "p2_v0613_gate", "p2_v0613_ablation", "p2_v0614_dev_check", "p2_v0614_gate", "p2_v0614_ablation", "p2_v0615_ablation", "p2_v0615_gate", "p2_v0616_profile_dev", "p2_v0616_ablation", "p2_v0616_gate", "p2_v0617_profile_dev", "p2_v0617_gate", "p2_v0618_repeat3x", "p2_v0618_holdout", "v0619a_regression", "v0619a_exp01_det_vs_async", "v0619b_n15_audit", "v070_m15_check", "v071_m4_ablation", "v071_m4_c3c4_recheck", "v071_m4_density", "v072_m5_ablation", "v073_risk_check", "v074_calib", "v074_integrity_eval", "v075_full19", "v075_ablation", "v075_lockbox",
        ],
        required=True,
    )
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--bags-root", type=Path, default=DEFAULT_BAGS_ROOT,
                        help="Root directory containing GEODE/, exp/, and hallway.bag datasets (or set FASTLIO_BAGS_ROOT).")
    parser.add_argument("--lockbox-manifest", type=Path, default=None,
                        help="JSON manifest for external unseen Lock-box bags used with --part v075_lockbox (N09).")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--require-clean-git", action="store_true",
                        help="Abort immediately if git working tree has uncommitted changes.")
    args = parser.parse_args()
    commit_sha, is_dirty = git_commit_and_dirty(WS_ROOT)
    if args.require_clean_git and is_dirty:
        raise SystemExit(f"ERROR: --require-clean-git set but git working tree is dirty at {commit_sha}")
    if args.part == "v075_lockbox":
        if args.lockbox_manifest is None or not args.lockbox_manifest.is_file():
            raise SystemExit("ERROR: --part v075_lockbox requires an existing --lockbox-manifest JSON file.")
        sequences, lockbox_jobs = load_lockbox_manifest(args.lockbox_manifest)
    else:
        sequences = build_sequences(args.bags_root)
        lockbox_jobs = None

    args.out.mkdir(parents=True, exist_ok=True)
    out_json = args.out / f"results_{args.part}.json"
    results = []
    done_run_ids = {}
    ref_kf_map = {}

    if args.resume and out_json.is_file():
        results = json.loads(out_json.read_text())
        for r in results:
            if r.get("status") == "ok":
                rid_existing = r.get("provenance", {}).get("run_id")
                if rid_existing:
                    done_run_ids[(r["sequence"], r["mode"], r["run"])] = rid_existing
            if r.get("mode") == "ikd_noloop_nostruct" and r.get("valid"):
                key = (r["sequence"], r.get("backend", "ikdtree"))
                ref_kf_map[key] = max(ref_kf_map.get(key, 0), r["keyframes"])
    # Also seed ref_kf_map from e1_core/e1 results if running e2 in same out dir
    for sib in args.out.glob("results_*core*.json"):
        for r in json.loads(sib.read_text()):
            if r.get("mode") == "ikd_noloop_nostruct" and r.get("valid"):
                key = (r["sequence"], r.get("backend", "ikdtree"))
                ref_kf_map[key] = max(ref_kf_map.get(key, 0), r["keyframes"])

    jobs = lockbox_jobs if lockbox_jobs is not None else build_jobs(args.part)
    rate_ovr = 1.0 if args.part == "tim_runtime" else None
    for i, (seq, mode, ridx) in enumerate(jobs, 1):
        spec = prepare_run_spec(seq, mode, ridx, args.out, sequences, rate_override=rate_ovr)
        expected_rid = spec["provenance"]["run_id"]
        if done_run_ids.get((seq, mode, ridx)) == expected_rid:
            print(f"[{args.part} {i}/{len(jobs)}] SKIP {seq} {mode} r{ridx} (resumed rid={expected_rid[:8]})", flush=True)
            continue
        print(f"[{args.part} {i}/{len(jobs)}] START {seq} {mode} r{ridx} rid={expected_rid[:8]}", flush=True)
        res = run_single(seq, mode, ridx, args.out, ref_kf_map, sequences, rate_override=rate_ovr, spec=spec)
        results = [x for x in results if (x.get("sequence"), x.get("mode"), x.get("run")) != (seq, mode, ridx)]
        results.append(res)
        out_json.write_text(json.dumps(results, indent=2) + "\n")
        val = res.get("back_indep_rmse_m", res.get("hallway_outbound_bend_pp_m"))
        print(
            f"[{args.part} {i}/{len(jobs)}] END {seq} {mode} r{ridx}: valid={res.get('valid')} "
            f"pf={res.get('program_failed')} if={res.get('integrity_failed')} af={res.get('accuracy_failed')} "
            f"fail={res.get('event_failed_count')} dur_cov={res.get('duration_coverage_ratio')} "
            f"fe={res.get('front_rmse_m')} on={res.get('online_indep_rmse_m')} val={val} "
            f"loops={res.get('verified_loops')} grav={res.get('grav_inserted')} "
            f"nis_all={res.get('loop_nis_all_mean')}(n={res.get('loop_nis_all_count')},rej={res.get('loop_nis_rej_count')})",
            flush=True,
        )

    common_rows = build_common_timestamp_comparison(results, args.out, sequences)
    if common_rows:
        (args.out / "common_timestamp_comparison.json").write_text(json.dumps(common_rows, indent=2) + "\n")

    commit_sha, is_dirty = git_commit_and_dirty(WS_ROOT)
    manifest = {
        "part": args.part,
        "git_commit": commit_sha,
        "git_dirty": is_dirty,
        "binary_sha256": sha256_file(MAPPER),
        "eval_script_sha256": sha256_file(Path(__file__).resolve()),
        "total_runs": len(results),
        "runs": [
            {
                "run_id": r.get("provenance", {}).get("run_id"),
                "sequence": r.get("sequence"),
                "mode": r.get("mode"),
                "run": r.get("run"),
                "summary_path": r.get("provenance", {}).get("summary_path"),
                "valid": r.get("valid"),
                "tim_failed": r.get("tim_failed"),
                "program_failed": r.get("program_failed"),
                "integrity_failed": r.get("integrity_failed"),
                "accuracy_failed": r.get("accuracy_failed"),
                "online_indep_rmse_m": r.get("online_indep_rmse_m"),
                "back_indep_rmse_m": r.get("back_indep_rmse_m"),
                "hallway_outbound_bend_pp_m": r.get("hallway_outbound_bend_pp_m"),
                "verified_loops": r.get("verified_loops"),
                "grav_inserted": r.get("grav_inserted"),
            }
            for r in results
        ],
    }
    (args.out / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    verify_campaign_manifest(args.out, args.part)
    if args.part == "v075_lockbox":
        write_lockbox_summary_table(results, args.out / "lockbox_summary_table.md")
    print(f"[{args.part}] MANIFEST VERIFIED: {len(results)} runs consistent.", flush=True)


if __name__ == "__main__":
    main()
