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
    align_se3,
    convert_platform_trajectory,
    independent_se3_rmse,
    interpolate_truth,
    read_truth,
    read_tum,
)
from export_trajectories import export_run, read_csv  # noqa: E402

DEFAULT_BAGS_ROOT = Path(os.environ.get("FASTLIO_BAGS_ROOT", "/path/to/bags"))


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
        return {"event_failed_count": 999999, "indeterminant_count": 999999, "reset_count": 999999}
    txt = re.sub(r"\x1b\[[0-9;]*m", "", log_path.read_text(errors="replace"))
    return {
        "event_failed_count": len(re.findall(r"event=failed", txt)),
        "indeterminant_count": len(re.findall(r"IndeterminantLinearSystem", txt)),
        "reset_count": len(re.findall(r"event=(?:reset|hot_reset|takeover_triggered)", txt)),
    }


def analyze_gravity_csv(gp):
    if not gp.is_file():
        return {}
    rows = list(csv.DictReader(gp.open()))
    ins = [r for r in rows if r.get("inserted") == "1"]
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


def run_single(seq_name, mode_name, run_idx, out_root, ref_kf_map, sequences, rate_override=None):
    platform, bag_path, gt_path, transform_name, gap, sparse, rate = sequences[seq_name]
    mode_spec = MODE_OVERRIDES[mode_name]
    if rate_override is not None:
        rate = float(rate_override)
    elif mode_spec.get("rate_override") is not None:
        rate = float(mode_spec["rate_override"])
    backend = mode_spec.get("backend", "ikdtree")
    pgo_enable = mode_spec.get("pgo_enable", True)
    collect_timing = bool(mode_spec.get("collect_timing", False))
    tag = f"{mode_name}__r{run_idx}"
    out_dir = out_root / f"{seq_name}__{backend}__{tag}"
    if out_dir.exists():
        shutil.rmtree(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    cfg_map = {
        "hesai": "hesai.yaml",
        "alpha": "geode_alpha.yaml",
        "gamma": "geode_gamma.yaml",
        "mid360": "mid360.yaml",
    }
    params = yaml.safe_load((CONFIG_DIR / cfg_map[platform]).read_text())
    params.update(
        use_sim_time=(platform != "hesai"),
        feature_extract_enable=False,
        point_filter_num=2,
        max_iteration=3,
        filter_size_surf=0.5,
        filter_size_map=0.5,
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
    if pcd_target and pcd_target.exists():
        pcd_target.unlink()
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
        params["degeneracy_aware_feature"].update(diagnostics_en=True, debug_en=False, mu_ieskf_decouple_en=True)
        params["pgo_backend"].update(enable=True, publish_global_map=False, **mode_spec.get("pgo", {}))

    lidar_topic = params["common"]["lid_topic"]
    imu_topic = params["common"]["imu_topic"]
    with rosbag.Bag(str(bag_path)) as bag:
        bag_start, bag_end = bag.get_start_time(), bag.get_end_time()
        bag_dur = round(bag_end - bag_start, 2)
        final_lidar = None
        for _, msg, _ in bag.read_messages(topics=[lidar_topic], start_time=genpy.Time.from_sec(bag_end - 2.0)):
            final_lidar = msg
        target_t = final_lidar.header.stamp.to_sec()

    (out_dir / "parameters.yaml").write_text(yaml.safe_dump(params, sort_keys=False))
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
            pgo_timing = {}
            if (run_dir / "pgo_timing_summary.csv").is_file():
                shutil.copy2(run_dir / "pgo_timing_summary.csv", out_dir / "pgo_timing_summary.csv")
                trows = read_csv(run_dir / "pgo_timing_summary.csv")
                if trows:
                    tr = trows[0]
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
            "reg_rank_mean": round(float(marker["reg_rank_mean"]), 2) if "reg_rank_mean" in marker else None,
            "reg_gain_min_mean": round(float(marker["reg_gain_min_mean"]), 4) if "reg_gain_min_mean" in marker else None,
            "reg_gain_weak_mean": round(float(marker["reg_gain_weak_mean"]), 4) if "reg_gain_weak_mean" in marker else None,
            "marg_info_loss_mean": round(float(marker["marg_info_loss_mean"]), 4) if "marg_info_loss_mean" in marker else None,
            "max_active_tracks": int(marker["max_active_tracks"]) if "max_active_tracks" in marker else None,
            "odom_nis_count": int(marker["odom_nis_count"]) if "odom_nis_count" in marker else None,
            "odom_nis_mean": round(float(marker["odom_nis_mean"]), 4) if "odom_nis_mean" in marker else None,
            "odom_nis_p90": round(float(marker["odom_nis_p90"]), 4) if "odom_nis_p90" in marker else None,
            "odom_nis_in99_ratio": round(float(marker["odom_nis_in99_ratio"]), 4) if "odom_nis_in99_ratio" in marker else None,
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
                raw_link = out_dir / "raw_logs"
                raw_link.symlink_to(run_dir)
                try:
                    front_imu, back_imu = imu_trajectory(out_dir, front, back)
                finally:
                    raw_link.unlink(missing_ok=True)
                if transform_name != "none":
                    front_imu = convert_platform_trajectory(front_imu, transform_name)
                    back_imu = convert_platform_trajectory(back_imu, transform_name)
                metrics, pair_data = evaluate_pair(front_imu, back_imu, truth, gap, sparse)
                t_matched, front_xyz, back_xyz, truth_xyz, _ = associate(front_imu, back_imu, truth, gap, sparse)
                r_fe, _ = align_se3(front_xyz, truth_xyz)
                r_be, t_be = align_se3(back_xyz, truth_xyz)
                cos_ang = np.clip(0.5 * (np.trace(r_fe.T @ r_be) - 1.0), -1.0, 1.0)
                res.update({
                    "matched": f"{metrics['matched']}/{metrics['eligible']}",
                    "front_rmse_m": round(metrics["front"]["rmse"], 4),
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

        reasons = []
        if res["event_failed_count"] != 0:
            reasons.append(f"event_failed={res['event_failed_count']}")
        if res["indeterminant_count"] != 0:
            reasons.append(f"indeterminant={res['indeterminant_count']}")
        if res["reset_count"] != 0:
            reasons.append(f"reset={res['reset_count']}")
        if res["duration_coverage_ratio"] < 0.98:
            reasons.append(f"dur_cov={res['duration_coverage_ratio']}")
        if pgo_enable and res["kf_coverage_ratio"] is not None and res["kf_coverage_ratio"] < 0.92:
            reasons.append(f"kf_cov={res['kf_coverage_ratio']}")
        res["valid"] = (len(reasons) == 0)
        res["invalid_reasons"] = reasons
        rmse_val = res.get("back_indep_rmse_m")
        res["tim_failed"] = bool(
            (not res["valid"])
            or res["duration_coverage_ratio"] < 0.80
            or (rmse_val is not None and rmse_val > 10.0)
        )
    except Exception as exc:
        res = {
            "sequence": seq_name,
            "backend": backend,
            "mode": mode_name,
            "run": run_idx,
            "status": f"failed: {exc}",
            "valid": False,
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
        shutil.rmtree(out_dir / "ros", ignore_errors=True)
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
    return jobs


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
        ],
        required=True,
    )
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--bags-root", type=Path, default=DEFAULT_BAGS_ROOT,
                        help="Root directory containing GEODE/, exp/, and hallway.bag datasets (or set FASTLIO_BAGS_ROOT).")
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    sequences = build_sequences(args.bags_root)

    args.out.mkdir(parents=True, exist_ok=True)
    out_json = args.out / f"results_{args.part}.json"
    results = []
    done_keys = set()
    ref_kf_map = {}

    if args.resume and out_json.is_file():
        results = json.loads(out_json.read_text())
        for r in results:
            if r.get("status") == "ok":
                done_keys.add((r["sequence"], r["mode"], r["run"]))
            if r.get("mode") == "ikd_noloop_nostruct" and r.get("valid"):
                key = (r["sequence"], r.get("backend", "ikdtree"))
                ref_kf_map[key] = max(ref_kf_map.get(key, 0), r["keyframes"])
    # Also seed ref_kf_map from e1_core/e1 results if running e2 in same out dir
    for sib in args.out.glob("results_*core*.json"):
        for r in json.loads(sib.read_text()):
            if r.get("mode") == "ikd_noloop_nostruct" and r.get("valid"):
                key = (r["sequence"], r.get("backend", "ikdtree"))
                ref_kf_map[key] = max(ref_kf_map.get(key, 0), r["keyframes"])

    jobs = build_jobs(args.part)
    for i, (seq, mode, ridx) in enumerate(jobs, 1):
        if (seq, mode, ridx) in done_keys:
            print(f"[{args.part} {i}/{len(jobs)}] SKIP {seq} {mode} r{ridx} (resumed)", flush=True)
            continue
        print(f"[{args.part} {i}/{len(jobs)}] START {seq} {mode} r{ridx}", flush=True)
        rate_ovr = 1.0 if args.part == "tim_runtime" else None
        res = run_single(seq, mode, ridx, args.out, ref_kf_map, sequences, rate_override=rate_ovr)
        results = [x for x in results if (x.get("sequence"), x.get("mode"), x.get("run")) != (seq, mode, ridx)]
        results.append(res)
        out_json.write_text(json.dumps(results, indent=2) + "\n")
        val = res.get("back_indep_rmse_m", res.get("hallway_outbound_bend_pp_m"))
        print(
            f"[{args.part} {i}/{len(jobs)}] END {seq} {mode} r{ridx}: valid={res.get('valid')} "
            f"fail={res.get('event_failed_count')} kf_cov={res.get('kf_coverage_ratio')} dur_cov={res.get('duration_coverage_ratio')} "
            f"val={val} tilt={res.get('map_tilt_deg')} p_lm={res.get('p_landmarks')} "
            f"reg={res.get('reg_accepted')}/{res.get('reg_attempted')}(r={res.get('reg_rank_mean')},lg={res.get('reg_rejected_low_gain')},gw={res.get('reg_gain_weak_mean')}) "
            f"nis={res.get('odom_nis_mean')}(in99={res.get('odom_nis_in99_ratio')}) nees={res.get('gt_trans_nees_mean')}(in99={res.get('gt_trans_nees_in99_ratio')}) "
            f"loss={res.get('marg_info_loss_mean')} trk={res.get('max_active_tracks')} loops={res.get('verified_loops')}",
            flush=True,
        )


if __name__ == "__main__":
    main()
