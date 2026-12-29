#!/usr/bin/env python3
"""Build verified IEEE TIM Stage 2 (v0.7.5) Markdown tables with paired bootstrap CIs,
Wilcoxon signed-rank tests, Holm-Bonferroni correction, strict L1/L2/L3 separation,
same-denominator pass rates, calibration-vs-evaluation split, and full integrity metrics.
"""

import argparse
import json
import math
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np

from tim_stats_report import (
    bootstrap_ci,
    holm_bonferroni,
    paired_wilcoxon_detailed,
    win_tie_loss,
)
from eval_strict_campaign import (
    DEFAULT_BAGS_ROOT,
    build_sequences,
    compute_rpe_and_weak_axis,
    convert_platform_trajectory,
    imu_trajectory,
    read_truth,
    read_tum,
)

CALIB_4 = {
    "exp01_construction_ground_level",
    "exp07_long_corridor",
    "Offroad1_alpha",
    "Tunneling_tunnel4_gamma",
}

NO_GT_2 = {"hallway", "stairs_gamma"}

ALL_19 = [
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
]

U0_COMMON_12 = {
    "exp01_construction_ground_level",
    "exp06_construction_upper_level_3",
    "Offroad1_alpha",
    "Offroad7_gamma",
    "exp07_long_corridor",
    "Tunneling_tunnel1_gamma",
    "Tunneling_tunnel4_gamma",
    "Tunneling_tunnel5_gamma",
    "exp16_attic_to_upper_gallery_2",
    "Urban_Tunnel03",
    "flat_surfaces_aggressive",
    "Inland_Waterways_Long_Alpha",
}

# Audits from gpt6_1.md §2.1 (common-timestamp matched U0, 1x, pfn=3/it=4 protocol)
U0_REF_RMSE = {
    "exp01_construction_ground_level": 0.057581,
    "exp06_construction_upper_level_3": 0.063802,
    "Offroad1_alpha": 0.122869,
    "Offroad7_gamma": 0.152650,
    "exp07_long_corridor": 0.085372,
    "Tunneling_tunnel1_gamma": 0.401621,
    "Tunneling_tunnel4_gamma": 0.158952,
    "Tunneling_tunnel5_gamma": 0.178270,
    "exp16_attic_to_upper_gallery_2": 206.3669,
    "Urban_Tunnel03": 1237.31,
    "flat_surfaces_aggressive": 1246.81,
    "Inland_Waterways_Long_Alpha": 166.13,
}

ABL_MODES = [
    ("v075_a0_v0618", "A0 `v0.6.18` 等价"),
    ("v075_a1_m15", "A1 `+M1.5` 相关传播"),
    ("v075_a2_m4", "A2 `+M4(C2)` 等立体角"),
    ("v075_a3_m5", "A3 `+M5(E)` 弱子空间抽稀"),
    ("v075_a4_m6", "A4 `+M6` 风险门/旁路"),
    ("v075_default", "A5 `+M7` 完整性 (Full)"),
]

ABL_SEQS = [
    "exp01_construction_ground_level",
    "exp06_construction_upper_level_3",
    "exp07_long_corridor",
    "Offroad1_alpha",
    "Tunneling_tunnel4_gamma",
    "hallway",
    "Shield_tunnel6_gamma",
    "Urban_Tunnel03",
    "stairs_gamma",
]


def _fmt(v: Optional[float], nd: int = 4) -> str:
    if v is None or not isinstance(v, (int, float)) or not math.isfinite(float(v)):
        return "-"
    f = float(v)
    if abs(f) >= 100.0:
        return f"{f:.1f}"
    return f"{f:.{nd}f}"


def _primary(r: dict) -> Optional[float]:
    if r.get("sequence") == "hallway":
        return r.get("hallway_outbound_bend_pp_m")
    return r.get("back_indep_rmse_m")


def _load_rows(path: Optional[Path]) -> List[dict]:
    if not path or not path.is_file():
        return []
    data = json.loads(path.read_text(encoding="utf-8"))
    return data if isinstance(data, list) else [data]


def _pct(v: Optional[float]) -> str:
    if v is None or not isinstance(v, (int, float)) or not math.isfinite(float(v)):
        return "-"
    return f"{100.0 * float(v):.2f}%"


def _enrich_rpe_and_weak_axis(row: dict, results_json_path: Path, sequences: dict) -> dict:
    """Compute missing RPE (1s / 10m) and weak-axis RMSE in memory without modifying source JSONs."""
    if row.get("rpe_1s_m") is not None or row.get("weak_axis_rmse_m") is not None:
        return row
    seq = row.get("sequence")
    if not seq or seq in NO_GT_2 or seq not in sequences:
        return row
    _, _, gt_path, transform_name, gap, sparse, _ = sequences[seq]
    if gt_path is None or not Path(gt_path).is_file():
        return row
    mode = row.get("mode", "v075_default")
    run_idx = row.get("run", 1)
    matches = sorted(results_json_path.parent.glob(f"{seq}__ikdtree__{mode}__r{run_idx}__*"))
    if not matches:
        return row
    run_dir = matches[0]
    front_tum = run_dir / "trajectories/fastlio_frontend_lidar.tum"
    back_tum = run_dir / "trajectories/pgo_final_lidar.tum"
    kf_csv = run_dir / "keyframes.csv"
    if not front_tum.is_file() or not back_tum.is_file() or not kf_csv.is_file():
        return row
    raw_link = run_dir / "raw_logs"
    created_link = False
    try:
        truth, _ = read_truth(gt_path)
        front_t = read_tum(front_tum)
        back_t = read_tum(back_tum)
        if not raw_link.exists():
            raw_link.symlink_to(run_dir)
            created_link = True
        _, back_imu = imu_trajectory(run_dir, front_t, back_t)
        if transform_name != "none":
            back_imu = convert_platform_trajectory(back_imu, transform_name)
        enriched = dict(row)
        enriched.update(
            compute_rpe_and_weak_axis(
                back_imu,
                truth,
                gap=gap,
                sparse=sparse,
                pose_cov6_csv=run_dir / "pgo_final_pose_cov6.csv",
            )
        )
        return enriched
    except Exception:
        return row
    finally:
        if created_link and raw_link.is_symlink():
            raw_link.unlink()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--full19", type=Path, required=True, help="results_v075_full19.json")
    parser.add_argument("--ablation", type=Path, required=True, help="results_v075_ablation.json")
    parser.add_argument("--calibration", type=Path, default=None, help="pl_calibration.json")
    parser.add_argument("--bags-root", type=Path, default=DEFAULT_BAGS_ROOT, help="Root directory for GT files")
    parser.add_argument("--out", type=Path, required=True, help="Output Markdown path")
    args = parser.parse_args()

    sequences = build_sequences(args.bags_root)
    full_rows = [_enrich_rpe_and_weak_axis(r, args.full19, sequences) for r in _load_rows(args.full19)]
    abl_rows = _load_rows(args.ablation)
    cal = json.loads(args.calibration.read_text(encoding="utf-8")) if (args.calibration and args.calibration.is_file()) else None

    full_by_seq: Dict[str, dict] = {r["sequence"]: r for r in full_rows}
    abl_map: Dict[tuple, dict] = {}
    for r in abl_rows:
        abl_map[(r["sequence"], r["mode"])] = r
    # Reuse A5 (v075_default) directly from full19.
    for r in full_rows:
        abl_map[(r["sequence"], "v075_default")] = r

    lines: List[str] = []

    if cal:
        lines.extend([
            "### 标定参数冻结（严格 4 序列标定集，其余 15 序列零泄漏）",
            "",
            f"- 标定集：`{', '.join(cal['calibration_sequences'])}`",
            f"- 目标风险 `alpha = {cal['alpha']}`，冻结 `k_alpha = {cal['k_alpha']}`",
            f"- 偏差底噪 `B_i (m)`：`weak={cal['biases_m']['weak']}`, `vert={cal['biases_m']['vert']}`, "
            f"`along={cal['biases_m']['along']}`, `lat={cal['biases_m']['lat']}`, `3d={cal['biases_m']['3d']}`",
            "",
        ])

    # Table 1: Full 19 layered comparison + same-denominator pass rates
    lines.extend([
        "## Table 1 — 全 19 序列分层精度与同分母通过率（`v0.7.5` vs `U0`）",
        "",
        "| 序列 | 角色 | GT | U0 (ref) | L1 `FE` | L2 `ON_pub` | L3 `BK` | Δ `BK` vs `FE` | Δ `BK` vs `U0` | RPE 1s / 10m | Weak RMSE | 状态 |",
        "| :--- | :---: | :---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: | ---: | :---: |",
    ])
    bk_vs_u0_a, bk_vs_u0_b = [], []
    bk_vs_fe_a, bk_vs_fe_b = [], []
    pass_19, pass_17_gt, pass_12_u0, pass_12_ref = 0, 0, 0, 0
    for seq in ALL_19:
        r = full_by_seq.get(seq)
        role = "Calib" if seq in CALIB_4 else "Eval"
        has_gt = "No" if seq in NO_GT_2 else "Yes"
        u0 = U0_REF_RMSE.get(seq)
        if not r:
            lines.append(f"| `{seq}` | {role} | {has_gt} | {_fmt(u0)} | - | - | - | - | - | - | - | MISS |")
            continue
        fe = r.get("front_rmse_m")
        onp = r.get("online_published_indep_rmse_m") or r.get("online_indep_rmse_m")
        bk = _primary(r)
        d_fe = f"{100.0*(bk-fe)/max(fe,1e-9):+.2f}%" if (bk is not None and fe is not None and seq not in NO_GT_2) else "-"
        d_u0 = f"{100.0*(bk-u0)/max(u0,1e-9):+.2f}%" if (bk is not None and u0 is not None and seq not in NO_GT_2) else "-"
        if bk is not None and fe is not None and seq not in NO_GT_2 and bk < 100.0 and fe < 100.0:
            bk_vs_fe_a.append(float(bk))
            bk_vs_fe_b.append(float(fe))
        if bk is not None and u0 is not None and seq not in NO_GT_2 and bk < 10000.0:
            bk_vs_u0_a.append(float(bk))
            bk_vs_u0_b.append(float(u0))
        rpe = f"{_fmt(r.get('rpe_1s_m'),3)} / {_fmt(r.get('rpe_10m_m'),3)}"
        wrmse = _fmt(r.get("weak_axis_rmse_m"))
        ok = not r.get("tim_failed", True)
        if ok:
            pass_19 += 1
        if seq not in NO_GT_2 and ok:
            pass_17_gt += 1
        if seq in U0_COMMON_12:
            if ok:
                pass_12_u0 += 1
            if u0 is not None and u0 <= 10.0:
                pass_12_ref += 1
        st = "PASS" if ok else ("UNAVAIL" if r.get("integrity_declared_unavailable") else "FAIL")
        lines.append(
            f"| `{seq}` | {role} | {has_gt} | {_fmt(u0)} | {_fmt(fe)} | {_fmt(onp)} | {_fmt(bk)} "
            f"| {d_fe} | {d_u0} | {rpe} | {wrmse} | {st} |"
        )

    lines.extend([
        "",
        f"**同分母有效定位通过率（严格分开，严禁混排）**：",
        f"- 全部 19 序列（含 2 无 GT + 3 历史未纳入开发集）：**{pass_19}/19 ({100*pass_19/19:.1f}%)**",
        f"- 全部 17 有 GT 序列：**{pass_17_gt}/17 ({100*pass_17_gt/17:.1f}%)**",
        f"- 与上游 `U0` 共同 12 序列：`v0.7.5` = **{pass_12_u0}/12 ({100*pass_12_u0/12:.1f}%)** vs `U0` = **{pass_12_ref}/12 ({100*pass_12_ref/12:.1f}%)**",
    ])
    if bk_vs_fe_a:
        diffs_fe = [100.0 * (a - b) / max(b, 1e-9) for a, b in zip(bk_vs_fe_a, bk_vs_fe_b)]
        lo, hi = bootstrap_ci(diffs_fe, n_boot=1000)
        w, p, mth = paired_wilcoxon_detailed(bk_vs_fe_a, bk_vs_fe_b)
        wtl = win_tie_loss(bk_vs_fe_a, bk_vs_fe_b)
        lines.append(
            f"- 配对 `BK vs FE`（未发散子集 n={len(bk_vs_fe_a)}）：中位 Δ=`{np.median(diffs_fe):+.2f}%` "
            f"`95% CI [{lo:+.2f}%, {hi:+.2f}%]`，W/T/L=`{wtl[0]}/{wtl[1]}/{wtl[2]}`，Wilcoxon `p={p:.4g}` (`{mth}`)"
        )
    if bk_vs_u0_a:
        diffs_u0 = [100.0 * (a - b) / max(b, 1e-9) for a, b in zip(bk_vs_u0_a, bk_vs_u0_b)]
        lo, hi = bootstrap_ci(diffs_u0, n_boot=1000)
        w, p, mth = paired_wilcoxon_detailed(bk_vs_u0_a, bk_vs_u0_b)
        wtl = win_tie_loss(bk_vs_u0_a, bk_vs_u0_b)
        lines.append(
            f"- 配对 `BK vs U0`（共同 GT n={len(bk_vs_u0_a)}）：中位 Δ=`{np.median(diffs_u0):+.2f}%` "
            f"`95% CI [{lo:+.2f}%, {hi:+.2f}%]`，W/T/L=`{wtl[0]}/{wtl[1]}/{wtl[2]}`，Wilcoxon `p={p:.4g}` (`{mth}`)"
        )

    # Table 2: Orthogonal Ablation A0 -> A5
    lines.extend([
        "",
        "## Table 2 — 正交模块消融阶梯（`A0 -> A5`）",
        "",
        "| 序列 | " + " | ".join(lbl for _, lbl in ABL_MODES) + " |",
        "| :--- | " + " | ".join("---:" for _ in ABL_MODES) + " |",
    ])
    for seq in ABL_SEQS:
        cells = []
        for m, _ in ABL_MODES:
            rr = abl_map.get((seq, m))
            if not rr:
                cells.append("-")
            elif seq == "stairs_gamma":
                cells.append(f"emp={rr.get('empty_cloud_kf_count',0)} / av={_pct(rr.get('trusted_availability_ratio'))}")
            else:
                cells.append(_fmt(_primary(rr)))
        lines.append(f"| `{seq}` | " + " | ".join(cells) + " |")

    lines.extend([
        "",
        "### Table 2-B — 消融相对 `A5` 配对统计（Holm–Bonferroni 多重检验校正）",
        "",
        "| 消融 | 共同 GT 序列 | 中位 Δ% | 95% Bootstrap CI | W/T/L | Wilcoxon `p` | `p_holm` |",
        "| :--- | ---: | ---: | :---: | :---: | ---: | ---: |",
    ])
    abl_stats = []
    for m, lbl in ABL_MODES[:-1]:
        av, bv = [], []
        for seq in ABL_SEQS:
            if seq in NO_GT_2:
                continue
            r1 = abl_map.get((seq, m))
            r2 = abl_map.get((seq, "v075_default"))
            if r1 and r2:
                v1, v2 = _primary(r1), _primary(r2)
                if v1 is not None and v2 is not None and v1 < 100.0 and v2 < 100.0:
                    av.append(float(v1))
                    bv.append(float(v2))
        if av:
            dp = [100.0 * (x - y) / max(y, 1e-9) for x, y in zip(av, bv)]
            lo, hi = bootstrap_ci(dp, n_boot=1000)
            _, pv, mth = paired_wilcoxon_detailed(av, bv)
            wtl = win_tie_loss(av, bv)
            abl_stats.append((lbl, len(av), float(np.median(dp)), lo, hi, wtl, pv, mth))
        else:
            abl_stats.append((lbl, 0, None, None, None, (0, 0, 0), 1.0, "-"))
    ph = holm_bonferroni([e[6] for e in abl_stats])
    for (lbl, nc, md, lo, hi, wtl, pv, mth), p_h in zip(abl_stats, ph):
        if nc:
            lines.append(
                f"| {lbl} | {nc} | {md:+.2f}% | [{lo:+.2f}%, {hi:+.2f}%] | "
                f"{wtl[0]}/{wtl[1]}/{wtl[2]} | {pv:.4g} ({mth}) | {p_h:.4g} |"
            )
        else:
            lines.append(f"| {lbl} | 0 | - | - | - | - | - |")

    # Table 3: Uncertainty Calibration & Integrity Metrics
    lines.extend([
        "",
        "## Table 3 — 不确定度校准与定位完整性（全 19 序列，`AL = 2.0 m`）",
        "",
        "| 序列 | 角色 | L-NEES (95% 2s) | W-NEES (95% 2s) | L-NLL | Trusted Avail | Outage (s) | Recov | HMI (2m) | MAR | FAR | Lead (s) | PL Exc 3D/W |",
        "| :--- | :---: | :---: | :---: | ---: | ---: | ---: | :---: | ---: | ---: | ---: | ---: | :---: |",
    ])
    for seq in ALL_19:
        r = full_by_seq.get(seq)
        if not r:
            continue
        role = "Calib" if seq in CALIB_4 else "Eval"
        ln = f"{_fmt(r.get('gt_leverarm_nees_mean'),2)} ({_pct(r.get('gt_leverarm_nees_in95_two_sided'))})" if r.get("gt_leverarm_nees_mean") is not None else "-"
        wn = f"{_fmt(r.get('gt_weak_axis_nees_mean'),2)} ({_pct(r.get('gt_weak_axis_nees_in95_two_sided'))})" if r.get("gt_weak_axis_nees_mean") is not None else "-"
        nll = _fmt(r.get("gt_leverarm_nll_mean"), 2)
        tav = _pct(r.get("trusted_availability_ratio"))
        out_s = _fmt(r.get("outage_total_s"), 1)
        rec = _pct(r.get("recovery_rate")) if r.get("unavail_episodes", 0) > 0 else "n/a"
        hmi = _pct(r.get("hmi_rate_2m"))
        mar = _pct(r.get("missed_alarm_rate_2m"))
        far = _pct(r.get("false_alarm_rate_2m"))
        lead = _fmt(r.get("warning_lead_time_2m_s") if r.get("warning_lead_time_2m_s") is not None else r.get("kinematic_warning_lead_time_s"), 2)
        ple = f"{_pct(r.get('pl_exceed_3d_rate'))} / {_pct(r.get('pl_exceed_weak_rate'))}"
        lines.append(
            f"| `{seq}` | {role} | {ln} | {wn} | {nll} | {tav} | {out_s} | {rec} | {hmi} | {mar} | {far} | {lead} | {ple} |"
        )

    # Table 3-B: Risk-Availability Curve aggregated over GT sequences
    lines.extend([
        "",
        "### Table 3-B — 风险—可用性曲线（Eval 有 GT 序列平均，剔除 4 条标定集）",
        "",
        "| Alert Limit (m) | Mean HMI (3D) | Mean MAR (3D) | Mean FAR (3D) | Mean Trusted Avail | Mean HMI (Weak) |",
        "| ---: | ---: | ---: | ---: | ---: | ---: |",
    ])
    for al in (0.2, 0.5, 1.0, 2.0, 5.0):
        es = []
        for seq in ALL_19:
            if seq in CALIB_4 or seq in NO_GT_2:
                continue
            r = full_by_seq.get(seq)
            if not r:
                continue
            for pt in r.get("risk_availability_curve", []):
                if abs(float(pt["alert_limit_m"]) - al) < 1e-6:
                    es.append(pt)
                    break
        if es:
            lines.append(
                f"| {al:.1f} | {_pct(float(np.mean([e['hmi_3d'] for e in es])))} "
                f"| {_pct(float(np.mean([e['mar_3d'] for e in es])))} "
                f"| {_pct(float(np.mean([e['far_3d'] for e in es])))} "
                f"| {_pct(float(np.mean([e['trusted_avail_3d'] for e in es])))} "
                f"| {_pct(float(np.mean([e['hmi_weak'] for e in es])))} |"
            )

    # Table 4: Runtime & Memory
    lines.extend([
        "",
        "## Table 4 — 1.0× 实时运行时、内存与保真旁路遥测",
        "",
        "| 序列 | FE p50/p90/p99 (ms) | PGO p50/p90 (ms) | Peak RSS (MB) | Valid LiDAR Cov | Empty KF | Bypass (`fm`/`ent`/`ext`) | Risk Rej (LP/PL/RB) |",
        "| :--- | :---: | :---: | ---: | ---: | ---: | :---: | :---: |",
    ])
    for seq in ALL_19:
        r = full_by_seq.get(seq)
        if not r:
            continue
        fe_t = f"{_fmt(r.get('fe_total_p50_ms'),1)}/{_fmt(r.get('fe_total_p90_ms'),1)}/{_fmt(r.get('fe_total_p99_ms'),1)}"
        pgo_t = f"{_fmt(r.get('pgo_kf_p50_ms'),2)}/{_fmt(r.get('pgo_kf_p90_ms'),2)}"
        rss = _fmt(r.get("peak_rss_mb"), 0)
        vlc = _pct(r.get("valid_lidar_update_cov_ratio"))
        ekf = str(r.get("empty_cloud_kf_count", 0))
        byp = f"{r.get('fidelity_mode','-')}/{r.get('fidelity_enter_count','-')}/{r.get('fidelity_exit_count','-')}"
        rsk = f"{r.get('loop_rejected_risk','-')}/{r.get('plane_rejected_risk','-')}/{r.get('loop_rolled_back','-')}"
        lines.append(f"| `{seq}` | {fe_t} | {pgo_t} | {rss} | {vlc} | {ekf} | {byp} | {rsk} |")

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"WROTE {args.out} ({len(lines)} lines)")


if __name__ == "__main__":
    main()
