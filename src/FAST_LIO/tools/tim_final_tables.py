#!/usr/bin/env python3
"""Build unified IEEE TIM Phase 5 final Tables I-IX and CSV exports (zero hardcoded local paths)."""

import argparse
import csv
import json
import math
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np

from tim_stats_report import (
    bootstrap_ci,
    holm_bonferroni,
    paired_wilcoxon_detailed,
    primary_metric,
    win_tie_loss,
)

CORE_10 = [
    "exp01_construction_ground_level",
    "exp06_construction_upper_level_3",
    "exp07_long_corridor",
    "Offroad1_alpha",
    "Tunneling_tunnel1_gamma",
    "Tunneling_tunnel4_gamma",
    "Tunneling_tunnel5_gamma",
    "Shield_tunnel6_gamma",
    "Shield_tunnel1_gamma",
    "hallway",
]

EXTENDED_9 = [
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

ALL_19 = CORE_10 + EXTENDED_9

T6_PARITY_6 = [
    "exp01_construction_ground_level",
    "exp07_long_corridor",
    "Offroad1_alpha",
    "Tunneling_tunnel5_gamma",
    "Shield_tunnel1_gamma",
    "hallway",
]

LADDER_SEQS = [
    "Tunneling_tunnel1_gamma",
    "Tunneling_tunnel4_gamma",
    "Tunneling_tunnel5_gamma",
    "Offroad1_alpha",
    "exp01_construction_ground_level",
    "exp07_long_corridor",
    "hallway",
    "exp16_attic_to_upper_gallery_2",
]

T3_SEQS = [
    "Tunneling_tunnel5_gamma",
    "Tunneling_tunnel4_gamma",
    "Tunneling_tunnel1_gamma",
]

OFFICIAL_FASTLIO2 = {
    "Tunneling_tunnel1_gamma": 1.16,
    "Tunneling_tunnel4_gamma": 0.15,
    "Tunneling_tunnel5_gamma": 0.27,
}

DATASET_META = {
    "exp01_construction_ground_level": ("Hilti 2022", "Hesai XT-32", "Total station CP (sparse)", "Normal ctrl", 530),
    "exp06_construction_upper_level_3": ("Hilti 2022", "Hesai XT-32", "Total station CP (sparse)", "Normal ctrl", 348),
    "exp07_long_corridor": ("Hilti 2022", "Hesai XT-32", "Total station CP (sparse)", "Long corridor", 303),
    "Offroad1_alpha": ("GEODE α", "VLP-16", "RTK-INS", "Normal ctrl", 957),
    "Tunneling_tunnel1_gamma": ("GEODE γ", "Livox Avia", "Leica ~3 Hz", "Curved tunnel", 478),
    "Tunneling_tunnel4_gamma": ("GEODE γ", "Livox Avia", "Leica ~3 Hz", "Curved tunnel", 490),
    "Tunneling_tunnel5_gamma": ("GEODE γ", "Livox Avia", "Leica ~3 Hz", "Curved tunnel", 455),
    "Shield_tunnel6_gamma": ("GEODE γ", "Livox Avia", "Leica ~3 Hz", "Pure shield (null-space)", 583),
    "Shield_tunnel1_gamma": ("GEODE γ", "Livox Avia", "Leica ~3 Hz", "Pure shield (null-space)", 1510),
    "hallway": ("Self-collected", "Livox Mid-360", "None (bend pp)", "Corridor loop", 904),
    "Offroad7_gamma": ("GEODE γ", "Livox Avia", "RTK-INS", "Normal ext", 475),
    "exp16_attic_to_upper_gallery_2": ("Hilti 2022", "Hesai XT-32", "Dense IMU GT", "High-dynamic", 397),
    "bridge01": ("GEODE α", "VLP-16", "RTK-INS", "Open bridge", 444),
    "flat_surfaces_smooth": ("GEODE γ", "Livox Avia", "Mocap/LiDAR", "Flat planar", 198),
    "flat_surfaces_aggressive": ("GEODE γ", "Livox Avia", "Mocap/LiDAR", "Flat planar (agg.)", 198),
    "Urban_Tunnel01": ("GEODE α", "VLP-16", "Leica/INS", "Urban tunnel", 452),
    "Urban_Tunnel03": ("GEODE α", "VLP-16", "Leica/INS", "Urban tunnel", 769),
    "Inland_Waterways_Long_Alpha": ("GEODE α", "VLP-16", "RTK-INS", "Long waterway", 1945),
    "stairs_gamma": ("GEODE γ", "Livox Avia", "None", "Stairs runtime", 973),
}

NO_GT_SEQS = {"hallway", "stairs_gamma"}
GT_CORE_9 = [s for s in CORE_10 if s not in NO_GT_SEQS]
GT_ALL_17 = [s for s in ALL_19 if s not in NO_GT_SEQS]

SCENE_CATEGORIES = [
    ("Normal ctrl", ["exp01_construction_ground_level", "exp06_construction_upper_level_3", "Offroad1_alpha", "Offroad7_gamma"]),
    ("Corridor", ["exp07_long_corridor", "hallway"]),
    ("Curved tunnel", ["Tunneling_tunnel1_gamma", "Tunneling_tunnel4_gamma", "Tunneling_tunnel5_gamma"]),
    ("Pure shield (null-space)", ["Shield_tunnel6_gamma", "Shield_tunnel1_gamma"]),
    ("Extreme stress", ["exp16_attic_to_upper_gallery_2", "bridge01", "flat_surfaces_smooth", "flat_surfaces_aggressive", "Urban_Tunnel01", "Urban_Tunnel03", "Inland_Waterways_Long_Alpha"]),
]

ODOM_SOTA = [
    ("point_lio", "Point-LIO"),
    ("dlio", "DLIO"),
    ("kiss_icp", "KISS-ICP v0.3.0"),
    ("genz_icp", "GenZ-ICP"),
    ("coin_lio", "COIN-LIO"),
]
SLAM_SOTA = [
    ("lio_sam", "LIO-SAM"),
    ("voxel_slam", "Voxel-SLAM"),
]

ABLATIONS = [
    ("tim_a1_nostruct", "A1 无结构 (`enable_plane/cyl=false`)"),
    ("tim_a2_legacy", "A2 `legacy_anchored`"),
    ("tim_a3_nobridge", "A3 无配准桥 (`bridge=false`)"),
    ("tim_a4_rank1", "A4 秩门关闭 (`reg_min_rank=1`)"),
    ("tim_a5_noloop", "A5 回环关闭 (`loop=false`)"),
    ("tim_a6_old_s8", "A6 旧 S8 启发式开启"),
    ("tim_a7_nomucov", "A7 μ 耦合协方差关闭 *(diag)*"),
    ("tim_a8_gaingate", "A8 增益门开启 (`gain>=0.05`) *(diag)*"),
]

CONSISTENCY_GROUPS = [
    ("良定闭环 / 常规控制", ["exp01_construction_ground_level", "exp06_construction_upper_level_3", "Offroad1_alpha", "Offroad7_gamma", "hallway"]),
    ("弱曲率走廊 / 弯曲隧道", ["exp07_long_corridor", "Tunneling_tunnel1_gamma", "Tunneling_tunnel4_gamma", "Tunneling_tunnel5_gamma"]),
    ("绝对不可观零空间 / 极端退化", ["Shield_tunnel6_gamma", "Shield_tunnel1_gamma", "exp16_attic_to_upper_gallery_2", "bridge01", "flat_surfaces_smooth", "flat_surfaces_aggressive", "Urban_Tunnel01", "Urban_Tunnel03", "Inland_Waterways_Long_Alpha", "stairs_gamma"]),
]

LADDER_ATTR = {
    "Offroad1_alpha": "`gravity` 单独引入 +340%（`0.1368→0.6025`, tilt `1.90°`）；回环拉回 `0.1620`",
    "Tunneling_tunnel4_gamma": "`gravity`（+32%, tilt `3.73°`）+ 无回环结构叠加（`0.3386`, tilt `15.85°`）",
    "Tunneling_tunnel1_gamma": "`gravity` 引入 `9.87°` 倾斜，`mucov`→`12.77°`，无回环结构→`0.4944`",
    "Tunneling_tunnel5_gamma": "`mu_ieskf_decouple_en` 前端 +17%；回环拉回至 `1.5229`",
    "exp01_construction_ground_level": "全程稳定 `0.056–0.059 m`",
    "exp07_long_corridor": "结构先验净增益 −10.4%（`0.0737→0.0660`）",
    "hallway": "`gravity` 校直贡献 −68%（`4.19→1.34`）；结构+回环再压至 `0.528`",
    "exp16_attic_to_upper_gallery_2": "`mu_ieskf_decouple_en` 高动态前端发散 `6.7×`（`23.25→155.42`）",
}


def load_json_rows(path: Optional[Path]) -> List[dict]:
    if not path or not path.is_file():
        return []
    data = json.loads(path.read_text(encoding="utf-8"))
    return data if isinstance(data, list) else [data]


def group_rows(rows: List[dict]) -> Dict[Tuple[str, str], List[dict]]:
    grouped: Dict[Tuple[str, str], List[dict]] = defaultdict(list)
    for r in rows:
        grouped[(r["sequence"], r["mode"])].append(r)
    return grouped


def load_p4_rows(p4_dir: Path) -> Dict[Tuple[str, str], List[dict]]:
    all_rows: List[dict] = []
    for name in (
        "results_tim_main.json",
        "results_tim_ext_smoke.json",
        "results_tim_baseline.json",
        "results_tim_noloop_ext.json",
        "results_tim_ablation.json",
    ):
        all_rows.extend(load_json_rows(p4_dir / name))
    return group_rows(all_rows)


def load_runtime_rows(p4_dir: Path) -> Dict[str, dict]:
    return {r["sequence"]: r for r in load_json_rows(p4_dir / "results_tim_runtime.json")}


def load_sota_runs(sota_dir: Path, algo: str, seq: str, run_ids: List[str]) -> List[dict]:
    out = []
    for rid in run_ids:
        sp = sota_dir / algo / seq / rid / "summary.json"
        if not sp.is_file():
            continue
        d = json.loads(sp.read_text(encoding="utf-8"))
        if d.get("status") == "ok":
            dc = d.get("dur_cov")
            if dc is None:
                tum = sp.parent / "traj_imu.tum"
                bag_dur = d.get("bag_duration_s")
                if tum.is_file() and bag_dur:
                    try:
                        ls = [ln for ln in tum.read_text().splitlines() if ln.strip()]
                        if len(ls) >= 2:
                            dc = (float(ls[-1].split()[0]) - float(ls[0].split()[0])) / max(float(bag_dur), 1e-3)
                        else:
                            dc = 0.0
                    except Exception:
                        dc = 0.0
                else:
                    dc = 0.0
            d["dur_cov"] = float(dc)
            rmse = d.get("rmse_m")
            d["tim_failed"] = bool(
                d["dur_cov"] < 0.80
                or d.get("gross_divergence", False)
                or (rmse is not None and rmse > 10.0)
            )
        elif d.get("status") == "not_applicable":
            d["tim_failed"] = False
        else:
            d["tim_failed"] = True
        out.append(d)
    return out


def _ours_vals(grouped, seq: str, mode: str) -> Tuple[List[float], int, int, List[dict]]:
    rs = grouped.get((seq, mode), [])
    if not rs:
        return [], 0, 0, []
    valid = [r for r in rs if r.get("valid")]
    vals = [primary_metric(r) for r in valid if math.isfinite(primary_metric(r))]
    fails = sum(1 for r in rs if r.get("tim_failed"))
    return vals, fails, len(rs), rs


def mean_or_none(rs: List[dict], key: str) -> Optional[float]:
    vs = [float(r[key]) for r in rs if r.get(key) is not None and math.isfinite(float(r[key]))]
    return float(np.mean(vs)) if vs else None


def fmt_ours_cell(grouped, seq: str, mode: str, with_ci: bool = False) -> str:
    vals, fails, ntot, rs = _ours_vals(grouped, seq, mode)
    if ntot == 0:
        return "-"
    if seq == "stairs_gamma":
        ok = sum(1 for r in rs if r.get("valid"))
        dc = mean_or_none([r for r in rs if r.get("valid")], "duration_coverage_ratio")
        dc_s = f", dur={dc:.2f}" if dc is not None else ""
        status = "OK" if (ok == ntot and fails == 0) else "FAIL"
        return f"no-GT {status} ({ok}/{ntot}{dc_s})"
    if not vals:
        return f"INV ({fails}/{ntot})"
    mu = float(np.mean(vals))
    if len(vals) == 1:
        ft = " **F**" if fails > 0 else ""
        return f"{mu:.4f}{ft}" if mu < 100 else f"{mu:.1f}{ft}"
    sd = float(np.std(vals, ddof=1))
    w = float(np.max(vals))
    ft = " **F**" if fails > 0 else ""
    base = f"{mu:.4f}±{sd:.4f} ({w:.4f}){ft}" if mu < 100 else f"{mu:.1f}±{sd:.1f}{ft}"
    if with_ci:
        lo, hi = bootstrap_ci(vals, n_boot=1000)
        return f"{base} [{lo:.4f}, {hi:.4f}]"
    return base


def fmt_sota_cell(runs: List[dict], seq: str, is_core: bool) -> str:
    if not runs:
        return "-"
    if all(r.get("status") == "not_applicable" for r in runs):
        return "N/A"
    ok = [r for r in runs if r.get("status") == "ok"]
    fails = sum(1 for r in runs if r.get("tim_failed"))
    ad = " *(A)*" if any(r.get("adapted") for r in runs) else ""
    if seq in NO_GT_SEQS:
        if not ok:
            return f"CRASH{ad}"
        dc = float(np.mean([r["dur_cov"] for r in ok]))
        return f"no-GT {'FAIL' if fails else 'OK'} (dur={dc:.2f}){ad}"
    if not ok:
        return f"CRASH ({fails}/{len(runs)}){ad}"
    rmses = [float(r["rmse_m"]) for r in ok if r.get("rmse_m") is not None]
    if not rmses:
        return f"NO-MATCH{ad}"
    mu = float(np.mean(rmses))
    ft = " **F**" if fails > 0 else ""
    if is_core and len(rmses) >= 2:
        sd = float(np.std(rmses, ddof=1))
        return f"{mu:.3f}±{sd:.3f}{ft}{ad}" if mu < 100 else f"{mu:.1f}±{sd:.1f}{ft}{ad}"
    return f"{mu:.4f}{ft}{ad}" if mu < 100 else f"{mu:.1f}{ft}{ad}"


def write_csv(path: Path, header: List[str], rows: List[List[object]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(header)
        w.writerows(rows)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--p4-dir", type=Path, required=True, help="Directory with results_tim_*.json")
    parser.add_argument("--sota-dir", type=Path, required=True, help="Directory with <algo>/<seq>/<run>/summary.json")
    parser.add_argument("--out", type=Path, required=True, help="Output Markdown path")
    parser.add_argument("--version-label", default="v0.5.8")
    parser.add_argument("--t2-ladder", type=Path, default=None)
    parser.add_argument("--t3-geode", type=Path, default=None)
    parser.add_argument("--t3-ours-avia", type=Path, default=None)
    parser.add_argument("--rt-1x-baseline", type=Path, default=None)
    parser.add_argument("--sota-1x-run-id", default="run_1x")
    parser.add_argument("--csv-dir", type=Path, default=None)
    args = parser.parse_args()

    grouped = load_p4_rows(args.p4_dir)
    rt_map = load_runtime_rows(args.p4_dir)
    ladder_g = group_rows(load_json_rows(args.t2_ladder))
    t3_bl_g = group_rows(load_json_rows(args.t3_geode))
    t3_ours_g = group_rows(load_json_rows(args.t3_ours_avia))
    bl_1x_map = {r["sequence"]: r for r in load_json_rows(args.rt_1x_baseline)}
    ver = args.version_label

    lines: List[str] = [
        f"# IEEE TIM Phase 5 终版收口实验总表（冻结基线 `{ver}`）",
        "",
        f"- **冻结算法**：`FAST_LIO_SAM {ver}`（核心算法 C++ 与默认 YAML 相对 `v0.5.7` 逐字节一致；仅合入零行为变化计时遥测与评测/统计工具链）。",
        "- **硬件与环境**：AMD Custom APU 0405（8 逻辑核）、14 GiB RAM、Ubuntu 20.04、ROS Noetic。",
        "- **统一口径**：IMU `body` 坐标系、独立 3D `SE(3)` Umeyama 对齐、`hallway` 使用往返弯曲峰峰值（主指标去程 `bend_pp_m`）；失败门控 `FAIL`：`status != ok`、`RMSE > 10.0 m`、`dur_cov < 0.80` 或 `gross_divergence`。",
        "- **统计规范**：Core 10 `tim_default` 5 遍，95% CI 为 `1000` 次 percentile bootstrap（`seed=42`）；Extended 9 为 1 遍压力测试（不作重复性统计）；Wilcoxon 双侧检验明确标注 `exact` / `approx`，跨对比统一施加 **Holm–Bonferroni** 校正（`p_holm`）；`Win/Tie/Loss` 使用 `1%` 相对容差。",
        "- **外部 SOTA 复用**：源自物理隔离工作区（Core 10 × 3 遍、Extended 9 × 1 遍）；凡使用格式/时间戳/IMU 桥接均标 `*(A)*`。",
        "",
        "## Table I — 19 序列数据集清单（Core 10 + Extended 9）",
        "",
        "| 分组 | 序列 | 数据集 | 传感器 | 时长 (s) | 真值类型 | 角色 | 名义 KF |",
        "| :---: | :--- | :---: | :---: | ---: | :--- | :--- | ---: |",
    ]

    for grp, slist in [("Core 10", CORE_10), ("Ext 9", EXTENDED_9)]:
        for s in slist:
            ds, sensor, gt, role, nom_kf = DATASET_META[s]
            dur = "-"
            for m in ("tim_default", "tim_baseline", "tim_noloop"):
                dval = mean_or_none(grouped.get((s, m), []), "bag_dur_s")
                if dval is not None:
                    dur = f"{dval:.1f}"
                    break
            lines.append(f"| {grp} | `{s}` | {ds} | {sensor} | {dur} | {gt} | {role} | {nom_kf} |")

    # Table II — Main Table
    lines.extend([
        "",
        "## Table II — 本方法主表（`tim_default` vs `no-loop` vs `FAST-LIO2` baseline）",
        "",
        "> Core 10：`tim_default` 5 遍 `mean ± std (worst) [95% CI]`，`tim_a5_noloop` / `tim_baseline` 3 遍；Extended 9：各 1 遍压力测试。`exp07_long_corridor` 脚注：关闭跨段配准桥（A3）时为 `0.0588 m`。",
        "",
        "| 序列 | 分组 | `tim_default` (Ours, SLAM) | `tim_noloop` (Ours, Odom) | `tim_baseline` (FAST-LIO2) | Δ vs baseline | `p_lm` / `fail` |",
        "| :--- | :---: | :---: | :---: | :---: | ---: | :---: |",
    ])

    main_def, main_bl, main_nl = {}, {}, {}
    t2_csv_rows = []
    for s in ALL_19:
        grp = "Core" if s in CORE_10 else "Ext"
        nl_mode = "tim_a5_noloop" if s in CORE_10 else "tim_noloop"
        v_def, _, _, rs_def = _ours_vals(grouped, s, "tim_default")
        v_nl, _, _, _ = _ours_vals(grouped, s, nl_mode)
        v_bl, _, _, _ = _ours_vals(grouped, s, "tim_baseline")
        delta = "-"
        pct_num = ""
        if v_def and v_bl:
            mu_d, mu_b = float(np.mean(v_def)), float(np.mean(v_bl))
            main_def[s], main_bl[s] = mu_d, mu_b
            if v_nl:
                main_nl[s] = float(np.mean(v_nl))
            pct = 100.0 * (mu_d - mu_b) / max(mu_b, 1e-9)
            delta = f"{pct:+.1f}%"
            pct_num = f"{pct:.2f}"
        elif v_def and v_nl:
            main_def[s], main_nl[s] = float(np.mean(v_def)), float(np.mean(v_nl))
        plm = mean_or_none(rs_def, "p_landmarks")
        evf = sum(int(r.get("event_failed_count", 0)) for r in rs_def)
        pf_str = f"{int(plm) if plm is not None else '-'} / {evf}"
        s_label = f"`{s}`*" if s == "exp07_long_corridor" else f"`{s}`"
        lines.append(
            f"| {s_label} | {grp} | {fmt_ours_cell(grouped, s, 'tim_default', with_ci=(s in CORE_10))} "
            f"| {fmt_ours_cell(grouped, s, nl_mode)} | {fmt_ours_cell(grouped, s, 'tim_baseline')} | {delta} | {pf_str} |"
        )
        t2_csv_rows.append([
            s, grp,
            f"{np.mean(v_def):.6f}" if v_def else "",
            f"{np.std(v_def, ddof=1):.6f}" if len(v_def) > 1 else "",
            f"{np.mean(v_nl):.6f}" if v_nl else "",
            f"{np.mean(v_bl):.6f}" if v_bl else "",
            pct_num,
            int(plm) if plm is not None else "",
            evf,
        ])

    lines.append("")
    for scope_lbl, scope_set in [("Core-9 有 GT", set(GT_CORE_9)), ("All-17 有 GT", set(GT_ALL_17))]:
        for cmp_lbl, ref_dict in [("`tim_baseline`", main_bl), ("`tim_noloop`", main_nl)]:
            common = sorted(set(main_def) & set(ref_dict) & scope_set)
            if not common:
                continue
            av = [main_def[s] for s in common]
            bv = [ref_dict[s] for s in common]
            w, p, mth = paired_wilcoxon_detailed(av, bv)
            md = float(np.median([x - y for x, y in zip(av, bv)]))
            mdp = float(np.median([100.0 * (x - y) / max(abs(y), 1e-9) for x, y in zip(av, bv)]))
            wtl = win_tie_loss(av, bv)
            lines.append(
                f"- **Wilcoxon（`tim_default` vs {cmp_lbl}, {scope_lbl}, n={len(common)}）**："
                f"中位差 `{md:+.4f} m` (`{mdp:+.1f}%`)，`W/T/L = {wtl[0]}/{wtl[1]}/{wtl[2]}`，`W={w:.2f}`，`p={p:.4g}` (`{mth}`)。"
            )

    # Table III — Unified Two-Layer SOTA Comparison
    lines.extend([
        "",
        "## Table III — 两层统一协议 SOTA 横向对比",
        "",
        "> 说明：`Voxel-SLAM` 在 `T5`/`Shield6` 等序列的 `F` 经 `1.0×` 实测确认为上游确定性 `system_reset`（`dur_cov=0.38–0.47`，非回放倍速假象，详见 Table IX）。与 GEODE 官方 Table 5 的协议差异见附录 Table VIII。",
        "",
        "### III-A 纯里程计层（无回环，单位：`m`）",
        "",
        f"| 序列 | FAST-LIO2 (baseline) | Point-LIO | DLIO | KISS-ICP v0.3.0 | GenZ-ICP | COIN-LIO | Ours (`{ver} no-loop`) |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ])
    sota_means: Dict[str, Dict[str, float]] = defaultdict(dict)
    sota_fail_stats: Dict[str, Tuple[int, int]] = defaultdict(lambda: (0, 0))
    for s in ALL_19:
        is_c = s in CORE_10
        rids = ["run1", "run2", "run3"] if is_c else ["run1"]
        nl_mode = "tim_a5_noloop" if is_c else "tim_noloop"
        row = [f"`{s}`", fmt_ours_cell(grouped, s, "tim_baseline")]
        v_bl, f_bl, n_bl, _ = _ours_vals(grouped, s, "tim_baseline")
        if s in GT_ALL_17:
            a, b = sota_fail_stats["tim_baseline"]
            sota_fail_stats["tim_baseline"] = (a + f_bl, b + n_bl)
            if v_bl:
                sota_means["tim_baseline"][s] = float(np.mean(v_bl))
        for algo, _ in ODOM_SOTA:
            rs = load_sota_runs(args.sota_dir, algo, s, rids)
            row.append(fmt_sota_cell(rs, s, is_c))
            if s in GT_ALL_17 and rs and not all(r.get("status") == "not_applicable" for r in rs):
                a, b = sota_fail_stats[algo]
                sota_fail_stats[algo] = (a + sum(1 for r in rs if r.get("tim_failed")), b + len(rs))
                ok_v = [float(r["rmse_m"]) for r in rs if r.get("status") == "ok" and r.get("rmse_m") is not None]
                if ok_v:
                    sota_means[algo][s] = float(np.mean(ok_v))
        row.append(fmt_ours_cell(grouped, s, nl_mode))
        v_nl, f_nl, n_nl, _ = _ours_vals(grouped, s, nl_mode)
        if s in GT_ALL_17:
            a, b = sota_fail_stats["ours_noloop"]
            sota_fail_stats["ours_noloop"] = (a + f_nl, b + n_nl)
            if v_nl:
                sota_means["ours_noloop"][s] = float(np.mean(v_nl))
        elif s == "hallway" and v_nl:
            sota_means["ours_noloop"][s] = float(np.mean(v_nl))
        lines.append("| " + " | ".join(row) + " |")

    lines.extend([
        "",
        "### III-B SLAM 层（带回环 / 全局优化，单位：`m`）",
        "",
        f"| 序列 | LIO-SAM | Voxel-SLAM (`traj_gba`) | Voxel-SLAM (在线 odom) | Ours (`{ver} default`) |",
        "| :--- | :---: | :---: | :---: | :---: |",
    ])
    for s in ALL_19:
        is_c = s in CORE_10
        rids = ["run1", "run2", "run3"] if is_c else ["run1"]
        rs_ls = load_sota_runs(args.sota_dir, "lio_sam", s, rids)
        rs_vs = load_sota_runs(args.sota_dir, "voxel_slam", s, rids)
        vs_odom_vals = [float(r["odom_rmse_m"]) for r in rs_vs if r.get("status") == "ok" and r.get("odom_rmse_m") is not None]
        vs_odom_s = f"{float(np.mean(vs_odom_vals)):.3f}" if vs_odom_vals else "-"
        lines.append(
            f"| `{s}` | {fmt_sota_cell(rs_ls, s, is_c)} | {fmt_sota_cell(rs_vs, s, is_c)} | {vs_odom_s} | {fmt_ours_cell(grouped, s, 'tim_default')} |"
        )
        if s in GT_ALL_17:
            for algo, rs in (("lio_sam", rs_ls), ("voxel_slam", rs_vs)):
                a, b = sota_fail_stats[algo]
                sota_fail_stats[algo] = (a + sum(1 for r in rs if r.get("tim_failed")), b + len(rs))
                ok_v = [float(r["rmse_m"]) for r in rs if r.get("status") == "ok" and r.get("rmse_m") is not None]
                if ok_v:
                    sota_means[algo][s] = float(np.mean(ok_v))
            v_d, f_d, n_d, _ = _ours_vals(grouped, s, "tim_default")
            a, b = sota_fail_stats["ours_default"]
            sota_fail_stats["ours_default"] = (a + f_d, b + n_d)
            if v_d:
                sota_means["ours_default"][s] = float(np.mean(v_d))
        elif s == "hallway":
            v_d, _, _, _ = _ours_vals(grouped, s, "tim_default")
            if v_d:
                sota_means["ours_default"][s] = float(np.mean(v_d))

    # Table III-C: Paired Wilcoxon + Holm-Bonferroni + W/T/L
    lines.extend([
        "",
        f"### III-C 跨序列失败率、效应量与 Holm 校正显著性（`Ours {ver} default` vs 各方法，有 GT 序列）",
        "",
        "| 方法 | 层级 | run FAIL 率 | Core-9 中位 (m) | All-17 中位 (m) | Core-9 W/T/L | All-17 W/T/L | 中位 Δ% | Wilcoxon `p` (method) | `p_holm` |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | ---: | :---: | ---: |",
    ])
    summary_order = [
        ("tim_baseline", "FAST-LIO2", "Odom"),
        ("point_lio", "Point-LIO", "Odom"),
        ("dlio", "DLIO", "Odom"),
        ("kiss_icp", "KISS-ICP v0.3.0", "Odom"),
        ("genz_icp", "GenZ-ICP", "Odom"),
        ("coin_lio", "COIN-LIO *(A)*", "Odom"),
        ("ours_noloop", "Ours (`no-loop`)", "Odom"),
        ("lio_sam", "LIO-SAM", "SLAM"),
        ("voxel_slam", "Voxel-SLAM", "SLAM"),
        ("ours_default", "Ours (`default`)", "SLAM"),
    ]
    comp_entries = []
    for key, label, layer in summary_order:
        fc, tc = sota_fail_stats[key]
        fstr = f"{fc}/{tc} ({100.0*fc/tc:.1f}%)" if tc else "-"
        c_vals = [sota_means[key][s] for s in GT_CORE_9 if s in sota_means[key]]
        a_vals = [sota_means[key][s] for s in GT_ALL_17 if s in sota_means[key]]
        cm = f"{float(np.median(c_vals)):.3f}" if c_vals else "-"
        am = f"{float(np.median(a_vals)):.3f}" if a_vals else "-"
        if key == "ours_default":
            comp_entries.append((key, label, layer, fstr, cm, am, "-", "-", "-", 1.0, "ref", True))
            continue
        cc = sorted(set(sota_means["ours_default"]) & set(sota_means[key]) & set(GT_CORE_9))
        ca = sorted(set(sota_means["ours_default"]) & set(sota_means[key]) & set(GT_ALL_17))
        c_wtl = win_tie_loss([sota_means["ours_default"][s] for s in cc], [sota_means[key][s] for s in cc]) if cc else (0, 0, 0)
        a_wtl = win_tie_loss([sota_means["ours_default"][s] for s in ca], [sota_means[key][s] for s in ca]) if ca else (0, 0, 0)
        c_wtl_s = f"{c_wtl[0]}/{c_wtl[1]}/{c_wtl[2]}" if cc else "-"
        a_wtl_s = f"{a_wtl[0]}/{a_wtl[1]}/{a_wtl[2]}" if ca else "-"
        if ca:
            av = [sota_means["ours_default"][s] for s in ca]
            bv = [sota_means[key][s] for s in ca]
            mdp = float(np.median([100.0 * (x - y) / max(abs(y), 1e-9) for x, y in zip(av, bv)]))
            _, pval, mth = paired_wilcoxon_detailed(av, bv)
            comp_entries.append((key, label, layer, fstr, cm, am, c_wtl_s, a_wtl_s, f"{mdp:+.1f}%", pval, mth, False))
        else:
            comp_entries.append((key, label, layer, fstr, cm, am, c_wtl_s, a_wtl_s, "-", 1.0, "-", False))

    non_ref_idx = [i for i, e in enumerate(comp_entries) if not e[11] and e[10] != "-"]
    p_holms = holm_bonferroni([comp_entries[i][9] for i in non_ref_idx])
    ph_map = {idx: ph for idx, ph in zip(non_ref_idx, p_holms)}
    t3c_csv_rows = []
    for i, (key, label, layer, fstr, cm, am, cw, aw, mdp, pv, mth, is_ref) in enumerate(comp_entries):
        if is_ref:
            lines.append(f"| {label} | {layer} | {fstr} | {cm} | {am} | - | - | - | ref | ref |")
            t3c_csv_rows.append([key, layer, fstr, cm, am, "", "", "", "", "", ""])
        elif mth == "-":
            lines.append(f"| {label} | {layer} | {fstr} | {cm} | {am} | {cw} | {aw} | - | - | - |")
            t3c_csv_rows.append([key, layer, fstr, cm, am, cw, aw, "", "", "", ""])
        else:
            ph = ph_map[i]
            lines.append(f"| {label} | {layer} | {fstr} | {cm} | {am} | {cw} | {aw} | {mdp} | {pv:.4g} ({mth}) | {ph:.4g} |")
            t3c_csv_rows.append([key, layer, fstr, cm, am, cw, aw, mdp, f"{pv:.6g}", mth, f"{ph:.6g}"])

    # Table III-D: Scene-Category Stratified Summary
    lines.extend([
        "",
        "### III-D 按场景类别分层汇总（中位误差 `m`，`hallway` 为弯曲峰峰值）",
        "",
        f"| 场景类别 | 序列数 | FAST-LIO2 | Point-LIO | Voxel-SLAM (`gba`) | Ours (`no-loop`) | Ours (`default`) |",
        "| :--- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ])
    for cat, slist in SCENE_CATEGORIES:
        def _cat_med(k):
            vs = [sota_means[k][s] for s in slist if s in sota_means[k]]
            return f"{float(np.median(vs)):.3f}" if vs else "-"
        lines.append(
            f"| {cat} | {len(slist)} | {_cat_med('tim_baseline')} | {_cat_med('point_lio')} | "
            f"{_cat_med('voxel_slam')} | {_cat_med('ours_noloop')} | {_cat_med('ours_default')} |"
        )

    # Table IV — Ablation Study A1-A8
    lines.extend([
        "",
        "## Table IV — 消融实验 A1–A8（Core 10 × 3 遍，对照 `tim_default` 5 遍）",
        "",
        "| 序列 | `default` | A1 无结构 | A2 legacy | A3 无桥 | A4 rank1 | A5 无回环 | A6 旧S8 | A7 无μ协方差 | A8 增益门 |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ])
    abl_means: Dict[str, Dict[str, float]] = defaultdict(dict)
    for s in CORE_10:
        row = [f"`{s}`", fmt_ours_cell(grouped, s, "tim_default")]
        vd, _, _, _ = _ours_vals(grouped, s, "tim_default")
        if vd:
            abl_means["tim_default"][s] = float(np.mean(vd))
        for m, _ in ABLATIONS:
            row.append(fmt_ours_cell(grouped, s, m))
            vm, _, _, _ = _ours_vals(grouped, s, m)
            if vm:
                abl_means[m][s] = float(np.mean(vm))
        lines.append("| " + " | ".join(row) + " |")

    lines.extend([
        "",
        "### IV-B 消融相对 `tim_default` 配对统计（Core 10，`p_holm` 覆盖 A1–A8）",
        "",
        "| 消融配置 | 共同序列 | 中位 Δ% | W/T/L (消融 vs default) | Wilcoxon `p` (method) | `p_holm` | `hallway` 去/返程 (m) |",
        "| :--- | ---: | ---: | :---: | :---: | ---: | :---: |",
    ])
    abl_entries = []
    for m, label in ABLATIONS:
        common = sorted(set(abl_means["tim_default"]) & set(abl_means[m]))
        h_rs = [r for r in grouped.get(("hallway", m), []) if r.get("valid")]
        ho = mean_or_none(h_rs, "hallway_outbound_bend_pp_m")
        hr = mean_or_none(h_rs, "hallway_return_bend_pp_m")
        hs = f"{ho:.3f} / {hr:.3f}" if (ho is not None and hr is not None) else "-"
        if common:
            av = [abl_means[m][s] for s in common]
            bv = [abl_means["tim_default"][s] for s in common]
            pcts = [100.0 * (x - y) / max(y, 1e-9) for x, y in zip(av, bv)]
            wtl = win_tie_loss(av, bv)
            _, pval, mth = paired_wilcoxon_detailed(av, bv)
            abl_entries.append((m, label, len(common), float(np.median(pcts)), wtl, pval, mth, hs))
        else:
            abl_entries.append((m, label, 0, None, (0, 0, 0), 1.0, "-", hs))
    abl_phs = holm_bonferroni([e[5] for e in abl_entries])
    t4b_csv_rows = []
    for (m, label, nc, mdp, wtl, pv, mth, hs), ph in zip(abl_entries, abl_phs):
        if nc:
            lines.append(f"| {label} | {nc} | {mdp:+.1f}% | {wtl[0]}/{wtl[1]}/{wtl[2]} | {pv:.4g} ({mth}) | {ph:.4g} | {hs} |")
            t4b_csv_rows.append([m, nc, f"{mdp:+.2f}", f"{wtl[0]}/{wtl[1]}/{wtl[2]}", f"{pv:.6g}", mth, f"{ph:.6g}", hs])
        else:
            lines.append(f"| {label} | 0 | - | - | - | - | {hs} |")
            t4b_csv_rows.append([m, 0, "", "", "", "", "", hs])

    # Table V-A — Our 1.0x Runtime Breakdown
    lines.extend([
        "",
        "## Table V — 1.0× 实时运行时与内存",
        "",
        "> 硬件：AMD Custom APU 0405（8 逻辑核）、14 GiB RAM、Ubuntu 20.04、ROS Noetic。",
        "",
        "### V-A 本方法分模块耗时分解（`tim_runtime`, 1.0× 实时）",
        "",
        "| 序列 | 倍速 | FE p50/p90/p99 (ms) | PGO p50/p90 (ms) | Struct p50 (ms) | Loop p50 (ms) | `stop()` cov/tot (ms) | Peak RSS (MB) | CPU (s) | KF |",
        "| :--- | :---: | :---: | :---: | ---: | ---: | :---: | ---: | ---: | ---: |",
    ])
    for s, r in rt_map.items():
        fe = f"{r.get('fe_total_p50_ms', 0):.1f}/{r.get('fe_total_p90_ms', 0):.1f}/{r.get('fe_total_p99_ms', 0):.1f}" if r.get("fe_total_p50_ms") is not None else "N/A"
        pgo = f"{r.get('pgo_kf_p50_ms', 0):.1f}/{r.get('pgo_kf_p90_ms', 0):.1f}" if r.get("pgo_kf_p50_ms") is not None else "N/A"
        st = f"{r['pgo_struct_p50_ms']:.1f}" if r.get("pgo_struct_p50_ms") is not None else "N/A"
        lp = f"{r['loop_p50_ms']:.1f}" if r.get("loop_p50_ms") is not None else "N/A"
        sp = f"{r.get('stop_cov_export_ms', 0):.0f}/{r.get('stop_total_ms', 0):.0f}" if r.get("stop_total_ms") is not None else "N/A"
        rss = f"{r['peak_rss_mb']:.0f}" if r.get("peak_rss_mb") is not None else "N/A"
        cpu = f"{r['mapper_cpu_s']:.1f}" if r.get("mapper_cpu_s") is not None else "N/A"
        kf = str(r.get("keyframes", "-"))
        lines.append(f"| `{s}` | {r.get('replay_rate', 1.0):.1f}× | {fe} | {pgo} | {st} | {lp} | {sp} | {rss} | {cpu} | {kf} |")

    # Table V-B — Unified 1.0x Runtime Parity split strictly into L1 / L2 / L3 (N11)
    lines.extend([
        "",
        "### V-B 同协议 1.0× 分层运行时横向对比（6 代表序列，N11 严禁混层排名）",
        "",
        "> 外部 SOTA 单元格：`mean/p95 ms | CPU s | RSS MB | ret%`；`FAST-LIO2`/`Ours`：`FE p50/p99 ms | CPU s | RSS MB | dur%`。**分层说明**：Layer 1 为纯里程计，Layer 2 为因果在线 SLAM，Layer 3 为最终批优化；不同速率（`1×` vs `2.5×`）与不同分母不混排。",
        "",
        "#### Layer 1 — 纯里程计（1.0× 同速率）",
        "",
        "| 序列 | Ours FE (`1×`) | FAST-LIO2 (`1×`) | Point-LIO (`1×`) | DLIO (`1×`) | GenZ-ICP (`1×*`) | COIN-LIO (`1×*`) |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: |",
    ])
    t5b_csv_rows = []
    def _fmt_fl(r):
        if not r:
            return "-"
        p50 = r.get("fe_total_p50_ms")
        p99 = r.get("fe_total_p99_ms")
        cpu = r.get("mapper_cpu_s")
        rss = r.get("peak_rss_mb")
        dc = r.get("duration_coverage_ratio")
        ms_s = f"{p50:.1f}/{p99:.1f}" if (p50 is not None and p99 is not None) else "n/a"
        return f"{ms_s} \\| {cpu or 0:.0f}s \\| {rss or 0:.0f}M \\| {100*(dc or 0):.1f}%"

    def _fmt_sb(s, algo, rid):
        rs = load_sota_runs(args.sota_dir, algo, s, [rid])
        if not rs:
            return "-"
        d = rs[0]
        if d.get("status") == "not_applicable":
            return "N/A"
        if d.get("status") != "ok":
            return "CRASH"
        mn, p95 = d.get("frame_mean_ms"), d.get("frame_p95_ms")
        cpu, rss, ret = d.get("cpu_s"), d.get("peak_rss_mb"), d.get("retention_pct")
        ms_s = f"{mn:.1f}/{p95:.1f}" if (mn is not None and p95 is not None) else "n/a"
        return f"{ms_s} \\| {cpu or 0:.0f}s \\| {rss or 0:.0f}M \\| {ret or 0:.1f}%"

    for s in T6_PARITY_6:
        r_ours = rt_map.get(s)
        ours_s = _fmt_fl(r_ours)
        bl_s = _fmt_fl(bl_1x_map.get(s))
        pl_s = _fmt_sb(s, "point_lio", args.sota_1x_run_id)
        dl_s = _fmt_sb(s, "dlio", args.sota_1x_run_id)
        gz_s = _fmt_sb(s, "genz_icp", "run1")
        cl_s = _fmt_sb(s, "coin_lio", "run1") if s in ("exp01_construction_ground_level", "exp07_long_corridor") else ("N/A" if "gamma" in s or s == "hallway" else "2.5× (ref)")
        lines.append(f"| `{s}` | {ours_s} | {bl_s} | {pl_s} | {dl_s} | {gz_s} | {cl_s} |")
        t5b_csv_rows.append([s, "L1", ours_s, bl_s, pl_s, dl_s, gz_s, cl_s])

    lines.extend([
        "",
        "#### Layer 2/3 — 后端 SLAM（因果在线 / 最终图优化，1.0× 同速率）",
        "",
        "| 序列 | Ours (`default`, 1×) | LIO-SAM (`1×`) | Voxel-SLAM (`1×`) |",
        "| :--- | :---: | :---: | :---: |",
    ])
    for s in T6_PARITY_6:
        ours_s = _fmt_fl(rt_map.get(s))
        ls_s = _fmt_sb(s, "lio_sam", args.sota_1x_run_id)
        vs_s = _fmt_sb(s, "voxel_slam", args.sota_1x_run_id)
        lines.append(f"| `{s}` | {ours_s} | {ls_s} | {vs_s} |")
        t5b_csv_rows.append([s, "L2/3", ours_s, ls_s, vs_s])

    # Table VI — Lever-arm Correct & Weak-Axis NEES + Two-Sided Coverage + NLL (N07)
    lines.extend([
        "",
        "## Table VI — 杆臂正确与弱轴不确定度诊断（NEES 双侧覆盖 + NLL，N07）",
        "",
        "> **口径声明**：(i) 主指标已从旧原点 `gt_trans_nees_*` 全面升级为杆臂正确 `gt_leverarm_nees_*` 及弱轴 1-DoF `gt_weak_axis_nees_*`；(ii) 报告双侧 95%（`[0.216, 9.348]`）/ 99%（`[0.072, 12.838]`）覆盖率与 3-DoF / 弱轴 1-DoF NLL，严禁只看单侧上界将严重过保守误判为“一致性良好”。",
        "",
        "| 场景类别 | 序列 | N | Post-Fit Odom Res. mean | Lever-Arm 3-DoF NEES mean (2-sided 95%/99%) | Lever-Arm NLL | Weak-Axis 1-DoF NEES mean (2-sided 95%) | Weak-Axis NLL |",
        "| :--- | :--- | ---: | :---: | :---: | ---: | :---: | ---: |",
    ])
    t6_csv_rows = []
    for cat, slist in CONSISTENCY_GROUPS:
        for s in slist:
            rs = [r for r in grouped.get((s, "tim_default"), []) if r.get("valid")]
            if not rs:
                continue
            nm, ni = mean_or_none(rs, "odom_nis_mean"), mean_or_none(rs, "odom_nis_in99_ratio")
            nis_s = f"{nm:.4f} ({ni:.3f})" if (nm is not None and ni is not None) else "N/A"
            lm = mean_or_none(rs, "gt_leverarm_nees_mean")
            l95 = mean_or_none(rs, "gt_leverarm_nees_in95_two_sided")
            l99 = mean_or_none(rs, "gt_leverarm_nees_in99_two_sided")
            lnll = mean_or_none(rs, "gt_leverarm_nll_mean")
            wm = mean_or_none(rs, "gt_weak_axis_nees_mean")
            w95 = mean_or_none(rs, "gt_weak_axis_nees_in95_two_sided")
            wnll = mean_or_none(rs, "gt_weak_axis_nll_mean")
            l_s = f"{lm:.3f} ({l95:.3f}/{l99:.3f})" if (lm is not None and l95 is not None and l99 is not None) else (f"{lm:.3f}" if lm is not None else "N/A")
            ln_s = f"{lnll:.3f}" if lnll is not None else "N/A"
            w_s = f"{wm:.3f} ({w95:.3f})" if (wm is not None and w95 is not None) else (f"{wm:.3f}" if wm is not None else "N/A")
            wn_s = f"{wnll:.3f}" if wnll is not None else "N/A"
            lines.append(f"| {cat} | `{s}` | {len(rs)} | {nis_s} | {l_s} | {ln_s} | {w_s} | {wn_s} |")
            t6_csv_rows.append([cat, s, len(rs), nm or "", ni or "", lm or "", l95 or "", l99 or "", lnll or "", wm or "", w95 or "", wnll or ""])

    # Appendix Table VII — T2 7-Step Feature Ladder
    t7_csv_rows = []
    if ladder_g:
        lines.extend([
            "",
            "## Appendix Table VII — T2 7 步特征阶梯归因（与 `FAST-LIO2` 差距来源）",
            "",
            "| 序列 | S1 `baseline` | S2 `+fe_mu` | S3 `+pgo_dkf` (BE, tilt) | S4 `+grav` (BE, tilt) | S5 `+mucov` (BE, tilt) | S6 `a5_noloop` (BE, tilt) | S7 `default` (BE, tilt) | 归因 |",
            "| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :--- |",
        ])
        def _lad_cell(rs, seq, show_tilt=True):
            if not rs:
                return "-"
            ok = [r for r in rs if r.get("valid") and math.isfinite(primary_metric(r))]
            if not ok:
                return "INV"
            val = float(np.mean([primary_metric(r) for r in ok]))
            if seq == "hallway":
                ret = mean_or_none(ok, "hallway_return_bend_pp_m")
                return f"{val:.3f} (ret {ret:.2f})" if ret is not None else f"{val:.3f}"
            if show_tilt:
                tl = mean_or_none(ok, "map_tilt_deg")
                return f"{val:.4f} ({tl:.2f}°)" if tl is not None else f"{val:.4f}"
            return f"{val:.4f}"

        for s in LADDER_SEQS:
            s1 = grouped.get((s, "tim_baseline"), [])
            s2 = ladder_g.get((s, "lad_s2_fe_mu"), [])
            s3 = ladder_g.get((s, "lad_s3_pgo_dkf"), [])
            s4 = ladder_g.get((s, "lad_s4_pgo_grav"), [])
            s5 = ladder_g.get((s, "lad_s5_pgo_mucov"), [])
            s6 = grouped.get((s, "tim_a5_noloop"), []) or grouped.get((s, "tim_noloop"), [])
            s7 = grouped.get((s, "tim_default"), [])
            c = [_lad_cell(s1, s, False), _lad_cell(s2, s, False), _lad_cell(s3, s), _lad_cell(s4, s), _lad_cell(s5, s), _lad_cell(s6, s), _lad_cell(s7, s)]
            attr = LADDER_ATTR.get(s, "")
            lines.append(f"| `{s}` | " + " | ".join(c) + f" | {attr} |")
            t7_csv_rows.append([s] + c + [attr])

    # Appendix Table VIII — T3 GEODE Official Table 5 Protocol Sensitivity
    if t3_bl_g or t3_ours_g:
        lines.extend([
            "",
            "## Appendix Table VIII — T3 GEODE 官方 Table 5 协议敏感性对照（`m`）",
            "",
            "> **静态差异说明**：`DLIO` 差异源自通用参数（`cropBox=1.0, voxel=0.25, maxCorr=0.5, computeTimeOffset=True`）及 Livox 桥接 `*(A)*`；`LIO-SAM` 差异源自 `Horizon_SCAN=6000`、通用 IMU 噪声、6→9 轴 IMU 桥接 `*(A)*` 及 `2.5×` 下 `49.7%` 帧保留率。",
            "",
            "| 序列 | BL `2.5×` 现协议 (`fov=90,pfn=2,it=3`) | BL `1.0×` 现协议 | BL `1.0×` 上游 `avia.yaml` (`fov=180,pfn=3,it=4`) | BL `1.0×` `pfn=1,fov=180` | Ours `1.0×` 上游 `avia.yaml` | GEODE 官方 Table 5 |",
            "| :--- | ---: | ---: | ---: | ---: | ---: | ---: |",
        ])
        def _t3_val(g, s, m):
            rs = [r for r in g.get((s, m), []) if r.get("valid") and math.isfinite(primary_metric(r))]
            return f"{float(np.mean([primary_metric(r) for r in rs])):.4f}" if rs else "-"
        for s in T3_SEQS:
            lines.append(
                f"| `{s}` | {_t3_val(grouped, s, 'tim_baseline')} | {_t3_val(t3_bl_g, s, 't3_bl_1x')} | "
                f"{_t3_val(t3_bl_g, s, 't3_bl_upstream_avia')} | {_t3_val(t3_bl_g, s, 't3_bl_pfn1')} | "
                f"{_t3_val(t3_ours_g, s, 't3_def_upstream_avia')} | {OFFICIAL_FASTLIO2[s]:.2f} |"
            )

    # Appendix Table IX — T4 Failure Anatomy & Voxel-SLAM 1.0x Check
    lines.extend([
        "",
        "## Appendix Table IX — T4 失效模式、物理边界与 `Voxel-SLAM` `1.0×` 核验",
        "",
        "| 序列 | `FAST-LIO2` (m) | Ours FE (m) | Ours BE (m) | `dur_cov` | `fail` | `reg` (acc/att) | `loops` | 归因 / 对应命题 |",
        "| :--- | ---: | ---: | ---: | ---: | ---: | :---: | ---: | :--- |",
    ])
    fail_notes = {
        "exp16_attic_to_upper_gallery_2": "高动态前端 `mu_ieskf_decouple_en` 发散",
        "flat_surfaces_smooth": "纯平面 2-DoF 平面内零空间（命题 1）",
        "flat_surfaces_aggressive": "纯平面 2-DoF 平面内零空间（命题 1）",
        "bridge01": "开阔桥面特征稀少，基线同量级发散",
        "Urban_Tunnel01": "长直城市隧道退化，基线同量级发散",
        "Urban_Tunnel03": "长直城市隧道退化，无回环闭合",
        "Inland_Waterways_Long_Alpha": "长距离开阔水域，基线同量级发散",
        "Shield_tunnel6_gamma": "纯圆盾构轴向不可观零空间（命题 1）",
        "Shield_tunnel1_gamma": "纯圆盾构轴向不可观零空间（命题 1）",
        "stairs_gamma": "no-GT（必须由运动学发散门控与空关键帧比例动态判定，禁止硬编码 OK）",
    }
    for s, note in fail_notes.items():
        # N02/N10: include ALL recorded runs (valid OR kinematic-diverged/invalid), never drop failures!
        dr = grouped.get((s, "tim_default"), [])
        br = [r for r in grouped.get((s, "tim_baseline"), []) if r.get("valid")]
        if not dr:
            continue
        bl_v = mean_or_none(br, "back_indep_rmse_m")
        fe_v = mean_or_none(dr, "front_rmse_m")
        be_v = mean_or_none(dr, "back_indep_rmse_m")
        dc_v = mean_or_none(dr, "duration_coverage_ratio")
        evf = sum(int(r.get("event_failed_count", 0)) for r in dr)
        r0 = dr[0]
        reg_s = f"{r0.get('reg_accepted')}/{r0.get('reg_attempted')}"
        dyn_note = note
        if r0.get("kinematic_diverged"):
            dyn_note = f"KINEMATIC DIVERGED ({','.join(r0.get('kinematic_diverge_reasons', []))})"
        elif s == "stairs_gamma" and r0.get("valid"):
            dyn_note = f"no-GT runtime OK (vel_max={r0.get('vel_max_mps')}m/s, empty_kf={r0.get('empty_cloud_kf_count')})"
        lines.append(
            f"| `{s}` | {f'{bl_v:.2f}' if bl_v is not None else 'n/a'} | "
            f"{f'{fe_v:.2f}' if fe_v is not None else 'n/a'} | {f'{be_v:.2f}' if be_v is not None else 'n/a'} | "
            f"{dc_v or 0:.4f} | {evf} | {reg_s} | {r0.get('verified_loops')} | {dyn_note} |"
        )

    lines.extend([
        "",
        "### IX-B `Voxel-SLAM` `2.5×` vs `1.0×` 确定性 `system_reset` 核验",
        "",
        "| 序列 | Run | 倍速 | `dur_cov` | `ret%` | `poses` | `odom_rmse` (m) | `final_rmse` (m) | `tim_failed` |",
        "| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | :---: |",
    ])
    for s in ("Tunneling_tunnel5_gamma", "Shield_tunnel6_gamma"):
        for rid in ("run1", "run_1x"):
            rs = load_sota_runs(args.sota_dir, "voxel_slam", s, [rid])
            if not rs:
                continue
            d = rs[0]
            lines.append(
                f"| `{s}` | `{rid}` | {d.get('rate', 0):.1f}× | {d.get('dur_cov', 0):.4f} | "
                f"{d.get('retention_pct', 0):.1f}% | {d.get('poses', '-')} | "
                f"{d.get('odom_rmse_m', 0):.3f} | {d.get('rmse_m', 0):.4f} | {d.get('tim_failed')} |"
            )

    if args.csv_dir:
        cd = args.csv_dir
        write_csv(cd / "table2_main.csv", ["sequence", "group", "default_mean", "default_std", "noloop_mean", "baseline_mean", "delta_pct", "p_landmarks", "event_failed"], t2_csv_rows)
        write_csv(cd / "table3c_sota_stats.csv", ["method", "layer", "fail_rate", "core9_median", "all17_median", "core9_wtl", "all17_wtl", "median_delta_pct", "wilcoxon_p", "method_tag", "p_holm"], t3c_csv_rows)
        write_csv(cd / "table4b_ablation_stats.csv", ["mode", "common_seqs", "median_delta_pct", "wtl", "wilcoxon_p", "method_tag", "p_holm", "hallway_out_ret"], t4b_csv_rows)
        write_csv(cd / "table5b_runtime_1x.csv", ["sequence", "ours_default", "fastlio2", "point_lio", "dlio", "lio_sam", "voxel_slam", "genz_icp", "coin_lio"], t5b_csv_rows)
        write_csv(cd / "table6_diagnostic.csv", ["category", "sequence", "n", "postfit_odom_res_mean", "postfit_odom_res_in99", "aligned_norm_err_mean", "aligned_norm_err_in99", "filtered_ratio", "unaligned_norm_err_mean", "unaligned_norm_err_in99"], t6_csv_rows)
        if t7_csv_rows:
            write_csv(cd / "table7_t2_ladder.csv", ["sequence", "s1_baseline", "s2_fe_mu", "s3_pgo_dkf", "s4_pgo_grav", "s5_pgo_mucov", "s6_a5_noloop", "s7_default", "attribution"], t7_csv_rows)

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"Wrote {args.out} ({len(lines)} lines)")


if __name__ == "__main__":
    main()
