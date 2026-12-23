#!/usr/bin/env python3
"""IEEE TIM statistical aggregation, bootstrap CI, Wilcoxon/Holm tests & diagnostic report generator."""

import argparse
import inspect
import json
import math
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np


def bootstrap_ci(values: List[float], n_boot: int = 1000, alpha: float = 0.05, seed: int = 42) -> Tuple[float, float]:
    arr = np.asarray(values, dtype=float)
    if arr.size == 0:
        return float("nan"), float("nan")
    if arr.size == 1:
        return float(arr[0]), float(arr[0])
    rng = np.random.default_rng(seed)
    samples = rng.choice(arr, size=(n_boot, arr.size), replace=True).mean(axis=1)
    lo = float(np.percentile(samples, 100.0 * alpha / 2.0))
    hi = float(np.percentile(samples, 100.0 * (1.0 - alpha / 2.0)))
    return lo, hi


def _has_ties(abs_d: np.ndarray) -> bool:
    if abs_d.size <= 1:
        return False
    s = np.sort(abs_d)
    return bool(np.any(np.diff(s) <= 1e-12))


def paired_wilcoxon_detailed(a: List[float], b: List[float]) -> Tuple[float, float, str]:
    """Return (statistic, two-sided p-value, method_tag) for paired differences a - b.

    Uses exact Wilcoxon signed-rank when n <= 25 (or <= 16 in pure-numpy fallback) without ties,
    and normal approximation (with tie variance correction) otherwise.
    """
    xa = np.asarray(a, dtype=float)
    xb = np.asarray(b, dtype=float)
    diffs = xa - xb
    nz = diffs[np.abs(diffs) > 1e-12]
    n = int(nz.size)
    if n == 0:
        return 0.0, 1.0, "exact"
    abs_d = np.abs(nz)
    has_ties = _has_ties(abs_d)
    try:
        from scipy.stats import wilcoxon
        sig = inspect.signature(wilcoxon)
        method = "approx" if (has_ties or n > 25) else "exact"
        kwargs = {"zero_method": "wilcox", "alternative": "two-sided"}
        if "method" in sig.parameters:
            kwargs["method"] = method
        elif "mode" in sig.parameters:
            kwargs["mode"] = method
        else:
            method = "approx" if (has_ties or n > 25) else "exact"
        stat, pval = wilcoxon(nz, **kwargs)
        return float(stat), float(pval), method
    except Exception:
        order = np.argsort(abs_d, kind="mergesort")
        ranks = np.empty(n, dtype=float)
        tie_groups: List[int] = []
        i = 0
        while i < n:
            j = i
            while j + 1 < n and abs(abs_d[order[j + 1]] - abs_d[order[i]]) <= 1e-12:
                j += 1
            avg_rank = 0.5 * (i + j) + 1.0
            ranks[order[i:j + 1]] = avg_rank
            if j > i:
                tie_groups.append(j - i + 1)
            i = j + 1
        w_pos = float(np.sum(ranks[nz > 0]))
        w_neg = float(np.sum(ranks[nz < 0]))
        w_stat = min(w_pos, w_neg)
        if not has_ties and n <= 16:
            total = 1 << n
            hits = 0
            rsum = float(np.sum(ranks))
            for mask in range(total):
                s = 0.0
                for k in range(n):
                    if (mask >> k) & 1:
                        s += ranks[k]
                if min(s, rsum - s) <= w_stat + 1e-12:
                    hits += 1
            return w_stat, hits / float(total), "exact"
        mean_w = n * (n + 1) / 4.0
        var_w = n * (n + 1) * (2 * n + 1) / 24.0
        if tie_groups:
            var_w -= sum(t * (t * t - 1) for t in tie_groups) / 48.0
        if var_w <= 1e-12:
            return w_stat, 1.0, "approx"
        z = (w_stat - mean_w) / math.sqrt(var_w)
        p = math.erfc(abs(z) / math.sqrt(2.0))
        return w_stat, float(min(1.0, max(0.0, p))), "approx"


def paired_wilcoxon(a: List[float], b: List[float]) -> Tuple[float, float]:
    """Backward-compatible wrapper returning (statistic, two-sided p-value)."""
    stat, pval, _ = paired_wilcoxon_detailed(a, b)
    return stat, pval


def holm_bonferroni(pvals: List[float]) -> List[float]:
    """Step-down Holm-Bonferroni multiple-comparison adjustment, clipped to [0, 1]."""
    m = len(pvals)
    if m == 0:
        return []
    indexed = sorted(enumerate(pvals), key=lambda kv: (1.0 if not math.isfinite(kv[1]) else kv[1]))
    adj = [1.0] * m
    running_max = 0.0
    for rank, (orig_idx, p) in enumerate(indexed):
        pv = 1.0 if not math.isfinite(p) else min(1.0, max(0.0, float(p)))
        cand = min(1.0, pv * (m - rank))
        running_max = max(running_max, cand)
        adj[orig_idx] = running_max
    return adj


def win_tie_loss(a: List[float], b: List[float], rel_tol: float = 0.01) -> Tuple[int, int, int]:
    """Count (wins, ties, losses) where lower metric is better (a vs reference b)."""
    wins = ties = losses = 0
    for x, y in zip(a, b):
        if not (math.isfinite(x) and math.isfinite(y)):
            continue
        if x < y * (1.0 - rel_tol):
            wins += 1
        elif x > y * (1.0 + rel_tol):
            losses += 1
        else:
            ties += 1
    return wins, ties, losses


def primary_metric(row: dict) -> float:
    if row.get("back_indep_rmse_m") is not None:
        return float(row["back_indep_rmse_m"])
    if row.get("hallway_outbound_bend_pp_m") is not None:
        return float(row["hallway_outbound_bend_pp_m"])
    return float("nan")


def load_rows(paths: List[Path]) -> List[dict]:
    rows = []
    for p in paths:
        data = json.loads(p.read_text())
        if isinstance(data, list):
            rows.extend(data)
        elif isinstance(data, dict):
            rows.append(data)
    return rows


def build_report(rows: List[dict], ref_mode: str, n_boot: int = 1000) -> str:
    grouped: Dict[Tuple[str, str], List[dict]] = defaultdict(list)
    for r in rows:
        grouped[(r["sequence"], r["mode"])].append(r)

    seqs = sorted({r["sequence"] for r in rows})
    modes = sorted({r["mode"] for r in rows})

    lines = [
        "# IEEE TIM Statistical Report",
        "",
        f"- Reference mode: `{ref_mode}`",
        f"- Bootstrap samples: `{n_boot}` (95% percentile CI, seed=42)",
        "- Note: Wilcoxon tests are two-sided (`zero_method=wilcox`); `exact` used when `n<=25` (SciPy) or `n<=16` (NumPy) without ties, `approx` otherwise; `p_holm` applies step-down Holm-Bonferroni correction across displayed comparisons.",
        "",
        "## 1. Accuracy Summary (`mean ± std (worst)` & 95% Bootstrap CI)",
        "",
        "| Sequence | Mode | N (valid) | Metric (m) | 95% CI | Return Bend (m) | Status / Fail |",
        "|---|---|---:|---:|---:|---:|:---:|",
    ]

    seq_means: Dict[str, Dict[str, float]] = defaultdict(dict)
    for seq in seqs:
        for mode in modes:
            rs = grouped.get((seq, mode), [])
            if not rs:
                continue
            valid_all = [r for r in rs if r.get("valid")]
            valid_rs = [r for r in valid_all if math.isfinite(primary_metric(r))]
            vals = [primary_metric(r) for r in valid_rs]
            fails = sum(1 for r in rs if r.get("tim_failed"))
            if not vals:
                if valid_all:
                    dcs = [float(r["duration_coverage_ratio"]) for r in valid_all if r.get("duration_coverage_ratio") is not None]
                    dc_s = f", dur={float(np.mean(dcs)):.2f}" if dcs else ""
                    lbl = "no-GT OK" if fails == 0 and len(valid_all) == len(rs) else "no-GT FAIL"
                    lines.append(f"| `{seq}` | `{mode}` | {len(valid_all)}/{len(rs)} | {lbl} ({len(valid_all)}/{len(rs)}{dc_s}) | N/A | N/A | {fails}/{len(rs)} |")
                else:
                    lines.append(f"| `{seq}` | `{mode}` | 0/{len(rs)} | N/A | N/A | N/A | {fails}/{len(rs)} |")
                continue
            mu = float(np.mean(vals))
            sd = float(np.std(vals, ddof=1)) if len(vals) > 1 else 0.0
            worst = float(np.max(vals))
            lo, hi = bootstrap_ci(vals, n_boot=n_boot)
            seq_means[mode][seq] = mu
            ret_vs = [float(x["hallway_return_bend_pp_m"]) for x in valid_rs if x.get("hallway_return_bend_pp_m") is not None]
            ret_str = f"{float(np.mean(ret_vs)):.3f}" if ret_vs else "-"
            lines.append(
                f"| `{seq}` | `{mode}` | {len(valid_rs)}/{len(rs)} | "
                f"{mu:.4f} ± {sd:.4f} ({worst:.4f}) | [{lo:.4f}, {hi:.4f}] | {ret_str} | {fails}/{len(rs)} |"
            )

    if ref_mode in seq_means:
        lines.extend([
            "",
            f"## 2. Paired Wilcoxon Tests vs `{ref_mode}` (Across Common Sequences)",
            "",
            "| Mode | Common Seqs | Median Δ (mode−ref) | Median Δ% | W/T/L (1% tol) | W | p (two-sided) | Method | p_holm |",
            "|---|---:|---:|---:|:---:|---:|---:|:---:|---:|",
        ])
        comp_rows = []
        for mode in modes:
            if mode == ref_mode:
                continue
            common = sorted(set(seq_means[ref_mode].keys()) & set(seq_means[mode].keys()))
            if not common:
                continue
            a = [seq_means[mode][s] for s in common]
            b = [seq_means[ref_mode][s] for s in common]
            med_d = float(np.median(np.asarray(a) - np.asarray(b)))
            pcts = [100.0 * (x - y) / max(abs(y), 1e-9) for x, y in zip(a, b)]
            med_pct = float(np.median(pcts))
            wtl = win_tie_loss(a, b, rel_tol=0.01)
            w_stat, pval, method = paired_wilcoxon_detailed(a, b)
            comp_rows.append((mode, len(common), med_d, med_pct, wtl, w_stat, pval, method))
        p_holms = holm_bonferroni([r[6] for r in comp_rows])
        for (mode, nc, med_d, med_pct, wtl, w_stat, pval, method), ph in zip(comp_rows, p_holms):
            lines.append(
                f"| `{mode}` | {nc} | {med_d:+.4f} | {med_pct:+.1f}% | "
                f"{wtl[0]}/{wtl[1]}/{wtl[2]} | {w_stat:.2f} | {pval:.4g} | {method} | {ph:.4g} |"
            )

    lines.extend([
        "",
        "## 3. Diagnostic Summary (Post-Fit Odom Residual Stat. & 3-DoF Normalized Posterior Error)",
        "",
        "> Diagnostic only (NOT a classical pre-fit Kalman innovation consistency pass test). `SE(3)` Umeyama alignment absorbs 6 gauge DoF.",
        "",
        "| Sequence | Mode | Post-Fit Odom Res. mean (≤χ²₆,0.99) | Aligned 3-DoF Norm. Pos. Err. mean (≤χ²₃,0.99) | Filtered | Unaligned 3-DoF Norm. Pos. Err. mean (≤χ²₃,0.99) |",
        "|---|---|---:|---:|---:|---:|",
    ])
    for seq in seqs:
        for mode in modes:
            rs = [r for r in grouped.get((seq, mode), []) if r.get("valid")]
            if not rs:
                continue

            def _mean(key):
                vs = [float(x[key]) for x in rs if x.get(key) is not None]
                return float(np.mean(vs)) if vs else None

            nm = _mean("odom_nis_mean")
            if nm is None:
                continue
            ni = _mean("odom_nis_in99_ratio")
            nis = f"{nm:.4f} ({ni if ni is not None else float('nan'):.3f})"
            gm = _mean("gt_trans_nees_mean")
            if gm is not None:
                gi = _mean("gt_trans_nees_in99_ratio")
                nees = f"{gm:.3f} ({gi if gi is not None else float('nan'):.3f})"
            else:
                nees = "N/A"
            fr = _mean("gt_trans_nees_filtered_ratio")
            filt = f"{fr:.3f}" if fr is not None else "N/A"
            um = _mean("gt_trans_nees_unaligned_mean")
            if um is not None:
                ui = _mean("gt_trans_nees_unaligned_in99_ratio")
                unees = f"{um:.3f} ({ui if ui is not None else float('nan'):.3f})"
            else:
                unees = "N/A"
            lines.append(f"| `{seq}` | `{mode}` | {nis} | {nees} | {filt} | {unees} |")

    lines.extend([
        "",
        "## 4. Runtime & Memory Summary",
        "",
        "| Sequence | Mode | Rate | FE p50/p90/p99 (ms) | PGO p50/p90 (ms) | Struct p50 (ms) | Loop p50 (ms) | Stop cov/tot (ms) | RSS (MB) | CPU (s) |",
        "|---|---|---:|---|---:|---:|---:|---|---:|---:|",
    ])
    for seq in seqs:
        for mode in modes:
            rs = [r for r in grouped.get((seq, mode), []) if r.get("valid")]
            if not rs:
                continue

            def _mean(key):
                vs = [float(x[key]) for x in rs if x.get(key) is not None]
                return float(np.mean(vs)) if vs else None

            if _mean("peak_rss_mb") is None and _mean("fe_total_p50_ms") is None:
                continue
            fe50, fe90, fe99 = _mean("fe_total_p50_ms"), _mean("fe_total_p90_ms"), _mean("fe_total_p99_ms")
            fe = f"{fe50:.1f}/{fe90 or 0:.1f}/{fe99 or 0:.1f}" if fe50 is not None else "N/A"
            p50, p90 = _mean("pgo_kf_p50_ms"), _mean("pgo_kf_p90_ms")
            pgo = f"{p50:.1f}/{p90 or 0:.1f}" if p50 is not None else "N/A"
            stv = _mean("pgo_struct_p50_ms")
            st = f"{stv:.1f}" if stv is not None else "N/A"
            lpv = _mean("loop_p50_ms")
            lp = f"{lpv:.1f}" if lpv is not None else "N/A"
            scov, stot = _mean("stop_cov_export_ms"), _mean("stop_total_ms")
            sp = f"{scov or 0:.0f}/{stot:.0f}" if stot is not None else "N/A"
            rssv = _mean("peak_rss_mb")
            rss = f"{rssv:.0f}" if rssv is not None else "N/A"
            cpuv = _mean("mapper_cpu_s")
            cpu = f"{cpuv:.1f}" if cpuv is not None else "N/A"
            rate_str = rs[0].get("replay_rate", "?")
            lines.append(f"| `{seq}` | `{mode}` | {rate_str} | {fe} | {pgo} | {st} | {lp} | {sp} | {rss} | {cpu} |")

    return "\n".join(lines) + "\n"


def self_test() -> None:
    lo, hi = bootstrap_ci([1.0, 1.0, 1.0, 1.0])
    assert abs(lo - 1.0) < 1e-12 and abs(hi - 1.0) < 1e-12
    lo2, hi2 = bootstrap_ci([1.0, 2.0, 3.0, 4.0, 5.0])
    assert lo2 < 3.0 < hi2
    w, p, m = paired_wilcoxon_detailed([10.0, 12.0, 14.0, 16.0, 18.0, 20.0], [1.0, 2.0, 3.0, 4.0, 5.0, 6.0])
    assert w == 0.0 and p < 0.05 and m == "exact"
    w_tie, p_tie, m_tie = paired_wilcoxon_detailed([2.0, 2.0, 3.0, 4.0], [1.0, 1.0, 1.0, 1.0])
    assert w_tie == 0.0 and 0.0 <= p_tie <= 1.0 and m_tie == "approx"
    w0, p0 = paired_wilcoxon([1.0, 2.0, 3.0], [1.0, 2.0, 3.0])
    assert w0 == 0.0 and p0 == 1.0
    ph = holm_bonferroni([0.01, 0.04, 0.03, 0.20])
    assert abs(ph[0] - 0.04) < 1e-12
    assert abs(ph[2] - 0.09) < 1e-12
    assert abs(ph[1] - 0.09) < 1e-12
    assert abs(ph[3] - 0.20) < 1e-12
    wtl = win_tie_loss([0.9, 1.005, 1.2, 0.5], [1.0, 1.0, 1.0, 1.0], rel_tol=0.01)
    assert wtl == (2, 1, 1)
    print("tim_stats_report self_test PASSED")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("inputs", nargs="*", type=Path)
    parser.add_argument("--ref-mode", default="tim_default")
    parser.add_argument("--out", type=Path, default=None)
    parser.add_argument("--n-boot", type=int, default=1000)
    parser.add_argument("--self-test", action="store_true")
    args = parser.parse_args()
    if args.self_test:
        self_test()
        return
    if not args.inputs:
        parser.error("provide at least one input JSON or --self-test")
    rows = load_rows(args.inputs)
    report = build_report(rows, args.ref_mode, args.n_boot)
    if args.out:
        args.out.write_text(report)
        print(f"Wrote {args.out}")
    else:
        print(report)


if __name__ == "__main__":
    main()
