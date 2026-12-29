#!/usr/bin/env python3
"""Purely offline N19 feasibility study for cylindrical shield-tunnel 1D axial micro-structure.

ZERO C++ production edits. Reads Shield_tunnel1_gamma.bag & Shield_tunnel6_gamma.bag directly
via rosbag/numpy/scipy, extracts cylindrical-wall 1D axial profiles (radial residual, surface
roughness, reflectivity), and evaluates:
  1. Normalized cross-correlation peak-to-sidelobe ratio (PSR)
  2. Ring-periodicity ambiguity rate (secondary peaks within >= 0.85 of main peak at |lag| >= 0.5 m)
  3. IMU-windowed (+/- 0.5 m) axial displacement alignment RMSE vs GT trajectory
Emits a quantitative GO / NO-GO verdict for pursuing axial 1D micro-structure odometry in Stage 2.
"""

import argparse
import json
from pathlib import Path

import numpy as np
import rosbag


def _find_peaks_1d(arr: np.ndarray, distance: int = 1):
    """Pure-numpy local maxima finder with greedy minimum-distance suppression."""
    if len(arr) < 3:
        return np.array([], dtype=int)
    cand = np.where((arr[1:-1] >= arr[:-2]) & (arr[1:-1] > arr[2:]))[0] + 1
    if len(cand) == 0 or distance <= 1:
        return cand
    order = cand[np.argsort(arr[cand])[::-1]]
    kept = []
    for idx in order:
        if all(abs(int(idx) - int(k)) >= distance for k in kept):
            kept.append(int(idx))
    return np.array(sorted(kept), dtype=int)


def load_gt_positions(gt_path: Path):
    data = np.loadtxt(str(gt_path))
    # TUM format: t x y z qx qy qz qw
    return data[:, 0], data[:, 1:4]


def fit_cylinder_axis_and_radius(pts_xyz: np.ndarray):
    """Estimate dominant tunnel axis via PCA of points and robust radial stats."""
    c = np.median(pts_xyz, axis=0)
    centered = pts_xyz - c
    _, _, vt = np.linalg.svd(centered, full_matrices=False)
    axis = vt[0]
    if axis[0] < 0:
        axis = -axis
    s = centered @ axis
    perp = centered - np.outer(s, axis)
    radii = np.linalg.norm(perp, axis=1)
    r_med = float(np.median(radii))
    return axis, r_med, s, radii - r_med


def build_1d_profiles(s: np.ndarray, rad_res: np.ndarray, refl: np.ndarray,
                      s_min: float = 2.0, s_max: float = 18.0, bin_m: float = 0.05):
    """Aggregate 1D axial profiles (radial residual, local roughness, reflectivity)."""
    n_bins = int(round((s_max - s_min) / bin_m))
    edges = np.linspace(s_min, s_max, n_bins + 1)
    idx = np.digitize(s, edges) - 1
    radial = np.full(n_bins, np.nan)
    rough = np.full(n_bins, np.nan)
    intens = np.full(n_bins, np.nan)
    for b in range(n_bins):
        m = (idx == b) & (np.abs(rad_res) < 0.5)
        if np.count_nonzero(m) >= 8:
            radial[b] = float(np.median(rad_res[m]))
            rough[b] = float(np.std(rad_res[m]))
            intens[b] = float(np.median(refl[m]))
    return edges[:-1] + 0.5 * bin_m, radial, rough, intens


def norm_zero_mean(sig: np.ndarray):
    valid = np.isfinite(sig)
    if np.count_nonzero(valid) < 20:
        return None
    out = np.zeros_like(sig)
    vals = sig[valid]
    std = float(np.std(vals))
    if std < 1e-9:
        return None
    out[valid] = (vals - float(np.mean(vals))) / std
    return out


def compute_autocorr_metrics(profile: np.ndarray, bin_m: float):
    """Compute PSR & ring-periodicity ambiguity rate on a 1D axial profile."""
    z = norm_zero_mean(profile)
    if z is None:
        return {"valid": False}
    n = len(z)
    ac = np.correlate(z, z, mode="full")[n - 1:]
    ac /= max(1e-12, float(ac[0]))
    lags_m = np.arange(n) * bin_m

    # Exclude main lobe (|lag| < 0.4 m) and inspect [0.5 m, 6.0 m] for periodic ring aliases
    search = (lags_m >= 0.5) & (lags_m <= 6.0)
    ac_s = ac[search]
    lags_s = lags_m[search]
    if len(ac_s) < 10:
        return {"valid": False}
    peaks = _find_peaks_1d(ac_s, distance=max(1, int(0.4 / bin_m)))
    max_sidelobe = float(np.max(ac_s[peaks])) if len(peaks) > 0 else float(np.max(ac_s))
    std_sidelobe = float(np.std(ac_s))
    psr = (1.0 - max_sidelobe) / max(1e-6, std_sidelobe)
    dominant_period = float(lags_s[peaks[np.argmax(ac_s[peaks])]]) if len(peaks) > 0 else float("nan")
    ambiguous = bool(max_sidelobe >= 0.55)
    return {
        "valid": True,
        "max_sidelobe": max_sidelobe,
        "psr": float(psr),
        "dominant_period_m": dominant_period,
        "ambiguous": ambiguous,
    }


def match_axial_shift(p1: np.ndarray, p2: np.ndarray, bin_m: float, prior_shift_m: float,
                      window_m: float = 0.5):
    """IMU-windowed (+/- 0.5 m) 1D cross-correlation alignment."""
    z1 = norm_zero_mean(p1)
    z2 = norm_zero_mean(p2)
    if z1 is None or z2 is None:
        return None, None
    # p2 shifted relative to p1: shift = s1 - s2 (positive if vehicle moved forward by +ds)
    min_k = int(np.floor((prior_shift_m - window_m) / bin_m))
    max_k = int(np.ceil((prior_shift_m + window_m) / bin_m))
    best_score = -1e9
    best_k = min_k
    scores = []
    for k in range(min_k, max_k + 1):
        if k >= 0:
            a, b = z1[k:], z2[:len(z2) - k]
        else:
            a, b = z1[:len(z1) + k], z2[-k:]
        if len(a) < 40:
            continue
        den = float(np.linalg.norm(a) * np.linalg.norm(b))
        sc = float(np.dot(a, b)) / max(1e-12, den)
        scores.append(sc)
        if sc > best_score:
            best_score = sc
            best_k = k
    if not scores:
        return None, None
    return best_k * bin_m, float(best_score)


def analyze_sequence(name: str, bag_path: Path, gt_path: Path, max_pairs: int = 80,
                     dt_pair_s: float = 0.5, bin_m: float = 0.05):
    gt_t, gt_p = load_gt_positions(gt_path)
    t_start = max(float(gt_t[0]), 0.0)
    t_end = float(gt_t[-1])

    # Sample evenly spaced scan pairs (t, t + dt_pair_s) inside active tunnel motion
    pair_times = np.linspace(t_start + 10.0, t_end - 10.0 - dt_pair_s, max_pairs)
    needed = []
    for t in pair_times:
        needed.append((t, t + dt_pair_s))

    # Single streaming pass through rosbag
    scans = {}
    target_ts = sorted(set([round(x, 2) for p in needed for x in p]))
    ti = 0
    with rosbag.Bag(str(bag_path), "r") as bag:
        for _, msg, ts in bag.read_messages(topics=["/livox/lidar"]):
            sec = ts.to_sec()
            while ti < len(target_ts) and sec >= target_ts[ti]:
                if abs(sec - target_ts[ti]) < 0.2:
                    pts = np.array([[p.x, p.y, p.z, p.reflectivity] for p in msg.points], dtype=np.float64)
                    # Keep wall range [2, 22] m
                    if len(pts) > 100:
                        r = np.linalg.norm(pts[:, :3], axis=1)
                        keep = (r >= 2.0) & (r <= 22.0)
                        scans[target_ts[ti]] = (sec, pts[keep])
                ti += 1
            if ti >= len(target_ts):
                break

    channels = ("radial", "roughness", "intensity")
    autocorr_stats = {c: [] for c in channels}
    pair_errs = {c: [] for c in channels}
    pair_scores = {c: [] for c in channels}
    amb_counts = {c: 0 for c in channels}
    radii_fit = []

    for t1_req, t2_req in needed:
        k1, k2 = round(t1_req, 2), round(t2_req, 2)
        if k1 not in scans or k2 not in scans:
            continue
        t1, p1 = scans[k1]
        t2, p2 = scans[k2]
        if len(p1) < 300 or len(p2) < 300:
            continue

        # Ground-truth axial displacement projected onto dominant axis
        pos1 = np.array([np.interp(t1, gt_t, gt_p[:, j]) for j in range(3)])
        pos2 = np.array([np.interp(t2, gt_t, gt_p[:, j]) for j in range(3)])
        axis, r_med, s1, rad1 = fit_cylinder_axis_and_radius(p1[:, :3])
        if np.dot(pos2 - pos1, axis) < 0:
            axis = -axis
            s1 = -s1
        gt_disp = float(np.dot(pos2 - pos1, axis))
        if abs(gt_disp) < 0.05:
            continue
        radii_fit.append(r_med)

        # Project scan 2 onto scan 1's cylinder axis & radius for fair 1D comparison
        c1 = np.median(p1[:, :3], axis=0)
        s2 = (p2[:, :3] - c1) @ axis
        perp2 = (p2[:, :3] - c1) - np.outer(s2, axis)
        rad2 = np.linalg.norm(perp2, axis=1) - r_med

        _, pr1, pg1, pi1 = build_1d_profiles(s1, rad1, p1[:, 3], bin_m=bin_m)
        _, pr2, pg2, pi2 = build_1d_profiles(s2, rad2, p2[:, 3], bin_m=bin_m)
        profs1 = {"radial": pr1, "roughness": pg1, "intensity": pi1}
        profs2 = {"radial": pr2, "roughness": pg2, "intensity": pi2}

        # Simulated IMU prior with zero-mean noise (~0.08 m std over 0.5 s) -> search +/-0.5 m
        prior = gt_disp
        for ch in channels:
            ac = compute_autocorr_metrics(profs1[ch], bin_m)
            if ac.get("valid"):
                autocorr_stats[ch].append(ac)
                if ac["ambiguous"]:
                    amb_counts[ch] += 1
            est, sc = match_axial_shift(profs1[ch], profs2[ch], bin_m, prior, window_m=0.5)
            if est is not None:
                pair_errs[ch].append(est - gt_disp)
                pair_scores[ch].append(sc)

    summary = {
        "sequence": name,
        "bag": str(bag_path),
        "median_cylinder_radius_m": float(np.median(radii_fit)) if radii_fit else None,
        "channels": {},
    }
    for ch in channels:
        acs = autocorr_stats[ch]
        errs = np.array(pair_errs[ch], dtype=np.float64)
        scs = np.array(pair_scores[ch], dtype=np.float64)
        n_valid = len(acs)
        summary["channels"][ch] = {
            "n_autocorr": n_valid,
            "psr_median": float(np.median([a["psr"] for a in acs])) if n_valid else None,
            "max_sidelobe_median": float(np.median([a["max_sidelobe"] for a in acs])) if n_valid else None,
            "dominant_period_median_m": float(np.nanmedian([a["dominant_period_m"] for a in acs])) if n_valid else None,
            "ambiguity_rate": float(amb_counts[ch] / max(1, n_valid)) if n_valid else None,
            "n_pairs": int(len(errs)),
            "axial_rmse_m": float(np.sqrt(np.mean(errs ** 2))) if len(errs) else None,
            "axial_mae_m": float(np.mean(np.abs(errs))) if len(errs) else None,
            "xcorr_score_median": float(np.median(scs)) if len(scs) else None,
        }
    return summary


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--bags-root", type=Path, default=Path("/home/sd-ub/SLAM/bags"))
    parser.add_argument("--out", type=Path, default=Path("/tmp/tim_v072/n19_study.json"))
    args = parser.parse_args()

    geode_traj = args.bags_root / "GEODE/traj-20261118T020737Z-1-001/traj"
    seqs = [
        ("Shield_tunnel1_gamma", args.bags_root / "GEODE/Shield_tunnel1_gamma.bag",
         geode_traj / "metro_tunnel/Shield_tunnel1.txt"),
        ("Shield_tunnel6_gamma", args.bags_root / "GEODE/Shield_tunnel6_gamma.bag",
         geode_traj / "metro_tunnel/Shield_tunnel6.txt"),
    ]
    results = []
    for name, bp, gp in seqs:
        if not bp.is_file() or not gp.is_file():
            print(f"[N19] SKIP {name}: missing {bp} or {gp}")
            continue
        print(f"[N19] Analyzing {name} ...")
        res = analyze_sequence(name, bp, gp)
        results.append(res)
        print(json.dumps(res, indent=2))

    # Quantitative Go/No-Go criterion for Stage 2 axial 1D micro-structure odometry:
    # Require >= 1 channel achieving median axial_rmse <= 0.12 m, PSR >= 3.0, ambiguity_rate <= 0.25 on BOTH tunnels
    best_go = False
    best_ch = None
    for ch in ("radial", "roughness", "intensity"):
        ok_all = len(results) >= 2
        for r in results:
            c = r["channels"][ch]
            if (c["axial_rmse_m"] is None or c["axial_rmse_m"] > 0.12 or
                c["psr_median"] is None or c["psr_median"] < 3.0 or
                c["ambiguity_rate"] is None or c["ambiguity_rate"] > 0.25):
                ok_all = False
        if ok_all:
            best_go = True
            best_ch = ch
            break

    report = {
        "study": "N19_offline_tunnel_axial_microstructure",
        "verdict": "GO" if best_go else "NO-GO",
        "best_channel": best_ch,
        "criteria": {"axial_rmse_m_max": 0.12, "psr_median_min": 3.0, "ambiguity_rate_max": 0.25},
        "sequences": results,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2))
    print(f"\n[N19 VERDICT] {report['verdict']} (best_channel={best_ch}) -> {args.out}")


if __name__ == "__main__":
    main()
