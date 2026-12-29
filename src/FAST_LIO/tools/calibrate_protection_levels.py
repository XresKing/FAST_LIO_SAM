#!/usr/bin/env python3
"""Strict calibration-split conformal calibration of directional Protection Levels (N18).

ONLY the 4 designated calibration sequences (across Hesai XT-32, VLP-16, Livox Avia) may be
used here. All other 15 evaluation/hold-out sequences are strictly excluded by assertion.
"""

import argparse
import csv
import json
import math
import sys
from pathlib import Path
from typing import Dict, List

import numpy as np

THIS_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(THIS_DIR))
sys.path.insert(0, str(THIS_DIR / "geode"))

from batch_report import associate  # noqa: E402
from eval_strict_campaign import DEFAULT_BAGS_ROOT, build_sequences  # noqa: E402
from evaluate_trajectories import align_se3, interpolate_truth, read_truth  # noqa: E402

CALIB_SEQS = (
    "exp01_construction_ground_level",
    "exp07_long_corridor",
    "Offroad1_alpha",
    "Tunneling_tunnel4_gamma",
)


def load_integrity_csv(path: Path) -> List[dict]:
    with path.open("r", encoding="utf-8", errors="ignore") as f:
        return list(csv.DictReader(f))


def conformal_quantile(scores: np.ndarray, alpha: float) -> float:
    n = len(scores)
    if n == 0:
        return 3.0
    level = min(1.0, math.ceil((n + 1) * (1.0 - alpha)) / float(n))
    return float(np.quantile(scores, level))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--calib-dir", type=Path, required=True)
    parser.add_argument("--bags-root", type=Path, default=DEFAULT_BAGS_ROOT)
    parser.add_argument("--alpha", type=float, default=0.01)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()

    seqs = build_sequences(args.bags_root)
    pooled_err: Dict[str, List[float]] = {k: [] for k in ("weak", "vert", "along", "lat", "3d")}
    pooled_sig: Dict[str, List[float]] = {k: [] for k in ("weak", "vert", "along", "lat", "3d")}
    used_runs = []

    for seq in CALIB_SEQS:
        if seq not in seqs:
            raise SystemExit(f"ERROR: calibration sequence missing from bag manifest: {seq}")
        matches = sorted(args.calib_dir.glob(f"{seq}__*"))
        if not matches:
            raise SystemExit(f"ERROR: calibration run directory not found for {seq} in {args.calib_dir}")
        run_dir = matches[-1]
        ic_path = run_dir / "integrity_log.csv"
        if not ic_path.is_file():
            raise SystemExit(f"ERROR: integrity_log.csv missing in {run_dir}")
        rows = load_integrity_csv(ic_path)
        if not rows:
            raise SystemExit(f"ERROR: empty integrity_log.csv in {run_dir}")

        _plat, _bag, gt_path, _tf, gap, sparse, _rate = seqs[seq]
        truth, _ = read_truth(gt_path)
        ts = np.array([float(r["t"]) for r in rows], dtype=float)
        pos_w = np.array([[float(r["x"]), float(r["y"]), float(r["z"])] for r in rows], dtype=float)

        if sparse:
            est_arr = np.column_stack([ts, pos_w])
            valid_gt, est_interp = interpolate_truth(est_arr, truth[:, 0], gap)
            gt_ts = truth[valid_gt, 0]
            est_idx = np.array([int(np.argmin(np.abs(ts - tg))) for tg in gt_ts], dtype=int)
            est_xyz = est_interp[valid_gt]
            gt_xyz = truth[valid_gt, 1:4]
        else:
            valid_mask, truth_xyz = interpolate_truth(truth, ts, gap)
            est_idx = np.where(valid_mask)[0]
            est_xyz = pos_w[valid_mask]
            gt_xyz = truth_xyz[valid_mask]

        if len(est_idx) < 5:
            raise SystemExit(f"ERROR: too few matched GT samples for calibration seq {seq}: {len(est_idx)}")

        # evaluate_trajectories.align_se3 uses row-vector convention: est_aln = est @ R + t.
        R_aln, t_aln = align_se3(est_xyz, gt_xyz)
        est_aln = est_xyz @ R_aln + t_aln
        err_vec_gt = est_aln - gt_xyz
        # Rotate error back to estimator world frame for u_i dot products: err_w = err_gt @ R_aln^T.
        err_vec_w = err_vec_gt @ R_aln.T

        seq_cnt = 0
        for local_i, ri in enumerate(est_idx):
            row = rows[int(ri)]
            if row.get("ieskf_committed", "1") != "1":
                continue
            ev = err_vec_w[local_i]
            if not np.all(np.isfinite(ev)):
                continue
            e_3d = float(np.linalg.norm(ev))
            uw = np.array([float(row["uw_x"]), float(row["uw_y"]), float(row["uw_z"])])
            ua = np.array([float(row["ua_x"]), float(row["ua_y"]), float(row["ua_z"])])
            uv = np.array([0.0, 0.0, 1.0])
            ul_raw = np.cross(uv, ua)
            ul = ul_raw / max(float(np.linalg.norm(ul_raw)), 1e-6)
            uw = uw / max(float(np.linalg.norm(uw)), 1e-6)
            ua = ua / max(float(np.linalg.norm(ua)), 1e-6)

            pooled_err["weak"].append(abs(float(np.dot(uw, ev))))
            pooled_err["vert"].append(abs(float(np.dot(uv, ev))))
            pooled_err["along"].append(abs(float(np.dot(ua, ev))))
            pooled_err["lat"].append(abs(float(np.dot(ul, ev))))
            pooled_err["3d"].append(e_3d)

            pooled_sig["weak"].append(float(row["sigma_weak"]))
            pooled_sig["vert"].append(float(row["sigma_vert"]))
            pooled_sig["along"].append(float(row["sigma_along"]))
            pooled_sig["lat"].append(float(row["sigma_lat"]))
            pooled_sig["3d"].append(float(row["sigma_3d"]))
            seq_cnt += 1
        used_runs.append({"sequence": seq, "run_dir": str(run_dir), "samples": seq_cnt})

    # Assert zero leakage: only CALIB_SEQS were read.
    assert set(u["sequence"] for u in used_runs) == set(CALIB_SEQS)

    biases: Dict[str, float] = {}
    k_per_axis: Dict[str, float] = {}
    for axis in ("weak", "vert", "along", "lat", "3d"):
        ea = np.asarray(pooled_err[axis], dtype=float)
        sa = np.asarray(pooled_sig[axis], dtype=float)
        q25 = float(np.quantile(sa, 0.25))
        low_mask = sa <= q25
        b_raw = float(np.quantile(ea[low_mask], 0.90)) if np.any(low_mask) else 0.05
        b_clamped = float(np.clip(b_raw, 0.02, 0.25))
        biases[axis] = round(b_clamped, 4)
        scores = np.maximum(0.0, (ea - b_clamped) / np.maximum(sa, 1e-3))
        k_per_axis[axis] = round(conformal_quantile(scores, args.alpha), 4)

    k_unified = round(float(max(k_per_axis.values())), 4)
    cov = {}
    for axis in ("weak", "vert", "along", "lat", "3d"):
        ea = np.asarray(pooled_err[axis], dtype=float)
        sa = np.asarray(pooled_sig[axis], dtype=float)
        pl = k_unified * sa + biases[axis]
        cov[axis] = {
            "n": int(len(ea)),
            "coverage": round(float(np.mean(ea <= pl)), 5),
            "exceedance": round(float(np.mean(ea > pl)), 5),
            "mean_pl_m": round(float(np.mean(pl)), 4),
            "p95_pl_m": round(float(np.quantile(pl, 0.95)), 4),
            "k_axis": k_per_axis[axis],
            "bias_m": biases[axis],
        }

    out = {
        "calibration_sequences": list(CALIB_SEQS),
        "strictly_excluded_holdout_count": 15,
        "alpha": args.alpha,
        "k_alpha": k_unified,
        "biases_m": biases,
        "per_axis_diagnostics": cov,
        "runs": used_runs,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
