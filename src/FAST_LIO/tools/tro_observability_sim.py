#!/usr/bin/env python3
"""M1 numerical verification for Propositions 1-3 (observability & curvature gain).

Generates quantitative synthetic verification tables without external runtime dependencies
beyond NumPy and optional matplotlib.
"""

import argparse
import csv
import math
from pathlib import Path

import numpy as np


def skew(v):
    return np.array([
        [0.0, -v[2], v[1]],
        [v[2], 0.0, -v[0]],
        [-v[1], v[0], 0.0],
    ])


def adjoint_se3(R, t):
    Ad = np.zeros((6, 6))
    Ad[:3, :3] = R
    Ad[3:, :3] = skew(t) @ R
    Ad[3:, 3:] = R
    return Ad


def point_plane_hessian(points, normals, sigma=0.03):
    H = np.zeros((6, 6))
    w = 1.0 / (sigma * sigma)
    for p, n in zip(points, normals):
        n = n / np.linalg.norm(n)
        J = np.concatenate([np.cross(p, n), n])
        H += w * np.outer(J, J)
    return 0.5 * (H + H.T)


def nullspace_analysis(H, length_scale=5.0):
    D_inv = np.diag([1.0 / length_scale] * 3 + [1.0] * 3)
    H_n = D_inv @ (0.5 * (H + H.T)) @ D_inv
    evals, evecs = np.linalg.eigh(H_n)
    cutoff = max(1e-6, evals.max() * 1e-8)
    rank = int(np.sum(evals > cutoff))
    return rank, 6 - rank, evals, evecs


def simulate_corridor_points(width=4.0, height=3.0, length=8.0, with_floor=True):
    pts, norms = [], []
    xs = np.linspace(-length * 0.5, length * 0.5, 5)
    zs = np.linspace(0.2, height, 4)
    ys = np.linspace(-width * 0.5, width * 0.5, 4)
    for x in xs:
        for z in zs:
            pts.append(np.array([x, width * 0.5, z]))
            norms.append(np.array([0.0, -1.0, 0.0]))
            pts.append(np.array([x, -width * 0.5, z]))
            norms.append(np.array([0.0, 1.0, 0.0]))
    if with_floor:
        for x in xs:
            for y in ys:
                pts.append(np.array([x, y, -1.0]))
                norms.append(np.array([0.0, 0.0, 1.0]))
    return pts, norms


def simulate_circular_pipe(radius=3.0, n_rings=3, n_theta=24):
    pts, norms = [], []
    for x in np.linspace(-2.0, 2.0, n_rings):
        for k in range(n_theta):
            th = 2.0 * math.pi * k / n_theta
            c, s = math.cos(th), math.sin(th)
            pts.append(np.array([x, radius * c, radius * s]))
            norms.append(np.array([0.0, -c, -s]))
    return pts, norms


def simulate_curved_sweep(total_bend_deg, arc_len=40.0, n_steps=20, with_gravity=True):
    pts, norms = simulate_corridor_points(with_floor=True)
    H_loc = point_plane_hessian(pts, norms, sigma=0.05)
    H_grav = np.zeros((6, 6))
    if with_gravity:
        sigma_g = math.radians(3.0)
        g = np.array([0.0, 0.0, -1.0])
        H_grav[:3, :3] = (1.0 / (sigma_g ** 2)) * (np.eye(3) - np.outer(g, g))

    total_bend = math.radians(total_bend_deg)
    H_accum = np.zeros((6, 6))
    H_prior = np.diag([1.0 / (0.05 ** 2)] * 3 + [1.0 / (0.20 ** 2)] * 3)
    for k in range(n_steps + 1):
        s = k / float(n_steps)
        yaw = total_bend * s
        if abs(total_bend) < 1e-9:
            t = np.array([arc_len * s, 0.0, 0.0])
        else:
            radius = arc_len / total_bend
            t = np.array([radius * math.sin(yaw), radius * (1.0 - math.cos(yaw)), 0.0])
        c, sn = math.cos(yaw), math.sin(yaw)
        R = np.array([[c, -sn, 0.0], [sn, c, 0.0], [0.0, 0.0, 1.0]])
        # T_0k^{-1} = (R^T, -R^T t)
        Ad_inv = adjoint_se3(R.T, -R.T @ t)
        H_accum += Ad_inv.T @ (H_loc + H_grav) @ Ad_inv

    rank, ndim, evals, _ = nullspace_analysis(H_accum)
    # Axial direction at end or start (x_0)
    u_axial = np.array([0.0, 0.0, 0.0, 1.0, 0.0, 0.0])
    mu_axial = float(u_axial.T @ H_accum @ u_axial) / float(u_axial.T @ H_prior @ u_axial)
    return {
        "bend_deg": total_bend_deg,
        "curvature_1_per_m": round(abs(total_bend) / arc_len, 6),
        "rank": rank,
        "nullspace_dim": ndim,
        "min_norm_eig": float(evals[0]),
        "mu_axial": round(mu_axial, 3),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out-csv", type=Path, default=None)
    args = parser.parse_args()

    # 1. Single-frame regimes
    H_walls = point_plane_hessian(*simulate_corridor_points(with_floor=False))
    r_w, k_w, ev_w, _ = nullspace_analysis(H_walls)
    H_corr = point_plane_hessian(*simulate_corridor_points(with_floor=True))
    r_c, k_c, ev_c, _ = nullspace_analysis(H_corr)
    H_pipe = point_plane_hessian(*simulate_circular_pipe())
    r_p, k_p, ev_p, _ = nullspace_analysis(H_pipe)

    print(f"[Prop 1] Walls-only corridor : rank={r_w} null={k_w}")
    print(f"[Prop 1] Walls+floor corridor: rank={r_c} null={k_c}")
    print(f"[Prop 1] Circular shield pipe: rank={r_p} null={k_p}")

    # 2. Curvature vs axial observability sweep
    rows = []
    for bend in (0.0, 2.0, 5.0, 10.0, 20.0, 30.0, 45.0, 60.0, 90.0):
        row = simulate_curved_sweep(bend)
        rows.append(row)
        print(
            f"[Curvature sweep] bend={row['bend_deg']:4.1f} deg "
            f"kappa={row['curvature_1_per_m']:.5f}/m rank={row['rank']} "
            f"null={row['nullspace_dim']} mu_axial={row['mu_axial']:.3f}"
        )

    if args.out_csv is not None:
        args.out_csv.parent.mkdir(parents=True, exist_ok=True)
        with args.out_csv.open("w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            writer.writeheader()
            writer.writerows(rows)


if __name__ == "__main__":
    main()
