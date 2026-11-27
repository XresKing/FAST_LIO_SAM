#!/usr/bin/env python3
"""Evaluate TUM-format estimates against timestamped GEODE position/pose truth."""

import argparse
import csv
import math
from pathlib import Path

import numpy as np


def read_tum(path):
    data = np.loadtxt(path, dtype=float, ndmin=2)
    if data.shape[1] != 8 or not np.isfinite(data).all():
        raise ValueError(f"{path}: expected finite TUM columns t x y z qx qy qz qw")
    order = np.argsort(data[:, 0], kind="stable")
    data = data[order]
    if np.any(np.diff(data[:, 0]) <= 0):
        raise ValueError(f"{path}: timestamps must be unique")
    norms = np.linalg.norm(data[:, 4:8], axis=1)
    if np.any(norms < 1e-8):
        raise ValueError(f"{path}: estimate contains an invalid zero quaternion")
    data[:, 4:8] /= norms[:, None]
    return data


def read_truth(path):
    rows = []
    for line_number, line in enumerate(Path(path).read_text().splitlines(), 1):
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        values = [float(value) for value in line.split()]
        if len(values) != 8 or not np.isfinite(values).all():
            raise ValueError(f"{path}:{line_number}: expected 8 finite columns")
        rows.append(values)
    if not rows:
        raise ValueError(f"{path}: no truth samples")
    data = np.asarray(rows)
    data = data[np.argsort(data[:, 0], kind="stable")]
    # GEODE Urban/Bridge truth files contain duplicate and out-of-order stamps.
    keep = np.r_[np.diff(data[:, 0]) > 1e-9, True]
    data = data[keep]
    if len(data) < 2:
        raise ValueError("ground truth needs at least two distinct timestamps")
    qnorm = np.linalg.norm(data[:, 4:8], axis=1)
    position_only = bool(np.all(qnorm < 1e-8))
    if not position_only and np.any(qnorm < 1e-8):
        raise ValueError("ground truth mixes valid and zero quaternions")
    if not position_only:
        data[:, 4:8] /= qnorm[:, None]
    return data, position_only


def interpolate_truth(truth, times, max_gap):
    indices = np.searchsorted(truth[:, 0], times, side="right")
    valid = (indices > 0) & (indices < len(truth))
    left = np.clip(indices - 1, 0, len(truth) - 1)
    right = np.clip(indices, 0, len(truth) - 1)
    exact = np.isclose(times, truth[left, 0], rtol=0.0, atol=1e-9)
    exact_right = np.isclose(times, truth[right, 0], rtol=0.0, atol=1e-9)
    exact_index = np.where(exact, left, right)
    exact |= exact_right
    left[exact] = exact_index[exact]
    right[exact] = exact_index[exact]
    valid |= exact
    gaps = truth[right, 0] - truth[left, 0]
    valid &= ((gaps > 0) & (gaps <= max_gap)) | (exact & (gaps == 0))
    alpha = np.zeros(len(times))
    interpolated = valid & (gaps > 0)
    alpha[interpolated] = ((times[interpolated] - truth[left[interpolated], 0]) /
                           gaps[interpolated])
    positions = np.full((len(times), 3), np.nan)
    positions[valid] = (truth[left[valid], 1:4] * (1 - alpha[valid, None]) +
                        truth[right[valid], 1:4] * alpha[valid, None])
    return valid, positions


def align_se3(estimate, truth):
    estimate_mean = estimate.mean(axis=0)
    truth_mean = truth.mean(axis=0)
    u, _, vt = np.linalg.svd((estimate - estimate_mean).T @
                             (truth - truth_mean))
    correction = np.eye(3)
    correction[2, 2] = np.linalg.det(u @ vt)
    rotation = u @ correction @ vt
    translation = truth_mean - estimate_mean @ rotation
    return rotation, translation


def independent_se3_rmse(estimate, truth):
    """Best rigid position RMSE on already associated samples."""
    estimate = estimate - estimate.mean(axis=0)
    truth = truth - truth.mean(axis=0)
    rotation, _ = align_se3(estimate, truth)
    residual = estimate @ rotation - truth
    return float(np.sqrt(np.mean(np.sum(residual ** 2, axis=1))))


def quaternion_rotation(qx, qy, qz, qw):
    norm = math.sqrt(qx*qx + qy*qy + qz*qz + qw*qw)
    if norm < 1e-8:
        raise ValueError("platform transform has an invalid quaternion")
    x, y, z, w = qx/norm, qy/norm, qz/norm, qw/norm
    return np.array([[1-2*(y*y+z*z), 2*(x*y-z*w), 2*(x*z+y*w)],
                     [2*(x*y+z*w), 1-2*(x*x+z*z), 2*(y*z-x*w)],
                     [2*(x*z-y*w), 2*(y*z+x*w), 1-2*(x*x+y*y)]])


GEODE_DEVICE_TO_EVAL = {
    "alpha-gnss": ((0.0090, -0.2925, 0.4533),
                   ( -0.0009, -0.00355, 0.0022, 0.9999909)),
    "gamma-gnss": ((0.0305, -0.5959, 0.0902),
                   (-0.0057758, 0.0022253, 0.0140019, 0.9998828)),
    "gamma-leica": ((0.00947221, -0.308202, -0.365733),
                    (-0.00492765, 0.00575961, 0.0117651, 0.999901)),
}


def convert_platform_trajectory(trajectory, transform_name):
    """Apply GEODE's official right-multiplied inverse device transform."""
    translation, quaternion = GEODE_DEVICE_TO_EVAL[transform_name]
    device_from_eval = np.eye(4)
    device_from_eval[:3, :3] = quaternion_rotation(*quaternion)
    device_from_eval[:3, 3] = translation
    return right_transform_trajectory(trajectory, np.linalg.inv(device_from_eval))


def right_transform_trajectory(trajectory, source_from_target):
    """Change the tracked origin; accept one transform or one per pose."""
    transforms = np.broadcast_to(source_from_target, (len(trajectory), 4, 4))
    converted = np.array(trajectory, dtype=float, copy=True)
    for row, transform in zip(converted, transforms):
        pose = np.eye(4)
        pose[:3, :3] = quaternion_rotation(*row[4:8])
        pose[:3, 3] = row[1:4]
        pose = pose @ transform
        row[1:4] = pose[:3, 3]
        row[4:8] = matrix_quaternion(pose[:3, :3])
    return converted


def matrix_quaternion(rotation):
    trace = float(np.trace(rotation))
    if trace > 0:
        s = math.sqrt(trace + 1.0) * 2
        qw = 0.25 * s
        qx = (rotation[2, 1] - rotation[1, 2]) / s
        qy = (rotation[0, 2] - rotation[2, 0]) / s
        qz = (rotation[1, 0] - rotation[0, 1]) / s
    else:
        index = int(np.argmax(np.diag(rotation)))
        if index == 0:
            s = math.sqrt(1 + rotation[0, 0] - rotation[1, 1] - rotation[2, 2]) * 2
            qw = (rotation[2, 1] - rotation[1, 2]) / s
            qx, qy, qz = 0.25*s, (rotation[0, 1] + rotation[1, 0])/s, (rotation[0, 2] + rotation[2, 0])/s
        elif index == 1:
            s = math.sqrt(1 + rotation[1, 1] - rotation[0, 0] - rotation[2, 2]) * 2
            qw = (rotation[0, 2] - rotation[2, 0]) / s
            qx, qy, qz = (rotation[0, 1] + rotation[1, 0])/s, 0.25*s, (rotation[1, 2] + rotation[2, 1])/s
        else:
            s = math.sqrt(1 + rotation[2, 2] - rotation[0, 0] - rotation[1, 1]) * 2
            qw = (rotation[1, 0] - rotation[0, 1]) / s
            qx, qy, qz = (rotation[0, 2] + rotation[2, 0])/s, (rotation[1, 2] + rotation[2, 1])/s, 0.25*s
    return np.array([qx, qy, qz, qw])


def evaluate(path, truth, max_gap, alignment, output_dir, position_only,
             geode_transform):
    estimate = read_tum(path)
    if geode_transform != "none":
        estimate = convert_platform_trajectory(estimate, geode_transform)
    valid, truth_positions = interpolate_truth(truth, estimate[:, 0], max_gap)
    if np.count_nonzero(valid) < 2:
        raise ValueError(f"{path}: fewer than two estimates match truth within {max_gap}s")
    estimate_positions = estimate[valid, 1:4]
    truth_positions = truth_positions[valid]
    rotation, translation, align_name = alignment
    estimate_positions = estimate_positions @ rotation + translation

    errors = np.linalg.norm(estimate_positions - truth_positions, axis=1)
    rmse = math.sqrt(float(np.mean(errors ** 2)))
    print(f"{path}: matched={len(errors)}/{len(estimate)} coverage={len(errors)/len(estimate):.3f} "
          f"position_rmse_m={rmse:.6f} median_m={np.median(errors):.6f} "
          f"p95_m={np.percentile(errors, 95):.6f} alignment={align_name}")

    output_dir.mkdir(parents=True, exist_ok=True)
    aligned_path = output_dir / f"{Path(path).stem}_aligned.csv"
    with aligned_path.open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(("t", "estimate_x", "estimate_y", "estimate_z",
                         "truth_x", "truth_y", "truth_z", "position_error_m"))
        for t, est, gt, error in zip(estimate[valid, 0], estimate_positions,
                                     truth_positions, errors):
            writer.writerow((f"{t:.9f}", *est, *gt, f"{error:.9f}"))
    if position_only:
        print("  Truth has zero quaternions; orientation error was not evaluated.")
    return rmse


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("truth", type=Path, help="GEODE 8-column timestamped truth file")
    parser.add_argument("estimates", nargs="+", type=Path, help="one or more TUM trajectories")
    parser.add_argument("--max-gap", type=float, default=0.1,
                        help="do not interpolate across truth gaps longer than this (s)")
    parser.add_argument("--align", choices=("se3", "none"), default="se3",
                        help="one rigid alignment from the first estimate, shared by all; no scale fitting")
    parser.add_argument("--geode-transform", choices=("none", *GEODE_DEVICE_TO_EVAL),
                        default="none", help="official device-to-evaluation transform; applied equally to all trajectories")
    parser.add_argument("--output-dir", type=Path, default=Path("geode_eval"))
    args = parser.parse_args()
    if args.max_gap <= 0:
        parser.error("--max-gap must be positive")
    truth, position_only = read_truth(args.truth)
    print(f"Truth samples={len(truth)} range=[{truth[0, 0]:.6f}, {truth[-1, 0]:.6f}] "
          f"position_only={position_only}")
    reference = read_tum(args.estimates[0])
    if args.geode_transform != "none":
        reference = convert_platform_trajectory(reference, args.geode_transform)
    reference_valid, reference_truth = interpolate_truth(
        truth, reference[:, 0], args.max_gap)
    if np.count_nonzero(reference_valid) < 2:
        parser.error("first estimate has fewer than two timestamps matched to truth")
    if args.align == "se3":
        rotation, translation = align_se3(reference[reference_valid, 1:4],
                                          reference_truth[reference_valid])
    else:
        rotation, translation = np.eye(3), np.zeros(3)
    alignment = (rotation, translation, args.align)
    print(f"Shared alignment fitted from {args.estimates[0]}")
    failed = False
    for estimate in args.estimates:
        try:
            evaluate(estimate, truth, args.max_gap, alignment,
                     args.output_dir, position_only, args.geode_transform)
        except (ValueError, OSError) as exc:
            failed = True
            print(f"ERROR: {exc}")
    if failed:
        raise SystemExit(1)


if __name__ == "__main__":
    main()