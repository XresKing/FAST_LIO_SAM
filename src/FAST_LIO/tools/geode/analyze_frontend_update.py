#!/usr/bin/env python3
"""Compare propagated and corrected position increments at mapper update times."""

import argparse
import csv
from pathlib import Path

import numpy as np

from evaluate_trajectories import interpolate_truth, read_truth


def analyze(trace, truth, max_gap):
    with Path(trace).open(newline="") as stream:
        rows = list(csv.DictReader(stream))
    if len(rows) < 2:
        raise ValueError("need at least two frontend update records")

    times = np.asarray([float(row["stamp"]) for row in rows])
    frame_ids = np.asarray([int(row["frame_id"]) for row in rows])
    pred, post = (np.asarray([[float(row[stage + axis]) for axis in "xyz"] for row in rows])
                  for stage in ("pred_", "post_"))
    if not all(np.isfinite(values).all() for values in (times, pred, post)):
        raise ValueError("trace contains nonfinite timestamps or positions")
    if np.any(np.diff(times) <= 0) or np.any(np.diff(frame_ids) != 1):
        raise ValueError("trace must have increasing timestamps and consecutive update IDs")

    valid, xyz = interpolate_truth(truth, times, max_gap)
    # Alongside vector increments in odom, report step lengths so no global fit is needed.
    for i in range(1, len(rows)):
        row = rows[i]
        prediction = pred[i] - post[i - 1]
        correction = post[i] - pred[i]
        posterior = post[i] - post[i - 1]
        associated = bool(valid[i - 1] and valid[i])
        result = dict(stamp=times[i], time_from_first_s=times[i] - times[0],
                      dt_s=times[i] - times[i - 1], frame_id=frame_ids[i],
                      last_match_points=int(row["last_match_points"]),
                      geometry_valid=int(row["geometry_valid"]), mu_valid=int(row["mu_valid"]),
                      truth_pair_valid=int(associated),
                      truth_step_m=np.linalg.norm(xyz[i] - xyz[i - 1]) if associated else "")
        for label, step in (("prediction", prediction), ("correction", correction),
                            ("posterior", posterior)):
            result.update({f"{label}_d{axis}_m": value for axis, value in zip("xyz", step)})
            result[label + "_step_m"] = np.linalg.norm(step)
        yield result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("trace", type=Path)
    parser.add_argument("truth", type=Path)
    parser.add_argument("output", type=Path, help="new CSV; existing files are not overwritten")
    parser.add_argument("--max-gap", type=float, default=0.12, help="maximum truth interpolation gap, seconds")
    args = parser.parse_args()
    if not np.isfinite(args.max_gap) or args.max_gap <= 0:
        parser.error("--max-gap must be finite and positive")
    try:
        truth, _ = read_truth(args.truth)
        rows = list(analyze(args.trace, truth, args.max_gap))
        with args.output.open("x", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=rows[0])
            writer.writeheader()
            writer.writerows(rows)
    except (OSError, ValueError, KeyError) as error:
        parser.exit(1, f"{error}\n")
    matched = sum(row["truth_pair_valid"] for row in rows)
    print(f"{args.output}: {len(rows)} update intervals, {matched} with truth at both endpoints")


if __name__ == "__main__":
    main()