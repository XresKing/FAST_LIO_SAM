#!/usr/bin/env python3
"""Check batch completion, paired trajectory exports, and reported statistics."""

import argparse
import json
from pathlib import Path

import numpy as np

from evaluate_trajectories import independent_se3_rmse
from export_trajectories import read_csv


def require(condition, message):
    if not condition:
        raise ValueError(message)


def verify_sequence(folder, row):
    state = json.loads((folder / "status.json").read_text())
    marker, = read_csv(folder / "raw_logs/pgo_final.csv")
    count = int(row["keyframes"])
    require(state["status"] == row["status"], "report and replay status differ")
    require(count == state["keyframes"] == int(marker["keyframes"]) == int(marker["estimates"])
            and state["batch"] == int(marker["last_successful_batch"]), "completion counts differ")
    front, back = (np.loadtxt(folder / "trajectories" / name, ndmin=2) for name in
                   ("fastlio_frontend_lidar.tum", "pgo_final_lidar.tum"))
    require(front.shape == back.shape == (count, 8) and np.isfinite(front).all() and np.isfinite(back).all(),
            "invalid trajectory shape or nonfinite values")
    require(np.array_equal(front[:, 0], back[:, 0]) and np.all(np.diff(front[:, 0]) > 0),
            "paired timestamps differ or are not increasing")

    evaluation = folder / "evaluation"
    data = np.loadtxt(evaluation / "matched_errors.csv", delimiter=",", skiprows=1, ndmin=2)
    require(data.shape == (int(row["matched"]), 12) and np.isfinite(data).all(), "invalid matched error rows")
    require(np.all(np.diff(data[:, 0]) > 0) and np.isclose(float(row["coverage"]),
            len(data) / int(row["eligible"]), atol=1e-12, rtol=0), "invalid match stamps or coverage")
    for leg, columns, error_col in (("front", slice(1, 4), 10), ("back", slice(4, 7), 11)):
        errors = np.linalg.norm(data[:, columns] - data[:, 7:10], axis=1)
        require(np.allclose(errors, data[:, error_col], atol=1e-9, rtol=0), f"{leg} per-pose error differs")
        values = {"rmse": np.sqrt(np.mean(errors ** 2)), "median": np.median(errors),
                  "p95": np.percentile(errors, 95), "max": errors.max()}
        for key, value in values.items():
            require(np.isclose(float(row[f"{leg}_{key}_m"]), value, atol=1e-9, rtol=0),
                    f"{leg} {key} differs from the error CSV")
    independent = independent_se3_rmse(data[:, 4:7], data[:, 7:10])
    metrics = json.loads((evaluation / "metrics.json").read_text())
    require(np.isclose(float(row["back_independent_rmse_m"]), independent, atol=1e-9, rtol=0) and
            np.isclose(metrics["back_independent_rmse_m"], independent, atol=1e-9, rtol=0),
            "independent PGO RMSE differs from the saved matched positions")
    require(independent <= float(row["back_rmse_m"]) + 1e-9, "independent RMSE exceeds shared RMSE")
    for name in ("trajectory.png", "error_vs_time.png"):
        with (evaluation / name).open("rb") as stream:
            require(stream.read(8) == b"\x89PNG\r\n\x1a\n", f"invalid PNG: {name}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--in-progress", action="store_true", help="allow pending, running, and draining rows")
    args = parser.parse_args()
    root = args.output.resolve()
    expected = [item[1] for item in json.loads((root / "batch_metadata.json").read_text())["manifest"]]
    rows = read_csv(root / "metrics.csv")
    if [row["sequence"] for row in rows] != expected:
        parser.error("metrics rows do not match the batch manifest")
    passed = failed = 0
    for row in rows:
        name = row["sequence"]
        if args.in_progress and row["status"] in {"pending", "running", "draining"}:
            print(f"PENDING {name}: {row['status']}")
            continue
        try:
            require(row["status"] in {"exported", "partial"} and row["matched"],
                    row["evaluation_error"] or row["error"] or row["status"])
            verify_sequence(root / name, row)
        except (ValueError, OSError, KeyError) as exc:
            failed += 1
            print(f"FAIL {name}: {exc}")
        else:
            passed += 1
            print(f"PASS {name}: {row['keyframes']} poses, {row['matched']}/{row['eligible']} matches")
    print(f"Verified {passed}/{len(rows)} sequences; {failed} failed")
    raise SystemExit(bool(failed))


if __name__ == "__main__":
    main()