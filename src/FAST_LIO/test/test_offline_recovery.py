#!/usr/bin/env python3
"""CLI tests with a synthetic graph; never use these inputs as physical evidence."""
import csv
from pathlib import Path
import subprocess
import sys
import tempfile


def write_csv(path, rows):
    with path.open("w", newline="") as stream:
        csv.writer(stream, lineterminator="\n").writerows(rows)


def fixture(run):
    run.mkdir()
    pose = ["x", "y", "z", "qx", "qy", "qz", "qw"]
    prefixes = [[str(i + 1), str(i), str(10 + i), str(100 + i)] for i in range(2)]
    values = [[i, 0, 0, 0, 0, 0, 1] for i in range(2)]
    keys = ["batch", "id", "frame_id", "t"]
    write_csv(run / "keyframes.csv", [keys + ["odom_lidar_" + p for p in pose]] +
              [key + value for key, value in zip(prefixes, values)])
    write_csv(run / "optimized_poses.csv", [keys + ["map_lidar_" + p for p in pose],
                                          prefixes[0] + values[0],
                                          ["2"] + prefixes[0][1:] + values[0], prefixes[1] + values[1]])
    write_csv(run / "gravity.csv", [keys + ["inserted"]] + [key + [0] for key in prefixes])
    write_csv(run / "pgo_final.csv", [["last_successful_batch", "keyframes", "estimates", "verified_loops"],
                                    [2, 2, 2, 0]])
    cov = [f"cov_{i}{j}" for i in range(6) for j in range(6)]
    write_csv(run / "pose_factors.csv", [["batch", "factor_index", "type", "from_id", "to_id"] +
              ["measurement_" + p for p in pose] + cov,
              [1, 0, "prior", 0, 0] + values[0] + [1e-8 if i % 7 == 0 else 0 for i in range(36)],
              [2, 1, "odom", 0, 1] + values[1] + [1 if i % 7 == 0 else 0 for i in range(36)]])
    return ["from_id", "from_frame_id", "from_t", "to_id", "to_frame_id", "to_t"], prefixes[0][1:] + prefixes[1][1:]


def main(executable):
    with tempfile.TemporaryDirectory(prefix="offline_recovery_unit_") as tmp:
        tmp = Path(tmp)
        run = tmp / "run"
        keys, endpoints = fixture(run)
        measurements, refs = tmp / "measurements.csv", tmp / "refs.csv"
        axis = ["axis_x", "axis_y", "axis_z", "displacement_m"]
        e_header = keys + axis + ["sigma_m", "label", "source", "review", "evidence_sha256"]
        edge = endpoints + [1, 0, 0, 2, .1, "covisible", "historical_registration", "accepted", "a" * 64]
        write_csv(measurements, [e_header, edge])
        write_csv(refs, [["metric"] + keys + axis + ["map_lidar_x", "map_lidar_y", "map_lidar_z",
                                                     "review", "reference_id"],
                         ["weak_axis_displacement_error"] + endpoints + [1, 0, 0, 2, "", "", "",
                                                                        "independent_verified", "fixture"],
                         ["exit_position_error"] + endpoints + ["", "", "", "", 2, 0, 0,
                                                               "independent_verified", "fixture"]])

        def call(name, *args, ok=True):
            out = tmp / name
            result = subprocess.run([executable, str(run), str(out), *map(str, args)], text=True,
                                    capture_output=True, timeout=30)
            assert (result.returncode == 0) == ok, result
            if not ok:
                assert not out.exists(), out
                return result.stderr
            assert (out / "COMPLETE.txt").exists()
            with (out / "recovery_metrics.csv").open() as stream:
                return list(csv.DictReader(stream))

        for row in call("missing", "--recovery-edges", "on"):
            assert row["off_m"] == row["on_m"] == "N/A"
        for row in call("off", "--recovery-edges", "off", "--reference", refs):
            assert float(row["off_m"]) == float(row["on_m"]) == 1.0
        for row in call("on", "--recovery-edges", "on", "--measurements", measurements, "--reference", refs):
            assert float(row["off_m"]) == 1.0 and 0 < float(row["on_m"]) < .02, row
        assert "Unexpected" in call("off_edge", "--recovery-edges", "off", "--measurements", measurements, ok=False)
        cases = [(11, "noncovisible", "unapproved"), (5, 999, "identity/stamp"), (6, 0, "unit vector")]
        for index, value, error in cases:
            invalid = edge.copy()
            invalid[index] = value
            write_csv(measurements, [e_header, invalid])
            assert error in call(f"invalid_{index}", "--recovery-edges", "on", "--measurements", measurements, ok=False)
    print("PASS: offline recovery OFF/ON, missing reference, rejection guards, and two checkpoint metrics")


if __name__ == "__main__":
    main(str(Path(sys.argv[1]).resolve(strict=True)))