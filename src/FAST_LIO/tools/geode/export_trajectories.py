#!/usr/bin/env python3
"""Export frontend and final-batch PGO LiDAR poses from one FAST-LIO run."""

import argparse
import csv
from pathlib import Path


def iter_csv(path):
    with path.open(newline="") as stream:
        yield from csv.DictReader(stream)


def read_csv(path):
    return list(iter_csv(path))


def write_tum(path, poses, prefix):
    with path.open("w") as stream:
        for row in poses:
            values = [row["t"]] + [row[f"{prefix}{field}"] for field in
                                    ("x", "y", "z", "qx", "qy", "qz", "qw")]
            stream.write(" ".join(f"{float(value):.12f}" for value in values) + "\n")


def export_run(run_dir, output_dir):
    run_dir = Path(run_dir)
    output_dir = Path(output_dir)
    final_path = run_dir / "pgo_final.csv"
    keyframes_path = run_dir / "keyframes.csv"
    optimized_path = run_dir / "optimized_poses.csv"
    for path in (final_path, keyframes_path, optimized_path):
        if not path.is_file():
            raise ValueError(f"required run log is missing: {path}")

    final_rows = read_csv(final_path)
    if len(final_rows) != 1:
        raise ValueError("pgo_final.csv must contain exactly one completion record")
    final_batch = int(final_rows[0]["last_successful_batch"])
    if final_batch < 1:
        raise ValueError("run contains no successful PGO batch")

    frontend_rows = read_csv(keyframes_path)
    frontend_by_id = {}
    for row in frontend_rows:
        keyframe_id = int(row["id"])
        if keyframe_id in frontend_by_id:
            previous = frontend_by_id[keyframe_id]
            columns = ("t", "odom_lidar_x", "odom_lidar_y", "odom_lidar_z",
                       "odom_lidar_qx", "odom_lidar_qy", "odom_lidar_qz",
                       "odom_lidar_qw")
            if any(abs(float(row[name]) - float(previous[name])) > 1e-9
                   for name in columns):
                raise ValueError(f"frontend keyframe {keyframe_id} changed across batches")
            continue
        frontend_by_id[keyframe_id] = row
    frontend = list(frontend_by_id.values())
    backend = [row for row in iter_csv(optimized_path)
               if int(row["batch"]) == final_batch]
    if not frontend or not backend:
        raise ValueError("run has no frontend or final-batch PGO poses")
    if (len(frontend) != int(final_rows[0]["keyframes"]) or
            len(backend) != int(final_rows[0]["estimates"])):
        raise ValueError("trajectory sizes do not match the PGO completion record")

    frontend.sort(key=lambda row: int(row["id"]))
    backend.sort(key=lambda row: int(row["id"]))
    if [int(row["id"]) for row in frontend] != [int(row["id"]) for row in backend]:
        raise ValueError("frontend and final PGO keyframe ids do not match")
    for front, back in zip(frontend, backend):
        if abs(float(front["t"]) - float(back["t"])) > 1e-6:
            raise ValueError(f"timestamp mismatch at keyframe {front['id']}")

    output_dir.mkdir(parents=True, exist_ok=True)
    write_tum(output_dir / "fastlio_frontend_lidar.tum", frontend, "odom_lidar_")
    write_tum(output_dir / "pgo_final_lidar.tum", backend, "map_lidar_")
    return final_batch, len(frontend)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run_dir", type=Path)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    output = args.output or args.run_dir / "geode_trajectories"
    batch, count = export_run(args.run_dir, output)
    print(f"Exported {count} paired LiDAR poses from final PGO batch {batch}: {output}")


if __name__ == "__main__":
    main()