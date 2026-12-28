#!/usr/bin/env python3
"""Export frontend and final-batch PGO LiDAR poses from one FAST-LIO run."""

import argparse
import bisect
import csv
import math
from pathlib import Path


def _quat_to_rot(qx, qy, qz, qw):
    n = math.sqrt(qx * qx + qy * qy + qz * qz + qw * qw)
    if n < 1e-12:
        return ((1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, 0.0, 1.0))
    x, y, z, w = qx / n, qy / n, qz / n, qw / n
    return (
        (1.0 - 2.0 * (y * y + z * z), 2.0 * (x * y - z * w), 2.0 * (x * z + y * w)),
        (2.0 * (x * y + z * w), 1.0 - 2.0 * (x * x + z * z), 2.0 * (y * z - x * w)),
        (2.0 * (x * z - y * w), 2.0 * (y * z + x * w), 1.0 - 2.0 * (x * x + y * y)),
    )


def _quat_mul(a, b):
    ax, ay, az, aw = a
    bx, by, bz, bw = b
    return (
        aw * bx + ax * bw + ay * bz - az * by,
        aw * by - ax * bz + ay * bw + az * bx,
        aw * bz + ax * by - ay * bx + az * bw,
        aw * bw - ax * bx - ay * by - az * bz,
    )


def _compose_pose(map_from_odom, odom_pose):
    mx, my, mz, mqx, mqy, mqz, mqw = map_from_odom
    ox, oy, oz, oqx, oqy, oqz, oqw = odom_pose
    rm = _quat_to_rot(mqx, mqy, mqz, mqw)
    tx = rm[0][0] * ox + rm[0][1] * oy + rm[0][2] * oz + mx
    ty = rm[1][0] * ox + rm[1][1] * oy + rm[1][2] * oz + my
    tz = rm[2][0] * ox + rm[2][1] * oy + rm[2][2] * oz + mz
    qx, qy, qz, qw = _quat_mul((mqx, mqy, mqz, mqw), (oqx, oqy, oqz, oqw))
    n = math.sqrt(qx * qx + qy * qy + qz * qz + qw * qw)
    if n > 1e-12:
        qx, qy, qz, qw = qx / n, qy / n, qz / n, qw / n
    return (tx, ty, tz, qx, qy, qz, qw)


def _export_online_tum(run_dir, frontend, output_path):
    batches_path = run_dir / "optimization_batches.csv"
    if not batches_path.is_file():
        return False
    batches = []
    for row in iter_csv(batches_path):
        try:
            t_b = float(row["latest_t"])
            pose = tuple(
                float(row[f"map_T_odom_{f}"])
                for f in ("x", "y", "z", "qx", "qy", "qz", "qw")
            )
            batches.append((t_b, int(row["batch"]), pose))
        except (KeyError, ValueError):
            continue
    if not batches:
        return False
    # Earliest batch recorded for each latest_t captures the causal online pose
    # right when that keyframe was incorporated into the graph.
    batches.sort(key=lambda item: (item[0], item[1]))
    batch_ts = [item[0] for item in batches]
    identity = (0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0)
    with output_path.open("w") as stream:
        for row in frontend:
            t_kf = float(row["t"])
            odom_pose = tuple(
                float(row[f"odom_lidar_{f}"])
                for f in ("x", "y", "z", "qx", "qy", "qz", "qw")
            )
            lo = bisect.bisect_left(batch_ts, t_kf - 1e-6)
            if lo < len(batches) and abs(batch_ts[lo] - t_kf) <= 1e-6:
                m_pose = batches[lo][2]
            elif lo > 0:
                m_pose = batches[lo - 1][2]
            else:
                m_pose = identity
            tx, ty, tz, qx, qy, qz, qw = _compose_pose(m_pose, odom_pose)
            vals = (t_kf, tx, ty, tz, qx, qy, qz, qw)
            stream.write(" ".join(f"{v:.12f}" for v in vals) + "\n")
    return True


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


def _export_online_published_tum(run_dir, output_path):
    pub_path = run_dir / "online_published_poses.csv"
    if not pub_path.is_file():
        return False
    rows_by_t = {}
    for row in iter_csv(pub_path):
        try:
            vals = tuple(float(row[k]) for k in ("t", "x", "y", "z", "qx", "qy", "qz", "qw"))
        except (KeyError, ValueError):
            continue
        t_key = round(vals[0], 6)
        if t_key not in rows_by_t:
            rows_by_t[t_key] = vals
    if not rows_by_t:
        return False
    rows = sorted(rows_by_t.values(), key=lambda r: r[0])
    with output_path.open("w") as stream:
        for vals in rows:
            stream.write(" ".join(f"{v:.12f}" for v in vals) + "\n")
    return True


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
    _export_online_tum(run_dir, frontend, output_dir / "pgo_online_batchsync_lidar.tum")
    # Preserve legacy filename alias for batch-synced causal reconstruction.
    _export_online_tum(run_dir, frontend, output_dir / "pgo_online_lidar.tum")
    _export_online_published_tum(run_dir, output_dir / "pgo_online_published_lidar.tum")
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