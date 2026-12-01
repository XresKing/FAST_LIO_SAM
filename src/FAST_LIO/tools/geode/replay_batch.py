#!/usr/bin/env python3
"""Replay the selected local GEODE and Hesai bags on a private ROS master."""

import argparse
import datetime
import fcntl
import hashlib
import json
import os
import re
import signal
import socket
import subprocess
import time
from pathlib import Path
from xmlrpc.client import ServerProxy

import genpy
import rosbag
import yaml

from export_trajectories import export_run, read_csv


PACKAGE = Path(__file__).resolve().parents[2]
MAPPER = PACKAGE.parents[1] / "devel/lib/fast_lio/fastlio_mapping"
MANIFEST = (
    ("gamma", "flat_surfaces_smooth", "Flat_Surfaces/flat_surfaces_smooth", "none", .12),
    ("gamma", "flat_surfaces_aggressive", "Flat_Surfaces/flat_surfaces_aggressive", "none", .12),
    ("hesai", "exp01_construction_ground_level", None, "none", 2.2),
    ("hesai", "exp06_construction_upper_level_3", None, "none", 2.2),
    ("gamma", "Tunneling_tunnel1_gamma", "metro_tunnel/Tunneling_tunnel1", "gamma-leica", .75),
    ("alpha", "bridge01", "Bridge/bridge01", "none", .1),
    ("alpha", "bridge02", "Bridge/bridge02", "none", .1),
    ("alpha", "Urban_Tunnel01", "Urban_tunnel/Urban_Tunnel01", "none", .1),
    ("alpha", "Offroad1_alpha", "offroad/Offroad1", "alpha-gnss", .1),
    ("gamma", "Shield_tunnel1_gamma", "metro_tunnel/Shield_tunnel1", "gamma-leica", .75),
    ("alpha", "Inland_Waterways_Long_Alpha", "Inland_Waterways/Inland_Waterways_Long_beta", "alpha-gnss", .1),
)


def write_json(path, data):
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(data, indent=2, ensure_ascii=False) + "\n")
    temporary.replace(path)


def child(command, logfile, env):
    with logfile.open("wb") as stream:
        return subprocess.Popen([str(x) for x in command], env=env,
                                stdin=subprocess.DEVNULL, stdout=stream,
                                stderr=subprocess.STDOUT, start_new_session=True)


def stop(process):
    if process is None or process.poll() is not None:
        return
    for sig, grace in ((signal.SIGINT, 8), (signal.SIGTERM, 3), (signal.SIGKILL, 3)):
        try:
            os.killpg(process.pid, sig)
            process.wait(timeout=grace)
            return
        except subprocess.TimeoutExpired:
            continue
        except ProcessLookupError:
            return


def wait_for(predicate, timeout, error):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        result = predicate()
        if result:
            return result
        time.sleep(.4)
    raise RuntimeError(error)


def last_frame(path):
    if not path.is_file():
        return None
    with path.open("rb") as stream:
        header = stream.readline().decode().strip().split(",")
        data_start = stream.tell()
        stream.seek(max(data_start, path.stat().st_size - 8192))
        if stream.tell() != data_start:
            stream.readline()
        lines = stream.read().splitlines(keepends=True)
    for line in reversed(lines):
        if not line.endswith(b"\n"):
            continue
        fields = line.decode().strip().split(",")
        if len(fields) == len(header):
            return int(fields[header.index("frame_id")]), float(fields[header.index("t")])
    return None


def parameters(platform):
    config_path = PACKAGE / "config" / ("hesai.yaml" if platform == "hesai" else f"geode_{platform}.yaml")
    params = yaml.safe_load(config_path.read_text())
    params.update(use_sim_time=platform != "hesai", feature_extract_enable=False,
                  point_filter_num=2, max_iteration=3, filter_size_surf=.5,
                  filter_size_map=.5, cube_side_length=1000, runtime_pos_log_enable=False)
    params["publish"].update(path_en=False, scan_publish_en=False,
                             dense_publish_en=False, scan_bodyframe_pub_en=False)
    params["pcd_save"]["pcd_save_en"] = False
    params["degeneracy_aware_feature"].update(diagnostics_en=True, debug_en=False)
    params["pgo_backend"].update(enable=True, enable_loop_factors=False, loop_candidate_num=0,
                                 enable_adaptive_covariance=True, enable_gravity_factors=True,
                                 publish_global_map=False)
    env_bools = {
        "PGO_LOOPS": ("enable_loop_factors", lambda v: (
            params["pgo_backend"].update(loop_candidate_num=5 if v else 0))),
        "PGO_GRAVITY": ("enable_gravity_factors", None),
        "PGO_ADAPTIVE": ("enable_adaptive_covariance", None),
        "PGO_TAKEOVER": ("inertial_takeover_en", None),
        "PGO_DYNAMIC": ("dynamic_keyframe_en", None),
        "PGO_MU_GRAVITY": ("enable_mu_gravity_gating", None),
        "PGO_MU_COV": ("enable_mu_coupled_covariance", None),
        "PGO_MU_LOOP": ("enable_mu_loop_covariance", None),
        "PGO_MU_DYNAMIC": ("enable_mu_dynamic_keyframe", None),
    }
    for env_key, (param_key, hook) in env_bools.items():
        raw = os.environ.get(env_key)
        if raw is not None:
            enabled = raw.strip().lower() in ("1", "true", "yes", "on")
            params["pgo_backend"][param_key] = enabled
            if hook is not None:
                hook(enabled)
    return params


def run_sequence(item, args, out, state):
    platform, name, truth, transform, gap = item
    params = parameters(platform)
    if args.frontend_update_trace:
        params["degeneracy_aware_feature"]["frontend_update_trace_en"] = True
    lidar, imu = (params["common"][k] for k in ("lid_topic", "imu_topic"))
    folder = args.bags / ("exp" if platform == "hesai" else "GEODE")
    bag_path = args.output / "repair/bridge02.bag" if name == "bridge02" else folder / f"{name}.bag"
    archive = folder / "traj-20261118T020737Z-1-001/traj"
    truth_path = archive / f"{truth}.txt" if truth else folder / f"{name}.txt"
    playback_rate = args.rate or (.5 if platform == "hesai" else 1.)
    state.update(platform=platform, bag=str(bag_path), truth=str(truth_path), transform=transform,
                 gap=gap, playback_rate=playback_rate, lidar_topic=lidar, imu_topic=imu)
    with rosbag.Bag(str(bag_path)) as bag:
        topics = bag.get_type_and_topic_info().topics
        expected_type = "livox_ros_driver/CustomMsg" if platform == "gamma" else "sensor_msgs/PointCloud2"
        if topics[lidar].msg_type != expected_type or topics[imu].msg_type != "sensor_msgs/Imu":
            raise ValueError("unexpected LiDAR/IMU message types")
        start, end = bag.get_start_time(), bag.get_end_time()
        lidar_count = topics[lidar].message_count
        # Use the actual last LiDAR header rather than the rosbag record clock.
        final_lidar = None
        for _, message, _ in bag.read_messages(topics=[lidar], start_time=genpy.Time.from_sec(end - 2)):
            final_lidar = message
        if final_lidar is None:
            raise ValueError("no LiDAR messages near the bag end")
        target = final_lidar.header.stamp.to_sec()
    state.update(bag_start=start, bag_end=end, input_lidar_count=lidar_count, last_lidar_header=target)
    (out / "parameters.yaml").write_text(yaml.safe_dump(params, sort_keys=False))
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
    env = dict(os.environ, ROS_MASTER_URI=f"http://127.0.0.1:{port}",
               ROS_IP="127.0.0.1", ROS_HOSTNAME="127.0.0.1", ROS_LOG_DIR=str(out / "ros"))
    core = mapper = player = None
    try:
        core = child(["roscore", "-p", port], out / "master.log", env)
        server = ServerProxy(env["ROS_MASTER_URI"])

        def core_ready():
            try:
                return server.getPid("/geode_batch")[0] == 1
            except OSError:
                return False

        wait_for(core_ready, 15, "private ROS master did not start")
        subprocess.run(["rosparam", "load", str(out / "parameters.yaml")], env=env, check=True, timeout=20)
        mapper = child(["stdbuf", "-oL", "-eL", MAPPER], out / "mapper.log", env)

        def run_directory():
            if mapper.poll() is not None:
                raise RuntimeError(f"mapper exited at startup: {mapper.returncode}")
            text = re.sub(r"\x1b\[[0-9;]*m", "", (out / "mapper.log").read_text(errors="replace"))
            match = re.search(r"event=run_created\s+directory=([^\s]+)", text)
            if not match:
                match = re.search(r"Run directory: ([^\s]+)", text)
            return Path(match[1]) if match else None

        run = wait_for(run_directory, 20, "mapper did not report a diagnostics directory")
        state["run_dir"] = str(run)
        (out / "raw_logs").symlink_to(run, target_is_directory=True)
        write_json(out / "status.json", state)
        player = child(["rosbag", "play", "--quiet", "--clock", "--wait-for-subscribers",
                        "-r", playback_rate, "--bags", bag_path, "--topics", lidar, imu],
                       out / "player.log", env)
        deadline = time.monotonic() + max(120, 1.5 * (end - start) / playback_rate + 45)
        while player.poll() is None:
            if mapper.poll() is not None:
                raise RuntimeError(f"mapper exited during playback: {mapper.returncode}")
            if time.monotonic() > deadline:
                raise RuntimeError("playback exceeded its wall-clock deadline")
            time.sleep(1)
        if player.returncode != 0:
            raise RuntimeError(f"player exited with code {player.returncode}")
        state["player_exit_code"] = player.returncode
        state["status"] = "draining"
        write_json(out / "status.json", state)
        try:
            wait_for(lambda: (last_frame(run / "degeneracy_log.csv") or (0, 0))[1] >= target - .65,
                     30, "mapper did not reach the tail of the bag")
        except RuntimeError as exc:
            state["drain_warning"] = str(exc)
        subprocess.run(["rosnode", "kill", "/laserMapping"], env=env, check=True,
                       timeout=30, stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
        if mapper.wait(timeout=900) != 0:
            raise RuntimeError(f"mapper exited with code {mapper.returncode}")
        marker = read_csv(run / "pgo_final.csv")[0]
        batch, count = export_run(run, out / "trajectories")
        tail = last_frame(run / "degeneracy_log.csv")
        if tail is None:
            raise RuntimeError("no completed frontend frames")
        errors = run / "pgo_errors.txt"
        if errors.exists() and errors.stat().st_size:
            raise RuntimeError("PGO recorded optimization errors")
        state.update(status="exported", batch=batch, keyframes=count,
                     verified_loops=int(marker["verified_loops"]), frontend_frames=tail[0],
                     frontend_end=tail[1], frontend_fraction=tail[0] / lidar_count,
                     lidar_tail_gap_s=target - tail[1])
        if state["frontend_fraction"] < .98 or state["lidar_tail_gap_s"] > .65:
            state["status"] = "partial"
    finally:
        for process in (player, mapper, core):
            stop(process)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--bags", type=Path, default=Path.home() / "SLAM/bags")
    parser.add_argument("--only", nargs="+", choices=[item[1] for item in MANIFEST])
    parser.add_argument("--rate", type=float)
    parser.add_argument("--frontend-update-trace", action="store_true",
                        help="record the IMU prediction and LiDAR posterior for each mapper update")
    args = parser.parse_args()
    if args.rate is not None and not 0 < args.rate <= 4:
        parser.error("--rate must be in (0, 4]")
    args.output = args.output.resolve()
    args.bags = args.bags.resolve()
    args.output.mkdir(parents=True, exist_ok=True)
    with (args.output / "batch.lock").open("w") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if not (args.output / "batch_metadata.json").exists():
            with MAPPER.open("rb") as stream:
                digest = hashlib.sha256()
                for chunk in iter(lambda: stream.read(1024 * 1024), b""):
                    digest.update(chunk)
            write_json(args.output / "batch_metadata.json", {"mapper": str(MAPPER),
                       "mapper_sha256": digest.hexdigest(), "manifest": MANIFEST})
        for item in MANIFEST:
            name = item[1]
            if args.only and name not in args.only:
                continue
            out = args.output / name
            if out.exists():
                print(f"Skipping existing directory: {out}", flush=True)
                continue
            out.mkdir()
            state = {"sequence": name, "status": "running", "started": datetime.datetime.now().isoformat()}
            write_json(out / "status.json", state)
            print(f"START {name}", flush=True)
            start = time.monotonic()
            try:
                run_sequence(item, args, out, state)
            except Exception as exc:
                state.update(status="failed", error=f"{type(exc).__name__}: {exc}")
            state["wall_seconds"] = round(time.monotonic() - start, 1)
            write_json(out / "status.json", state)
            print(f"END {name} {state['status']} {state.get('error', '')}", flush=True)
    print("REPLAY FINISHED", flush=True)


if __name__ == "__main__":
    main()