#!/usr/bin/env python3
"""Single 70 s tunnel prefix, using the same smaller crop window in both arms."""
import argparse
import csv
import hashlib
import json
import math
import os
from pathlib import Path
import re
import socket
import subprocess
import sys
import time
from xmlrpc.client import ServerProxy

import yaml

PACKAGE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PACKAGE / "tools/geode"))
from replay_batch import MAPPER, child, stop, wait_for

NAME = "Tunneling_tunnel1_gamma"
FROZEN = PACKAGE / "Log/milestone_b_projection_ab_20261120/off" / NAME


def replay(out, bag, mode):
    out.mkdir()
    params = yaml.safe_load((FROZEN / "parameters.yaml").read_text())
    params["cube_side_length"] = 53.0
    params["mapping"].update(det_range=15.0, map_write_protection=mode, map_write_recovery_en=False)
    config = out / "parameters.yaml"
    config.write_text(yaml.safe_dump(params))
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
    env = dict(os.environ, ROS_MASTER_URI=f"http://127.0.0.1:{port}", ROS_IP="127.0.0.1",
               ROS_HOSTNAME="127.0.0.1", ROS_LOG_DIR=str(out / "ros"))
    core = mapper = player = None
    try:
        core = child(["roscore", "-p", port], out / "master.log", env)
        def ready():
            try:
                return ServerProxy(env["ROS_MASTER_URI"]).getPid("/c2_healthy_crop")[0] == 1
            except OSError:
                return False

        wait_for(ready, 15, "no private ROS master")
        subprocess.run(["rosparam", "load", config], env=env, check=True, timeout=20)
        log = out / "mapper.log"
        mapper = child(["stdbuf", "-oL", "-eL", MAPPER], log, env)
        def log_path():
            if mapper.poll() is not None:
                raise RuntimeError(f"mapper exited: {mapper.returncode}")
            match = re.search(r"Run directory: ([^\s\x1b]+)", log.read_text(errors="replace"))
            return Path(match[1]) if match else None

        run = wait_for(log_path, 20, "missing mapper diagnostics directory")
        (out / "raw_logs").symlink_to(run, target_is_directory=True)
        player = child(["rosbag", "play", "--quiet", "--clock", "--wait-for-subscribers", "-r", "1",
                        "--duration", "70", "--bags", bag, "--topics", "/livox/lidar", "/imu/data"],
                       out / "player.log", env)
        if player.wait(timeout=100) != 0:
            raise RuntimeError(f"player exited: {player.returncode}")
        time.sleep(1)
        subprocess.run(["rosnode", "kill", "/laserMapping"], env=env, check=True, timeout=20)
        if mapper.wait(timeout=60) != 0 or (run / "pgo_errors.txt").exists():
            raise RuntimeError("mapper or PGO failed")
    finally:
        for process in (player, mapper, core):
            stop(process)


def rows(path):
    with path.open() as stream:
        result = {float(row["stamp"]): row for row in csv.DictReader(stream)}
    if not result or max(result) - min(result) < 68.0:
        raise RuntimeError(f"incomplete prefix: {path}")
    return result


def compare(out):
    report, states, traces = {}, {}, {}
    for mode in ("audit", "enforce"):
        raw = out / mode / "raw_logs"
        states[mode] = rows(raw / "map_write.csv")
        traces[mode] = rows(raw / "frontend_update.csv")
        scans = list(states[mode].values())
        report[mode] = dict(processed=len(scans), updates=len(traces[mode]),
                            isolated=sum(row["would_hold"] == "1" for row in scans),
                            crop_scans=sum(int(row["crop_deleted"]) > 0 for row in scans),
                            crop_deleted=sum(int(row["crop_deleted"]) for row in scans))
    paired = sorted(traces["audit"].keys() & traces["enforce"].keys())
    def position_delta(stamp):
        a, b = (traces[m][stamp] for m in ("audit", "enforce"))
        return math.sqrt(sum((float(a[k]) - float(b[k])) ** 2 for k in ("post_x", "post_y", "post_z")))

    crop = sorted(stamp for stamp, row in states["enforce"].items() if int(row["crop_deleted"]) > 0)
    report.update(common_updates=len(paired), same_update_support=traces["audit"].keys() == traces["enforce"].keys(),
                  max_common_position_delta_m=max((position_delta(s) for s in paired), default=None),
                  first_enforce_deletion_stamp=crop[0] if crop else None,
                  max_common_position_delta_after_first_crop_m=max(
                      (position_delta(s) for s in paired if crop and s >= crop[0]), default=None),
                  classification=("no_deleted_points" if not crop else
                                  "isolation_seen" if report["enforce"]["isolated"] else "healthy_crop_observed"))
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    out = args.output.resolve()
    out.mkdir()
    bag = Path(json.loads((FROZEN / "status.json").read_text())["bag"])
    for mode in ("audit", "enforce"):
        replay(out / mode, bag, mode)
    report = compare(out)
    report.update(bag=str(bag), mapper_sha256=hashlib.sha256(MAPPER.read_bytes()).hexdigest(),
                  duration_s=70, det_range_m=15, cube_side_m=53)
    (out / "comparison.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))