#!/usr/bin/env python3
"""Replay the same bag/config with the four keyframe/takeover combinations.

Requires the workspace ROS environment. Owns an isolated ROS master; does not
change the user's running master or configuration files. No ground-truth claim.
"""
import argparse
import csv
import json
import os
from pathlib import Path
import signal
import subprocess
import time
import xmlrpc.client


def stop(process):
    if process.poll() is None:
        process.send_signal(signal.SIGINT)
        try:
            process.wait(timeout=40)
        except subprocess.TimeoutExpired:
            process.terminate()
            try:
                process.wait(timeout=10)
            except subprocess.TimeoutExpired:
                process.kill()
                process.wait(timeout=10)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("bag", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--duration", type=float, default=100.0)
    parser.add_argument("--rate", type=float, default=1.0)
    parser.add_argument("--port", type=int, default=11325)
    parser.add_argument("--cases", nargs="+", default=["00", "10", "01", "11"], choices=["00", "10", "01", "11"])
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    os.environ["ROS_MASTER_URI"] = f"http://127.0.0.1:{args.port}"
    os.environ["ROS_HOME"] = str(args.output / "ros_home")
    root = Path(__file__).resolve().parents[1]
    (args.output / "arguments.json").write_text(json.dumps(vars(args), default=str, indent=2))
    with (args.output / "master.log").open("w") as master_log:
        master = subprocess.Popen(["roscore", "-p", str(args.port)], stdin=subprocess.DEVNULL, stdout=master_log, stderr=subprocess.STDOUT, start_new_session=True)
        try:
            for _ in range(100):
                try:
                    xmlrpc.client.ServerProxy(os.environ["ROS_MASTER_URI"]).getPid("replay_regression")
                    break
                except OSError:
                    time.sleep(0.1)
            else:
                raise RuntimeError("Isolated ROS master did not start")
            import rospy
            from nav_msgs.msg import Odometry
            rospy.init_node("hallway_regression", disable_signals=True)
            for case in args.cases:
                destination = args.output / case
                destination.mkdir()
                subprocess.run(["rosparam", "load", str(root / "config/mid360.yaml")], check=True)
                parameters = {
                    "use_sim_time": True, "feature_extract_enable": False,
                    "point_filter_num": 3, "max_iteration": 3,
                    "filter_size_surf": 0.3, "filter_size_map": 0.3,
                    "cube_side_length": 1000.0, "runtime_pos_log_enable": False,
                    "pgo_backend/dynamic_keyframe_en": case[0] == "1",
                    "pgo_backend/inertial_takeover_en": case[1] == "1",
                    "degeneracy_aware_feature/debug_en": False,
                    "degeneracy_aware_feature/frontend_update_trace_en": True,
                }
                for key, value in parameters.items():
                    rospy.set_param("/" + key, value)
                (destination / "overrides.json").write_text(json.dumps(parameters, indent=2))
                rows = []

                def receive(message, topic):
                    p = message.pose.pose.position
                    q = message.pose.pose.orientation
                    rows.append([topic, message.header.stamp.to_sec(), p.x, p.y, p.z,
                                 q.x, q.y, q.z, q.w, *message.pose.covariance])

                subscribers = [rospy.Subscriber(topic, Odometry, receive, callback_args=topic, queue_size=10000)
                               for topic in ["/Odometry", "/pgo/odometry"]]
                with (destination / "mapper.log").open("w") as mapper_log, (destination / "player.log").open("w") as player_log:
                    mapper = subprocess.Popen(["rosrun", "fast_lio", "fastlio_mapping"], stdin=subprocess.DEVNULL, stdout=mapper_log, stderr=subprocess.STDOUT, start_new_session=True)
                    try:
                        for _ in range(100):
                            if mapper.poll() is not None:
                                raise RuntimeError(f"Mapper exited during startup, case {case}")
                            state = xmlrpc.client.ServerProxy(os.environ["ROS_MASTER_URI"]).getSystemState("replay_regression")[2]
                            if any(topic == "/livox/lidar" and nodes for topic, nodes in state[1]):
                                break
                            time.sleep(0.1)
                        player = subprocess.Popen(["rosbag", "play", str(args.bag), "--clock", "--rate", str(args.rate),
                                                   "--duration", str(args.duration), "--delay", "1", "--quiet", "--topics", "/livox/imu", "/livox/lidar"],
                                                  stdin=subprocess.DEVNULL, stdout=player_log, stderr=subprocess.STDOUT, start_new_session=True)
                        try:
                            player.wait(timeout=args.duration / args.rate + 120)
                        finally:
                            stop(player)
                        # Drain callbacks by observing stable output, bounded by wall time.
                        last_count, stable = -1, 0
                        for _ in range(100):
                            time.sleep(0.1)
                            stable = stable + 1 if len(rows) == last_count else 0
                            last_count = len(rows)
                            if stable >= 20:
                                break
                    finally:
                        stop(mapper)
                for subscriber in subscribers:
                    subscriber.unregister()
                with (destination / "odometry.csv").open("w") as file:
                    writer = csv.writer(file)
                    writer.writerow(["topic", "stamp", "x", "y", "z", "qx", "qy", "qz", "qw"] + [f"cov_{i}" for i in range(36)])
                    writer.writerows(rows)
                summary = {"case": case, "mapper_exit": mapper.returncode, "player_exit": player.returncode,
                           "mapper_pid": mapper.pid,
                           "diagnostic_directories": [str(path) for path in (root / "Log").glob(f"run_*_{mapper.pid}_*")],
                           "messages": {topic: sum(row[0] == topic for row in rows) for topic in ["/Odometry", "/pgo/odometry"]}}
                (destination / "summary.json").write_text(json.dumps(summary, indent=2))
                print(json.dumps(summary), flush=True)
        finally:
            stop(master)


if __name__ == "__main__":
    main()