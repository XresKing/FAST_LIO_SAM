#!/usr/bin/env python3
import csv
import importlib.util
import json
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np


TOOLS = Path(__file__).resolve().parents[1] / "tools" / "geode"


def load_tool(name):
    spec = importlib.util.spec_from_file_location(name, TOOLS / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


exporter = load_tool("export_trajectories")
evaluator = load_tool("evaluate_trajectories")
sys.path.insert(0, str(TOOLS))
batch = load_tool("batch_report")
frontend = load_tool("analyze_frontend_update")


class GeodeTrajectoryToolsTest(unittest.TestCase):
    def test_frontend_update_step_decomposition_and_missing_truth(self):
        with tempfile.TemporaryDirectory() as temporary:
            trace = Path(temporary) / "trace.csv"
            trace.write_text(
                "stamp,frame_id,pred_x,pred_y,pred_z,post_x,post_y,post_z,"
                "last_match_points,geometry_valid,mu_valid\n"
                "1,1,0,0,0,1,0,0,20,1,1\n"
                "2,2,3,0,0,3,4,0,20,1,1\n"
                "3,3,3,4,0,3,4,0,0,0,0\n")
            truth = np.array([[1, 0, 0, 0], [2, 1, 0, 0], [4, 3, 0, 0]])
            first, second = frontend.analyze(trace, truth, max_gap=0.5)
            self.assertEqual(first["prediction_step_m"], 2)
            self.assertEqual(first["correction_step_m"], 4)
            self.assertAlmostEqual(first["posterior_step_m"], np.sqrt(20))
            self.assertEqual(first["truth_step_m"], 1)
            self.assertEqual(second["truth_pair_valid"], 0)
            self.assertEqual(second["truth_step_m"], "")
            self.assertEqual(second["correction_step_m"], 0)

    def test_export_uses_only_last_successful_backend_batch(self):
        with tempfile.TemporaryDirectory() as temporary:
            run = Path(temporary) / "run"
            out = Path(temporary) / "out"
            run.mkdir()
            (run / "pgo_final.csv").write_text(
                "last_successful_batch,keyframes,estimates,verified_loops\n2,2,2,0\n")
            header = ("batch,id,frame_id,t,cloud_points,odom_lidar_x,odom_lidar_y,"
                      "odom_lidar_z,odom_lidar_qx,odom_lidar_qy,odom_lidar_qz,odom_lidar_qw,"
                      "imu_T_lidar_x,imu_T_lidar_y,imu_T_lidar_z,imu_T_lidar_qx,"
                      "imu_T_lidar_qy,imu_T_lidar_qz,imu_T_lidar_qw,interval_samples,"
                      "interval_invalid_samples,interval_start,interval_end,interval_last_frame_id\n")
            suffix = ",0,0,0,0,0,0,1,1,0,10,10,1\n"
            rows = ("1,0,1,10,1,0,0,0,0,0,0,1" + suffix
                    + "2,0,1,10,1,0,0,0,0,0,0,1" + suffix
                    + "2,1,2,11,1,1,0,0,0,0,0,1" + suffix)
            (run / "keyframes.csv").write_text(header + rows)
            pgo_header = "batch,id,frame_id,t,map_lidar_x,map_lidar_y,map_lidar_z,map_lidar_qx,map_lidar_qy,map_lidar_qz,map_lidar_qw\n"
            pgo_rows = ("1,0,1,10,0,0,0,0,0,0,1\n"
                        "2,0,1,10,0,0,0,0,0,0,1\n"
                        "2,1,2,11,1.1,0,0,0,0,0,1\n")
            (run / "optimized_poses.csv").write_text(pgo_header + pgo_rows)
            batch, count = exporter.export_run(run, out)
            self.assertEqual((batch, count), (2, 2))
            trajectory = np.loadtxt(out / "pgo_final_lidar.tum")
            np.testing.assert_allclose(trajectory[:, 1], [0.0, 1.1])

    def test_evaluation_sorts_truth_and_skips_long_gaps(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            truth_path = root / "truth.txt"
            truth_path.write_text(
                "3 3 0 0 0 0 0 0\n"
                "0 0 0 0 0 0 0 0\n"
                "1 1 0 0 0 0 0 0\n")
            truth, position_only = evaluator.read_truth(truth_path)
            self.assertTrue(position_only)
            valid, positions = evaluator.interpolate_truth(
                truth, np.array([0.5, 2.0, 3.0]), max_gap=1.1)
            np.testing.assert_array_equal(valid, [True, False, True])
            np.testing.assert_allclose(positions[0], [0.5, 0.0, 0.0])
            np.testing.assert_allclose(positions[2], [3.0, 0.0, 0.0])

    def test_se3_alignment_does_not_apply_scale(self):
        estimate = np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0],
                             [0.0, 2.0, 0.0]])
        rotation = np.array([[0.0, -1.0, 0.0],
                             [1.0, 0.0, 0.0],
                             [0.0, 0.0, 1.0]])
        truth = estimate @ rotation + np.array([4.0, -2.0, 1.0])
        fitted_rotation, fitted_translation = evaluator.align_se3(estimate, truth)
        np.testing.assert_allclose(estimate @ fitted_rotation + fitted_translation,
                                   truth, atol=1e-12)

    def test_shared_alignment_retains_relative_frontend_backend_error(self):
        reference = np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0],
                              [0.0, 1.0, 0.0]])
        truth = reference + np.array([3.0, -2.0, 1.0])
        rotation, translation = evaluator.align_se3(reference, truth)
        backend = reference + np.array([0.05, 0.0, 0.0])
        aligned_backend = backend @ rotation + translation
        np.testing.assert_allclose(aligned_backend - truth,
                                   np.tile([0.05, 0.0, 0.0], (3, 1)), atol=1e-12)

    def test_geode_device_transform_preserves_rigid_distances(self):
        trajectory = np.array([[0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0],
                               [1.0, 2.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0]])
        converted = evaluator.convert_platform_trajectory(trajectory, "alpha-gnss")
        self.assertAlmostEqual(np.linalg.norm(converted[1, 1:4] - converted[0, 1:4]),
                               2.0, places=8)

    def test_evaluator_writes_position_errors(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            truth_path = root / "truth.txt"
            estimate_path = root / "estimate.tum"
            truth_path.write_text("0 0 0 0 0 0 0 0\n1 1 0 0 0 0 0 0\n")
            estimate_path.write_text("0 0 0 0 0 0 0 1\n1 1.2 0 0 0 0 0 1\n")
            truth, position_only = evaluator.read_truth(truth_path)
            alignment = (np.eye(3), np.zeros(3), "none")
            rmse = evaluator.evaluate(estimate_path, truth, 0.1, alignment,
                                      root / "out", position_only, "none")
            self.assertAlmostEqual(rmse, np.sqrt(0.02), places=8)
            with (root / "out" / "estimate_aligned.csv").open() as stream:
                self.assertEqual(len(list(csv.DictReader(stream))), 2)

    def test_imu_origin_removes_body_fixed_lever_arm(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            (root / "raw_logs").mkdir()
            (root / "raw_logs/keyframes.csv").write_text(
                "id,t,imu_T_lidar_x,imu_T_lidar_y,imu_T_lidar_z,imu_T_lidar_qx,"
                "imu_T_lidar_qy,imu_T_lidar_qz,imu_T_lidar_qw\n"
                "0,0,1,0,0,0,0,0,1\n1,1,1,0,0,0,0,0,1\n")
            q = np.sqrt(0.5)
            poses = np.array([[0, 1, 0, 0, 0, 0, 0, 1], [1, 2, 4, 0, 0, 0, q, q]])
            front, back = batch.imu_trajectory(root, poses, poses.copy())
            np.testing.assert_allclose(front[:, 1:4], [[0, 0, 0], [2, 3, 0]], atol=1e-12)
            np.testing.assert_array_equal(front, back)

    def test_sparse_association_interpolates_estimates_at_truth_only(self):
        front = np.array([[0, 0, 0, 0, 0, 0, 0, 1], [2, 2, 0, 0, 0, 0, 0, 1],
                          [9, 9, 0, 0, 0, 0, 0, 1]], dtype=float)
        back = front.copy()
        back[:, 2] = 0.5
        truth = np.array([[1, 1, 0, 0, 0, 0, 0, 0], [5, 5, 0, 0, 0, 0, 0, 0],
                          [9, 9, 0, 0, 0, 0, 0, 0]])
        t, f, b, gt, total = batch.associate(front, back, truth, 2.2, True)
        np.testing.assert_array_equal(t, [1, 9])
        np.testing.assert_array_equal(f, gt)
        np.testing.assert_array_equal(b[:, 1], [0.5, 0.5])
        self.assertEqual(total, 3)

    def test_pair_flags_overextended_and_compressed_trajectories(self):
        truth = np.array([[0, 0, 0, 0, 0, 0, 0, 1], [1, 20, 0, 0, 0, 0, 0, 1],
                          [2, 0, 10, 0, 0, 0, 0, 1]], dtype=float)
        for scale, anomalies in ((.15, ["compressed"]), (20., ["inflated"]), (1., [])):
            with self.subTest(scale=scale):
                front = truth.copy()
                front[:, 1:4] *= scale
                metrics, _ = batch.evaluate_pair(front, front, truth, .1, False)
                self.assertEqual(metrics["extent_anomalies"], anomalies)
                self.assertEqual(metrics["gross_divergence"], bool(anomalies))

    def test_independent_rmse_removes_rigid_shift_but_not_scale(self):
        truth = np.array([[0, 0, 0, 0, 0, 0, 0, 1], [1, 1, 0, 0, 0, 0, 0, 1],
                          [2, 0, 2, 0, 0, 0, 0, 1], [3, 0, 0, 3, 0, 0, 0, 1]], dtype=float)
        back = truth.copy()
        rotation = np.array([[0., -1., 0.], [1., 0., 0.], [0., 0., 1.]])
        back[:, 1:4] = truth[:, 1:4] @ rotation + [5., 2., 1.]
        metrics, _ = batch.evaluate_pair(truth, back, truth, .1, False)
        self.assertEqual(metrics["matched"], 4)
        self.assertGreater(metrics["back"]["rmse"], 1.)
        self.assertAlmostEqual(metrics["back_independent_rmse_m"], 0., places=12)
        back[:, 1:4] *= 2.
        metrics, _ = batch.evaluate_pair(truth, back, truth, .1, False)
        centered_truth = truth[:, 1:4] - truth[:, 1:4].mean(axis=0)
        self.assertAlmostEqual(metrics["back_independent_rmse_m"], np.linalg.norm(centered_truth) / 2)

    def test_independent_rmse_upgrades_cached_matches_without_truth_or_replay(self):
        with tempfile.TemporaryDirectory() as temporary:
            folder = Path(temporary)
            (folder / "status.json").write_text("{}")
            out = folder / "evaluation"
            out.mkdir()
            matches = out / "matched_errors.csv"
            truth = np.array([[0., 0., 0.], [1., 0., 0.], [0., 2., 0.]])
            rows = np.column_stack((np.arange(3), truth, truth + [0., 0., 2.], truth,
                                    np.zeros(3), np.full(3, 2.)))
            np.savetxt(matches, rows, delimiter=",", header="matched rows")
            original_matches = matches.read_bytes()
            old_metrics = {"metrics_version": 3, "matched": 3, "back": {"rmse": 2.}}
            cached = out / "metrics.json"
            cached.write_text(json.dumps(old_metrics))
            metrics = batch.analyze(folder, {})
            self.assertEqual(metrics["back"], old_metrics["back"])
            self.assertAlmostEqual(metrics["back_independent_rmse_m"], 0., places=12)
            self.assertEqual(metrics, json.loads(cached.read_text()))
            self.assertEqual(matches.read_bytes(), original_matches)

    def test_report_accepts_initial_replay_status(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            (root / "batch_metadata.json").write_text(
                '{"manifest": [["alpha", "offroad", null, "none", 0.1]]}')
            (root / "offroad").mkdir()
            (root / "offroad/status.json").write_text('{"sequence": "offroad", "status": "running"}')
            states = batch.summary(root)
            self.assertEqual(states[0]["platform"], "alpha")
            batch.make_report(root, states, done=False, active=True)
            self.assertIn("| offroad | 回放中 |", (root / "REPORT.md").read_text())


if __name__ == "__main__":
    unittest.main()