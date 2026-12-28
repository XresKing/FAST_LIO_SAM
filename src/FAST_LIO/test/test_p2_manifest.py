#!/usr/bin/env python3
"""Self-test for P2.1/P2.2-R RunID provenance, failure taxonomy, and common-timestamp eval."""

import json
import sys
import tempfile
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
from eval_strict_campaign import (  # noqa: E402
    _is_baseline_mode,
    compute_kinematic_and_empty_stats,
    compute_run_id,
    evaluate_track_on_reference_timestamps,
    lidar_tum_to_imu_with_kf_extrinsic,
    verify_campaign_manifest,
)


def main():
    base = compute_run_id("abc", "bin1", "cfg1", "bag1", "eval1", 1.0, 1, "p2_gate", "gt1")
    assert base == compute_run_id("abc", "bin1", "cfg1", "bag1", "eval1", 1.0, 1, "p2_gate", "gt1")
    # Sensitivity to every single input field including gt_sha
    assert base != compute_run_id("def", "bin1", "cfg1", "bag1", "eval1", 1.0, 1, "p2_gate", "gt1")
    assert base != compute_run_id("abc", "bin2", "cfg1", "bag1", "eval1", 1.0, 1, "p2_gate", "gt1")
    assert base != compute_run_id("abc", "bin1", "cfg2", "bag1", "eval1", 1.0, 1, "p2_gate", "gt1")
    assert base != compute_run_id("abc", "bin1", "cfg1", "bag2", "eval1", 1.0, 1, "p2_gate", "gt1")
    assert base != compute_run_id("abc", "bin1", "cfg1", "bag1", "eval2", 1.0, 1, "p2_gate", "gt1")
    assert base != compute_run_id("abc", "bin1", "cfg1", "bag1", "eval1", 2.0, 1, "p2_gate", "gt1")
    assert base != compute_run_id("abc", "bin1", "cfg1", "bag1", "eval1", 1.0, 2, "p2_gate", "gt1")
    assert base != compute_run_id("abc", "bin1", "cfg1", "bag1", "eval1", 1.0, 1, "other", "gt1")
    assert base != compute_run_id("abc", "bin1", "cfg1", "bag1", "eval1", 1.0, 1, "p2_gate", "gt2")

    # Common-timestamp evaluation sanity: identical analytic trajectory sampled at 10 Hz vs 1 Hz
    ts_10hz = np.linspace(0.0, 10.0, 101)
    track = np.zeros((len(ts_10hz), 8))
    track[:, 0] = ts_10hz
    track[:, 1] = ts_10hz * 1.5
    track[:, 2] = 0.2 * ts_10hz
    track[:, 7] = 1.0
    truth = np.zeros((11, 8))
    truth[:, 0] = np.linspace(0.0, 10.0, 11)
    truth[:, 1] = truth[:, 0] * 1.5
    truth[:, 2] = 0.2 * truth[:, 0]
    truth[:, 7] = 1.0
    rmse_dense, cnt_dense = evaluate_track_on_reference_timestamps(track, truth[:, 0], truth, 0.2, False)
    assert cnt_dense == 11 and rmse_dense is not None and rmse_dense < 1e-6, (rmse_dense, cnt_dense)

    with tempfile.TemporaryDirectory() as td:
        out = Path(td)
        run_dir = out / f"seq__ikd__mode__r1__{base[:8]}"
        run_dir.mkdir()
        rec = {
            "sequence": "seq",
            "mode": "mode",
            "run": 1,
            "valid": True,
            "tim_failed": False,
            "program_failed": False,
            "integrity_failed": False,
            "accuracy_failed": False,
            "online_indep_rmse_m": 0.1301,
            "back_indep_rmse_m": 0.1234,
            "hallway_outbound_bend_pp_m": None,
            "verified_loops": 5,
            "grav_inserted": 2,
            "provenance": {"run_id": base, "summary_path": f"{run_dir.name}/summary.json"},
        }
        (run_dir / "summary.json").write_text(json.dumps(rec))
        (out / "results_test.json").write_text(json.dumps([rec]))
        manifest = {
            "part": "test",
            "runs": [{
                "run_id": base,
                "summary_path": f"{run_dir.name}/summary.json",
                "valid": True,
                "tim_failed": False,
                "program_failed": False,
                "integrity_failed": False,
                "accuracy_failed": False,
                "online_indep_rmse_m": 0.1301,
                "back_indep_rmse_m": 0.1234,
                "hallway_outbound_bend_pp_m": None,
                "verified_loops": 5,
                "grav_inserted": 2,
            }],
        }
        (out / "manifest.json").write_text(json.dumps(manifest))
        assert verify_campaign_manifest(out, "test") is True

        # Tamper summary.json -> must raise RuntimeError
        bad = dict(rec, back_indep_rmse_m=0.9999)
        (run_dir / "summary.json").write_text(json.dumps(bad))
        raised = False
        try:
            verify_campaign_manifest(out, "test")
        except RuntimeError:
            raised = True
        assert raised, "verify_campaign_manifest failed to catch tampered summary.json"

        # Tamper online_indep_rmse_m -> must raise RuntimeError
        bad2 = dict(rec, online_indep_rmse_m=0.5555)
        (run_dir / "summary.json").write_text(json.dumps(bad2))
        raised2 = False
        try:
            verify_campaign_manifest(out, "test")
        except RuntimeError:
            raised2 = True
        assert raised2, "verify_campaign_manifest failed to catch tampered online_indep_rmse_m"

    # N02: synthetic stairs_gamma-like runaway trajectory MUST trigger kinematic_diverged.
    with tempfile.TemporaryDirectory() as td:
        out = Path(td)
        bad_tum = out / "runaway.tum"
        lines = []
        for i in range(100):
            t = float(i) * 0.5
            x = 0.0 if i < 20 else (i - 20) * 1000.0  # 2000 m/s runaway
            lines.append(f"{t:.6f} {x:.6f} 0.0 0.0 0.0 0.0 0.0 1.0")
        bad_tum.write_text("\n".join(lines) + "\n")
        bad_kf = out / "keyframes.csv"
        kf_lines = ["id,t,cloud_points,starvation_imu_fallback"]
        for i in range(100):
            cp = 500 if i < 20 else 0
            sb = 0 if i < 20 else 1
            kf_lines.append(f"{i},{i*0.5:.3f},{cp},{sb}")
        bad_kf.write_text("\n".join(kf_lines) + "\n")
        ks = compute_kinematic_and_empty_stats(bad_tum, bad_kf)
        assert ks["kinematic_diverged"] is True, ks
        assert ks["vel_max_mps"] > 1000.0, ks
        assert ks["empty_cloud_kf_count"] == 80, ks

        # Healthy trajectory must NOT trigger kinematic_diverged.
        ok_tum = out / "ok.tum"
        ok_tum.write_text("\n".join(
            f"{i*0.5:.6f} {i*0.5:.6f} 0.0 0.0 0.0 0.0 0.0 1.0" for i in range(100)
        ) + "\n")
        ok_kf = out / "ok_kf.csv"
        ok_kf.write_text("\n".join(
            ["id,t,cloud_points,starvation_imu_fallback"] +
            [f"{i},{i*0.5:.3f},500,0" for i in range(100)]
        ) + "\n")
        ks_ok = compute_kinematic_and_empty_stats(ok_tum, ok_kf)
        assert ks_ok["kinematic_diverged"] is False, ks_ok

    # N08: dynamic role/name baseline detection covers arbitrary v0.7.x mode names.
    assert _is_baseline_mode("baseline") is True
    assert _is_baseline_mode("v0610_u0_matched_1x") is True
    assert _is_baseline_mode("v070_b0") is True
    assert _is_baseline_mode("v071_default") is False

    # N12: lidar_tum_to_imu_with_kf_extrinsic must handle subset timestamps without crashing.
    with tempfile.TemporaryDirectory() as td:
        kf_csv = Path(td) / "keyframes.csv"
        kf_csv.write_text(
            "id,t,imu_T_lidar_x,imu_T_lidar_y,imu_T_lidar_z,imu_T_lidar_qx,imu_T_lidar_qy,imu_T_lidar_qz,imu_T_lidar_qw\n"
            "0,0.0,0.1,0.0,0.0,0.0,0.0,0.0,1.0\n"
            "1,1.0,0.1,0.0,0.0,0.0,0.0,0.0,1.0\n"
            "2,2.0,0.1,0.0,0.0,0.0,0.0,0.0,1.0\n"
        )
        # Subset: missing t=0.0 (typical before first PGO snapshot publishes)
        pub_lidar = np.array([
            [1.0, 1.1, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0],
            [2.0, 2.1, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0],
        ], dtype=float)
        pub_imu = lidar_tum_to_imu_with_kf_extrinsic(kf_csv, pub_lidar)
        assert pub_imu is not None and pub_imu.shape == pub_lidar.shape
        assert abs(pub_imu[0, 1] - 1.0) < 1e-9 and abs(pub_imu[1, 1] - 2.0) < 1e-9

    print("PASS: test_p2_manifest.py (gt_sha sensitivity, common-time eval, N02 kinematic gate, N08 role detection, N12 subset extrinsic, tamper block)")


if __name__ == "__main__":
    main()
