#!/usr/bin/env python3
"""Self-test for P2.1/P2.2-R RunID provenance, failure taxonomy, and common-timestamp eval."""

import json
import sys
import tempfile
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
from eval_strict_campaign import (  # noqa: E402
    compute_run_id,
    evaluate_track_on_reference_timestamps,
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

    print("PASS: test_p2_manifest.py (gt_sha sensitivity, common-time eval, split failures, online/final tamper block)")


if __name__ == "__main__":
    main()
