#!/usr/bin/env python3
"""Exercise the offline candidate CLI with synthetic PCDs, not recovery evidence."""
import math
from pathlib import Path
import random
import subprocess
import sys
import tempfile
import unittest


def write_pcd(path, points):
    with path.open("w", encoding="ascii") as stream:
        stream.write("VERSION .7\nFIELDS x y z\nSIZE 4 4 4\nTYPE F F F\nCOUNT 1 1 1\n")
        stream.write(f"WIDTH {len(points)}\nHEIGHT 1\nPOINTS {len(points)}\nDATA ascii\n")
        for point in points:
            stream.write(" ".join(format(value, ".10g") for value in point) + "\n")


class RecoveryCandidateTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory(prefix="offline_recovery_candidate_")
        self.addCleanup(tmp.cleanup)
        self.historical = Path(tmp.name) / "historical.pcd"
        self.query = Path(tmp.name) / "query.pcd"

        rng = random.Random(213)
        self.structure = [(rng.uniform(-.35, .35), rng.uniform(-.6, .6), rng.uniform(0, .9))
                          for _ in range(180)]
        # Query coordinates = Rz(yaw)^T * (historical coordinates - translation).
        self.yaw = .12
        c, s = math.cos(self.yaw), math.sin(self.yaw)
        self.truth = -.32
        query = [(c * (x - self.truth) + s * (y - .08),
                  -s * (x - self.truth) + c * (y - .08), z + .03)
                 for x, y, z in self.structure]
        write_pcd(self.query, query)

    def run_candidate(self, points):
        write_pcd(self.historical, points)
        options = [1, 0, 0, -.25, .04, 0, 0, 0, math.sin(self.yaw / 4), math.cos(self.yaw / 4),
                   .22, .5, 4, .20]
        result = subprocess.run([EXECUTABLE, str(self.historical), str(self.query), *map(str, options)],
                                text=True, capture_output=True, check=True, timeout=30)
        return dict(line.split("=", 1) for line in result.stdout.splitlines())

    def test_distinct_geometry_recovers_signed_displacement(self):
        report = self.run_candidate(self.structure)
        self.assertEqual(report["status"], "candidate_unreviewed", report)
        self.assertLessEqual(abs(float(report["candidate_displacement_m"]) - self.truth), .01, report)
        self.assertGreater(float(report["best_query_overlap"]), .95, report)

    def test_no_overlap_emits_no_candidate(self):
        report = self.run_candidate([(x, y + 20, z) for x, y, z in self.structure])
        self.assertEqual(report["status"], "rejected", report)
        self.assertEqual(report["reason"], "insufficient_overlap", report)
        self.assertEqual(float(report["max_query_overlap"]), 0, report)
        self.assertNotIn("candidate_displacement_m", report)

    def test_repeated_structure_rejects_low_residual_alternatives(self):
        repeated = self.structure + [(x + 1.5, y, z) for x, y, z in self.structure]
        report = self.run_candidate(repeated)
        self.assertEqual(report["status"], "rejected", report)
        self.assertEqual(report["reason"], "weak_axis_ambiguity", report)
        self.assertGreater(float(report["best_query_overlap"]), .95, report)
        self.assertLess(float(report["best_inlier_rmse_m"]), .005, report)
        self.assertLess(float(report["alternative_truncated_rmse_m"]), .005, report)
        self.assertNotIn("candidate_displacement_m", report)


def default_executable():
    candidate = Path(__file__).resolve().parents[3] / "devel" / "lib" / "fast_lio" / "offline_recovery_candidate"
    return str(candidate)


EXECUTABLE = default_executable()


if __name__ == "__main__":
    if len(sys.argv) > 1:
        EXECUTABLE = str(Path(sys.argv.pop(1)).resolve(strict=True))
    unittest.main(verbosity=2)