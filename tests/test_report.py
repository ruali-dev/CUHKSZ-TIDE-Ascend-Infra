import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
import unittest

import report


class R3EvidenceTests(unittest.TestCase):
    def test_failure_does_not_require_numeric_metrics_or_tp0(self):
        result = report.r3_evidence([
            f"[ds41-v12] query_check dp={dp} tp={tp} k=5 ep=16 policy=structural "
            "numeric_warn=0 metrics=unavailable structural=fail EP(layout,nonfinite,drift,frozen)=[0, 1, 0, 0]"
            for dp, tp in [(0, 0), (1, 5)]
        ], 5)
        self.assertEqual(result["query_check"]["structural_failures"], ["D0", "D1"])
        self.assertEqual(result["query_check"]["missing"], ["D1"])
        self.assertFalse(result["malformed_or_truncated"])

    def test_dispatch_summary_and_overlapping_windows(self):
        result = report.r3_evidence([
            "[ds41-v12] role=kv_consumer dp=1 rank=0 first_dispatch package_k=5 query_graphs=2",
            "[ds41-v12] query_runtime dp=1 idle=1 attempts=64 replay=64 fallback=0",
            "[ds41-v12] query_runtime dp=1 idle=1 attempts=1 replay=1 fallback=0",
            "[ds41-v12] query_runtime dp=0 idle=0 attempts=2 replay=1 fallback=0",
        ], 5)
        self.assertEqual(result["port_ready"]["covered"], 1)
        self.assertEqual(result["query_runtime"]["by_dp_idle"]["D1-idle1"]["replay"], 64)
        self.assertEqual(result["malformed_or_truncated"], ["query_runtime:D0-idle0"])

    def test_separates_structural_status_warnings_coverage_and_runtime(self):
        lines = [
            "[ds41-v12] query_check dp=0 tp=0 policy=structural numeric_warn=16 NN=1.00%/0.0625 GG=2.00%/0.1 GN=3.00%/0.2 structural=pass",
            "[ds41-v12] query_check dp=1 tp=0 policy=structural numeric_warn=0 NN=0.00%/0 GG=0.00%/0 GN=0.00%/0 structural=fail",
            "[ds41-v12] port_ready dp=0 rank=0 query_graphs=2",
            "[ds41-v12] port_ready dp=1 rank=7 query_graphs=1",
            "[ds41-v12] query_runtime dp=0 idle=0 attempts=64 replay=63 fallback=1",
        ]
        result = report.r3_evidence(lines)
        self.assertEqual(result["query_check"]["structural_failures"], ["D1"])
        self.assertEqual(result["query_check"]["numeric_warnings"], ["D0"])
        self.assertEqual(result["query_check"]["by_dp"]["D0"]["numeric_warn"], 16)
        self.assertEqual(result["port_ready"]["covered"], 2)
        self.assertEqual(result["port_ready"]["query_graphs_not_2"], ["D1-TP7"])
        self.assertEqual(result["query_runtime"]["by_dp_idle"]["D0-idle0"],
                         {"attempts": 64, "replay": 63, "fallback": 1})
        self.assertEqual(len(result["query_check"]["missing"]), 0)

    def test_missing_and_truncated_evidence_is_reported(self):
        result = report.r3_evidence([
            "[ds41-v12] query_check dp=0 tp=0 policy=structural numeric_warn=4 NN=0.1%/1",
            "[ds41-v12] query_runtime dp=2 idle=x attempts=no replay=1 fallback=0",
        ])
        self.assertEqual(result["query_check"]["missing"], ["D0", "D1"])
        self.assertEqual(result["port_ready"]["covered"], 0)
        self.assertIn("query_check:D0", result["malformed_or_truncated"])
        self.assertIn("query_runtime", result["malformed_or_truncated"])

    def test_explicit_numeric_warning_zero_is_not_failure(self):
        line = ("[ds41-v12] query_check dp=0 tp=0 policy=structural numeric_warn=0 "
                "NN=0.00%/0 GG=0.00%/0 GN=0.00%/0 structural=pass")
        result = report.r3_evidence([line])
        self.assertEqual(result["query_check"]["structural_failures"], [])
        self.assertEqual(result["query_check"]["numeric_warnings"], [])


if __name__ == "__main__":
    unittest.main()
