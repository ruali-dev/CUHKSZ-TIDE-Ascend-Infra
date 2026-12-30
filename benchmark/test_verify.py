"""Exercise failure semantics using modified in-memory copies of the exported tables."""
from contextlib import redirect_stdout
from io import StringIO
import unittest

import verify


class ExportTests(unittest.TestCase):
    def test_complete_export(self):
        with redirect_stdout(StringIO()) as out:
            verify.main()
        for value in ("+39.76%", "+36.84%", "154.71", "234.34", "42.55", "83.50", "49.85%"):
            self.assertIn(value, out.getvalue())

    def test_missing_bucket_is_not_concurrent_output(self):
        evidence = verify.read_json("agent-samples")
        samples = evidence["output_offsets_s"]
        key = next(iter(samples))
        samples[key] = [x for x in samples[key] if x >= 5]
        with redirect_stdout(StringIO()), self.assertRaisesRegex(ValueError, "overlap buckets"):
            verify.agent(verify.read_csv("agent"), evidence)

    def test_crossing_request_is_excluded(self):
        evidence = verify.read_json("agent-samples")
        rows = verify.read_csv("agent")
        start, end = evidence["window_ms"]
        row = next(r for r in rows if r["outcome"] == "ok" and start <= int(r["start_ms"]) < int(r["end_ms"]) < end)
        row["start_ms"] = str(start-1)
        with redirect_stdout(StringIO()), self.assertRaisesRegex(ValueError, "Fixed window"):
            verify.agent(rows, evidence)

    def test_broken_counter_continuity(self):
        windows = verify.read_json("windows")
        r3 = [r for r in verify.read_csv("regression") if r["version"] == "R3"]
        windows["prefix"]["0"][1]["queries"] += 1
        with self.assertRaisesRegex(ValueError, "discontinuity"):
            verify.check_windows(r3, windows)

    def test_misrouted_affinity(self):
        rows = verify.read_csv("affinity")
        rows[0]["prefill"] = "P1"
        with self.assertRaisesRegex(ValueError, "Affinity"):
            verify.affinity(rows)

    def test_wrong_token_budget(self):
        data = verify.read_json("context")
        data["retrieval"][-1]["completion_tokens"] = 513
        with self.assertRaisesRegex(ValueError, "budget"):
            verify.context(data)
