"""Offline tests for pd_trace. Run with python -B -m unittest discover -s benchmark -p test_pd_trace.py."""
import json
import tempfile
import subprocess
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import pd_trace

A = "-".join(("12345678", "1234", "1234", "1234", "123456789abc"))
B = "-".join(("abcdef01", "1234", "1234", "1234", "123456789abc"))
COLLISION = "-".join(("12345678", "9999", "1234", "1234", "123456789abc"))


def full(rid, suffix):
    return "chatcmpl-" + rid + "-" + suffix


def handoff(rid=A, suffix="11111111"):
    return ("2000-01-01 12:00:00  | (EngineCore_DP0 pid=10) INFO 01-01 04:00:00 "
            "[pull_scheduler.py:698] Delaying free of 12 blocks for request " + full(rid, suffix) + "\n")


def pull(ids=None, rank=2, ms=12.5):
    ids = ids or [full(A, "22222222")]
    return (f"2000-01-01 12:00:01  | (Worker_DP1_TP{rank}_EP{rank} pid=20) INFO 01-01 04:00:01 "
            f"[pull_worker.py:1422] KV cache transfer for requests {ids!r} took {ms} ms "
            "(55 ranges, 6005376 bytes). local_ip ignored\n")


def worker(message, rank=2, pid=30):
    return (f"2000-01-01 12:00:02  | (Worker_DP0_TP{rank}_EP{rank} pid={pid}) INFO 01-01 04:00:02 "
            f"[diagnostic_worker.py:79] [ds41-v4] role=kv_producer dp=0 rank={rank} pid={pid} {message}\n")


def runtime(req=A[:8], end=10000, cpu=1000000, events=1, listener=True):
    return worker(f"phase=runtime step=1 req={req} tokens=34 cpu_call_us={cpu} "
                  f"events={events} listener_ok={listener} end_ms={end}")


def compile_event(end=9500, duration=200000, rank=2):
    return worker(f"phase=runtime step=1 kernel=_pool_kernel key=abcdef disk_hit=False "
                  f"compiler_us={duration} end_ms={end}", rank=rank)


class TraceTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)

    def put(self, name, content):
        (self.root / name).write_text(content, encoding="utf-8")

    def test_join_different_side_suffixes_and_deduplicate_snapshots(self):
        p = handoff() + worker(f"first_dispatch req={A[:8]} c2_status=ok") + compile_event() + runtime()
        self.put("120000-prefill-0-0.txt", p)
        self.put("120100-prefill-0-0.txt", p)
        self.put("120001-decode-0-1.txt", pull(rank=2) + pull(rank=3, ms=30.0))
        r = pd_trace.trace(self.root, [A])["requests"][0]
        self.assertFalse(r["identity_ambiguous"])
        self.assertEqual(r["prefill"]["replicas"], ["P0"])
        self.assertEqual(r["decode"]["replicas"], ["D1"])
        self.assertEqual(len(r["prefill"]["evidence"]), 1)
        self.assertEqual(r["kv_pull"]["max_single_request_ms"], 30)
        self.assertEqual([x["rank"] for x in r["kv_pull"]["single_request_events"]], [2, 3])
        rt = r["worker_first_runtime"][0]
        self.assertTrue(rt["listener_ok"])
        self.assertTrue(rt["compile_event_count_matches"])
        self.assertEqual(rt["compile_events_in_cpu_interval"][0]["kernel"], "_pool_kernel")
        self.assertEqual(len(r["worker_first_dispatch"]), 1)

    def test_prefix_collision_is_not_attributed(self):
        self.put("120000-prefill-0-0.txt", handoff() + runtime() + handoff(COLLISION))
        r = pd_trace.trace(self.root, [A])["requests"][0]
        self.assertIsNone(r["worker_first_runtime"])
        self.assertIsNotNone(r["prefill"])

    def test_slow_later_step_is_not_a_worker_first(self):
        self.put("120000-prefill-0-0.txt", handoff() + runtime(events=0).replace("step=1", "step=73"))
        r = pd_trace.trace(self.root, [A])["requests"][0]
        self.assertIsNone(r["worker_first_runtime"])
        self.assertEqual(r["worker_later_runtime"][0]["tokens"], 34)

    def test_no_full_id_evidence_cannot_resolve_prefix(self):
        self.put("120000-prefill-0-0.txt", runtime())
        r = pd_trace.trace(self.root, [A])["requests"][0]
        self.assertIsNone(r["worker_first_runtime"])
        self.assertIsNone(r["prefill"])

    def test_multiple_internal_ids_on_one_side_are_ambiguous(self):
        self.put("120000-prefill-0-0.txt", handoff() + handoff(suffix="33333333"))
        self.put("120001-decode-0-1.txt", pull())
        r = pd_trace.trace(self.root, [A])["requests"][0]
        self.assertTrue(r["identity_ambiguous"])
        self.assertIsNone(r["kv_pull"])
        self.assertIsNone(r["prefill"])

    def test_shared_batch_not_a_per_request_duration(self):
        self.put("120001-decode-0-1.txt", pull([full(A, "22222222"), full(B, "33333333")]))
        r = pd_trace.trace(self.root, [A])["requests"][0]
        self.assertIsNone(r["kv_pull"]["max_single_request_ms"])
        self.assertEqual(len(r["kv_pull"]["shared_batch_events"]), 1)

    def test_compiles_require_worker_step_and_contained_interval(self):
        self.put("120000-prefill-0-0.txt", handoff() + compile_event(end=8000)
                 + compile_event(end=9900, rank=3) + compile_event(end=9050, duration=200000)
                 + runtime(events=3))
        r = pd_trace.trace(self.root, [A])["requests"][0]["worker_first_runtime"][0]
        self.assertIsNone(r["compile_events_in_cpu_interval"])
        self.assertFalse(r["compile_event_count_matches"])

    def test_zero_events_and_listener_observation_are_distinct(self):
        listen = ("2000-01-01 11:00:00  | (EngineCore_DP0 pid=10) INFO 01-01 03:00:00 "
                  "[pull_scheduler.py:339] Mooncake scheduler sending thread listening on tcp://ignored\n")
        self.put("120000-prefill-0-0.txt", listen + handoff() + runtime(events=0, listener=False))
        r = pd_trace.trace(self.root, [A])["requests"][0]
        rt = r["worker_first_runtime"][0]
        self.assertFalse(rt["listener_ok"])
        self.assertEqual(rt["compile_events_in_cpu_interval"], [])
        self.assertEqual(r["replica_listening"][0]["replica"], "P0")

    def test_cli_client_and_invalid_ids(self):
        client = self.root / "client.json"
        client.write_text(json.dumps({"request_id": "chatcmpl-" + A}), encoding="utf-8")
        script = Path(pd_trace.__file__)
        cmd = [sys.executable, "-B", str(script), "--logs", str(self.root), "--client", str(client)]
        proc = subprocess.run(cmd, capture_output=True, text=True, check=True)
        self.assertEqual(json.loads(proc.stdout)["requests"][0]["request_id"], A)
        client.write_text('{"request_id":"12345678"}', encoding="utf-8")
        proc = subprocess.run(cmd, capture_output=True, text=True)
        self.assertEqual(proc.returncode, 2)
        self.assertNotIn("12345678", proc.stderr)


if __name__ == "__main__":
    unittest.main()
