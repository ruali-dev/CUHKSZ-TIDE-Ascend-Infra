"""Offline failure paths and in-memory SSE fixtures. No service or credentials required."""
from contextlib import redirect_stdout
from io import BytesIO, StringIO
import json
import os
import ssl
import unittest
from unittest.mock import MagicMock, patch

import probe
from quality import Quality
from replay import common_prefix
import runner
from stream_metrics import measure, StreamError


def event(data):
    return b"data: " + json.dumps(data).encode() + b"\n"


def sample():
    return [
        event({"id": "chatcmpl-abcdef01", "choices": [{"delta": {"content": "391"}, "finish_reason": "stop"}]}),
        event({"id": "chatcmpl-abcdef01", "choices": [], "usage": {
            "prompt_tokens": 42, "completion_tokens": 1, "total_tokens": 43}}),
        b"data: [DONE]\n",
    ]


class ProbeTests(unittest.TestCase):
    def setUp(self):
        env = {"BENCHMARK_ENDPOINT": "https://example.invalid/v1/chat/completions",
               "BENCHMARK_MODEL": probe.SMOKE["model"], "BENCHMARK_API_KEY": "fixture-only"}
        env_patch = patch.dict(os.environ, env, BENCHMARK_CA="")
        env_patch.start()
        self.addCleanup(env_patch.stop)
        connection = patch("probe.http.client.HTTPSConnection")
        self.http = connection.start()
        self.addCleanup(connection.stop)
        self.conn = self.http.return_value
        self.response = self.conn.getresponse.return_value.__enter__.return_value
        self.response.status = 200
        self.response.headers.get_content_type.return_value = "text/event-stream"
        self.response.readline.side_effect = BytesIO(b"".join(sample())).readline

    def test_offline_default_needs_no_credentials(self):
        with patch.dict(os.environ, {}, clear=True), redirect_stdout(StringIO()) as out:
            self.assertEqual(runner.main([]), 0)
            self.assertFalse(json.loads(out.getvalue())["network"])
        self.http.assert_not_called()

    def test_endpoint_and_key_guards(self):
        for url in ("http://example.invalid/v1/chat/completions", "https://user@example.invalid/v1/chat/completions",
                    "https://example.invalid/v1/chat/completions?key=q", "https://example.invalid/other",
                    "https://example.invalid/../chat/completions", "https://example.invalid:0/chat/completions"):
            with patch.dict(os.environ, BENCHMARK_ENDPOINT=url), self.assertRaises(ValueError):
                probe.Target.from_env()
        for value in ("", "a b", "a\nb"):
            with patch.dict(os.environ, BENCHMARK_API_KEY=value), self.assertRaises(ValueError):
                probe.Target.from_env()
        self.http.assert_not_called()

    def test_tls_required_before_upload(self):
        target = probe.Target.from_env()
        self.assertTrue(target.context.check_hostname)
        self.assertEqual(target.context.verify_mode, ssl.CERT_REQUIRED)
        self.assertNotIn("fixture-only", repr(target))
        self.conn.connect.side_effect = ssl.SSLCertVerificationError("fixture-only")
        row = probe.run(target, "once")
        self.assertFalse(row["ok"])
        self.assertEqual(row["stage"], "connect")
        self.assertNotIn("fixture-only", json.dumps(row))
        self.conn.request.assert_not_called()
        self.conn.close.assert_called_once()

    def test_no_redirect_retry_or_error_echo(self):
        self.response.status = 307
        self.response.read.return_value = b"fixture-only"
        row = probe.run(probe.Target.from_env(), "once")
        self.assertFalse(row["ok"])
        self.assertEqual(row["http_status"], 307)
        self.conn.request.assert_called_once()
        self.assertNotIn("fixture-only", json.dumps(row))

    def test_http_200_requires_terminal_usage_and_done(self):
        rows = sample()
        for lines in (rows[:-1], [rows[0], rows[2]], [rows[0], rows[1], rows[1], rows[2]],
                      [rows[1], rows[0], rows[2]], [rows[0], rows[1].replace(b"abcdef01", b"abcdef02"), rows[2]],
                      [rows[0], rows[1].replace(b"43", b"42"), rows[2]]):
            with self.assertRaises(StreamError):
                measure(lines, 0, strict=True)
        self.assertTrue(measure(rows, 0, strict=True)["answer_ok"])

    def test_whitelisted_report(self):
        with redirect_stdout(StringIO()) as out:
            self.assertEqual(runner.main(["send"]), 0)
        row = json.loads(out.getvalue())
        self.assertTrue(row["ok"])
        for value in ("fixture-only", "abcdef01", "example.invalid", '"391"', "chunk_gaps_ms"):
            self.assertNotIn(value, out.getvalue())
        self.conn.request.assert_called_once()
        self.assertEqual(self.conn.request.call_args.args[:2], ("POST", "/v1/chat/completions"))

    def test_long_body_change_is_rejected_before_connect(self):
        case = MagicMock()
        case.payload = dict(probe.SMOKE)
        case.metadata = {"case_version": 2, "body_bytes": 1, "body_sha256": "changed"}
        row = probe.run(probe.Target.from_env(), "retrieval", case)
        self.assertEqual(row["error"], "body_changed_after_calibration")
        self.http.assert_not_called()

    def test_tool_selection_failure_stops_second_turn(self):
        with patch("probe.run", return_value={"ok": False}) as send, redirect_stdout(StringIO()):
            self.assertEqual(runner.execute(None, "tools", runner.build("tools", None)), 1)
            send.assert_called_once()

    def test_duplicate_id_fails_closed(self):
        cases = [("a", "once", None, 0), ("b", "once", None, 0)]
        with patch("probe.run", side_effect=[dict(ok=True, request_id="same") for _ in cases]), \
                redirect_stdout(StringIO()) as out:
            self.assertEqual(runner.execute(None, "tools", cases), 1)
            self.assertIn("duplicate_id", out.getvalue())
            self.assertNotIn("same", out.getvalue())

    def test_stream_bounds_and_loop_detection(self):
        with self.assertRaises(StreamError):
            list(probe.bounded_lines(BytesIO(b"x" * (1024*1024+1))))
        q = Quality("short-check", None, None)
        q.observe({"content": "x"*32})
        self.assertIn("loop", q.score()["quality"]["flags"])
        self.assertEqual(common_prefix([1, 2, 3], [1, 2, 4]), 2)
        self.assertEqual(common_prefix([1, 2], [1, 2, 3]), 2)
