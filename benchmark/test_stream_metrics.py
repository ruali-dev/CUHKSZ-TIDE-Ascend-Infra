import json
import unittest

from stream_metrics import StreamError, measure


def event(value):
    return b"data: " + json.dumps(value).encode() + b"\n"


def choice(delta=None, finish=None):
    return {"choices": [{"index": 0, "delta": delta or {}, "finish_reason": finish}]}


def run_stream(events, times, **kwargs):
    ticks = iter(times)
    return measure(events, 10, clock=lambda: 10 + next(ticks), **kwargs)


class MetricsTests(unittest.TestCase):
    def test_reasoning_content_usage(self):
        events = [
            b": heartbeat\n", event(choice({"role": "assistant"})),
            event(choice({"reasoning_content": "private"})),
            event(choice({"reasoning": "more"})),
            event(choice({"content": " 391 "})),
            event(choice(finish="stop")),
            event({"id": "chatcmpl-abcdef12", "choices": [], "usage": {
                "prompt_tokens": 4, "completion_tokens": 5, "total_tokens": 9,
                "completion_tokens_details": {"reasoning_tokens": 3}}}),
            b"data: [DONE]\n"]
        result = run_stream(events, [.1, .2, .3, .5, .6, .7, .8])
        self.assertEqual(result["ttft_ms"], 200)
        self.assertEqual(result["first_event_ms"], 100)
        self.assertEqual(result["first_reasoning_ms"], 200)
        self.assertEqual(result["output_chunks"], 3)
        self.assertEqual(result["first_text_ms"], 500)
        self.assertEqual(result["last_output_ms"], 500)
        self.assertEqual(result["chunk_gaps_ms"], [100, 200])
        self.assertEqual(result["chunk_gap_p50_ms"], 150)
        self.assertEqual(result["chunk_gap_p95_ms"], 195)
        self.assertEqual(result["tpot_ms"], 75)
        self.assertEqual(result["decode_tps"], 13.333)
        self.assertEqual(result["e2e_tps"], 6.25)
        self.assertTrue(result["answer_ok"])
        self.assertNotIn("private", str(result))

    def test_missing_usage_and_text(self):
        result = run_stream([event(choice({"reasoning": "secret"})),
                             event(choice(finish="length")), b"data: [DONE]\n"], [.1, .2, .3])
        for key in ("tpot_ms", "decode_tps", "e2e_tps", "completion_tokens", "first_text_ms",
                    "chunk_gap_p50_ms"):
            self.assertIsNone(result[key])
        self.assertFalse(result["answer_ok"])

    def test_single_chunk_and_untrusted_metadata(self):
        result = run_stream([event(dict(choice({"content": "abc"}, "stop"), id="secret")),
                             event({"choices": [], "usage": {"completion_tokens": 1}}),
                             b"data: [DONE]\n"], [.1, .2, .3], expected_text="abc")
        self.assertIsNone(result["request_id"])
        self.assertIsNone(result["decode_tps"])
        self.assertTrue(result["answer_ok"])

    def test_invalid_and_incomplete(self):
        cases = [
            [b"data: {secret}\n"], [event({"error": "secret"})],
            [b"event: error\n"], [b"data: [DONE]\n"],
            [event(choice({"content": "391"}))],
            [event(choice(finish="secret"))],
            [event({"choices": [], "usage": {"completion_tokens": True}})],
            [event(choice(finish="stop")), event(choice({"content": "secret"}))],
            [event({"choices": [{}, {}]})],
        ]
        for events in cases:
            with self.subTest(events=events):
                with self.assertRaises(StreamError) as caught:
                    run_stream(events, [0] * 10)
                self.assertNotIn("secret", str(caught.exception))


if __name__ == "__main__":
    unittest.main()
