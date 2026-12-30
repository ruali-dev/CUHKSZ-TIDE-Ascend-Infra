"""Offline tests for streamed tool-call scoring."""
import json
import unittest

from probe import SMOKE
from tool_case import ToolCase


def part(index=0, **fields):
    return {"tool_calls": [{"index": index, **fields}]}


def complete(**overrides):
    call = {"id": "call_123", "type": "function", "function": {
        "name": "get_file_metadata", "arguments": '{"path":"docs/atlas-note.md"}'}}
    call.update(overrides)
    return call


class ToolCaseTests(unittest.TestCase):
    def test_payload_is_independent_and_auto(self):
        case = ToolCase()
        self.assertEqual(case.payload["model"], SMOKE["model"])
        self.assertEqual(case.payload["tool_choice"], "auto")
        self.assertEqual(case.payload["max_tokens"], 512)
        self.assertEqual(case.payload["stream_options"], {"include_usage": True})
        self.assertEqual(len(case.payload["tools"]), 1)
        self.assertNotIn("strict", case.payload["tools"][0]["function"])
        case.payload["stream_options"]["include_usage"] = False
        self.assertTrue(SMOKE["stream_options"]["include_usage"])

    def test_fragmented_call_and_marker(self):
        case = ToolCase()
        case.observe({"content": "<｜DS"})
        case.observe({"content": "ML｜ calls>"})
        case.observe(part(id="call_", type="function", function={"name": "get_file_", "arguments": '{"pa'}))
        case.observe(part(id="123", function={"name": "metadata", "arguments": 'th":"docs/atlas-'}))
        case.observe(part(function={"arguments": 'note.md"}'}))
        score = case.score()
        self.assertTrue(score["answer_ok"])
        self.assertTrue(score["dsml_detected"])
        self.assertEqual(score["tool_call_count"], 1)
        self.assertTrue(all(type(v) in (bool, int) for v in score.values()))
        self.assertNotIn("atlas", json.dumps(score))

    def test_no_call_and_multiple_calls(self):
        case = ToolCase()
        case.observe({"content": "done"})
        self.assertFalse(case.score()["answer_ok"])
        case.observe(part(**complete()))
        case.observe(part(1, **complete()))
        self.assertEqual(case.score()["tool_call_count"], 2)
        self.assertFalse(case.score()["answer_ok"])

    def test_invalid_fields_and_arguments(self):
        for override in ({"id": ""}, {"id": "bad id"}, {"type": "other"},
                         {"function": {"name": "wrong", "arguments": "{}"}},
                         {"function": {"name": "get_file_metadata", "arguments": "{"}},
                         {"function": {"name": "get_file_metadata", "arguments": '{"path":"wrong"}'}},
                         {"function": {"name": "get_file_metadata", "arguments":
                                       '{"path":"wrong","path":"docs/atlas-note.md"}'}}):
            with self.subTest(override=override):
                case = ToolCase()
                case.observe(part(**complete(**override)))
                self.assertFalse(case.score()["answer_ok"])

    def test_malformed_delta(self):
        for delta in ({"tool_calls": "bad"}, {"tool_calls": [{}]},
                      part(function="bad"), part(id=42), part(-1, **complete())):
            case = ToolCase()
            case.observe(delta)
            case.observe(part(**complete()))
            self.assertFalse(case.score()["answer_ok"])


if __name__ == "__main__":
    unittest.main()
