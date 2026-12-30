import json
import unittest

from tool_roundtrip import Selection, Result


def selection():
    case = Selection("offline")
    case.observe({"reasoning_content": "private"})
    case.observe({"tool_calls": [{"index": 0, "id": "call_abc", "type": "function",
                  "function": {"name": "get_file_metadata", "arguments": '{"path":'}}]})
    case.observe({"tool_calls": [{"index": 0, "function": {"arguments": '"docs/atlas-note.md"}'}}]})
    return case


class RoundTripTests(unittest.TestCase):
    def test_link_private_history_and_exact_answer(self):
        first = selection()
        second = Result(first)
        user, assistant, result = second.payload["messages"]
        self.assertNotIn(second.expected, user["content"])
        self.assertEqual(assistant["reasoning"], "private")
        self.assertEqual(result["tool_call_id"], assistant["tool_calls"][0]["id"])
        self.assertEqual(result["role"], "tool")
        value = str(json.loads(result["content"])["size_bytes"])
        second.observe({"reasoning": value})
        self.assertFalse(second.score()["answer_ok"])
        second.observe({"content": value[:3]})
        second.observe({"content": value[3:]})
        self.assertTrue(second.score()["answer_ok"])
        for item in (first.score(), second.score(), first.metadata, second.metadata):
            for private in ("private", "call_abc", value):
                self.assertNotIn(private, json.dumps(item))

    def test_extra_call_or_invalid_selection(self):
        with self.assertRaises(ValueError):
            Result(Selection("offline"))
        r = Result(selection())
        r.observe({"content": r.expected, "tool_calls": [{"index": 0}]})
        self.assertFalse(r.score()["answer_ok"])
