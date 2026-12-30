import importlib.util
import json
import unittest

from retrieval import Retrieval, TOKENIZER_PATH
from stream_metrics import measure


class RetrievalTests(unittest.TestCase):
    def test_usage_missing_or_changed(self):
        case = Retrieval.__new__(Retrieval)
        case.metadata = {"local_prompt_tokens": 8192}
        for n, match in [(8192, True), (None, None), (8176, False), (8200, False)]:
            report = {"ok": True, "prompt_tokens": n}
            case.validate_usage(report)
            self.assertIs(report["count_match"], match)
            self.assertEqual(report["ok"], bool(match))

    def test_only_final_content_graded(self):
        case = Retrieval.__new__(Retrieval)
        case.expected = ["111111", "222222", "333333"]
        events = [
            {"choices": [{"delta": {"reasoning": "111111 222222 333333"}}]},
            {"choices": [{"delta": {"content": "111111 22"}}]},
            {"choices": [{"delta": {"content": "2222 444444"}, "finish_reason": "stop"}]},
            {"choices": [], "usage": {"prompt_tokens": 8192, "prompt_tokens_details": {"cached_tokens": 0}}},
        ]
        lines = [b"data: " + json.dumps(chunk).encode() for chunk in events] + [b"data: [DONE]"]
        result = measure(lines, 0, grade=case.grade)
        self.assertEqual(result["retrieval_hits"], [True, True, False])
        self.assertFalse(result["answer_ok"])
        self.assertEqual(result["cached_tokens"], 0)
        self.assertNotIn("111111", json.dumps(result))

    @unittest.skipUnless(importlib.util.find_spec("tokenizers") and
                         TOKENIZER_PATH.is_file(), "local tokenizer needed")
    def test_1214_fixture(self):
        case = Retrieval(8, 1219)
        self.assertEqual(case.metadata["local_prompt_tokens"], 8192)
        self.assertEqual(case.metadata["needle_token_offsets"], [446, 4085, 7731])
        self.assertEqual(case.metadata["distractors"], 41)
        self.assertEqual(case.metadata["user_sha256"],
                         "ddad89bd885c0fef5d993274157fdd7013dd3dc157357538d5221e616c6e5b30")
        self.assertEqual(case.grade(" ".join(case.expected)), [True] * 3)
