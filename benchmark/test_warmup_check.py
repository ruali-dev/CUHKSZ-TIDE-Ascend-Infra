import unittest
import warmup_check as w


class Checks(unittest.TestCase):
    def test_order_and_replays(self):
        rows = []
        for label, mode, c, gap in w.steps({32: object(), 128: object()}):
            rows.append((mode, c))
            if mode == "tool":
                c.observe({"tool_calls": [{"index": 0, "id": "call_demo", "type": "function",
                    "function": {"name": "get_file_metadata", "arguments": '{"path":"docs/atlas-note.md"}'}}]})
            if mode == "tool-result":
                c.observe({"content": c.expected})
                self.assertTrue(c.score()["answer_ok"])
        self.assertEqual(len(rows), w.COUNT)
        self.assertEqual([m for m, _ in rows], ["short-check"]*6 + ["sustain"]*8 +
                         ["chat-check", "tool", "tool", "tool-result"])
        for start in (6, 10):
            self.assertTrue(all(row[1] is rows[start][1] for row in rows[start:start+4]))

    def test_chat_and_short(self):
        c = w.Chat()
        c.observe({"reasoning": "明天上午十点在图书馆门口"})
        self.assertFalse(c.score()["answer_ok"])
        c.observe({"content": "明天上午十点在图书馆门口集合哦！"})
        self.assertTrue(c.score()["answer_ok"])
        self.assertNotIn("图书馆", str(c.score()))
        for n in (42, 41):
            r = dict(prompt_tokens=n, finish_reason="length", completion_tokens=32)
            w.Short().validate_usage(r)
            self.assertEqual(r["ok"], n == 42)
