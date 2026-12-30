import re
import unittest

from context_case import build_case, check_answer


class ContextCaseTests(unittest.TestCase):
    def test_length_positions_and_determinism(self):
        for target in (8192, 32768, 261632):
            with self.subTest(target=target):
                prompt, answers = build_case(target, len, 42)
                self.assertTrue(target - 16 <= len(prompt) <= target)
                self.assertEqual(len(set(answers)), 3)
                codes = re.findall(r"[0-9]+", prompt)
                self.assertGreater(len(codes), 3)
                self.assertTrue(all(len(code) == 6 for code in codes))
                self.assertEqual(len(codes), len(set(codes)))
                self.assertEqual([code for code in codes if code in answers], answers)
                self.assertIn("馆的", prompt)
                for answer, fraction in zip(answers, (0.05, 0.50, 0.95)):
                    self.assertLess(abs(prompt.index(answer) / len(prompt) - fraction), 0.03)
                self.assertEqual((prompt, answers), build_case(target, len, 42))
                self.assertIn("用空格分隔", prompt[-100:])
        self.assertNotEqual(build_case(8192, len, 42)[1], build_case(8192, len, 43)[1])

    def test_counter_receives_complete_prompt(self):
        calls = []

        def count(prompt):
            calls.append(1)
            self.assertTrue(prompt.startswith("以下是"))
            self.assertTrue(prompt.endswith("无需解释。"))
            return len(prompt.encode("utf-8"))

        prompt, _ = build_case(8192, count, 7)
        self.assertTrue(8176 <= len(prompt.encode("utf-8")) <= 8192)
        self.assertLess(len(calls), 25)

    def test_answer_check(self):
        expected = ["123456", "234567", "345678"]
        self.assertEqual(check_answer(" 123456，234567、345678。\n", expected), [True] * 3)
        self.assertEqual(check_answer("123456 345678 234567", expected), [True, False, False])
        for answer in ("123456 234567", "123456 234567 345678 456789",
                       "1234567 234567 345678", "答案123456 234567 345678"):
            self.assertEqual(check_answer(answer, expected), [False] * 3)

    def test_invalid_targets_and_counter(self):
        with self.assertRaises(ValueError):
            build_case(8191, len, 0)
        with self.assertRaises(ValueError):
            build_case(8192, lambda _: 0, 0)


if __name__ == "__main__":
    unittest.main()
