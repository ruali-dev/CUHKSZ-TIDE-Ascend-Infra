import unittest
from pathlib import Path
from unittest.mock import patch

from spec_windows import summarize


def line(stamp, accepted, drafted, positions="0.500, 0.250", mean="1.50"):
    return (
        f"{stamp}  | (Worker_DP0_TP0_EP0 pid=12) INFO SpecDecoding metrics: "
        f"Mean acceptance length: {mean}, Accepted throughput: 1.00 tokens/s, "
        f"Drafted throughput: 2.00 tokens/s, Accepted: {accepted} tokens, "
        f"Drafted: {drafted} tokens, Per-position acceptance rate: {positions}, "
        f"Avg Draft acceptance rate: {100 * accepted / drafted:.1f}%"
    )


class SpecWindowsTests(unittest.TestCase):
    def test_k4_reconstructs_rounds_without_changing_default_k5(self):
        # 20 is divisible by both 4 and 5. Width and mean must be verified too.
        row = line("2000-01-02 10:00:00", 10, 20, "0.800, 0.600, 0.400, 0.200", "3.00")
        with patch.object(Path, "glob", return_value=[Path("100001-decode-0-0.txt")]), patch.object(
                Path, "read_text", return_value=row):
            result = summarize("unused", k=4)["overall"]
            self.assertEqual(result["drafts"], 5)
            self.assertEqual(result["position_counts"], [4, 3, 2, 1])
            self.assertEqual(result["mean_acceptance_length"], 3.0)
            self.assertNotIn("drafts", summarize("unused")["overall"])
            with patch("spec_windows._SPEC_K", 4):
                self.assertEqual(summarize("unused")["overall"], result)
            with self.assertRaises(ValueError):
                summarize("unused", k=0)

    def test_timestamp_dedup_and_d_per_file_aggregation(self):
        contents = {
            "220000-decode-0-0.txt": "\n".join([
                line("2000-01-01 10:00:00", 5, 10, "1.000, 1.000, 0.500, 0.000, 0.000", "3.50"),
                line("2000-01-01 10:00:01", 3, 15, "1.000, 0.000, 0.000, 0.000, 0.000", "2.00"),
            ]),
            "220001-decode-0-0.txt": line("2000-01-01 10:00:00", 5, 10, "1.000, 1.000, 0.500, 0.000, 0.000", "3.50"),
            "220000-decode-0-1.txt": line("2000-01-01 10:00:00", 2, 10, "0.500, 0.500, 0.000, 0.000, 0.000", "2.00"),
        }
        paths = [Path(name) for name in contents]
        with patch.object(Path, "glob", return_value=paths), patch.object(
            Path,
            "read_text",
            side_effect=lambda self, **kwargs: contents[self.name],
            autospec=True,
        ):
            result = summarize("unused")
        self.assertEqual(result["by_d"]["D0"]["window_count"], 2)
        self.assertEqual(result["by_d"]["D0"]["accepted_tokens"], 8)
        self.assertEqual(result["by_d"]["D0"]["drafted_tokens"], 25)
        self.assertEqual(result["by_d"]["D0"]["accepted_drafted_ratio"], 8 / 25)
        self.assertEqual(result["by_d"]["D0"]["windows"][0]["drafts"], 2)
        self.assertEqual(result["overall"]["position_counts"], [6, 3, 1, 0, 0])
        self.assertEqual(result["overall"]["window_count"], 3)
        self.assertEqual(result["overall"]["accepted_drafted_ratio"], 10 / 35)
        self.assertEqual(result["overall"]["drafts"], 7)

    def test_inconsistent_window_does_not_produce_weighted_aggregates(self):
        contents = {"220000-decode-0-0.txt": line("2000-01-01 10:00:00", 5, 10, "0.500", "1.50")}
        with patch.object(Path, "glob", return_value=[Path(next(iter(contents)))]), patch.object(
            Path, "read_text", side_effect=lambda self, **kwargs: contents[self.name], autospec=True
        ):
            result = summarize("unused")
        self.assertFalse(result["by_d"]["D0"]["windows"][0]["verified"])
        self.assertNotIn("drafts", result["by_d"]["D0"])

    def test_empty_input_does_not_claim_zero_observations(self):
        with patch.object(Path, "glob", return_value=[]):
            result = summarize("unused")
        self.assertIsNone(result["overall"]["accepted_tokens"])
        self.assertIsNone(result["overall"]["accepted_drafted_ratio"])
        self.assertEqual(result["overall"]["window_count"], 0)

    def test_conflicting_snapshots_are_not_silently_merged(self):
        a = line("2000-01-01 10:00:00", 2, 10, "0.500, 0.500, 0.000, 0.000, 0.000", "2.00")
        b = line("2000-01-01 10:00:00", 3, 10, "1.000, 0.500, 0.000, 0.000, 0.000", "2.50")
        paths = [Path(f"22000{i}-decode-0-0.txt") for i in range(2)]
        with patch.object(Path, "glob", return_value=paths), patch.object(
            Path, "read_text", side_effect=[a, b]
        ), self.assertRaisesRegex(ValueError, "Conflicting"):
            summarize("unused")


if __name__ == "__main__":
    unittest.main()
