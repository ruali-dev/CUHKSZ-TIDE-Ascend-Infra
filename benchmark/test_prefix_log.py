import os
import tempfile
import unittest
from pathlib import Path

from prefix_log import read_prefix_log


def line(body, pid=366):
    return (f"2000-01-02 12:00:00  | (ApiServer_0 pid={pid}) "
            f"INFO 01-02 04:00:00 [affinity.py:290] prefix_cache_v1 {body}\n")


def record(engine, q, h, dq=0, dh=0, reset=0, baseline=0, suffix="", pid=366):
    return line(f"engine={engine} queries={q} hits={h} delta_queries={dq} "
                f"delta_hits={dh} reset={reset} baseline={baseline}{suffix}", pid)


def baselines():
    return record(0, 100, 40, baseline=1) + record(1, 200, 80, baseline=1)


class PrefixLogTests(unittest.TestCase):
    def setUp(self):
        fd, name = tempfile.mkstemp(dir=Path(__file__).parent, suffix=".tmp")
        os.close(fd)
        self.path = Path(name)
        self.addCleanup(self.path.unlink, missing_ok=True)

    def read(self, content):
        self.path.write_text(content, encoding="utf-8")
        return read_prefix_log(self.path)

    def test_missing_empty_and_unpaired(self):
        self.assertIsNone(read_prefix_log(self.path.with_suffix(".missing")))
        self.assertIsNone(self.read("unrelated\n"))
        self.assertIsNone(self.read(record(0, 10, 2, baseline=1)))

    def test_paired_deltas_only_and_timestamp(self):
        result = self.read(baselines() + record(0, 110, 47, 10, 7)
                           + record(1, 220, 89, 20, 9))
        self.assertEqual(result["queries"], 30)
        self.assertEqual(result["hits"], 16)
        self.assertAlmostEqual(result["pct"], 100 * 16 / 30)
        self.assertEqual(result["at"], self.path.stat().st_mtime)
        self.assertEqual(result["source"], "prefix_cache_v1")

    def test_zero_queries_duplicates_and_partial_tail(self):
        self.assertIsNone(self.read(baselines())["pct"])
        update = record(0, 110, 45, 10, 5)
        result = self.read(baselines() + update + update + record(1, 210, 85, 10, 5).rstrip("\n"))
        self.assertEqual((result["queries"], result["hits"]), (10, 5))

    def test_inconsistent_and_invalid_counters_fail_closed(self):
        for update in (record(0, 110, 45, 9, 5), record(0, 99, 39, 1, 1),
                       record(0, 101, 43, 1, 3), record(0, 100, 101),
                       record(0, 100, 40), record(0, 110, 45, 10, 5, reset=1),
                       record(0, 110, 45, suffix=" resync=1"),
                       line("warning=incomplete_snapshot"), line("engine=0 broken")):
            with self.subTest(update=update):
                self.assertIsNone(self.read(baselines() + update))

    def test_restart_and_process_change(self):
        start = line("version=1.1 pid=366 api=0 interval_s=5 residency=0")
        self.assertIsNone(self.read(baselines() + start))
        self.assertIsNone(self.read(baselines() + record(0, 110, 45, 10, 5, pid=400)))
        result = self.read(baselines() + start + record(0, 3, 1, baseline=1)
                           + record(1, 4, 2, baseline=1) + record(1, 8, 3, 4, 1))
        self.assertEqual((result["queries"], result["hits"]), (4, 1))

    def test_updates_before_pair_and_fresh_recovery(self):
        partial = record(0, 100, 40, baseline=1) + record(0, 110, 45, 10, 5)
        self.assertIsNone(self.read(partial + record(1, 200, 80, baseline=1)))
        result = self.read(baselines() + record(0, 0, 0, reset=1)
                           + baselines() + record(0, 110, 45, 10, 5))
        self.assertEqual((result["queries"], result["hits"]), (10, 5))

    def test_unrelated_lines_are_ignored(self):
        result = self.read(baselines() + "request data prefix_cache_v1 engine=0\n"
                           + "other_metric 123\n")
        self.assertEqual(result["queries"], 0)
