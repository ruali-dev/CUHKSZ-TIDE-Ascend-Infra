import importlib.util
import logging
import os
from pathlib import Path
import sys
import threading
import types
import unittest
from unittest.mock import patch


MODULE_PATH = Path(__file__).resolve().parents[1] / "src/monitor/prefix_monitor.py"
spec = importlib.util.spec_from_file_location("prefix_monitor_tested", MODULE_PATH)
pm = importlib.util.module_from_spec(spec)
spec.loader.exec_module(pm)


class Sample:
    def __init__(self, name, value, engine, model="model-secret"):
        self.name, self.value = name, value
        self.labels = {"engine": engine, "model_name": model}


class Family:
    def __init__(self, *samples):
        self.samples = samples


def families(q0=10, h0=4, q1=20, h1=8, model="model-secret"):
    return [Family(
        Sample("vllm:prefix_cache_queries_total", q0, "0", model),
        Sample("vllm:prefix_cache_hits_total", h0, "0", model),
        Sample("vllm:prefix_cache_queries_total", q1, "1", model),
        Sample("vllm:prefix_cache_hits_total", h1, "1", model),
        Sample("vllm:other_total", 999, "0", "private-label"),
    )]


class Registry:
    def __init__(self, rows):
        self.rows = iter(rows)
        self.calls = 0

    def collect(self):
        self.calls += 1
        value = next(self.rows)
        if isinstance(value, Exception):
            raise value
        return value


class PrefixMonitorTests(unittest.TestCase):
    def run_rows(self, rows, callback=None, interval=0.001):
        stop = threading.Event()
        registry = Registry(rows)
        vllm = types.ModuleType("vllm")
        v1 = types.ModuleType("vllm.v1")
        metrics = types.ModuleType("vllm.v1.metrics")
        prom = types.ModuleType("vllm.v1.metrics.prometheus")
        prom.get_prometheus_registry = lambda: registry
        modules = {"vllm": vllm, "vllm.v1": v1,
                   "vllm.v1.metrics": metrics,
                   "vllm.v1.metrics.prometheus": prom}
        output = []
        class Capture(logging.Handler):
            def emit(self, record):
                output.append(record.getMessage())
        handler = Capture()
        pm._PREFIX_LOG.addHandler(handler)
        pm._PREFIX_LOG.setLevel(logging.INFO)
        try:
            with patch.dict(sys.modules, modules), patch.dict(os.environ,
                    {"PROMETHEUS_MULTIPROC_DIR": "configured"}):
                # For normal test runs, end after all queued scrapes.
                if callback is None:
                    expected = len(rows)
                    original = registry.collect
                    def collect():
                        result = original()
                        if registry.calls >= expected:
                            stop.set()
                        return result
                    registry.collect = collect
                observe = (lambda scraped: callback(scraped, stop)) if callback else None
                pm._run_prefix_monitor(stop, interval, observe)
        finally:
            pm._PREFIX_LOG.removeHandler(handler)
        return output, registry

    def test_baseline_and_changed_cumulative_deltas(self):
        out, _ = self.run_rows([families(), families(13, 5, 24, 10)])
        self.assertTrue(any("engine=0" in x and "baseline=1" in x for x in out))
        self.assertTrue(any("engine=0" in x and "delta_queries=3 delta_hits=1" in x for x in out))
        self.assertTrue(any("engine=1" in x and "delta_queries=4 delta_hits=2" in x for x in out))

    def test_reset_and_recovery(self):
        out, _ = self.run_rows([families(), families(2, 1, 23, 9), families(4, 1, 24, 9)])
        self.assertTrue(any("engine=0" in x and "reset=1" in x for x in out))
        self.assertTrue(any("engine=0" in x and "delta_queries=2" in x for x in out))

    def test_sustained_inconsistent_split_resynchronizes_without_rate(self):
        out, _ = self.run_rows([
            families(), families(10, 5, 20, 8), families(10, 5, 20, 8),
            families(12, 6, 22, 9),
        ])
        self.assertTrue(any("engine=0" in x and "resync=1" in x for x in out))
        self.assertTrue(any("engine=0" in x and "delta_queries=2 delta_hits=1" in x for x in out))

    def test_incomplete_snapshot_warns_on_first_poll(self):
        partial = [Family(Sample("vllm:prefix_cache_queries_total", 5, "0"),
                          Sample("vllm:prefix_cache_hits_total", 2, "0"))]
        out, _ = self.run_rows([partial])
        self.assertIn("prefix_cache_v1 warning=incomplete_snapshot", out)

    def test_partial_and_inconsistent_samples_are_ignored(self):
        bad = [Family(Sample("vllm:prefix_cache_queries_total", 5, "0"),
                      Sample("vllm:prefix_cache_hits_total", 6, "0"))]
        out, _ = self.run_rows([bad, families()])
        self.assertEqual(sum("baseline=1" in x for x in out), 2)

    def test_duplicate_metric_is_ambiguous(self):
        row = families()
        row.append(Family(Sample("vllm:prefix_cache_queries_total", 1, "0")))
        self.assertEqual(pm._prefix_snapshot(row), {"1": ("model-secret", 20, 8)})

    def test_invalid_values_and_multiple_models_fail_closed(self):
        invalid = [Family(Sample("vllm:prefix_cache_queries_total", float("nan"), "0"),
                          Sample("vllm:prefix_cache_hits_total", 0, "0"))]
        self.assertEqual(pm._prefix_snapshot(invalid), {})
        self.assertEqual(pm._prefix_snapshot(families() + families(model="other")), {})

    def test_only_allowlisted_metric_and_labels_are_logged(self):
        out, _ = self.run_rows([families()])
        text = "\n".join(out)
        self.assertNotIn("private-label", text)
        self.assertNotIn("model-secret", text)
        self.assertNotIn("999", text)

    def test_callback_gets_scrape_and_failure_does_not_stop_monitor(self):
        seen = []
        def callback(rows, stop):
            seen.append(rows)
            if len(seen) == 1:
                raise RuntimeError("private callback details")
            stop.set()
        out, registry = self.run_rows([families(), families(11, 4)], callback)
        self.assertEqual(registry.calls, 2)
        self.assertEqual(len(seen), 2)
        self.assertTrue(any("delta_queries=1" in x for x in out))
        self.assertFalse(any("private callback details" in x for x in out))

    def test_missing_multiprocess_mode_fails_closed(self):
        stop = threading.Event()
        with patch.dict(os.environ, {}, clear=True):
            pm._run_prefix_monitor(stop)


if __name__ == "__main__":
    unittest.main()
