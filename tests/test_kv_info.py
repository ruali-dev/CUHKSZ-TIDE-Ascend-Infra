"""CPU-only tests for the worker observation mixin."""
from pathlib import Path
import sys
from types import SimpleNamespace as NS
import unittest
from unittest.mock import patch

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE / "src" / "ds41_engram_v11"))
import kv_info


def spec(tokens, page, version=None):
    return NS(block_size=tokens, page_size_bytes=page, model_version=version)


def group(value, host=False):
    return NS(kv_cache_spec=value, host_resident=host)


def tensor(size, stride, host=False):
    return NS(size=size, block_stride=stride, host_resident=host)


def config(groups, tensors, blocks=10):
    return NS(kv_cache_groups=groups, kv_cache_tensors=tensors, num_blocks=blocks)


class Base:
    rank = 3

    def determine_available_memory(self):
        if getattr(self, "fail", False):
            raise RuntimeError("base memory failure")
        return 12345

    def initialize_from_config(self, cfg):
        if getattr(self, "fail", False):
            raise RuntimeError("base init failure")
        self.received = cfg
        return self.sentinel


class Worker(kv_info.KVInfoMixin, Base):
    sentinel = object()


class KVInfoTests(unittest.TestCase):
    def test_v41_aliases_and_hybrid_groups(self):
        wrapped = NS(kv_cache_specs={"a": spec(128, 80, "deepseek_v41"),
                                     "b": spec(128, 40, "deepseek_v41")})
        cfg = config([group(wrapped), group(spec(16, 32)), group(spec(16, 32))],
                     [tensor(800, 80), tensor(1200, 120)])
        worker = Worker()
        self.assertEqual(worker.determine_available_memory(), 12345)
        with self.assertLogs(kv_info._kv_logger, level="INFO") as logs:
            self.assertIs(worker.initialize_from_config(cfg), worker.sentinel)
        self.assertIs(worker.received, cfg)
        self.assertIn("rank=3", logs.output[0])
        echo = worker._kv_echo
        self.assertNotIn(" ", echo)
        for expected in ("kvavail=12345", "kvblocks=10", "d:16/32*2",
                         "d:128/40+128/80*1", "kvphys=2000", "kvslot=80*1,120*1"):
            self.assertIn(expected, echo)

    def test_generic_descriptors_may_alias(self):
        cfg = config([group(spec(64, 100))], [tensor(1000, 100), tensor(1000, 100)])
        fields = kv_info._kv_config_fields(cfg)
        self.assertIn("kvdesc=1000*2", fields)
        self.assertIn("kvphys=unknown", fields)
        self.assertNotIn("kvphys=2000", fields)

    def test_host_and_unknown_available(self):
        cfg = config([group(spec(128, 80, "deepseek_v41"), True)],
                     [tensor(800, 80, True)])
        worker = Worker()
        worker.initialize_from_config(cfg)
        self.assertIn("kvavail=unknown", worker._kv_echo)
        self.assertIn("kvphys=0;kvhost=800;kvslot=none", worker._kv_echo)
        self.assertIn("h:128/80", worker._kv_echo)

    def test_missing_stride_and_histogram(self):
        cfg = config([group(spec(128, 80, "deepseek_v41"))],
                     [tensor(800, 80), tensor(800, 80), tensor(100, None)])
        fields = kv_info._kv_config_fields(cfg)
        self.assertIn("kvslot=80*2", fields)
        self.assertIn("kvphys=1700", fields)

    def test_observation_failure_preserves_result(self):
        worker = Worker()
        with self.assertLogs(kv_info._kv_logger, level="WARNING"):
            self.assertIs(worker.initialize_from_config(object()), worker.sentinel)
        self.assertEqual(worker._kv_echo, "kvobserve=error")
        with patch.object(kv_info._kv_logger, "info", side_effect=ValueError), \
             patch.object(kv_info._kv_logger, "warning", side_effect=ValueError):
            self.assertIs(worker.initialize_from_config(config([], [])), worker.sentinel)

    def test_base_failures_propagate(self):
        worker = Worker()
        worker.fail = True
        with self.assertRaisesRegex(RuntimeError, "base memory failure"):
            worker.determine_available_memory()
        with self.assertRaisesRegex(RuntimeError, "base init failure"):
            worker.initialize_from_config(config([], []))
        self.assertFalse(hasattr(worker, "_kv_echo"))


if __name__ == "__main__":
    unittest.main()
