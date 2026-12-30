import hashlib
import io
import json
import os
from pathlib import Path
import shutil
import sys
import unittest
from types import SimpleNamespace as NS, ModuleType
from unittest.mock import patch
import uuid

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE / "src"))
from ds41_engram_v11 import weight_io as w


class IO(unittest.TestCase):
    def setUp(self):
        self.folder = HERE / (".io-" + uuid.uuid4().hex)
        self.folder.mkdir()
        self.addCleanup(shutil.rmtree, self.folder)

    def fixture(self):
        entries = {
            "layers.2.ffn.experts.0.w1.weight": {"data_offsets": [0, 70001]},
            "shared": {"data_offsets": [70001, 70004]},
            "layers.2.ffn.experts.383.w3.scale_bias": {"data_offsets": [70004, 140011]},
        }
        data = json.dumps(entries).encode()
        (self.folder / "test").write_bytes(len(data).to_bytes(8, "little") + data + bytes(140011))
        return len(data)+8

    def test_ranges(self):
        header = self.fixture()
        with (self.folder / "test").open("rb") as f:
            _, spans = w.header(f)
        self.assertEqual(w.wanted(spans, 0), [(header, header+70004)])
        self.assertEqual(w.wanted(spans, 1), [(header+70001, header+140011)])
        for name in ("mtp.1.ffn.experts.222.w3.weight", "layers.40.ffn.experts.222.w3.weight",
                     "layers.0.ffn.experts.222.w3.input_scale"):
            self.assertEqual(w.wanted({name: (0, 17)}, 0), [(0, 17)])

    def test_incomplete_reads(self):
        class Partial(io.BytesIO):
            def readinto(self, target):
                return super().readinto(target[:2])
        buf = memoryview(bytearray(8))
        w.read_exact(Partial(b"12345678"), buf)
        self.assertEqual(bytes(buf), b"12345678")
        with self.assertRaises(EOFError):
            w.read_exact(Partial(b"1234567"), buf)
        self.fixture()
        with (self.folder / "test").open("r+b") as f:
            f.truncate(os.fstat(f.fileno()).st_size-1)
            with self.assertRaises(ValueError):
                w.header(f)

    def test_lane(self):
        self.fixture()
        index = self.folder / w.INDEX
        with index.open("wb") as f:
            f.truncate(18068587)
        job = w.EarlyRead(self.folder, 1, 0)
        with patch.object(w, "FILES", ["test"] * 83), patch.object(
                w, "INDEX_SHA", hashlib.sha256(index.read_bytes()).hexdigest()):
            job.run()
        self.assertTrue(job.claim(self.folder, 1, 0))
        self.assertEqual((job.state, job.count, job.total), ("done", 11, 70010*11))
        self.assertFalse(job.claim(self.folder, 0, 0))
        bad = w.EarlyRead(self.folder, 1, 0)
        bad.run()
        self.assertFalse(bad.claim(self.folder, 1, 0))
        self.assertEqual(bad.state, "index")

    def test_guard(self):
        p = NS(data_parallel_rank=0, enable_ep_weight_filter=True, expert_placement_strategy="linear",
               enable_eplb=False)
        cfg = NS(model_config=NS(model=str(w.ROOT)), parallel_config=p, speculative_config=None,
                 load_config=NS(safetensors_load_strategy="prefetch", safetensors_prefetch_num_threads=1))
        kwargs = dict(vllm_config=cfg, local_rank=4)
        with patch.object(w.threading, "Thread") as thread:
            self.assertEqual(w.start_early(kwargs).identity, (w.ROOT, 0, 4))
            thread.return_value.start.assert_called_once()
            with patch.dict(os.environ, DS41_PREFETCH_MODE="native"):
                self.assertIsNone(w.start_early(kwargs))
            cfg.load_config.safetensors_prefetch_num_threads = 2
            self.assertIsNone(w.start_early(kwargs))
            cfg.load_config.safetensors_prefetch_num_threads = 1
            p.enable_eplb = True
            self.assertIsNone(w.start_early(kwargs))

    @unittest.skipUnless(sys.version_info[:2] == (3, 12), "requires CPython 3.12")
    def test_engine_probe(self):
        mods = {x: ModuleType(x) for x in ("vllm", "vllm.v1", "vllm.v1.executor")}
        mods["vllm.v1.executor"].multiproc_executor = NS(MultiprocExecutor=object)
        with patch.dict(sys.modules, mods):
            from ds41_engram_v11.fast_executor import Handshakes
        def hello(x):
            return x + 1
        probe = Handshakes()
        if sys.monitoring.get_tool(probe.tool) is not None:
            self.skipTest("monitoring ID busy")
        try:
            probe.watch(hello.__code__)
            other = Handshakes()
            other.watch(hello.__code__)
            self.assertFalse(other.active)
            self.assertEqual(hello(1), 2)
            self.assertEqual(hello(4), 5)
        finally:
            probe.close()
        hello(8)
        self.assertEqual(len(probe.durations), 2)
        self.assertIsNone(sys.monitoring.get_tool(probe.tool))
