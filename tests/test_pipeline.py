"""Exercise the packaged worker under deterministic concurrency and fault injection."""
from contextlib import nullcontext
from pathlib import Path
import importlib
import os
import sys
import threading
from types import SimpleNamespace as NS
import unittest
from unittest.mock import patch

HERE = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(HERE / "src"), str(HERE)]
from ds41_engram_v11 import engram_pipeline as pipe, load_probe


class Table:
    def __init__(self, fixture, index):
        self.vocab_start_idx, self.vocab_end_idx, self.num_embeddings = 0, 1, 1
        self.fx = fixture
        self._checkpoint_key = "table" + str(index)
        self._checkpoint_path = "root"

    def load_checkpoint(self, path, key):
        fx = self.fx
        fx.writes.append((key, threading.get_ident()))
        if key == "table0":
            fx.producer.set()
            if not fx.consumer.wait(5):
                raise TimeoutError("foreground did not run")
        if fx.fault == key:
            raise OSError("table read failed")


class Fixture:
    def __init__(self, fault=None, threads=1):
        self.fault = fault
        self.writes = []
        self.producer, self.consumer = threading.Event(), threading.Event()
        self.tables = [Table(self, i) for i in range(2)]
        self.scheduled = []
        self.worker = NS(model_config=NS(model="root"), local_rank=0,
                         parallel_config=NS(data_parallel_rank=0),
                         kv_transfer_config=NS(kv_role="kv_producer"))
        self.paths = [str(Path("root") / n) for n in pipe.FILES]

        def iterator():
            paths = self.paths[::-1] if self.fault == "order" else self.paths
            self.utils._prefetch_all_checkpoints(paths, num_prefetch_threads=threads, block_size=1024)
            if len(self.scheduled[0]) == 81 and not self.producer.wait(5):
                raise TimeoutError("no background write")
            self.consumer.set()
            if self.fault == "front":
                raise ValueError("front")
            for i, path in enumerate(self.paths):
                with self.utils.safe_open(path, framework="pt") as f:
                    for key in f.keys():
                        yield i, f.get_tensor(key)

        self.utils = NS(safetensors_weights_iterator=iterator,
                        _prefetch_all_checkpoints=lambda paths, **kw: self.scheduled.append(paths),
                        safe_open=lambda *a, **kw: nullcontext(NS(keys=lambda: ["x"], get_tensor=lambda k: k)))
        fx = self

        class Loader:
            local_expert_ids = {0}
            load_config = NS(safetensors_load_strategy="prefetch")

            def get_all_weights(self, model_config, model):
                yield from iterator()

            def load_weights(self, model, model_config):
                for i, item in self.get_all_weights(model_config, model):
                    if i < 81 or (fx.fault == "missing" and i == 82):
                        continue
                    t = fx.tables[82-i if fx.fault == "reverse" else i-81]
                    t.load_checkpoint(t._checkpoint_path, t._checkpoint_key)
                    if fx.fault == "twice":
                        t.load_checkpoint(t._checkpoint_path, t._checkpoint_key)
                return 83

        self.cls = Loader
        self.default = NS(DefaultModelLoader=Loader)
        self.orig = self.current()
        self.run = None

    def current(self):
        return (self.cls.load_weights, self.cls.get_all_weights, self.utils.safe_open,
                self.utils._prefetch_all_checkpoints)

    def restored(self):
        return (self.current() == self.orig
                and all("load_checkpoint" not in vars(t) for t in self.tables)
                and not any(t.name.startswith("ds41-cpu") for t in threading.enumerate()))

    def consume(self):
        return self.cls().load_weights(object(), self.worker.model_config)

    def execute(self, enabled=True, native=False):
        self.run = pipe.Pipeline(self.worker, "native" if native else "auto", enabled)
        with pipe.pipeline_scope(self.run, self.default, self.utils):
            return self.consume()


class Tests(unittest.TestCase):
    def setUp(self):
        fake = NS(inference_mode=nullcontext, get_num_threads=lambda: 1)
        for context in (patch.dict(sys.modules, torch=fake),
                        patch.object(load_probe, "approved_ids", return_value={0})):
            context.start()
            self.addCleanup(context.stop)

    def test_concurrent_single_writer(self):
        f = Fixture()
        with patch.object(pipe, "tables_for", return_value=f.tables):
            self.assertEqual(f.execute(), 83)
        self.assertEqual(f.scheduled, [f.paths[:81]])
        self.assertEqual([k for k, _ in f.writes], ["table0", "table1"])
        self.assertEqual(len({t for _, t in f.writes}), 1)
        self.assertNotEqual(f.writes[0][1], threading.get_ident())
        self.assertTrue(f.restored())
        self.assertEqual(len(f.run.files), 83)
        for field in ("pipeline=overlap gate=verified", "wait1_ms=", "bg14_ms=", "bg_span_ms="):
            self.assertIn(field, f.run.summary())

    def test_disable_native_mismatch(self):
        for case in ("disabled", "native", "order", "threads", "unsafe"):
            with self.subTest(case=case):
                f = Fixture(case, threads=2 if case == "threads" else 1)
                with patch.object(pipe, "tables_for", return_value=f.tables,
                                  side_effect=pipe.Incompatible("unsafe") if case == "unsafe" else None):
                    f.execute(enabled=case != "disabled", native=case == "native")
                self.assertTrue(f.restored())
                self.assertIsNone(f.run.copies)
                self.assertEqual(len(f.scheduled[0]), 83)
                self.assertEqual(f.writes, [(k, threading.get_ident()) for k in ("table0", "table1")])

    def test_failure_and_cleanup(self):
        for case, error in (("table0", OSError), ("table1", OSError), ("front", ValueError),
                            ("reverse", RuntimeError), ("missing", RuntimeError), ("twice", RuntimeError)):
            with self.subTest(case=case):
                f = Fixture(case)
                with patch.object(pipe, "tables_for", return_value=f.tables), self.assertRaises(error):
                    f.execute()
                self.assertTrue(f.restored())
                if case == "table0":
                    self.assertEqual(len(f.writes), 1)
