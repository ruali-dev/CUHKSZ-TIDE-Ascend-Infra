"""Offline checks on the real flat candidate. Run with Python 3.12 -B."""
import argparse
import ast
from contextlib import ExitStack
from hashlib import sha256
import importlib
import inspect
import itertools
import os
from pathlib import Path
import pickle
import sys
from uuid import uuid4
from textwrap import dedent
from types import SimpleNamespace as NS
import unittest
from unittest.mock import Mock, patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "build_tools"))
import stage
import check_config
import check_compact


def expect_error(fn, exc=ValueError):
    try:
        fn()
    except exc:
        return
    raise AssertionError("expected failure")


def check_affinity_source(files):
    fixture = b"class PrefillAffinityMiddleware: pass\n"
    digest = sha256(fixture).hexdigest()
    with patch.object(stage.middleware, "candidate", return_value=fixture):
        expect_error(lambda: stage.with_affinity(files, ""))
        expect_error(lambda: stage.with_affinity(files, "0" * 64))
        updated = stage.with_affinity(files, digest)
        assert {k for k in files if updated[k] != files[k]} == {"affinity.py"}
        assert updated["affinity.py"] == fixture


def test_gate(ex, k):
    # Exercise the exact Linux/source-guard branch on a Windows CPU.
    root = Path(os.environ["DS41_SOURCE_030"])
    path = root / "vllm/v1/executor/multiproc_executor.py"
    assert sha256(path.read_bytes()).hexdigest() == ex.PIN
    stock = NS(__file__=str(path), MultiprocExecutor=NS(), WorkerProc=NS())
    # Simulate module-global ownership, without importing the NPU module.
    exec(compile("def init(): pass\ndef start(): pass", str(path), "exec"), vars(stock))
    stock.MultiprocExecutor._init_executor = stock.init
    stock.WorkerProc.make_worker_process = stock.start
    cfg = NS(tensor_parallel_size=8, data_parallel_size=2, data_parallel_size_local=1,
             pipeline_parallel_size=1, prefill_context_parallel_size=1, nnodes=1,
             local_world_size=8, enable_expert_parallel=True)
    with patch.object(ex, "stock", stock), patch.object(sys, "platform", "linux"):
        for cls, reason in [(stage.BASE, "verified"), (stage.EXPERIMENT, "verified"),
                            ("ds41_engram_v11.load_worker.LoadWorker", "worker"),
                            ("ds41_engram_v11.experimental.ExperimentalDWorker", "worker"),
                            (stage.EXPERIMENT + "X", "worker")]:
            cfg.worker_cls = cls
            assert ex.gate(cfg) == reason
        cfg.tensor_parallel_size = 4
        assert ex.gate(cfg) == "layout"
    spec = NS(method="dspark", num_speculative_tokens=k)
    prefill = NS(parallel_config=NS(worker_cls=stage.BASE), speculative_config=spec,
                 kv_transfer_config=NS(kv_role="kv_producer"))
    before = dict(os.environ)
    ex._v12_isolate(prefill)
    assert before == dict(os.environ)
    with patch.object(spec, "num_speculative_tokens", 9-k):
        expect_error(lambda: ex._v12_isolate(prefill), RuntimeError)
    with patch.object(prefill.parallel_config, "worker_cls", stage.EXPERIMENT):
        expect_error(lambda: ex._v12_isolate(prefill), RuntimeError)
    with patch.object(prefill.kv_transfer_config, "kv_role", "kv_consumer"):
        expect_error(lambda: ex._v12_isolate(prefill), RuntimeError)
    with patch.dict(os.environ, DS41_V12_GATE="maybe"):
        expect_error(ex._v12_options)
    print("PASS exact P/D memfd gate, foreign worker/layout rejection, P cache isolation")


def check_symbols(mod):
    # Detect name collisions or changes to the JIT bodies/annotations after
    # flattening. A source file on disk is essential for Triton introspection.
    for folder, name in [("gate", "_engram_gate_a3_kernel"), ("swa", "_swa_slots")]:
        tree = ast.parse((stage.PORT / folder / "kernel.py").read_text("utf8"))
        expected = next(n for n in tree.body if getattr(n, "name", None) == name)
        actual = ast.parse(dedent(inspect.getsource(getattr(mod, name)))).body[0]
        assert ast.dump(expected) == ast.dump(actual)
    assert mod._swa_slots.__annotations__["PAGE_SIZE"] is int
    assert mod._engram_gate_a3_kernel.__annotations__["DIM"] is int


def port_tests(mod):
    # The original CPU harness reads the two kernel files from port030.
    # check_symbols above first establishes AST equality to the staged file.
    sys.path.insert(0, str(stage.PORT.parent))
    from port030 import test_builder, test_query
    from port030.gate import test_gate
    from port030.swa import test_swa
    suite = unittest.TestSuite()
    for case in (test_query.QueryTest, test_query.QueryK5Test, test_builder.BuilderTest,
                 test_gate, test_swa):
        loader = unittest.defaultTestLoader
        suite.addTests(loader.loadTestsFromModule(case) if inspect.ismodule(case)
                       else loader.loadTestsFromTestCase(case))
    with patch.object(test_query, "query", mod), patch.object(test_builder, "query", mod), \
         patch.multiple(test_gate, _bind=mod._bind_gate, install=mod._install_gate), \
         patch.multiple(test_swa, _Hook=mod._Hook, _matches=mod._matches,
                        _prepare=mod._prepare, install=mod._install_swa):
        result = unittest.TextTestRunner().run(suite)
        assert result.wasSuccessful() and not result.skipped and result.testsRun >= 18


def lifecycle(mod, base, flags, dp, k):
    import torch
    from fixtures import fixture

    worker = mod.ExperimentalDWorker()
    vars(worker).update(vars(fixture(dp * 8, "kv_consumer")))
    cfg = worker.vllm_config
    cfg.speculative_config.num_speculative_tokens = k
    cfg.speculative_config.enforce_eager = True
    worker.model_config.max_model_len = 1048576
    events = []
    capture = lambda: events.append("main") or 101
    worker.model_runner = NS(vllm_config=cfg, is_kv_consumer=True, is_kv_producer=False,
                             capture_model=capture, use_async_scheduling=True)

    def install(name):
        def start(runner):
            events.append(name)
            buckets = {key: NS(replay=Mock(return_value="submitted")) for key in (False, True)}
            return NS(count=2, prepare=lambda: events.append("prepare") or 22, extra_bytes=22,
                      buckets=buckets, close=lambda: events.append("-" + name))
        return start

    def load(w):
        w._load_echo = ("role=D", "loaded")
        events.append("load")
        return 42

    with ExitStack() as ctx:
        enter = ctx.enter_context
        enter(patch.object(base.LoadWorker, "load_model", load))
        enter(patch.object(base.NPUWorker, "compile_or_warm_up_model", lambda w: w.model_runner.capture_model()))
        enter(patch.object(mod, "_runtime"))
        enter(patch.multiple(mod, _install_gate=install("gate"), _install_swa=install("swa"),
                             QueryGraph=install("query")))
        enter(patch.object(torch, "npu", NS(mem_get_info=lambda: (500, 900)), create=True))
        enter(patch.dict(sys.modules, {"triton": NS(knobs=NS(compilation=NS(listener=None)))}))
        enter(patch.object(base, "_check_layout"))
        warm = enter(patch.object(base, "warmup_engram", return_value={}))
        for name in ("warmup_slot_mapping", "warmup_extra", "warmup"):
            enter(patch.object(base, name, return_value={"status": "ok", "k": k, "query": k, "context": k+1}))
        assert mod.ExperimentalDWorker.__bases__ == (mod.Port030Mixin, base.LoadWorker)
        assert pickle.loads(pickle.dumps(type(worker))) is type(worker)
        for obj, key, bad in [(cfg.speculative_config, "num_speculative_tokens", 9-k),
                              (cfg.speculative_config, "enforce_eager", False),
                              (worker.model_config, "max_model_len", 262144),
                              (worker.kv_transfer_config, "kv_role", "kv_producer")]:
            with patch.object(obj, key, bad):
                expect_error(worker.load_model, RuntimeError)
        with patch.dict(os.environ, DS41_V12_CACHE_ID="stale"):
            expect_error(worker.load_model, RuntimeError)
        assert not events and worker.load_model() == 42
        worker._kv_echo = "kvphys=8192"
        assert worker.compile_or_warm_up_model() == (123 if "query" in flags else 101)
        warm.assert_called_once_with(worker, warm_lookup=True)
        assert worker.model_runner.capture_model is capture
        assert worker._rounds.k == k and worker._rounds.dp == dp
        summary = worker._v4_trace.summary
        assert "kvphys=8192" in summary and f"spark_k={k} spark_q={k} spark_ctx={k+1}" in summary
        assert f"package_k={k}" in summary and "hbm_free=500" in summary
        assert f"query_graphs={2 if 'query' in flags else 0}" in summary
        if "query" in flags:
            for idle, bucket in worker._port030["query"].buckets.items():
                with patch.object(mod._log, "info") as log:
                    assert bucket.replay(None, {}, None) == "submitted"
                    assert log.call_args.args[1:] == (dp, idle, 1, 1, 0)
        worker._v4_trace.close()
        worker.close_port030()
        installed = [n for n in ("gate", "swa", "query") if n in flags]
        assert events == ["load", *installed, "main"] + (["prepare"] if "query" in flags else []) + [
            "-" + n for n in reversed(installed)]


def variants(root, k):
    # assert_close lazily registers DTensor operators. Keep those modules
    # alive across the harness's short-lived patch.dict(sys.modules) blocks.
    import torch.distributed.tensor
    folder = root / f"compact-k{k}"
    sys.path.insert(0, str(folder))
    with patch.dict(sys.modules, {"vllm.v1.executor": NS(multiproc_executor=NS(MultiprocExecutor=object))}):
        ex = importlib.import_module(stage.NAME + ".fast_executor")
    assert Path(ex.__file__).parent == folder / stage.NAME
    base = importlib.import_module(stage.NAME + ".load_worker")
    module = stage.NAME + ".experimental"
    assert module not in sys.modules
    test_gate(ex, k)
    seen = set()
    for bits in itertools.product("01", repeat=3):
        flags = tuple(n for n, bit in zip(("query", "gate", "swa"), bits) if bit == "1")
        knobs = dict(zip(("DS41_V12_QUERY", "DS41_V12_GATE", "DS41_V12_SWA"), bits))
        envs = NS(VLLM_CACHE_ROOT=str(root))
        jit = lambda fn=None, **kw: fn if fn is not None else lambda f: f
        fake = {"vllm": NS(envs=envs), "vllm.triton_utils": NS(tl=NS(constexpr=int), triton=NS(jit=jit))}
        spec = NS(method="dspark", num_speculative_tokens=k)
        cfg = NS(parallel_config=NS(worker_cls=stage.EXPERIMENT), kv_transfer_config=NS(kv_role="kv_consumer"),
                 speculative_config=spec)
        with patch.dict(os.environ, knobs), patch.dict(sys.modules, fake):
            with patch.object(spec, "num_speculative_tokens", 9-k):
                expect_error(lambda: ex._v12_isolate(cfg), RuntimeError)
            ex._v12_isolate(cfg)
            envs.VLLM_CACHE_ROOT = os.environ["VLLM_CACHE_ROOT"]
            seen.add(envs.VLLM_CACHE_ROOT)
            mod = importlib.import_module(module)
            assert Path(mod.__file__).parent == folder / stage.NAME
            assert f"ds41-v12-k{k}-" in envs.VLLM_CACHE_ROOT and mod._PACKAGE_K == ex._PACKAGE_K == k
            assert mod._FEATURES == flags
            assert hasattr(mod, "_engram_gate_a3_kernel") == ("gate" in flags)
            assert hasattr(mod, "_swa_slots") == ("swa" in flags)
            for dp in (0, 1):
                lifecycle(mod, base, flags, dp, k)
            if len(flags) == 3:
                check_symbols(mod)
                port_tests(mod)
    assert len(seen) == 8
    print("PASS all 8 D switch combinations on both DP fixtures, load/warm/capture, KV, replay and cleanup")


def check_staged(files, k, replay=False):
    """Exercise the exact bytes to be published, in a fresh interpreter."""
    if not __debug__ or not sys.dont_write_bytecode:
        raise RuntimeError("run with -B and assertions enabled")
    root = stage.HERE / (".offline-" + uuid4().hex)
    target = root / f"compact-k{k}" / stage.NAME
    target.mkdir(parents=True)
    try:
        for name, raw in files.items():
            (target / name).write_bytes(raw)
        with patch.multiple(check_compact, HERE=root, NAME=stage.NAME, compact=lambda originals, k: files):
            check_compact.check(k, replay=replay)
        variants(root, k)
    finally:
        for name in files:
            (target / name).unlink(missing_ok=True)
        target.rmdir()
        target.parent.rmdir()
        root.rmdir()
    print(f"PASS K{k} seven staged files")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--k", type=int, choices=(4, 5), default=5)
    parser.add_argument("--weights", action="store_true")
    args = parser.parse_args()
    k = args.k
    files = stage.release(k)
    check_affinity_source(files)
    check_config.check(files, k)
    other = stage.release(9-k)
    for name in ("experimental.py", "fast_executor.py", f"prefill-k{k}.yaml", f"decode-k{k}.yaml"):
        mixed = {**files, name: other[name.replace(f"-k{k}.", f"-k{9-k}.")]}
        expect_error(lambda: check_config.check(mixed, k))
    check_staged(files, k, args.weights)
    print("PASS mixed-width negatives, Affinity v1.1 pinned")


if __name__ == "__main__":
    if not __debug__ or not sys.dont_write_bytecode:
        raise RuntimeError("run with -B and assertions enabled")
    main()
