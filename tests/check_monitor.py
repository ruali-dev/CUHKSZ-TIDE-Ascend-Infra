"""Offline lifecycle check against each built ZIP, with KV sampling off."""
from hashlib import sha256
import importlib.util
import logging
import os
from pathlib import Path
import subprocess
import sys
import threading
from types import ModuleType, SimpleNamespace as NS
from unittest.mock import patch
from uuid import uuid4
from zipfile import ZipFile

from fastapi import FastAPI
from starlette.testclient import TestClient


HERE = Path(__file__).resolve().parent
WRITER = """
from prometheus_client import Counter
for name, value in [('queries', 30), ('hits', 20)]:
    counter = Counter('vllm:prefix_cache_' + name, name, ['model_name', 'engine'])
    for engine in (0, 1):
        counter.labels('test', str(engine)).inc(value * (engine + 1))
"""


def check(k):
    path = HERE.parent / f"dist/v12-k{k}.zip"
    member = "ds41_engram_v12/affinity.py"
    with ZipFile(path) as z:
        raw = z.read(member)
    assert sha256(raw).hexdigest() == "855b3e8baef4ca1c3aeff31b26cc592690556db96fd87988019af9f44c34ea47"
    mod = ModuleType("affinity")
    exec(compile(raw, member, "exec"), vars(mod))
    src = Path(os.environ["DS41_SOURCE_030"]) / "vllm/v1/metrics/prometheus.py"
    assert sha256(src.read_bytes()).hexdigest() == "a835583311820f2e374a9e42ae229de1195081b288abc40ccc08eb368d6dc228"
    name = "vllm.v1.metrics.prometheus"
    spec = importlib.util.spec_from_file_location(name, src)
    prom = importlib.util.module_from_spec(spec)
    modules = {key: ModuleType(key) for key in ("vllm", "vllm.v1", "vllm.v1.metrics", "vllm.logger")}
    modules["vllm.logger"].init_logger = logging.getLogger
    modules[name] = prom
    lines, both = [], threading.Event()

    class Log(logging.Handler):
        def emit(self, record):
            lines.append(record.getMessage())
            if sum("baseline=1" in line for line in lines) == 2:
                both.set()

    def api(index, role):
        app = FastAPI()
        app.state.engine_client = NS(engine_core=NS(client_index=index))
        app.state.vllm_config = NS(kv_transfer_config=NS(kv_role=role),
                                  parallel_config=NS(data_parallel_size=2),
                                  observability_config=NS(kv_cache_metrics=False))
        app.add_middleware(mod.PrefillAffinityMiddleware)
        return TestClient(app)

    directory = HERE / (".prefix-" + uuid4().hex)
    directory.mkdir()
    handler = Log()
    log = mod._PREFIX_LOG
    log.setLevel(logging.INFO)
    log.addHandler(handler)
    try:
        with patch.dict(sys.modules, modules), patch.dict(os.environ, PROMETHEUS_MULTIPROC_DIR=str(directory)):
            os.environ.pop("DS41_PREFIX_MONITOR", None)
            spec.loader.exec_module(prom)
            subprocess.run([sys.executable, "-B", "-c", WRITER], check=True, timeout=20)
            with api(1, "kv_producer"), api(0, "kv_consumer"):
                assert not lines, lines
                with api(0, "kv_producer"):
                    assert both.wait(5), lines
                    threads = [t for t in threading.enumerate() if t.name == "ds41-prefix-monitor"]
                    assert len(threads) == 1
                threads[0].join(2)
                assert not threads[0].is_alive()
        assert len(lines) == 3 and sum("api=0 interval_s=5 residency=0" in l for l in lines) == 1, lines
        for i in (0, 1):
            assert any(f"engine={i} queries={30*(i+1)} hits={20*(i+1)}" in l and "baseline=1" in l
                       for l in lines), lines
        print(f"K{k} PASS", *lines, sep="\n")
    finally:
        log.removeHandler(handler)
        for p in directory.iterdir():
            p.unlink()
        directory.rmdir()


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("assertions required")
    for width in (5, 4):
        check(width)
