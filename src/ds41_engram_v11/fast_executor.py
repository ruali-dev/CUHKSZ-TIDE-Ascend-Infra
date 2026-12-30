"""Narrow vLLM 0.30.0 MP adapter for the 1214 four-pod setup."""
import hashlib
import logging
import multiprocessing as mp
import os
from pathlib import Path
import sys
import time
from time import monotonic_ns, time_ns
from types import FunctionType

from vllm.v1.executor import multiproc_executor as stock

from .spawn_payload import PayloadProcess

logger = logging.getLogger("vllm.engram_warmup")
# In a spawned EngineCore the executor is resolved during unpickling.
# This interval includes the handshake and DP setup, not just the API wait.
_IMPORTED = (os.getpid(), monotonic_ns())
PIN = "3ed0149a8a8e1550c4f062af40e645d1b734e70f99981bc5bf15f0360507648a"


class Handshakes:
    """Optional local events for the stock HELLO -> INIT call in this spawned engine."""
    pin = "268bf40534a853812867ae8e80040f190983cb364b41182b55969aace20c93f5"
    tool = 3

    def __init__(self):
        self.active = False
        self.begin = None
        self.durations = []

    def arm(self):
        if (sys.version_info[:2] != (3, 12) or not getattr(mp.current_process(), "_inheriting", False)
                or mp.current_process().name not in ("EngineCore_DP0", "EngineCore_DP1")
                or os.getenv("DS41_HANDSHAKE_TIMING", "1") != "1"):
            return
        try:
            core = sys.modules["vllm.v1.engine.core"]
            if hashlib.sha256(Path(core.__file__).read_bytes()).hexdigest() != self.pin:
                return
            code = core.EngineCoreProc.startup_handshake.__code__
            if code.co_filename != core.__file__ or code.co_firstlineno != 1244:
                return
            self.watch(code)
        except Exception:
            self.close()

    def watch(self, code):
        monitor = sys.monitoring
        if monitor.get_tool(self.tool) is not None:
            return
        monitor.use_tool_id(self.tool, "ds41-startup")
        self.active = True
        self.code = code
        monitor.register_callback(self.tool, monitor.events.PY_START, self.enter)
        monitor.register_callback(self.tool, monitor.events.PY_RETURN, self.leave)
        monitor.set_local_events(self.tool, code, monitor.events.PY_START | monitor.events.PY_RETURN)

    def enter(self, code, offset):
        self.begin = monotonic_ns()

    def leave(self, code, offset, result):
        if self.begin is not None:
            self.durations.append((monotonic_ns() - self.begin) // 10**6)
            self.begin = None

    def close(self):
        if not self.active:
            return
        self.active = False
        try:
            monitor = sys.monitoring
            if monitor.get_tool(self.tool) == "ds41-startup":
                monitor.set_local_events(self.tool, self.code, 0)
                monitor.register_callback(self.tool, monitor.events.PY_START, None)
                monitor.register_callback(self.tool, monitor.events.PY_RETURN, None)
                monitor.free_tool_id(self.tool)
        except Exception:
            pass


_handshakes = Handshakes()
_handshakes.arm()


def gate(p):
    if sys.platform != "linux" or sys.implementation.name != "cpython" or sys.version_info[:2] != (3, 12):
        return "runtime"
    if (p.tensor_parallel_size, p.data_parallel_size, p.data_parallel_size_local,
            p.pipeline_parallel_size, p.prefill_context_parallel_size, p.nnodes,
            p.local_world_size) != (8, 2, 1, 1, 1, 1, 8) or not p.enable_expert_parallel:
        return "layout"
    if p.worker_cls != "ds41_engram_v11.load_worker.LoadWorker":
        return "worker"
    try:
        if hashlib.sha256(Path(stock.__file__).read_bytes()).hexdigest() != PIN:
            return "source"
    except (OSError, TypeError):
        return "source"
    for fn in (stock.MultiprocExecutor._init_executor, stock.WorkerProc.make_worker_process):
        if (not isinstance(fn, FunctionType) or fn.__globals__ is not vars(stock)
                or fn.__closure__ or fn.__code__.co_filename != stock.__file__):
            return "patched"
    return "verified"


def scoped(fn, **bindings):
    # Private globals for exactly one executor. No interpreter-wide monkeypatch,
    # no replacement of multiprocessing, no changes to WorkerProc.worker_main.
    result = FunctionType(fn.__code__, {**fn.__globals__, **bindings}, fn.__name__, fn.__defaults__)
    result.__kwdefaults__ = fn.__kwdefaults__
    return result


def early_phases(begin):
    """Estimate process births without ever reading argv or environment."""
    try:
        ticks = os.sysconf("SC_CLK_TCK")
        parent = mp.parent_process()
        if not parent or parent.pid != os.getppid():
            return -1, -1

        def birth(pid):
            # Field 22 after the final ')' of comm, which can contain spaces.
            stat = Path(f"/proc/{pid}/stat").read_bytes().rsplit(b")", 1)[1]
            return int(stat.split()[19]) * 10**9 // ticks

        cli, engine = birth(parent.pid), birth("self")
        start = time.clock_gettime_ns(time.CLOCK_BOOTTIME) - (monotonic_ns() - begin)
        if 0 < cli <= engine <= start:
            return (engine - cli) // 10**6, (start - engine) // 10**6
    except (OSError, AttributeError, IndexError, ValueError, ZeroDivisionError):
        pass
    return -1, -1


def launch(executor, begin, mode):
    early = early_phases(begin)

    class LocalContext:
        def __init__(self, base):
            self.Pipe = base.Pipe

        @staticmethod
        def Process(**kwargs):
            proc = PayloadProcess(**kwargs)
            proc.executor_ns = begin
            proc.early_ms = early
            proc.import_to_exec_ms = ((begin - _IMPORTED[1]) // 10**6
                                      if _IMPORTED[0] == os.getpid() else -1)
            proc.handshake_ms = tuple(_handshakes.durations)
            proc.use_memfd = mode == "memfd"
            return proc

    def worker_context():
        base = stock.get_mp_context()
        if base.get_start_method() != "spawn" or base.Process is not mp.context.SpawnProcess:
            return base
        return LocalContext(base)

    make = scoped(stock.WorkerProc.make_worker_process, get_mp_context=worker_context)

    class Workers(stock.WorkerProc):
        @staticmethod
        def make_worker_process(**kwargs):
            before = monotonic_ns()
            handle = make(**kwargs)
            now = monotonic_ns()
            proc = handle.proc
            logger.info("[ds41-v11] spawn rank=%d transport=%s payload_bytes=%d start_ms=%d elapsed_ms=%d",
                        kwargs["local_rank"], getattr(proc, "transport", "stock"),
                        getattr(proc, "payload_bytes", 0), (now - before) // 10**6, (now - begin) // 10**6)
            return handle

    init = scoped(stock.MultiprocExecutor._init_executor, WorkerProc=Workers)
    return init(executor)


class FastExecutor(stock.MultiprocExecutor):
    def _init_executor(self):
        begin = monotonic_ns()
        _handshakes.close()
        mode = os.environ.get("DS41_SPAWN_MODE", "memfd").strip().lower()
        reason = gate(self.parallel_config) if mode in ("memfd", "native") else "disabled"
        logger.info("[ds41-v11] executor_begin gate=%s epoch_ms=%d", reason, time_ns() // 10**6)
        if reason != "verified":
            return super()._init_executor()
        # Do not retry after even one process may have been launched.
        return launch(self, begin, mode)
