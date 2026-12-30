"""v11 phase measurements repeated near API readiness."""
import multiprocessing
from time import monotonic_ns, time_ns
import logging
import os

from .round_stats import RoundMixin
from .kv_info import KVInfoMixin
from .draft_audit import audit_scope
from .diagnostic_worker import C2WarmupWorker
from .engram_worker import _version
from .engram_pipeline import Pipeline, pipeline_scope

logger = logging.getLogger("vllm.engram_warmup")


class LoadWorker(KVInfoMixin, RoundMixin, C2WarmupWorker):
    def init_device(self):
        self._device_start = monotonic_ns()
        return super().init_device()

    def _init_worker_distributed_environment(self):
        self._dist_start = monotonic_ns()
        result = super()._init_worker_distributed_environment()
        self._dist_end = monotonic_ns()
        return result

    def _boot(self):
        end = monotonic_ns()
        proc = multiprocessing.current_process()
        if not getattr(proc, "executor_ns", 0):
            return "transport=stock"
        values = [proc.executor_ns, proc.spawn_ns, proc.restore_ns, proc.restored_ns,
                  self._device_start, getattr(self, "_dist_start", None),
                  getattr(self, "_dist_end", None), end]
        if None in values or values != sorted(values):
            return "transport=unmeasured"
        names = ("dispatch", "bootstrap", "restore", "worker", "device", "dist", "runner")
        phases = " ".join(f"{name}_ms={(b-a)//10**6}"
                          for name, a, b in zip(names, values, values[1:]))
        parent, engine = proc.early_ms
        handshake = getattr(proc, "handshake_ms", ())
        return (f"transport={proc.transport} payload_bytes={proc.payload_bytes} "
                f"parent_to_engine_ms={parent} engine_to_exec_ms={engine} "
                f"hs_count={len(handshake)} hs_ms={sum(handshake) if handshake else -1} "
                f"import_to_exec_ms={getattr(proc, 'import_to_exec_ms', -1)} "
                f"preload_ms={(end-proc.executor_ns)//10**6} load_epoch_ms={time_ns()//10**6} "
                + phases)

    def load_model(self):
        boot = self._boot()
        self._load_echo = None
        request = os.environ.get("DS41_LOAD_MODE", "auto").strip().lower()
        if request not in ("auto", "native"):
            return super().load_model()
        from vllm.model_executor.model_loader import default_loader, weight_utils

        enabled = os.environ.get("DS41_ENGRAM_MODE", "overlap").strip().lower() == "overlap"
        run = Pipeline(self, request, enabled)
        logger.info("%s boot %s", run.label, boot)
        with pipeline_scope(run, default_loader, weight_utils), audit_scope(run, default_loader) as stats:
            result = super().load_model()
        summary = run.summary() + f" safetensors={_version('safetensors')}"
        summary += " " + " ".join(f"{k}={v}" for k, v in stats.items())
        self._load_echo = (run.label, summary + " " + boot)
        logger.info("%s load_done %s", run.label, summary)
        return result

    def compile_or_warm_up_model(self):
        result = super().compile_or_warm_up_model()
        kv = " " + getattr(self, "_kv_echo", "kv=unknown")
        self._extra_echo = getattr(self, "_extra_echo", "") + kv
        trace = getattr(self, "_v4_trace", None)
        if trace is not None:
            trace.summary += kv
        if self._load_echo:
            logger.info("%s load_echo %s %s", *self._load_echo, getattr(self, "_extra_echo", ""))
        return result
