"""Ascend V1/A2: v3 diagnostics and isolated C2 warmup for Prefill."""

import ast
import hashlib
import inspect

import logging
import os
import re
from time import perf_counter_ns, time_ns

from .engram_worker import EngramWarmupWorker, _CompileTrace, _setting, _version
from . import dspark_probe

logger = logging.getLogger("vllm.engram_warmup")
_SLOT = "_compute_slot_mapping_fused_groups_kernel"
_REQUEST = re.compile(r"chatcmpl-([0-9a-fA-F]{8})-")


class _Trace:
    """One per worker process. Observe compiler events, not hot launches."""

    def __init__(self, label):
        self.label = label
        self.phase = "slot"
        self.step = "-"
        self.compilation = self.previous = None
        self.hooks = []
        self.pending = {}
        self.extra = []
        self.spark = []
        self.c2 = []
        self.slot = None
        self.slot_count = 0
        self.slot_gap = None
        self.slot_load = None
        self.events = 0
        self.summary = ""

    def install(self, knobs):
        comp = getattr(knobs, "compilation", None)
        if not hasattr(comp, "listener"):
            logger.warning("%s compilation listener unavailable", self.label)
            return False
        previous = comp.listener
        # v2 has already printed its startup totals. Replace only our own
        # v2 filter and keep the original third-party listener underneath.
        if type(previous) is _CompileTrace:
            previous = previous.previous
        self.previous = previous
        self.compilation = comp
        comp.listener = self
        runtime = getattr(knobs, "runtime", None)
        for key, cb in (("kernel_load_start_hook", self.load_start),
                        ("kernel_load_end_hook", self.load_end)):
            chain = getattr(runtime, key, None)
            if not (hasattr(chain, "add") and hasattr(chain, "remove")):
                break
            chain.add(cb)
            self.hooks.append((chain, cb))
        if len(self.hooks) != 2:
            self._remove_hooks()
        return True

    def _remove_hooks(self):
        for chain, cb in self.hooks:
            chain.remove(cb)
        self.hooks.clear()
        self.pending.clear()

    def close(self):
        self._remove_hooks()
        if self.compilation is not None and self.compilation.listener is self:
            self.compilation.listener = self.previous

    def __call__(self, **event):
        if self.previous is not None:
            self.previous(**event)
        name = getattr(event.get("src"), "name", "?")
        key = (event.get("metadata") or {}).get("hash", "?")
        hit = event.get("cache_hit")
        us = getattr(event.get("times"), "total", None)
        self.events += 1
        if self.phase == "c2" and name in _KERNELS:
            self.c2.append((name, key, hit))
        if self.phase == "v10_extra" and name in (_SLOT, "_prepare_indexer_indices_kernel"):
            self.extra.append(("slot" if name == _SLOT else "idx", str(key)[:8], hit))
        if self.phase == "v10_dspark":
            kind = {dspark_probe.EXPAND: "expand", dspark_probe.SWA: "swa",
                    "_prepare_indexer_indices_kernel": "idx"}.get(name)
            if kind:
                self.spark.append(f"{kind}:{str(key)[:8]}:{hit}")
        if self.phase == "slot" and name == _SLOT:
            self.slot_count += 1
            self.slot = (key, hit, us)
        logger.info("%s phase=%s step=%s kernel=%s key=%s disk_hit=%s compiler_us=%s end_ms=%d",
                    self.label, self.phase, self.step, name, key, hit, us, time_ns() // 10**6)
        if self.hooks and key and key != "?":
            # Limit retention for compile-only paths that never initialize handles.
            if len(self.pending) >= 128:
                self.pending.pop(next(iter(self.pending)))
            self.pending[key] = (perf_counter_ns(), None, name, self.phase, self.step)

    def load_start(self, module, function, name, metadata_group, hash):
        item = self.pending.get(hash)
        if item:
            self.pending[hash] = (item[0], perf_counter_ns(), *item[2:])

    def load_end(self, module, function, name, metadata_group, hash):
        item = self.pending.pop(hash, None)
        if not item or item[1] is None:
            return
        done, start, kernel, phase, step = item
        gap = (start - done) // 1000
        load = (perf_counter_ns() - start) // 1000
        if phase == "slot" and kernel == _SLOT:
            self.slot_gap, self.slot_load = gap, load
        # post2 constructs the host launcher BEFORE load_start. The gap also
        # contains other work and can include deferred use, never label it JIT.
        logger.info("%s phase=%s step=%s kernel=%s key=%s post_compile_gap_us=%d load_us=%d",
                    self.label, phase, step, kernel, hash, gap, load)


def _request_tag(output):
    # Only a validated short correlation prefix, never arbitrary request data.
    scheduled = getattr(output, "num_scheduled_tokens", None)
    if isinstance(scheduled, dict) and len(scheduled) == 1:
        req = next(iter(scheduled))
        match = _REQUEST.match(req) if isinstance(req, str) else None
        if match:
            return match.group(1)
    return "-"


_KERNELS = ("_pool_kernel", "_cache_update_kernel")
# CPython 3.12 ast.dump hashes from vllm-ascend v0.30.0. Only these reviewed
# bodies may use a two-page allocation with a larger logical block count.
_PIN = {
    "_pooled_blocked": "1156426b8829ebe394d97f16d749a7ea6c02c594f9fa1072ed44f9f0db3f0812",
    "_pool_kernel": "8a6210ebf1a76044e214aff1c4b4039f9d15c1b6e2d1ea979398e71ad86b60d2",
    "_cache_update_kernel": "a2818cf8d6f1858cacde10d267c94f89cd039440140dd6b01c7611f75193f381",
    "compressor_from_projected": "54aaaa79b00e4852653279e46082e116eec54b0f907f00a519fe59c5fcf60af9",
}


def _reviewed_source(source):
    relevant = [node for node in ast.parse(source).body
                if isinstance(node, ast.FunctionDef) and node.name in _PIN]
    return len(relevant) == len(_PIN) and {
        node.name: hashlib.sha256(ast.dump(node).encode()).hexdigest()
        for node in relevant
    } == _PIN


def _c2_layout(worker, compressor_type):
    """Collect shape constants. Never return a tensor or a pointer."""
    import torch

    runner = worker.model_runner
    device = torch.device(worker.device)
    if device.type != "npu" or runner.max_num_tokens < 34:
        raise ValueError("C2 requires NPU and capacity for 34 tokens")
    layouts = set()
    for module in runner.model.modules():
        if not isinstance(module, compressor_type) or module.ratio != 2:
            continue
        # Same view as DeepseekV41Compressor.pool_projected. No data reads.
        ring = module.state_cache.kv_cache[0].squeeze(-2)
        width, cores = module.width, module._ring_num_cores
        output = module._ring_pooled
        if (width != 512 or ring.ndim != 3 or tuple(ring.shape[1:]) != (32, 1024)
                or ring.dtype != torch.float32 or not ring.is_contiguous()
                or ring.device.type != device.type or output.device != ring.device
                or (device.index is not None and device != ring.device)
                or output.ndim != 2 or output.shape[0] < 34 or output.shape[1] != width
                or output.dtype != torch.bfloat16 or not output.is_contiguous()
                or not 2 <= ring.shape[0] < 2**31 or not 1 <= cores <= 65535):
            raise ValueError("incompatible C2 layout")
        layouts.add((int(width), int(ring.shape[0]), int(cores)))
    if len(layouts) != 1:
        raise ValueError("expected a single shared C2 layout")
    return layouts.pop()


def _warm_c2(worker):
    # A different image/layout should keep v3 behavior. Once actual device
    # work starts, surface failures instead of serving with a bad context.
    try:
        from vllm_ascend.models.deepseek_v41.compressor import DeepseekV41Compressor
        from vllm_ascend.ops.triton.compressor import compressor_triton as ops

        if not _reviewed_source(inspect.getsource(ops)):
            return {"status": "skipped", "reason": "unrecognized C2 kernel source"}
        width, blocks, cores = _c2_layout(worker, DeepseekV41Compressor)
        pool, update = ops._pool_kernel, ops._cache_update_kernel
    except (ImportError, OSError, AttributeError, IndexError, TypeError, ValueError, SyntaxError) as exc:
        return {"status": "skipped", "reason": str(exc)[:160]}

    from .c2_probe import run_c2_probe
    return run_c2_probe(device=worker.device, width=width, num_blocks=blocks,
                        num_cores=cores, synchronize=worker.synchronize_device,
                        pool_kernel=pool, update_kernel=update)


class C2WarmupWorker(EngramWarmupWorker):
    def compile_or_warm_up_model(self):
        previous = getattr(self, "_v4_trace", None)
        if previous is not None:
            previous.close()
        self._v4_trace = None
        self._v4_steps = 0
        probe = _setting("ENGRAM_SLOT_WARMUP", "1", ("0", "1")) == "1"
        probe = probe and os.getenv("ENGRAM_WARMUP", "full").strip().lower() != "off"
        observe = _setting("ENGRAM_JIT_TRACE", "1", ("0", "1")) == "1"
        c2 = _setting("ENGRAM_C2_WARMUP", "1", ("0", "1")) == "1"
        c2 = c2 and os.getenv("ENGRAM_WARMUP", "full").strip().lower() != "off"
        role = getattr(self.kv_transfer_config, "kv_role", "local")
        result = super().compile_or_warm_up_model()
        label = (f"[ds41-v11] role={getattr(self.kv_transfer_config, 'kv_role', 'local')}"
                 f" dp={self.parallel_config.data_parallel_rank} rank={self.local_rank} pid={os.getpid()}")
        trace = _Trace(label)
        try:
            from triton import knobs
        except ImportError:
            knobs = None
        active = observe and trace.install(knobs)
        environment = ""
        if self.local_rank == 0:
            cache = getattr(knobs, "cache", None)
            environment = (f" triton_ascend={_version('triton-ascend')}"
                           f" cache_dir={getattr(cache, 'dir', None)!r}"
                           f" custom_manager={bool(os.getenv('TRITON_CACHE_MANAGER'))}"
                           f" always_compile={getattr(getattr(knobs, 'compilation', None), 'always_compile', None)}")
        try:
            report = {"status": "off"}
            if probe:
                from .slot_probe import warmup_slot_mapping
                logger.info("%s slot_begin", label)
                report = warmup_slot_mapping(self)
            c2_report = {"status": "off"}
            if c2 and role == "kv_producer":
                trace.phase = "c2"
                logger.info("%s c2_begin", label)
                c2_report = _warm_c2(self)
                if c2_report["status"] != "ok":
                    logger.warning("%s c2_skipped %s", label, c2_report)
            elif c2:
                c2_report = {"status": "not_prefill"}
            from .slot_probe import warmup_extra
            trace.phase = "v10_extra"
            extra_report = warmup_extra(self)
            trace.phase = "v10_dspark"
            spark = dspark_probe.warmup(self)
            spark_keys = ",".join(trace.spark) or "-"
            keys = ",".join(f"{kind}:{key}:{hit}" for kind, key, hit in trace.extra) or "-"
            self._extra_echo = (f"warmup={extra_report['status']} warm_keys={keys} "
                                f"c2={c2_report['status']} slot={report['status']} "
                                f"warm_trace={int(active)} "
                                f"warm_slot_ms={extra_report.get('slot_ms', -1)} "
                                f"warm_idx_ms={extra_report.get('indexer_ms', -1)} "
                                f"spark_warm={spark['status']} spark_keys={spark_keys} "
                                f"expand_ms={spark.get('expand_ms', -1)} swa_ms={spark.get('swa_ms', -1)} "
                                f"idx255_ms={spark.get('idx255_ms', -1)} idx41_ms={spark.get('idx41_ms', -1)}")
            self._extra_echo += (f" spark_k={spark.get('k', '-')} spark_q={spark.get('query', '-')}"
                                 f" spark_ctx={spark.get('context', '-')}")
            logger.info("%s extra_done %s probe=%s spark=%s", label, self._extra_echo, extra_report, spark)
        except Exception:
            trace.close()
            logger.exception("%s %s probe failed", label, trace.phase)
            raise
        trace.phase = "runtime"
        self._v4_trace = trace if active else None
        key, hit, us = trace.slot or ("-", None, None)
        trace.summary = (f"slot_events={trace.slot_count} slot_key={key} slot_hit={hit} "
                         f"slot_us={us} gap_us={trace.slot_gap} load_us={trace.slot_load}"
                         f" probe={report} c2_status={c2_report['status']} c2_events={len(trace.c2)}"
                         f" c2={c2_report} c2_keys={trace.c2}{environment} {self._extra_echo}")
        logger.info("%s probe_done trace_active=%s load_hooks=%s %s",
                    label, active, bool(trace.hooks), trace.summary)
        return result

    def execute_model(self, scheduler_output):
        trace = getattr(self, "_v4_trace", None)
        if trace is None or not getattr(scheduler_output, "total_num_scheduled_tokens", 0):
            return super().execute_model(scheduler_output)
        self._v4_steps += 1
        step = self._v4_steps
        trace.step = step
        before = trace.events
        if step == 1:
            # Echo the timing and installed versions after startup log truncation.
            logger.info("%s first_dispatch req=%s %s", trace.label,
                        _request_tag(scheduler_output), trace.summary)
        start = perf_counter_ns()
        try:
            return super().execute_model(scheduler_output)
        finally:
            elapsed = (perf_counter_ns() - start) // 1000
            trace.step = "-"
            if step == 1 or before != trace.events or elapsed >= 500000:
                logger.info("%s phase=runtime step=%d req=%s tokens=%d cpu_call_us=%d "
                            "events=%d listener_ok=%s end_ms=%d", trace.label, step,
                            _request_tag(scheduler_output), scheduler_output.total_num_scheduled_tokens,
                            elapsed, trace.events - before, trace.compilation.listener is trace,
                            time_ns() // 10**6)
