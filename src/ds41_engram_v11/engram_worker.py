"""Opt-in vLLM Ascend 0.30.0 worker for DeepSeek V4.1 Flash on A2."""

import logging
import os
import sys
from importlib.metadata import PackageNotFoundError, version
from time import perf_counter

import torch
from vllm_ascend.worker.worker import NPUWorker

logger = logging.getLogger("vllm.engram_warmup")
_TARGETS = frozenset({
    "_engram_req_index_kernel",
    "_write_hash_cache_kernel",
    "_hash_ids_kernel",
    "_engram_host_uva_gather_dequant_kernel",
    "_prepare_indexer_indices_kernel",
})


def _setting(name, default, choices):
    value = os.environ.get(name, default).strip().lower()
    if value not in choices:
        raise ValueError(f"{name} must be one of {choices}")
    return value


def _version(package):
    try:
        return version(package)
    except PackageNotFoundError:
        return "unknown"


def _check_layout(worker):
    if worker.use_v2_model_runner:
        raise RuntimeError("This warmup requires the v0.30.0 Ascend V1 runner")
    p = worker.parallel_config
    topology = (p.tensor_parallel_size, p.data_parallel_size_local, p.pipeline_parallel_size,
                p.prefill_context_parallel_size, p.decode_context_parallel_size)
    if topology != (8, 1, 1, 1, 1):
        raise RuntimeError(f"Expected TP8, local DP1, PP1, PCP1, DCP1; got {topology}")
    cfg = worker.model_config.hf_text_config
    if (getattr(cfg, "model_type", None) not in ("deepseek_v41", "deepseek_v41_text")
            or tuple(cfg.engram_layer_ids) != (1, 14)
            or cfg.engram_max_ngram_size != 4 or cfg.engram_n_heads != 8):
        raise RuntimeError("Expected the DeepSeek V4.1 Flash 1214 Engram layout")


class _CompileTrace:
    """Observe the compiler's disk-cache decision, not just the Python JIT hook."""

    def __init__(self, label):
        self.label = label
        self.phase = "extra"
        self.previous = None
        self.hits = self.misses = 0

    def install(self):
        try:
            from triton import knobs
            self.previous = knobs.compilation.listener
            # The executor can invoke warmup again after KV reinitialization.
            if isinstance(self.previous, _CompileTrace):
                self.previous = self.previous.previous
            knobs.compilation.listener = self
        except (ImportError, AttributeError):
            logger.warning("%s Triton compilation.listener unavailable", self.label)
            return False
        return True

    def __call__(self, **event):
        if self.previous is not None:
            self.previous(**event)
        name = getattr(event.get("src"), "name", None)
        if name not in _TARGETS:
            return
        hit = event.get("cache_hit")
        self.hits += int(hit is True)
        self.misses += int(hit is False)
        key = (event.get("metadata") or {}).get("hash", "?")
        logger.info(
            "%s phase=%s kernel=%s key=%s disk_hit=%s compiler_us=%s",
            self.label, self.phase, name, key, hit, getattr(event.get("times"), "total", "?"),
        )


def _warm_indexer(worker):
    """Complement the stock WRITE_LENGTHS=False calls, using its tile selection."""
    from vllm_ascend.model_executor.warmup.indexer_triton_warmup import (
        collect_indexer_warmup_token_counts,
    )
    from vllm_ascend.ops.triton.prepare_indexer_indices import (
        _FUSED_LENGTHS_MAX_ELEMENTS,
        prepare_indexer_indices,
    )
    from vllm_ascend.ops.triton.triton_utils import get_vectorcore_num

    cfg = worker.model_config.hf_text_config
    ratios = sorted(set(cfg.compress_ratios[:cfg.num_hidden_layers]) - {0})
    if cfg.index_topk != 512 or ratios != [1, 2]:
        raise RuntimeError("Expected the 1214 indexer layout (topk=512, ratios 1 and 2)")
    limit = min(worker.scheduler_config.max_num_batched_tokens,
                _FUSED_LENGTHS_MAX_ELEMENTS // cfg.index_topk)
    rows = collect_indexer_warmup_token_counts(cfg.index_topk, get_vectorcore_num(), limit)
    for n in rows:
        selected = torch.zeros((n, cfg.index_topk), dtype=torch.int32, device=worker.device)
        positions = torch.zeros(n, dtype=torch.int64, device=worker.device)
        lengths = torch.empty((n, 1), dtype=torch.int32, device=worker.device)
        for ratio in ratios:
            prepare_indexer_indices(selected, positions, ratio, lengths_output=lengths)
    torch.npu.synchronize()
    return len(rows) * len(ratios)


class EngramWarmupWorker(NPUWorker):
    """Called by the executor after initialize_from_config, before ACL capture."""

    def _log_import_paths(self, stage):
        # One rank per compute pod in the pinned TP8 / local DP1 topology.
        if self.local_rank == 0 and os.getenv("ENGRAM_LOG_PATHS") == "1":
            logger.info(
                "[engram-path] stage=%s dp=%s pid=%s module=%r python=%r PYTHONPATH=%r sys.path=%r",
                stage, self.parallel_config.data_parallel_rank, os.getpid(),
                __file__, sys.executable, os.getenv("PYTHONPATH"), sys.path,
            )

    def init_device(self):
        self._log_import_paths("before_device")
        return super().init_device()

    def compile_or_warm_up_model(self):
        mode = _setting("ENGRAM_WARMUP", "full", ("off", "hash", "full"))
        indexer = _setting("ENGRAM_WARMUP_INDEXER", "0", ("0", "1")) == "1"
        observe = _setting("ENGRAM_JIT_TRACE", "1", ("0", "1")) == "1"
        role = getattr(self.kv_transfer_config, "kv_role", "local")
        label = (f"[engram-warmup] role={role} dp={self.parallel_config.data_parallel_rank}"
                 f" local_rank={self.local_rank} pid={os.getpid()}")
        trace = _CompileTrace(label)
        tracing = observe and trace.install()
        logger.info(
            "%s start mode=%s indexer=%s vllm=%s ascend=%s triton-ascend=%s module=%s",
            label, mode, indexer, _version("vllm"), _version("vllm-ascend"), _version("triton-ascend"),
            __file__,
        )
        try:
            if mode != "off" or indexer:
                _check_layout(self)
                with torch.inference_mode():
                    if mode != "off":
                        if __package__:
                            from .engram_kernels import warmup_engram
                        else:
                            from engram_kernels import warmup_engram

                        start = perf_counter()
                        result = warmup_engram(self, warm_lookup=mode == "full")
                        logger.info("%s engram=%s elapsed_s=%.3f", label, result, perf_counter() - start)
                    if indexer:
                        start = perf_counter()
                        cases = _warm_indexer(self)
                        logger.info("%s indexer_cases=%d elapsed_s=%.3f", label, cases, perf_counter() - start)
            trace.phase = "stock"
            result = super().compile_or_warm_up_model()
        except Exception:
            logger.exception("%s failed phase=%s", label, trace.phase)
            raise
        trace.phase = "runtime"
        self._log_import_paths("after_warmup")
        logger.info("%s complete target_disk_hits=%d target_compiles=%d trace_active=%s",
                    label, trace.hits, trace.misses, tracing)
        return result
