"""Host submission timing for consecutive single-request verification steps.

No NPU events, tensor reads, or synchronization. The sample call includes drafting.
"""
import logging
import os
import re
from time import perf_counter_ns, time_ns

from .dspark_guard import profile

LOG = logging.getLogger("vllm.engram_warmup")
TAG = re.compile(r"chatcmpl-([0-9a-fA-F]{8})-")
WINDOW = 64


class Rounds:
    def __init__(self, dp, k):
        self.dp, self.k = dp, k
        self.reset()

    def reset(self):
        self.req = self.start = self.execute = self.sample = None
        self.padded = -1
        self.rows = []

    def begin(self, output, now):
        tokens = getattr(output, "num_scheduled_tokens", None)
        spec = getattr(output, "scheduled_spec_decode_tokens", None)
        if (not isinstance(tokens, dict) or len(tokens) != 1 or not isinstance(spec, dict)
                or len(spec) != 1 or output.total_num_scheduled_tokens != self.k + 1):
            self.reset()
            return
        req = next(iter(tokens))
        if (not isinstance(req, str) or tokens[req] != self.k + 1
                or len(spec.get(req, ())) != self.k):
            self.reset()
            return
        if self.req != req or self.execute is None or self.sample is None:
            self.reset()
        else:
            self.rows.append((now - self.start, self.execute, self.sample, self.padded))
            # An incomplete final window can still contain a multi-second pause.
            if now - self.start >= 1_000_000_000:
                match = TAG.match(req)
                LOG.info("[ds41-v11] round_pause dp=%d req=%s k=%d cycle_us=%d execute_us=%d sample_us=%d end_ms=%d",
                         self.dp, match.group(1) if match else "-", self.k, (now-self.start)//1000,
                         self.execute//1000, self.sample//1000, time_ns()//1000000)
            if len(self.rows) == WINDOW:
                self.emit(req)
                self.rows.clear()
        self.req, self.start, self.execute, self.sample = req, now, None, None

    def emit(self, req):
        match = TAG.match(req)
        cycles, execute, sample, sizes = zip(*self.rows)
        n = len(cycles)
        LOG.info("[ds41-v11] round_window dp=%d req=%s k=%d n=%d cycle_us=%d "
                 "execute_us=%d sample_us=%d other_us=%d max_cycle_us=%d desc_min=%d desc_max=%d end_ms=%d",
                 self.dp, match.group(1) if match else "-", self.k, n, sum(cycles)//(1000*n),
                 sum(execute)//(1000*n), sum(sample)//(1000*n),
                 (sum(cycles)-sum(execute)-sum(sample))//(1000*n), max(cycles)//1000,
                 min(sizes), max(sizes), time_ns()//1000000)


class RoundMixin:
    _rounds = None

    def compile_or_warm_up_model(self):
        self._rounds = None
        result = super().compile_or_warm_up_model()
        cfg = self.vllm_config
        if self.local_rank == 0 and profile(cfg) == "dspark":
            role = self.kv_transfer_config.kv_role
            dp = self.parallel_config.data_parallel_rank
            k = cfg.speculative_config.num_speculative_tokens
            runner = self.model_runner
            if (role == "kv_consumer" and os.getenv("DS41_V11_TIMING", "1") == "1"):
                self._rounds = Rounds(dp, k)
            graph = getattr(getattr(runner, "compilation_config", None), "cudagraph_mode", None)
            ascend = getattr(runner, "ascend_config", None)
            info = (
                f" timing={int(self._rounds is not None)} graph_cfg={getattr(graph, 'name', graph)}"
                f" async_sched={getattr(runner, 'use_async_scheduling', None)}"
                f" shared_overlap={getattr(ascend, 'multistream_overlap_shared_expert', None)}"
                f" engram_overlap={getattr(ascend, 'multistream_engram_overlap', None)}"
                f" draft_graph={getattr(getattr(runner, 'drafter', None), 'use_cuda_graph', None)}")
            self._extra_echo += info
            trace = getattr(self, "_v4_trace", None)
            if trace is not None:
                trace.summary += info
        return result

    def execute_model(self, scheduler_output):
        stats = self._rounds
        if stats is None:
            return super().execute_model(scheduler_output)
        stats.begin(scheduler_output, perf_counter_ns())
        start = perf_counter_ns()
        result = super().execute_model(scheduler_output)
        if stats.req is not None:
            stats.execute = perf_counter_ns() - start
            state = getattr(self.model_runner, "execute_model_state", None)
            size = getattr(getattr(state, "batch_desc", None), "num_tokens", None)
            stats.padded = size if type(size) is int else -1
        return result

    def sample_tokens(self, grammar_output):
        stats = self._rounds
        if stats is None or stats.execute is None:
            return super().sample_tokens(grammar_output)
        start = perf_counter_ns()
        result = super().sample_tokens(grammar_output)
        stats.sample = perf_counter_ns() - start
        return result
