# Integration layer only. Graph preparation, routing and kernels belong to port030.
import logging
from . import load_worker as _base

_log = logging.getLogger("vllm.engram_warmup")


def _observe_replays(bucket, dp, idle):
    # Arm only after warmup and both startup canaries. Count completed Python
    # replay submissions, never treat the canary as a live hit or sync the NPU.
    original = bucket.replay
    attempts = hits = 0

    def observed(ctx, args, wait):
        nonlocal attempts, hits
        result = original(ctx, args, wait)
        attempts += 1
        hits += int(result is not None)
        if attempts == 1 or attempts % 64 == 0 or (hits == 1 and result is not None):
            _log.info("[ds41-v12] query_runtime dp=%d idle=%d attempts=%d replay=%d fallback=%d",
                      dp, idle, attempts, hits, attempts - hits)
        return result

    bucket.replay = observed


class ExperimentalDWorker(Port030Mixin, _base.LoadWorker):
    port030_features = _FEATURES

    def load_model(self):
        from vllm import envs

        _v12_check_width(self.vllm_config)
        key = _v12_cache_id(self.port030_features)
        if (os.environ.get("DS41_V12_CACHE_ID") != key or Path(envs.VLLM_CACHE_ROOT).name != key
                or self.kv_transfer_config.kv_role != "kv_consumer"
                or self.model_config.max_model_len != 1048576
                or not self.vllm_config.speculative_config.enforce_eager
                or _base.profile(self.vllm_config) != "dspark"):
            raise RuntimeError(f"Expected isolated v12 Decode worker, K{_PACKAGE_K}, 1M and reviewed loader")
        result = super().load_model()
        handles = getattr(self, "_port030", {})
        if set(handles) != set(self.port030_features):
            raise RuntimeError("Incomplete v12 D installation")
        _base._TARGETS = _base._TARGETS.union({"_engram_gate_a3_kernel", "_swa_slots"})
        _log.info("[ds41-v12] installed dp=%d rank=%d features=%s cache=%s",
                  self.parallel_config.data_parallel_rank, self.local_rank,
                  ",".join(self.port030_features) or "off", key)
        return result

    def compile_or_warm_up_model(self):
        result = super().compile_or_warm_up_model()
        handles = getattr(self, "_port030", {})
        query = handles.get("query")
        dp = self.parallel_config.data_parallel_rank
        if query is not None:
            if set(query.buckets) != {False, True}:
                raise RuntimeError("Expected both DSpark query graphs")
            if self.local_rank == 0:
                for idle, bucket in query.buckets.items():
                    _observe_replays(bucket, dp, idle)
        free, total = torch.npu.mem_get_info()
        info = (f" package_k={_PACKAGE_K} port030={','.join(self.port030_features) or 'off'}"
                f" gate_layers={getattr(handles.get('gate'), 'count', 0)}"
                f" swa_hook={int('swa' in handles)}"
                f" query_graphs={len(query.buckets) if query is not None else 0}"
                f" query_extra_bytes={getattr(query, 'extra_bytes', 0)}"
                f" hbm_free={free} hbm_total={total}")
        _log.info("[ds41-v12] port_ready dp=%d rank=%d%s", dp, self.local_rank, info)
        if self._v4_trace is not None:
            self._v4_trace.summary += info
        return result
