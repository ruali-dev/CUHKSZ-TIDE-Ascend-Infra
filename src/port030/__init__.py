# SPDX-License-Identifier: Apache-2.0
"""Opt-in overlay for the existing V11 LoadWorker. No patch at import time."""

from contextlib import contextmanager


@contextmanager
def _capture_scope(runner, graph):
    # 0.30 worker.py consumes capture_model()'s byte count for its KV
    # suggestion/startup plan. Include the extra graph pools in that count.
    original = runner.capture_model
    owned = "capture_model" in vars(runner)
    prepared = False

    def capture():
        nonlocal prepared
        if prepared:
            raise RuntimeError("Unexpected repeated model capture")
        main_bytes = original()
        extra_bytes = graph.prepare()
        prepared = True
        return main_bytes + extra_bytes

    runner.capture_model = capture
    try:
        yield
        if not prepared:
            raise RuntimeError("Expected V1 main capture before DSpark preparation")
    finally:
        if vars(runner).get("capture_model") is capture:
            if owned:
                runner.capture_model = original
            else:
                del runner.capture_model


def _validate(runner, features):
    if set(features) - {"gate", "swa", "query"} or len(features) != len(set(features)):
        raise ValueError("Expected unique gate, swa, query options")
    cfg = runner.vllm_config
    p = cfg.parallel_config
    spec = cfg.speculative_config
    if ((p.tensor_parallel_size, p.data_parallel_size, p.pipeline_parallel_size,
         p.prefill_context_parallel_size, p.decode_context_parallel_size) != (8, 2, 1, 1, 1)
            or not p.enable_expert_parallel or spec is None or spec.method != "dspark"
            or type(spec.num_speculative_tokens) is not int or spec.num_speculative_tokens not in (4, 5)
            or getattr(spec, "num_speculative_tokens_per_batch_size", None) is not None
            or not spec.enforce_eager):
        raise RuntimeError("Expected TP8 DP2 EP16 PP/PCP/DCP1, DSpark eager static K4 or K5")


def _runtime(runner):
    from importlib.metadata import version
    from vllm_ascend.device.hardware import AscendDeviceType
    from vllm_ascend.device.hardware_profile import get_current_hardware_profile, get_hardware_profile
    from vllm_ascend.worker.model_runner_v1 import NPUModelRunner

    if type(runner) is not NPUModelRunner or get_current_hardware_profile() is not get_hardware_profile(AscendDeviceType.A2):
        raise RuntimeError("Requires Ascend A2 V1")
    for package in ("vllm", "vllm-ascend"):
        if version(package).split("+", 1)[0] != "0.30.0":
            raise RuntimeError(f"Unexpected {package} version")


class Port030Mixin:
    """Place before LoadWorker in the isolated worker's MRO. Never enable on P."""
    port030_features = ()

    def load_model(self, *args, **kwargs):
        result = super().load_model(*args, **kwargs)
        if not self.port030_features:
            return result
        runner = self.model_runner
        if not runner.is_kv_consumer or runner.is_kv_producer:
            return result
        if getattr(self, "_port030", None):
            raise RuntimeError("Duplicate port030 installation")
        _validate(runner, self.port030_features)
        _runtime(runner)
        self._port030 = {}
        try:
            if "gate" in self.port030_features:
                from . import gate
                self._port030["gate"] = gate.install(runner)
            if "swa" in self.port030_features:
                from . import swa
                self._port030["swa"] = swa.install(runner)
            if "query" in self.port030_features:
                from .query import QueryGraph
                self._port030["query"] = QueryGraph(runner)
        except BaseException:
            self.close_port030()
            raise
        return result

    def compile_or_warm_up_model(self, *args, **kwargs):
        graph = getattr(self, "_port030", {}).get("query")
        if graph is None:
            return super().compile_or_warm_up_model(*args, **kwargs)
        with _capture_scope(self.model_runner, graph):
            return super().compile_or_warm_up_model(*args, **kwargs)

    def close_port030(self):
        """For pre-capture rollback or quiescent teardown only."""
        handles = getattr(self, "_port030", {})
        while handles:
            handles.popitem()[1].close()
