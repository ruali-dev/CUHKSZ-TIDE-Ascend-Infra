"""Observe the native 1214 DSpark loader. Never filter, reorder or retry a draft."""
from contextlib import contextmanager, ExitStack
from hashlib import sha256
import logging
from pathlib import Path
import sys
from threading import get_ident
from time import monotonic_ns

from .dspark_guard import profile
from .load_probe import PINS, INDEX, INDEX_SHA

logger = logging.getLogger("vllm.engram_warmup")
DRAFT_SHA = "fcee256905928917154d8dac94d6611bb83d02da441e8aa154a525ef51e6a601"
# Sorted non-routed mtp.* keys + the two root aliases, from INDEX_SHA.
OTHER_SHA = "6ec0e865882448a36ba47c66093d36320e95cd37377f9c8c7fc63a0799e2a7b2"


def require(ok, reason):
    if not ok:
        raise RuntimeError("DSpark load audit: " + reason)


def verify_source(model, cfg):
    from vllm_ascend.models.deepseek_v41 import dspark
    require(type(model) is dspark.DSparkDeepseekV41ForCausalLM
            and model.config is cfg.hf_text_config and model.model.num_dspark_layers == 3
            and not getattr(model, "secondary_weights", ()), "unexpected draft class or config")
    pins = {name: digest for name, digest in PINS.items()
            if name.endswith((".default_loader", ".weight_utils"))}
    pins[dspark.__name__] = DRAFT_SHA
    for name, digest in pins.items():
        require(sha256(Path(sys.modules[name].__file__).read_bytes()).hexdigest() == digest,
                "unreviewed source " + name)
    require(sha256((Path(cfg.model) / INDEX).read_bytes()).hexdigest() == INDEX_SHA, "index changed")


class Coverage:
    """Audit the input key and successful callback together, including fused w13."""
    def __init__(self, ep):
        self.ids = frozenset(range(8 * ep, 8 * ep + 8))
        self.owner = get_ident()
        self.expected = {}
        for layer in range(3):
            for eid in self.ids:
                for proj in ("w1", "w2", "w3"):
                    dest = "w2" if proj == "w2" else "w13"
                    key = f"mtp.{layer}.ffn.experts.{eid}.{proj}.weight"
                    name = f"model.layers.{40+layer}.mlp.experts.routed_experts.{dest}_weight"
                    self.expected[key] = (name, eid, proj)
        self.current = None
        self.other = []
        self.success = set()
        self.complete = False

    def wrap(self, name, param, original):
        def checked(p, tensor, mapped, *, shard_id, expert_id, return_success):
            key = self.current
            require(get_ident() == self.owner and p is param and name == mapped
                    and return_success is True and key not in self.success
                    and self.expected.get(key) == (name, expert_id, shard_id),
                    "unexpected routed destination or duplicate")
            result = original(p, tensor, mapped, shard_id=shard_id,
                              expert_id=expert_id, return_success=return_success)
            require(result is True, "native expert write rejected")
            self.success.add(key)
            return result
        return checked

    @contextmanager
    def bind(self, model):
        params = dict(model.named_parameters())
        expected_map = [i - min(self.ids) if i in self.ids else -1 for i in range(128)]
        for i in range(40, 43):
            module = model.get_submodule(f"model.layers.{i}.mlp.experts.routed_experts")
            require(module.expert_map_manager.expert_map.tolist() == expected_map,
                    "draft expert map")
        hooks = []
        try:
            for name in sorted({item[0] for item in self.expected.values()}):
                param = params.get(name)
                require(param is not None and callable(getattr(param, "weight_loader", None))
                        and all(param is not p for p, _, _ in hooks), "draft expert parameter")
                original = param.weight_loader
                hook = self.wrap(name, param, original)
                param.weight_loader = hook
                hooks.append((param, hook, original))
            yield
        finally:
            for param, hook, original in hooks:
                if param.weight_loader is hook:
                    param.weight_loader = original

    def watch(self, stream):
        for key, tensor in stream:
            if key.startswith("mtp.") and ".experts." in key:
                require(key in self.expected and key not in self.success, "unexpected routed source")
                self.current = key
                yield key, tensor
                require(key in self.success, "missing successful callback")
                self.current = None
            else:
                if key.startswith("mtp.") or key in ("embed.weight", "head.weight"):
                    self.other.append(key)
                yield key, tensor
        require(self.success == self.expected.keys(), "incomplete expert coverage")
        require(sha256("\n".join(sorted(self.other)).encode()).hexdigest() == OTHER_SHA,
                "missing or duplicate non-routed draft inputs")
        self.complete = True


def memory():
    # Read allocator counters only. Do not reset global peaks or synchronize.
    try:
        npu = sys.modules["torch"].npu
        return tuple(int(fn()) for fn in (npu.memory_allocated, npu.memory_reserved,
                                          npu.max_memory_allocated))
    except (KeyError, AttributeError, TypeError, RuntimeError, ValueError):
        return None


@contextmanager
def audit_scope(run, default):
    """Enter inside pipeline_scope. load_model includes construction and postprocessing."""
    worker = run.worker
    cfg = getattr(worker, "vllm_config", None)
    status = profile(cfg)
    stats = {"spec_gate": status}
    if status != "dspark" or worker.use_v2_model_runner or run.request != "auto":
        yield stats
        return

    owner = get_ident()
    cls = default.DefaultModelLoader
    inherited = "load_model" not in vars(cls)
    load, weights = cls.load_model, cls.get_all_weights
    target, draft = worker.model_config, cfg.speculative_config.draft_model_config
    ep = worker.parallel_config.data_parallel_rank * 8 + worker.local_rank
    require(target is cfg.model_config and 0 <= ep < 16, "target identity or EP rank")
    phases = []
    coverage = Coverage(ep)
    active = None
    bound = False

    def all_weights(loader, model_config, model):
        nonlocal bound
        stream = weights(loader, model_config, model)
        if get_ident() != owner or active is None or loader is not active[0]:
            return stream
        require(model_config is active[1] and not bound, "loader identity or repeated stream")
        bound = True
        if model_config is target:
            require(loader.local_expert_ids == set(range(24*ep, 24*ep+24)), "target EP IDs")
            return stream
        require(loader.local_expert_ids == coverage.ids, "draft EP IDs")
        require(loader.load_config.safetensors_load_strategy == "lazy", "draft strategy")
        verify_source(model, draft)
        stack = active[2]
        stack.enter_context(coverage.bind(model))
        def checked_stream():
            try:
                yield from coverage.watch(stream)
            finally:
                stack.close()  # Restore callbacks before postprocessing, even on short reads.
        return checked_stream()

    def load_model(loader, vllm_config, model_config, prefix=""):
        nonlocal active, bound
        if (get_ident() != owner or type(loader) is not cls
                or (model_config is not target and model_config is not draft)):
            return load(loader, vllm_config=vllm_config, model_config=model_config, prefix=prefix)
        phase = "target" if model_config is target else "draft"
        require(active is None and phases == ([] if phase == "target" else ["target"]),
                "unexpected load order")
        before = memory()
        start = monotonic_ns()
        with ExitStack() as stack:
            active, bound = (loader, model_config, stack), False
            try:
                result = load(loader, vllm_config=vllm_config, model_config=model_config, prefix=prefix)
                require(bound and (phase == "target" or coverage.complete), "incomplete " + phase)
            finally:
                active = None
        stats[phase + "_ms"] = (monotonic_ns() - start) // 10**6
        after = memory()
        if before and after:
            stats[phase + "_alloc_delta"] = after[0] - before[0]
            stats[phase + "_reserved"] = after[1]
            stats[phase + "_peak"] = after[2]
        phases.append(phase)
        logger.info("%s %s_done ms=%d", run.label, phase, stats[phase + "_ms"])
        return result

    cls.load_model = load_model
    try:
        cls.get_all_weights = all_weights
        yield stats
        require(phases == ["target", "draft"], "expected target followed by draft")
        stats.update(draft_ep=ep, draft_writes=len(coverage.success),
                     draft_other=len(coverage.other), draft_strategy="lazy")
    finally:
        if cls.get_all_weights is all_weights:
            cls.get_all_weights = weights
        if cls.load_model is load_model:
            if inherited:
                del cls.load_model
            else:
                cls.load_model = load
