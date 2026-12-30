"""Startup-only measurements and a narrowly guarded ModelSlim EP shortcut."""

from contextlib import contextmanager
import hashlib
import logging
from pathlib import Path
import re
import sys
from threading import get_ident
from time import perf_counter_ns as clock, thread_time_ns

from .dspark_guard import profile

logger = logging.getLogger("vllm.engram_warmup")
INDEX = "quant_model_weights.safetensors.index.json"
INDEX_SHA = "bae8fff19724df9abb38fcde871897772207f25fa34bc9c0bba3477b2e61d48f"
FILES = tuple(f"quant_model_weights-{i:05d}-of-00081.safetensors" for i in range(1, 82)) + (
    "quant_model_weights-engram-1.safetensors", "quant_model_weights-engram-14.safetensors")
AUX = re.compile(r"layers\.([0-9]{1,2})\.ffn\.experts\.([0-9]{1,3})\.w[123]\."
                 r"(weight_scale|weight_offset|scale_bias)")
PINS = {
    "vllm.model_executor.model_loader.default_loader": "9c9d54b1b650bf5affc924ebb8b8c73711e187ae7486cadd9f737bb1279cc7b8",
    "vllm.model_executor.model_loader.weight_utils": "7443e55184777dcc99f621b0d97d9149d52c2ea8b4304c6621eb4902e1c8ba5b",
    "vllm_ascend.models.deepseek_v41.model": "101f96b38e9fc47e7be147ddfe56976aee896867c73a33a7d95c3e3c833a6e91",
    "vllm_ascend.models.deepseek_v41.vl_model": "637239d63cadfa0d85c02b7a3b8f7f52b56f4d88f8cfcfb51237157b2e361d59",
    "vllm.model_executor.layers.fused_moe.routed_experts": "68c48e5df0ea4a7cc1f04436b7b9153eb53802ecd9bb55d38db8738508daac6d",
    "vllm_ascend.quantization.configs.modelslim_config": "acaf01c519ac4eb9343f2728d1875881cb0a475e2010585139ed9b857fc8eb9a",
    "vllm.model_executor.layers.fused_moe.expert_map_manager": "308c00f63fcb6f44518ec3a56d8f902c7bba75928c2e3aea30fbe1f3f473973b",
}


def remote_aux(name, local):
    """Never match a shared expert, MTP, a projection weight or an input scale."""
    match = AUX.fullmatch(name)
    if not match:
        return False
    layer, expert = int(match[1]), int(match[2])
    return (layer < 40 and expert < 384 and str(layer) == match[1]
            and str(expert) == match[2] and expert not in local)


def check(condition, reason):
    if not condition:
        raise Incompatible(reason)


class Incompatible(Exception):
    pass


def verify_maps(llm, local, routed, manager, wrapper_code):
    """Verify each real destination and the exact branch that rejects remote IDs."""
    check(llm.num_redundant_experts == 0 and llm.config.n_routed_experts == 384
          and llm.config.num_hidden_layers == 40, "layout")
    mapping = llm.get_expert_mapping()
    expected = [(f"experts.routed_experts.{dest}_", f"experts.{eid}.{proj}.", eid, shard)
                for eid in range(384) for dest, proj, shard in (
                    ("w13", "gate_proj", "w1"), ("w2", "down_proj", "w2"), ("w13", "up_proj", "w3"))]
    check(mapping == expected, "projection_map")
    params = dict(llm.named_parameters())
    expected_map = [i - min(local) if i in local else -1 for i in range(384)]
    for i in range(40):
        prefix = f"model.layers.{i}.mlp.experts.routed_experts."
        owner = None
        for proj in ("w13_", "w2_"):
            for suffix in ("weight_scale", "weight_offset", "scale_bias"):
                loader = params[prefix + proj + suffix].weight_loader
                check(getattr(loader, "__code__", None) is wrapper_code, "modelslim")
                bound = loader.__wrapped__
                check(bound.__func__ is routed.weight_loader, "loader")
                if owner is None:
                    owner = bound.__self__
                check(bound.__self__ is owner, "owner")
        check(owner._map_global_expert_id_to_local_expert_id.__func__
              is routed._map_global_expert_id_to_local_expert_id, "mapper")
        check(not owner.quant_config or owner.quant_config.get_name() != "gpt_oss_mxfp4", "quant")
        table = owner.expert_map_manager
        check(table.map_global_to_local.__func__ is manager.map_global_to_local, "manager")
        check(table.expert_map.tolist() == expected_map, "expert_map")


def approved_ids(worker, loader, model, root):
    from vllm_ascend.ascend_config import get_ascend_config
    from vllm_ascend.models.deepseek_v41.model import AscendDeepseekV41LLMForCausalLM
    from vllm_ascend.models.deepseek_v41.vl_model import AscendDeepseekV41ForCausalLM
    from vllm_ascend.quantization.configs.modelslim_config import _make_modelslim_moe_weight_loader
    from vllm.model_executor.layers.fused_moe.routed_experts import RoutedExperts
    from vllm.model_executor.layers.fused_moe.expert_map_manager import ExpertMapManager

    p = worker.parallel_config
    cfg = get_ascend_config()
    check(not loader.enable_weights_track and worker.model_config.quantization is not None, "tracking")
    check(not worker.use_v2_model_runner and p.enable_expert_parallel and p.enable_ep_weight_filter
          and not p.enable_eplb and not cfg.mix_placement and not cfg.eplb_config.dynamic_eplb
          and cfg.eplb_config.expert_map_path is None and p.expert_placement_strategy == "linear"
          and profile(worker.vllm_config) in ("base", "dspark"), "parallel")
    check((p.data_parallel_size, p.data_parallel_size_local, p.tensor_parallel_size, p.pipeline_parallel_size,
           p.prefill_context_parallel_size, p.decode_context_parallel_size) == (2, 1, 8, 1, 1, 1), "topology")
    ep = p.data_parallel_rank * 8 + worker.local_rank
    local = frozenset(range(24 * ep, 24 * (ep + 1)))
    check(0 <= ep < 16 and loader.local_expert_ids == local, "native_ids")
    check(type(model) is AscendDeepseekV41ForCausalLM
          and type(model.language_model) is AscendDeepseekV41LLMForCausalLM
          and not getattr(model, "secondary_weights", ()), "model")
    for name, digest in PINS.items():
        check(hashlib.sha256(Path(sys.modules[name].__file__).read_bytes()).hexdigest() == digest,
              "source_" + name.split(".")[-1])
    index = root / INDEX
    check(index.stat().st_size == 18068587 and hashlib.sha256(index.read_bytes()).hexdigest() == INDEX_SHA,
          "index")
    wrapper = _make_modelslim_moe_weight_loader(RoutedExperts.weight_loader)
    verify_maps(model.language_model, local, RoutedExperts, ExpertMapManager, wrapper.__code__)
    return local


def faults():
    try:
        import resource
        return resource.getrusage(resource.RUSAGE_THREAD).ru_majflt
    except (ImportError, AttributeError, OSError, ValueError):
        return None


class FileView:
    """Used only inside the stock safe_open context; never retain a tensor."""

    def __init__(self, handle, run):
        self.handle, self.run = handle, run

    def keys(self):
        keys = self.handle.keys()
        run = self.run
        run.seen += len(keys)
        if run.local is None:
            return keys
        keep = [key for key in keys if not remote_aux(key, run.local)]
        run.aux += len(keys) - len(keep)
        return keep

    def get_tensor(self, key):
        start = clock()
        tensor = self.handle.get_tensor(key)
        self.run.get += clock() - start
        self.run.kept += 1
        return tensor

    def __getattr__(self, key):
        return getattr(self.handle, key)


class Probe:
    def __init__(self, worker, request):
        self.worker = worker
        self.request = request
        self.label = (f"[ds41-v11] role={worker.kv_transfer_config.kv_role} "
                      f"dp={worker.parallel_config.data_parallel_rank} rank={worker.local_rank}")
        self.mode, self.reason, self.local = "unobserved", "no_iterator", None
        self.open = self.get = self.consumer = self.kept = self.aux = self.seen = 0
        self.files = []
        self.first = self.last = None
        self.start = clock()
        self.cpu = thread_time_ns()
        self.major = faults()

    def configure(self, loader, model, root):
        self.mode = "ep" if loader.local_expert_ids is not None else "stock"
        self.reason = "native_only"
        if self.request != "auto" or self.mode != "ep":
            return
        try:
            self.local = approved_ids(self.worker, loader, model, root)
        except Incompatible as exc:
            self.reason = str(exc)
        except (AttributeError, ImportError, KeyError, OSError, TypeError, ValueError, IndexError,
                NotImplementedError) as exc:
            self.reason = type(exc).__name__
        else:
            self.mode, self.reason = "aux", "verified"

    @contextmanager
    def opened(self, original, path, kwargs):
        start = clock()
        if self.first is None:
            self.first = start
        get, consume, kept = self.get, self.consumer, self.kept
        with original(path, **kwargs) as handle:
            self.open += clock() - start
            yield FileView(handle, self)
        self.last = clock()
        self.files.append((self.last - start, self.get - get, self.consumer - consume, self.kept - kept))

    def summary(self):
        wall = clock() - self.start
        fields = dict(mode=self.mode, reason=self.reason, files=len(self.files), wall_ms=wall // 10**6)
        if self.files:
            fields.update(kept=self.kept, skipped=self.seen - self.kept, aux=self.aux,
                          before_ms=(self.first - self.start) // 10**6,
                          after_ms=(self.start + wall - self.last) // 10**6,
                          open_ms=self.open // 10**6, get_ms=self.get // 10**6,
                          consumer_ms=self.consumer // 10**6, cpu_ms=(thread_time_ns() - self.cpu) // 10**6)
            end = faults()
            if end is not None and self.major is not None:
                fields["major"] = end - self.major
        if len(self.files) == 83:
            fields.update(ordinary_ms=sum(x[0] for x in self.files[:81]) // 10**6,
                          eng1_ms=self.files[81][0] // 10**6, eng14_ms=self.files[82][0] // 10**6)
            for n in (36, 57, 72):
                total, get, consume, count = self.files[n - 1]
                fields[f"s{n}"] = f"{total//10**6}/{get//10**6}/{consume//10**6}/{count}"
        return " ".join(f"{k}={v}" for k, v in fields.items())


@contextmanager
def observe(run, default, utils):
    """Scope the temporary hooks to this worker, owner thread and first model."""
    cls = default.DefaultModelLoader
    original = cls.get_all_weights
    original_open = utils.safe_open
    thread = get_ident()
    active = False
    root = None

    iterator_code = getattr(utils.safetensors_weights_iterator, "__code__", None)

    def traced_open(*args, **kwargs):
        # No interception of Engram's own get_slice callback, other threads,
        # other call sites or another source of weights.
        if (active and get_ident() == thread and len(args) == 1 and kwargs == {"framework": "pt"}
                and sys._getframe(1).f_code is iterator_code
                and len(run.files) < 83 and Path(args[0]) == root / FILES[len(run.files)]):
            return run.opened(original_open, args[0], kwargs)
        return original_open(*args, **kwargs)

    def all_weights(loader, model_config, model):
        nonlocal active, root
        stream = original(loader, model_config, model)
        if (get_ident() != thread or active or root is not None or type(loader) is not cls
                or model_config is not run.worker.model_config
                or loader.load_config.safetensors_load_strategy != "prefetch"):
            yield from stream
            return
        root = Path(model_config.model)
        run.configure(loader, model, root)
        logger.info("%s load_begin mode=%s reason=%s", run.label, run.mode, run.reason)
        active = True
        try:
            for item in stream:
                start = clock()
                yield item
                run.consumer += clock() - start
        finally:
            active = False

    cls.get_all_weights = all_weights
    try:
        utils.safe_open = traced_open
        yield
    finally:
        if utils.safe_open is traced_open:
            utils.safe_open = original_open
        if cls.get_all_weights is all_weights:
            cls.get_all_weights = original
