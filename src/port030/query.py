# SPDX-License-Identifier: Apache-2.0
"""Single-stream V1 DSpark query replay. No graph is ever captured on a request."""
from __future__ import annotations

import hashlib
import inspect
import logging
import textwrap
from copy import copy
from pathlib import Path
from types import MethodType, SimpleNamespace

import torch

_QUERY_LOG = logging.getLogger("vllm.engram_warmup")


_SOURCES = {
    "attention/dsa_v41.py": "3505769857f83fa7e67f652984f50bd0478158f1d24f185cab091203e70392fd",
    "models/deepseek_v41/dspark.py": "fcee256905928917154d8dac94d6611bb83d02da441e8aa154a525ef51e6a601",
    "spec_decode/dspark_proposer.py": "70d216de21875e679d510153ebdb0f0ccf130875a0e644f0673d60b67b6b633c",
    "ascend_forward_context.py": "848112214c9f56371b4bf43a59d39fadbed0e0e864581e300a3a89778d4083cb",
}
_RUN = "b2d47aaffd37c2995a4b2dd4b3291f06babce1b305dc5392914536e8c1d3e8a1"


def verify_sources(root):
    for path, digest in _SOURCES.items():
        if hashlib.sha256((Path(root) / path).read_text("utf8").encode()).hexdigest() != digest:
            raise RuntimeError(f"Unreviewed 0.30 source: {path}")


def _bind(original, route):
    """Change only the first call site. Never rewrite a module or the model class."""
    fn = original.__func__
    source = textwrap.dedent(inspect.getsource(fn)).strip()
    if fn.__closure__ or hashlib.sha256(source.encode()).hexdigest() != _RUN:
        raise RuntimeError("Unreviewed _run_merged_draft, refusing to patch")
    needle = "ret_hidden_states = self.model(**model_kwargs)"
    if source.count(needle) != 2:
        raise RuntimeError("Unexpected draft call sites")
    code = source.replace(needle, "ret_hidden_states = _query030(self, model_kwargs, is_prefill)", 1)
    namespace = dict(fn.__globals__, _query030=route)
    exec(compile(code, "<port030:verified-draft>", "exec"), namespace)
    return MethodType(namespace[fn.__name__], original.__self__)


def _layout(x):
    return x.device, x.dtype, x.shape, x.stride()


def _pointer(x):
    return None if x is None else (_layout(x), x.data_ptr())


def _signature(ctx):
    # The MC2 mask is updated in place by set_ascend_forward_context every step.
    return (ctx.num_tokens, ctx.max_tokens_across_dp, ctx.padded_num_tokens,
            ctx.moe_comm_type, id(ctx.moe_comm_method), _pointer(getattr(ctx, "mc2_mask", None)),
            ctx.use_mega_moe, ctx.is_draft_model, ctx.is_draft_model_prefill,
            ctx.eplb_heat_collection_status, ctx.cudagraph_runtime_mode)


def _metadata_signature(item, rope_name):
    # A2 V41 SWA uses device lengths and tiling. max_seq_len itself is a
    # builder input, never a scalar argument to npu_sparse_flash_mla.
    fields = (item.query_start_loc, item.seq_lens, item.slot_mapping, item.ori_sparse_indices,
              item.ori_topk_length, item.smla_metadata, item.cos[rope_name], item.sin[rope_name])
    return (item.cache_kind, item.num_actual_tokens, item.num_input_tokens,
            item.num_reqs, item.num_actual_reqs, item.num_prefills, item.causal is False,
            item.ori_mask_mode, item.ori_win_left, item.ori_win_right, item.storage_block_size,
            _layout(item.block_table), tuple(map(_pointer, fields)))


class _Bucket:
    def __init__(self, ctx, names, inputs, graph, output, caches, *, entry_key):
        self.graph, self.output = graph, output
        self.inputs = inputs
        # routed_experts.py replaces the initial comm method inside forward.
        # Comparing the exit state with the next entry would miss every replay.
        self.ctx_key = entry_key
        self.exit_method = ctx.moe_comm_method
        self.metadata = ctx.attn_metadata
        self.names = names
        self.keys = {k: _metadata_signature(m, names[k]) for k, m in (self.metadata or {}).items()}
        self.caches = [(obj, _pointer(obj.kv_cache[0])) for obj in caches]
        self.mask = getattr(ctx, "mc2_mask", None)

    def replay(self, ctx, args, wait):
        live = ctx.attn_metadata
        if (self.ctx_key != _signature(ctx) or args["inputs_embeds"] is not None
                or (live is None) != (self.metadata is None)
                or any(_layout(args[k]) != _layout(self.inputs[k]) for k in ("input_ids", "positions"))
                or any(_pointer(cache.kv_cache[0]) != address for cache, address in self.caches)):
            return None
        if live is not None:
            if live.keys() != self.keys.keys():
                return None
            for k, m in live.items():
                if _metadata_signature(m, self.names[k]) != self.keys[k]:
                    return None
        # Complete all eligibility checks before enqueueing copies or waiting.
        # The original proposer retains ownership of submit/release.
        for k in ("input_ids", "positions"):
            self.inputs[k].copy_(args[k])
        seen = set()
        for k, item in (live or {}).items():
            self.metadata[k].block_table.copy_(item.block_table)
            group = id(item.smla_metadata)
            if group not in seen:
                wait(group)
                seen.add(group)
        self.graph.replay()
        ctx.moe_comm_method = self.exit_method
        # The caller immediately gathers sample rows into a separate tensor.
        return self.output


def _fixture(draft, count, *, offset=0):
    """Construct a real noncausal B=1 builder path with no writable KV slots."""
    from vllm_ascend.attention.dsa_v41 import AscendDSAV41MetadataBuilder

    result = {}
    start = draft.query_start_loc_group[0][:2]
    start[0], start[1] = 0, count
    length = count + offset
    pos = torch.arange(offset, length, device=draft.device, dtype=draft.positions.dtype)
    for group in draft.draft_attn_groups:
        builder = group.get_metadata_builder()
        if type(builder) is not AscendDSAV41MetadataBuilder or builder._cache_kind != "swa":
            raise RuntimeError("Expected 0.30 DSpark SWA builder")
        gid = group.kv_cache_group_id
        table = draft.runner.input_batch.block_table[gid].get_device_tensor()[:1]
        common = SimpleNamespace(
            num_reqs=1, num_actual_tokens=count, num_input_tokens=count,
            max_query_len=count, max_seq_len=length, causal=False,
            block_table_tensor=torch.zeros_like(table), positions=pos, query_start_loc=start,
            query_start_loc_cpu=torch.tensor([0, count], dtype=torch.int32, device="cpu"),
            seq_lens=torch.full_like(draft.seq_lens_group[0][:1], length),
            slot_mapping=torch.full_like(draft._per_group_query_slot_mapping_buffers[gid][:count], -1),
            is_prefilling=torch.zeros(1, dtype=torch.bool, device="cpu"),
        )
        item = builder.build_for_drafting(common, draft_index=1)
        # Startup only. No request producer stream or pending submission exists.
        for task in builder.take_device_metadata_tasks():
            task.run()
        if (item.smla_metadata is None or item.ori_sparse_indices is None
                or item.ori_topk_length is None or not bool((item.slot_mapping == -1).all().item())):
            raise RuntimeError("Invalid DSpark synthetic metadata or writable startup slots")
        result.update(dict.fromkeys(group.layer_names, item))
    if not result:
        raise RuntimeError("No draft attention groups")
    return result


def _scope(draft, metadata):
    from vllm_ascend.ascend_forward_context import set_ascend_forward_context

    count = draft.num_query_per_req
    across = torch.full((2,), count, dtype=torch.int32, device="cpu")
    return set_ascend_forward_context(
        metadata, draft.vllm_config, num_tokens=count, num_tokens_across_dp=across,
        num_actual_tokens=count, is_draft_model=True,
        model_instance=draft.model if metadata is None else None,
        draft_attn_metadatas=[] if metadata is None else [metadata],
    )


def _capture(draft, metadata, names, caches, stream):
    from vllm.forward_context import get_forward_context
    from vllm_ascend.ascend_forward_context import MoECommType

    count = draft.num_query_per_req
    inputs = dict(input_ids=torch.zeros_like(draft.input_ids[:count]),
                  positions=torch.arange(count, dtype=draft.positions.dtype, device=draft.device),
                  inputs_embeds=None)
    graph = torch.npu.NPUGraph()
    for recording in (False, False, True):
        if recording:
            _startup_fence(draft)
        with _scope(draft, metadata):
            ctx = get_forward_context()
            if ctx.moe_comm_type != MoECommType.MC2 or ctx.use_mega_moe:
                raise RuntimeError("Expected the measured DSpark MC2 path")
            if metadata is not None:
                ctx.moe_layer_index = 0
            if not recording:
                draft.model(**inputs)
                continue
            entry_key = _signature(ctx)
            ctx.capturing = True
            try:
                with torch.npu.graph(graph, stream=stream):
                    output = draft.model(**inputs)
            finally:
                ctx.capturing = False
            if not isinstance(output, torch.Tensor) or output.shape[0] != count:
                raise RuntimeError("Unexpected draft output")
            return _Bucket(ctx, names, inputs, graph, output, caches, entry_key=entry_key)


def _startup_fence(draft):
    if torch.device(draft.device).type != "cpu":
        torch.npu.synchronize()


def _test_inputs(draft, bucket, token, anchor):
    ids = torch.full_like(bucket.inputs["input_ids"], token)
    if anchor:
        ids[1:].fill_(draft.parallel_drafting_token_id)
    args = dict(input_ids=ids, positions=torch.arange(
        ids.numel(), device=ids.device, dtype=bucket.inputs["positions"].dtype), inputs_embeds=None)
    if bucket.metadata is None:
        return args, None
    # Keep builder-owned tensors at their captured addresses. Block tables
    # must come from another allocation, as they do on a real request.
    live = {}
    for k, m in bucket.metadata.items():
        item = copy(m)
        item.block_table = torch.zeros_like(m.block_table)
        live[k] = item
    return args, live


def _test_forward(draft, bucket, args, live, *, replay=False):
    from vllm.forward_context import get_forward_context

    with _scope(draft, live):
        ctx = get_forward_context()
        if live is not None:
            ctx.moe_layer_index = 0
        if replay:
            # Only startup uses these private buffers. Both zero and one
            # are valid page indices in the verified cache. A missing copy
            # must not look correct just because the previous table was zero.
            for m in (bucket.metadata or {}).values():
                m.block_table.fill_(1)
            # Startup builder tasks ran inline, so no producer events exist.
            bucket.output.fill_(float("nan"))
            result = bucket.replay(ctx, args, lambda group: None)
            if result is None:
                raise RuntimeError("DSpark startup replay missed its own bucket")
        else:
            result = draft.model(**args)
        # Graph outputs are overwritten on every replay, including diagnostics.
        return result.clone()


def _buffers(bucket):
    if bucket.mask is not None:
        yield "mask", bucket.mask
    for key, m in (bucket.metadata or {}).items():
        for name in ("query_start_loc", "seq_lens", "slot_mapping", "ori_sparse_indices",
                     "ori_topk_length", "smla_metadata"):
            yield f"{key}.{name}", getattr(m, name)
        for name in ("cos", "sin"):
            yield f"{key}.{name}", getattr(m, name)[bucket.names[key]]


# R2: native repeats already fail per-element BF16 closeness. Keep those
# differences as telemetry. Structural faults are still fatal on all ranks.
# (DP active mask, token, use the actual anchor + parallel drafting noise)
_CASES = ((1, 1, False), (2, 2, False), (1, 2, False), (2, 1, False),
          (3, 1, True), (0, 1, True))
_NATIVE_ORDER = (0, 0, 2, 1, 1, 3, 4, 5)
_GRAPH_ORDER = (0, 2, 0, 1, 3, 1, 4, 5)


def _native_samples(draft, active):
    # Run on the caller stream BEFORE either DSpark query graph exists.
    k = draft.num_query_per_req
    inputs = dict(input_ids=draft.input_ids[:k], positions=draft.positions[:k])
    samples = []
    for index in _NATIVE_ORDER:
        mask, token, anchor = _CASES[index]
        md = active if mask & (1 << draft.runner.dp_rank) else None
        stub = SimpleNamespace(inputs=inputs, metadata=md)
        args, live = _test_inputs(draft, stub, token, anchor)
        samples.append(_test_forward(draft, stub, args, live))
        _startup_fence(draft)
    return samples


def _replay_sample(draft, bucket, token, anchor, checks, *, shifted=None):
    args, live = _test_inputs(draft, bucket, token, anchor)
    if shifted is not None:
        args["positions"].add_(7)
        live = shifted
    # Record equality on device before the next replay reuses the buffers.
    target = {key: args[key].clone() for key in ("input_ids", "positions")}
    out = _test_forward(draft, bucket, args, live, replay=True)
    for key, expected in target.items():
        checks.extend([(args[key] == expected).all(), (bucket.inputs[key] == expected).all()])
    for key, item in (live or {}).items():
        checks.append((item.block_table == bucket.metadata[key].block_table).all())
    return out, args


def _output_faults(samples, k, hidden):
    layout = any(not t.is_floating_point() or t.shape != (k, hidden)
                 or t.dtype != samples[0].dtype or t.device != samples[0].device for t in samples)
    return layout, any(not torch.isfinite(t).all().item() for t in samples)


def _numerics(native, graphs, shifted):
    # CPU diagnostics only. The old bfloat16 tolerance is a reporting scale,
    # never a startup threshold. Do not confuse it with token disagreement.
    n = [t.detach().cpu().float() for t in native]
    g = [t.detach().cpu().float() for t in graphs]
    pairs = ((n[0], n[1]), (n[3], n[4])), ((g[0], g[2]), (g[3], g[5]))
    refs = {i: n[_NATIVE_ORDER.index(i)] for i in range(len(_CASES))}
    cross = [(out, refs[i]) for out, i in zip(g, _GRAPH_ORDER)]
    cross.append(tuple(t.detach().cpu().float() for t in shifted))
    def metric(items):
        x, y = (torch.stack(t) for t in zip(*items))
        misses = (~torch.isclose(x, y, rtol=0.016, atol=1e-5)).float().mean().item()
        return misses, (x - y).abs().max().item()

    values = [metric(items) for items in (*pairs, cross)]
    detail = " ".join(f"{name}={frac:.2%}/{peak:.5g}"
                      for name, (frac, peak) in zip(("NN", "GG", "GN"), values))
    # Identical complete outputs across A/B/A despite distinguishable native
    # inputs indicate a frozen graph. Ordinary finite drift is not a fault.
    frozen = any(torch.equal(g[i], g[i+1]) and torch.equal(g[i], g[i+2])
                 and not torch.equal(n[i], n[i+2]) for i in (0, 3))
    return frozen, any(frac for frac, _ in values), detail


def _ep_failures(local):
    # Numerical failures must not terminate one HCCL participant before a
    # peer finishes the same sequence. Use the existing EP16 host group.
    import torch.distributed as dist
    from vllm.distributed.parallel_state import get_ep_group

    group = get_ep_group()
    if group.world_size != 16 or dist.get_world_size(group.cpu_group) != 16:
        raise RuntimeError("Expected a dedicated D EP16 host group")
    with torch.inference_mode(False):
        failed = torch.tensor(local, device="cpu", dtype=torch.int32)
        dist.all_reduce(failed, op=dist.ReduceOp.SUM, group=group.cpu_group)
        return failed.tolist()


def _query_state(draft, bucket):
    model = draft.model
    dispatcher = getattr(bucket.exit_method, "token_dispatcher", None)
    cfg = getattr(model, "compilation_config", None)
    runner = next(iter(model.model.layers.values())).mlp.experts
    shared = getattr(runner, "ascend_shared_experts", None)
    mode = shared.parallel_mode().name if shared is not None else "none"
    return (f"sp={int(model.model.use_sequence_parallel_moe)} global_bs={getattr(dispatcher, 'global_bs', '?')}"
            f" shared={mode} overlap={int(getattr(shared, 'multistream_overlap', False))}"
            f" quant={getattr(runner, 'quant_type', '?')}"
            f" aot={int(getattr(model, 'aot_compiled_fn', None) is not None)}"
            f" copy_inputs={getattr(cfg, 'cudagraph_copy_inputs', '?')}")


def _check_all(draft, buckets, native):
    real = buckets[False]
    before = {key: t.clone() for key, t in _buffers(real)}
    checks, graphs = [], []
    dp, tp, k = draft.runner.dp_rank, draft.runner.tp_rank, draft.num_query_per_req
    for index in _GRAPH_ORDER:
        mask, token, anchor = _CASES[index]
        bucket = buckets[not bool(mask & (1 << dp))]
        out, _ = _replay_sample(draft, bucket, token, anchor, checks)
        graphs.append(out)
    _startup_fence(draft)
    drift = [key for key, t in _buffers(real) if not torch.equal(before[key], t)]

    # Same read-only page, new positions, lengths, RoPE and SMLA. Replay
    # first so a native call cannot accidentally prime the replay inputs.
    live = _fixture(draft, k, offset=7)
    shifted, args = _replay_sample(draft, real, 3, True, checks, shifted=live)
    _startup_fence(draft)
    ref = _test_forward(draft, real, args, live)
    _startup_fence(draft)
    _fixture(draft, k)
    _startup_fence(draft)

    layout, invalid = _output_faults([*native, *graphs, shifted, ref], k, draft.model.model.hidden_size)
    if not torch.stack(checks).all().item():
        drift.append("static_copy")
    frozen, warn, detail = False, False, "metrics=unavailable"
    if not layout and not invalid:
        frozen, warn, detail = _numerics(native, graphs, (shifted, ref))
    votes = _ep_failures([int(layout), int(invalid), int(bool(drift)), int(frozen), int(warn)])
    msg = (f"[ds41-v12] query_check dp={dp} tp={tp} k={k} mc2=1 {_query_state(draft, real)} "
           f"ep=16 policy=structural numeric_warn={votes[-1]} {detail}")
    if any(votes[:-1]):
        raise RuntimeError(f"{msg} structural=fail EP(layout,nonfinite,drift,frozen)={votes[:-1]} local={drift}")
    if tp == 0:
        log = _QUERY_LOG.warning if votes[-1] else _QUERY_LOG.info
        log("%s structural=pass", msg)


def _query_width(draft, spec):
    k = spec.num_speculative_tokens
    if (type(k) is not int or k not in (4, 5) or not draft.sample_from_anchor
            or draft.num_speculative_tokens != k or draft.num_query_per_req != k
            or draft._dspark_draft_buffer.shape[1] != k + 1
            or spec.draft_model_config.hf_text_config.dspark_block_size != 5
            or getattr(spec, "num_speculative_tokens_per_batch_size", None) is not None):
        raise RuntimeError("Expected matching static K4/K5 anchor, K queries and K+1 draft columns")
    return k


class QueryGraph:
    """Attach after loading. Capture after the original V1 target graphs."""
    def __init__(self, runner):
        import vllm_ascend
        from vllm.forward_context import get_forward_context
        from vllm_ascend.worker.device_metadata import DeviceMetadataStage, wait_for_device_metadata
        from vllm_ascend.spec_decode.dspark_proposer import AscendDSparkProposer
        from vllm_ascend.models.deepseek_v41.dspark import DSparkDeepseekV41ForCausalLM

        verify_sources(Path(vllm_ascend.__file__).parent)
        d = runner.drafter
        if (type(d) is not AscendDSparkProposer or type(d.model) is not DSparkDeepseekV41ForCausalLM
                or d.method != "dspark" or d.use_cuda_graph or d.dynamic_spec is not None
                or not d.parallel_drafting
                or d.uses_mrope or d.sliding_window is not None or d.enable_enpu
                or runner.dynamic_eplb or getattr(runner.vllm_config, "lora_config", None) is not None
                or getattr(d._runnable, "__self__", None) is not d):
            raise RuntimeError("Expected unwrapped V1 DSpark anchor, fixed MC2 decode")
        self.width = _query_width(d, runner.vllm_config.speculative_config)
        self.draft, self.original, self.model = d, d._runnable, d.model
        self.context = get_forward_context
        self.wait = lambda group: wait_for_device_metadata(DeviceMetadataStage.ATTENTION, group)
        self.buckets = {}
        self.bound = _bind(self.original, self.route)
        d._runnable = self.bound

    @torch.inference_mode()
    def prepare(self):
        d = self.draft
        if self.buckets or d.model is not self.model or d.runner.input_batch.req_ids:
            raise RuntimeError("Only prepare on a fresh, idle D worker")
        if self.width != _query_width(d, d.runner.vllm_config.speculative_config):
            raise RuntimeError("DSpark width changed after model loading")
        executor = getattr(d.runner, "device_metadata_executor", None)
        if executor is not None and executor.submission_in_flight:
            raise RuntimeError("Cannot capture over pending metadata")
        names, caches = {}, []
        for layer in d.model.model.layers.values():
            a = layer.self_attn
            if a.packed_cache_ops is not None or a.v41_impl.role.compress_ratio != 0:
                raise RuntimeError("Expected uncompressed A2 SWA")
            names[a.v41_impl.swa_prefix] = a.rotary_emb.layername
            cache = a.dsa_attn.swa_cache_layer
            if cache.kv_cache[0].shape[0] < 2:
                raise RuntimeError("DSpark startup table check requires two addressable pages")
            caches.append(cache)
        before = torch.npu.mem_get_info()[0]
        self.buckets = self._validated_pair(names, caches)
        self.extra_bytes = max(0, before - torch.npu.mem_get_info()[0])
        return self.extra_bytes

    def _validated_pair(self, names, caches):
        from vllm_ascend.worker.model_runner_v1 import graph_capture

        d = self.draft
        native = _native_samples(d, _fixture(d, self.width))
        with graph_capture(d.device) as capture:
            active = _fixture(d, self.width)
            if active.keys() != names.keys():
                raise RuntimeError("Draft layer names do not match SWA groups")
            real = _capture(d, active, names, caches, capture.stream)
            capture.stream.synchronize()
            idle = _capture(d, None, {}, [], capture.stream)
            capture.stream.synchronize()
        # Replay on the caller's stream, as in decoding, after capture has
        # left the temporary stream. Do not arm either graph on any failure.
        _startup_fence(d)
        candidate = {False: real, True: idle}
        _check_all(d, candidate, native)
        return candidate

    def route(self, draft, args, is_prefill):
        if (self.buckets and not is_prefill and draft.model is self.model
                and not torch.npu.is_current_stream_capturing()):
            ctx = self.context()
            if not ctx.capturing and not ctx.in_profile_run:
                result = self.buckets[ctx.attn_metadata is None].replay(ctx, args, self.wait)
                if result is not None:
                    return result
        return draft.model(**args)

    def close(self):
        self.buckets.clear()
        if self.draft._runnable is self.bound:
            self.draft._runnable = self.original
