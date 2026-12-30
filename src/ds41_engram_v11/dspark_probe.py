"""Startup-only probes. No real request, KV page or drafter buffer is passed."""
import ast
from hashlib import sha256
import inspect
import os
from time import perf_counter

import torch

from .dspark_guard import profile, supported_k

EXPAND = "copy_and_expand_dflash_and_dspark_inputs_kernel"
SWA = "_build_dspark_swa_indices_kernel"
PINS = {
    EXPAND: "097f35dd528779fc51e4779b05beb6d49a06edce76d6eba6680a1f7c3a53f253",
    SWA: "0a532601dc0cdde19ae6a27fa824dd55743ff73cc1e6b33f21d88283815b215a",
    "build_dspark_swa_indices_triton": "d6b125b7d856478d42b63b2123d47a11cacbb0721a6a3c73a48bb7b20de936d5",
}


def reviewed(*sources):
    nodes = [n for s in sources for n in ast.parse(s).body
             if isinstance(n, ast.FunctionDef) and n.name in PINS]
    return len(nodes) == len(PINS) and {
        n.name: sha256(ast.dump(n).encode()).hexdigest() for n in nodes
    } == PINS


def layout(worker):
    # Only read Python metadata. Different KV groups can have distinct pitches.
    runner = worker.model_runner
    drafter = runner.drafter
    k = worker.vllm_config.speculative_config.num_speculative_tokens
    if (worker.use_v2_model_runner or type(drafter).__name__ != "AscendDSparkProposer"
            or not supported_k(k) or drafter.num_speculative_tokens != k
            or drafter.num_query_per_req != (k if drafter.sample_from_anchor else k + 1)
            or getattr(drafter, "dcp_size", 1) != 1
            or worker.model_config.hf_text_config.sliding_window != 128
            or worker.vllm_config.speculative_config.disable_padded_drafter_batch):
        raise ValueError("unreviewed DSpark layout")
    if (runner.positions.dtype != torch.int64 or drafter.input_ids.dtype != torch.int32
            or drafter.positions.dtype != torch.int32
            or drafter._context_positions_buffer.dtype != torch.int32
            or drafter.backup_next_token_ids.gpu.dtype != torch.int32):
        raise ValueError("unreviewed DSpark dtypes")
    noise = drafter.parallel_drafting_token_id
    if type(noise) is not int or not 0 <= noise < 2**31:
        raise ValueError("invalid draft noise token")
    groups = set()
    for attn in drafter.draft_attn_groups:
        gid = attn.kv_cache_group_id
        block = int(drafter._per_group_kernel_block_sizes[gid])
        table = runner.input_batch.block_table[gid]
        buf = table.block_table.gpu
        stride = int(buf.stride(0))
        if (buf.ndim != 2 or buf.dtype != torch.int32 or buf.stride(1) != 1
                or table.slot_mapping.gpu.dtype != torch.int32
                or not 1 <= stride <= 65536 or not 1 <= block <= 65536):
            raise ValueError("unreviewed block table")
        groups.add((block, stride))
    if not 1 <= len(groups) <= 64:
        raise ValueError("missing draft groups")
    return sorted(groups), noise, bool(drafter.sample_from_anchor)


def run_scratch(device, sync, expand, swa, groups, noise, anchor, decode, k):
    if not supported_k(k):
        raise ValueError("unsupported DSpark K")
    # First scheduled shapes in the v9-C logs. The D path has padded rejection
    # metadata. Only the scalar specialization and input signatures matter.
    n = k + 1 if decode else 41
    rejected = 2 if decode else 0
    q = k if anchor else k + 1
    def ints(values, dtype=torch.int32):
        return torch.tensor(values, device="cpu", dtype=dtype).to(device)
    def fresh(size):
        return torch.full((size,), -7, dtype=torch.int32, device=device)
    pos = ints(range(n), torch.int64)
    slots = ints(range(100, 100+n))
    bonus, starts, seq = ints([13]), ints([0, n]), ints([n])
    rejects = ints([rejected]) if decode else None
    ids, cpos, qpos, cslots, qslots, picks = map(fresh, (q, n, q, n, q, k))
    expected = [[13] + [noise]*(q-1), list(range(n)), list(range(n-rejected, n-rejected+q)),
                list(range(100, 100+n)), None, list(range(q-k, q))]
    sync()
    start = perf_counter()
    for block, stride in groups:
        # One synthetic request. Allocate enough entries even for circular tables
        # whose physical row is smaller than the synthetic sequence.
        table = ints([2] * max(stride, (n+q+block-1)//block))
        qslots.fill_(-7)
        try:
            expand[(1,)](
                next_token_ids_ptr=bonus, target_positions_ptr=pos, context_slot_mapping_ptr=slots,
                out_input_ids_ptr=ids, out_context_positions_ptr=cpos, out_query_positions_ptr=qpos,
                out_context_slot_mapping_ptr=cslots, out_query_slot_mapping_ptr=qslots,
                out_token_indices_ptr=picks, block_table_ptr=table, block_table_stride=stride,
                query_start_loc_ptr=starts, seq_lens_ptr=seq, num_rejected_tokens_ptr=rejects,
                parallel_drafting_token_id=noise, block_size=block, num_query_per_req=q,
                num_speculative_tokens=k, total_input_tokens=n, batch_size=1,
                HAS_NUM_REJECTED=decode, SAMPLE_FROM_ANCHOR=anchor,
                DCP_SIZE=1, DCP_RANK=0, CP_INTERLEAVE_SIZE=1)
        finally:
            sync()
        expected[4] = [2*block + x % block for x in expected[2]]
        for tensor, want in zip((ids, cpos, qpos, cslots, qslots, picks), expected):
            if tensor.cpu().tolist() != want:
                raise RuntimeError("DSpark input expansion scratch mismatch")
    expanded = perf_counter()
    # Same logical indices and 128-column rounding as dsa_v41 -> dsa_v1.
    query, lengths = ints([0, q]), ints([140+q])
    try:
        idx, lens = swa(query, lengths, q, 256, 128)
    finally:
        sync()
    visible = 128 + q
    row = list(range(12, 140+q)) + [-1]*(256-visible)
    if idx.cpu().tolist() != [[row] for _ in range(q)] or lens.cpu().tolist() != [[visible]]*q:
        raise RuntimeError("DSpark SWA scratch mismatch")
    return dict(expand_ms=round((expanded-start)*1000, 3),
                swa_ms=round((perf_counter()-expanded)*1000, 3), groups=len(groups),
                k=k, query=q, context=n, rejected=decode, anchor=anchor)


@torch.inference_mode()
def warmup(worker):
    switch = os.getenv("DS41_V10_WARMUP", "1").strip()
    if switch not in ("0", "1"):
        raise ValueError("DS41_V10_WARMUP must be 0 or 1")
    if switch == "0" or os.getenv("ENGRAM_WARMUP", "full").strip().lower() == "off":
        return dict(status="off")
    cfg = getattr(worker, "vllm_config", None)
    if cfg is None or getattr(cfg, "speculative_config", None) is None:
        return dict(status="base")
    role = worker.kv_transfer_config.kv_role
    if role not in ("kv_producer", "kv_consumer") or profile(cfg) != "dspark":
        return dict(status="unsupported")
    try:
        from vllm_ascend.ops.triton.spec_decode import dspark_swa_indices as swa, utils
        if not reviewed(inspect.getsource(utils), inspect.getsource(swa)):
            return dict(status="source_changed")
        groups, noise, anchor = layout(worker)
    except (ImportError, OSError, AttributeError, KeyError, TypeError, IndexError, SyntaxError, ValueError) as exc:
        return dict(status="skipped", reason=str(exc)[:120])
    # Do not suppress device or validation failures after starting any work.
    stats = run_scratch(worker.device, worker.synchronize_device,
                        getattr(utils, EXPAND), swa.build_dspark_swa_indices_triton,
                        groups, noise, anchor, role == "kv_consumer",
                        cfg.speculative_config.num_speculative_tokens)
    if role == "kv_producer":
        from .indexer_probe import warmup_indexer
        for rows in (255, 41):
            result = warmup_indexer(worker, rows)
            stats[f"idx{rows}_ms"] = round(sum(result["elapsed_ms"]), 3)
    return dict(status="ok", **stats)
