"""Isolated Ascend 0.30 V1 fused slot-mapping warmup. No live buffers are passed."""

from time import perf_counter

import torch


class _Unsupported(ValueError):
    pass


def _layout(runner, token_count=16):
    try:
        tables = runner.input_batch.block_table
        if not tables._can_fuse_slot_mapping:
            raise _Unsupported("fused slot mapping is disabled")
        active = [t for t in tables.block_tables if not t.is_mamba_group]
        if len(active) < 2 or len(active) != tables._fused_slot_mapping_group_count:
            raise _Unsupported("unexpected fused group count")
        if len(active) > 64 or any(t.dcp_world_size != 1 for t in active):
            raise _Unsupported("unsupported group count or DCP")
        limit = int(tables._fused_max_num_batched_tokens)
        minimum = int(tables._fused_min_block_size)
        if limit < 2 or minimum < 1:
            raise _Unsupported("invalid token limit or minimum block size")
        groups = []
        for t in active:
            table, slots = t.block_table.gpu, t.slot_mapping.gpu
            if (table.dtype != torch.int32 or slots.dtype != torch.int32
                    or table.ndim != 2 or slots.ndim != 1
                    or table.shape[0] < 1 or table.shape[1] < 1
                    or table.stride(0) != table.shape[1] or table.stride(1) != 1
                    or slots.stride(0) != 1 or slots.numel() < limit
                    or t.max_num_batched_tokens != limit or not 1 <= t.block_size < 2**31 // 17):
                raise _Unsupported("unsupported table or slot layout")
            groups.append((int(t.block_size), int(table.stride(0)), bool(t.is_circular)))
        if minimum != min(g[0] for g in groups):
            raise _Unsupported("inconsistent minimum block size")
        # The v10 cold shape is a single 2048-token request.  The selected
        # fused launch uses 1024-token tiles with two parallel tiles.
        if token_count not in (16, 2048):
            raise _Unsupported("unreviewed token count")
        n = min(16, limit) if token_count == 16 else 2048
        if limit < n:
            raise _Unsupported("capacity is below the 2048-token target")
        if any(not circular and (n - 1) // size >= stride
               for size, stride, circular in groups):
            raise _Unsupported("table cannot hold the request")
        # Table IDs are 1-based. For a non-circular table slot(p) = size+p.
        if any(size + n - 1 >= 2**31 for size, _, _ in groups):
            raise _Unsupported("scratch slot overflow")
        # Bound scratch allocation before allocating any device storage.
        if sum(stride + limit for _, stride, _ in groups) * 4 > 256 * 1024 * 1024:
            raise _Unsupported("scratch allocation exceeds 256 MiB")
        return groups, limit, minimum, n
    except _Unsupported:
        raise
    except (AttributeError, TypeError, IndexError, ValueError, OverflowError) as exc:
        raise _Unsupported("missing or incompatible V1 table metadata") from exc


@torch.inference_mode()
def _run_probe(layout, device, compute, pad_id, synchronize):
    groups, limit, minimum, n = layout
    # Each pointer refers only to a fresh scratch allocation. Keep the tensors
    # alive through synchronization and validation.
    scratch_tables = [
        torch.arange(1, stride + 1, dtype=torch.int32, device=device).reshape(1, stride)
        for _, stride, _ in groups
    ]
    scratch_slots = [torch.full((limit,), -12345, dtype=torch.int32, device=device) for _ in groups]
    table_addrs = torch.tensor([t.data_ptr() for t in scratch_tables], dtype=torch.uint64, device=device)
    slot_addrs = torch.tensor([s.data_ptr() for s in scratch_slots], dtype=torch.uint64, device=device)
    strides = torch.tensor([g[1] for g in groups], dtype=torch.int64, device=device)
    sizes = torch.tensor([g[0] for g in groups], dtype=torch.int32, device=device)
    circular = torch.tensor([g[2] for g in groups], dtype=torch.int32, device=device)
    query = torch.tensor([0, n], dtype=torch.int32, device=device)
    positions = torch.arange(n, dtype=torch.int64, device=device)
    times = []
    for _ in range(2):
        for slots in scratch_slots:
            slots.fill_(-12345)
        synchronize()
        start = perf_counter()
        compute(len(groups), 1, n, limit, query, positions, table_addrs, slot_addrs,
                strides, sizes, minimum, pad_id=pad_id, is_circular_ptr=circular)
        synchronize()
        times.append((perf_counter() - start) * 1000)
        for slots, (size, _, is_circular) in zip(scratch_slots, groups):
            values = slots.cpu().tolist()
            expected = [(1 if is_circular else 1 + p // size) * size + p % size for p in range(n)]
            if values[:n] != expected or any(v != pad_id for v in values[n:]):
                raise RuntimeError("fused slot mapping scratch validation failed")
    return {"status": "ok", "groups": len(groups), "requests": 1,
            "tokens": n, "max_tokens": limit, "min_block_size": minimum,
            "first_ms": times[0], "repeat_ms": times[1]}


def warmup_slot_mapping(worker, token_count=16):
    """Run once per rank after V1 input-batch initialization, outside graph capture."""
    try:
        if worker.use_v2_model_runner:
            raise _Unsupported("V2 runner is unsupported")
        p = worker.parallel_config
        topology = (p.tensor_parallel_size, p.data_parallel_size_local, p.pipeline_parallel_size,
                    p.prefill_context_parallel_size, p.decode_context_parallel_size)
        if topology != (8, 1, 1, 1, 1):
            raise _Unsupported("requires TP8, local DP1, PP1, PCP1, DCP1")
        if torch.device(worker.device).type != "npu":
            raise _Unsupported("requires an NPU device")
        layout = _layout(worker.model_runner, token_count)
    except (_Unsupported, AttributeError) as exc:
        return {"status": "skipped", "reason": str(exc)}
    from vllm.v1.attention.backends.utils import PAD_SLOT_ID
    from vllm_ascend.ops.triton.compute_slot_mapping import compute_slot_mapping_fused_groups

    return _run_probe(layout, worker.device, compute_slot_mapping_fused_groups,
                      PAD_SLOT_ID, worker.synchronize_device)


def warmup_extra(worker):
    """Run the gated P-only v10 probes and return compact timing diagnostics."""
    import os

    enabled = os.environ.get("DS41_V9_WARMUP", "1").strip()
    if enabled not in ("0", "1"):
        raise ValueError("DS41_V9_WARMUP must be one of ('0', '1')")
    if enabled == "0" or os.environ.get("ENGRAM_WARMUP", "full").strip().lower() == "off":
        return {"status": "off"}
    if getattr(worker.kv_transfer_config, "kv_role", "local") != "kv_producer":
        return {"status": "not_prefill"}
    start = perf_counter()
    slot = warmup_slot_mapping(worker, token_count=2048)
    slot_ms = (perf_counter() - start) * 1000
    if slot["status"] != "ok":
        return {"status": slot["status"], "reason": slot.get("reason", "slot probe skipped"),
                "slot_ms": round(slot_ms, 3)}
    start = perf_counter()
    from .indexer_probe import warmup_indexer
    indexer = warmup_indexer(worker)
    return {"status": "ok", "slot_ms": round(slot_ms, 3),
            "slot_run1_ms": round(slot["first_ms"], 3),
            "slot_run2_ms": round(slot["repeat_ms"], 3),
            "slot_groups": slot["groups"], "slot_tokens": slot["tokens"],
            "indexer_ms": round((perf_counter() - start) * 1000, 3),
            "indexer_rows": indexer["rows"], "indexer_topk": indexer["topk"],
            "indexer_ratios": indexer["ratios"],
            "indexer_fused_lengths": indexer["fused_lengths"],
            "indexer_ratio1_ms": round(indexer["elapsed_ms"][0], 3),
            "indexer_ratio2_ms": round(indexer["elapsed_ms"][1], 3)}
