"""Rank-local, isolated Engram kernel warmup for the pinned Ascend V1 path."""

from __future__ import annotations

import copy

import torch


def _require(condition: bool, message: str) -> None:
    if not condition:
        raise RuntimeError(f"Engram warmup: {message}")


def _npu_device(kv: torch.Tensor) -> torch.device:
    _require(kv.device.type == "npu", "expected an NPU KV cache")
    return kv.device


@torch.inference_mode()
def warmup_engram(worker, *, warm_lookup: bool = True) -> dict[str, int]:
    """Compile the V1 request search, slot write, hash and local UVA lookup.

    Call after KV allocation and before graph capture on every rank. All writes
    target private scratch storage. Table lookup bypasses embedding forward,
    whose TP gather would involve a collective.
    """
    runner = worker.model_runner
    wrapper = runner.get_model()
    language_model = getattr(wrapper, "language_model", wrapper)
    model = language_model.model
    state = model.engram_hash
    _require(state is not None and state.use_slot_cache, "expected V1 slot-cache hash state")
    kv = state.swa_cache_module.kv_cache
    _require(isinstance(kv, torch.Tensor) and kv.numel() > 0, "SWA KV cache is not bound")
    device = _npu_device(kv)
    block_size = int(state.block_size)
    depth = int(state.lookback_depth)
    _require(block_size > depth + 1 and depth == 3, "unsupported block size or lookback depth")
    _require(kv.shape[0] >= 2, "need at least two allocated KV blocks")
    for name in ("token_map", "multipliers", "primes", "offsets"):
        tensor = getattr(state, name)
        _require(
            tensor.device == device and tensor.is_contiguous(),
            f"{name} must be contiguous on the KV device",
        )
    _require(state.token_map.numel() > 2, "token map is too small")
    _require(
        state.multipliers.ndim == 2
        and state.multipliers.shape[1] == depth + 1
        and state.primes.ndim == 3
        and state.primes.shape[:2] == (state.multipliers.shape[0], depth)
        and state.offsets.shape == (state.multipliers.shape[0], depth * state.primes.shape[-1]),
        "unexpected hash parameter layout",
    )

    layer_ids = list(model.config.engram_layer_ids)
    _require(len(layer_ids) == state.multipliers.shape[0] and bool(layer_ids), "layer count mismatch")
    tables = [model.layers[i].engram.embed_tokens for i in layer_ids]
    for table in tables:
        _require(
            table.cpu_offload and table.tp_size == 8 and table.dp_size == 1
            and table._codes_uva is not None and table._scales_uva is not None,
            "expected rank-local TP8 CPU-offloaded quantized tables",
        )
        _require(
            table.weight.dtype == torch.int8 and table.weight.device.type == "cpu"
            and table.weight_scale_inv is not None
            and table.weight_scale_inv.dtype == torch.float32
            and table.weight_scale_inv.device.type == "cpu",
            "expected CPU INT8 codes and FP32 scales",
        )
        _require(
            table.n_hash_cols == state.primes.shape[-1] * depth
            and table.part_n_hash_cols * table.tp_size == table.n_hash_cols
            and table.head_start >= 0
            and table.head_start + table.part_n_hash_cols <= table.n_hash_cols
            and table.vocab_end_idx > table.vocab_start_idx
            and table.dim > 0,
            "unexpected table head layout",
        )

    layer_name = wrapper.engram_cache_layer_name
    groups = runner.kv_cache_config.kv_cache_groups
    group_ids = [i for i, group in enumerate(groups) if layer_name in group.layer_names]
    _require(len(group_ids) == 1, "cannot identify the SWA block-table group")
    block_buffer = runner.input_batch.block_table[group_ids[0]]
    _require(
        block_buffer.blocks_per_phys_block == 1 and block_buffer.block_size == block_size,
        "virtual or mismatched SWA blocks are unsupported",
    )
    live_table = block_buffer.get_device_tensor(2)
    live_slot = block_buffer.slot_mapping.gpu
    live_query = runner.query_start_loc.gpu
    live_ids = runner.input_ids.gpu
    live_pos = runner.positions
    _require(runner.lookback_token_ids is not None, "runner lookback buffer is missing")
    live_window = runner.lookback_token_ids.gpu
    _require(
        live_table.ndim == 2 and live_table.shape[0] >= 2 and live_table.shape[1] > 0
        and live_table.is_contiguous() and live_table.dtype == torch.int32
        and live_window.ndim == 2 and live_window.shape[0] >= 2
        and live_window.shape[1] == depth and live_window.dtype == torch.int32
        and live_window.is_contiguous()
        and all(t.ndim == 1 and t.stride(0) == 1 for t in (live_slot, live_query, live_ids, live_pos))
        and live_slot.dtype in (torch.int32, torch.int64)
        and live_ids.dtype == live_query.dtype == torch.int32 and live_pos.dtype == torch.int64
        and all(t.device == device for t in (live_table, live_slot, live_query, live_ids, live_pos, live_window)),
        "unexpected runner metadata layout or device",
    )
    # A shallow module copy shares read-only parameters/buffers. _cache is an
    # ordinary attribute in NgramHashState, so assigning it does not alter the
    # live module or its KV reference. Never call ensure_cache on this copy.
    _require("_cache" in vars(state) and "_kv_cache_ref" in vars(state),
             "expected the v0.30.0 private slot-cache attributes")
    isolated = copy.copy(state)
    _require(isolated is not state and vars(isolated) is not vars(state), "unsafe hash state copy")
    isolated._cache = torch.zeros(2 * block_size, dtype=torch.int32, device=device)
    isolated._kv_cache_ref = None
    block_table = torch.zeros_like(live_table)
    block_table[1, 0] = 1

    def run_case(ids, positions, query, slots):
        requests = len(query) - 1
        input_ids = live_ids.new_tensor(ids)
        pos = live_pos.new_tensor(positions)
        query_start = live_query.new_tensor(query)
        slot_mapping = live_slot.new_tensor(slots)
        dead = torch.zeros_like(input_ids, dtype=torch.bool)
        window = live_window.new_full((requests, depth), -1)
        window_dead = torch.zeros_like(window, dtype=torch.bool)
        # Direct forward avoids invoking any hooks shared with the live module.
        hashes = isolated.forward(
            input_ids, pos, query_start, dead, window, window_dead, slot_mapping, block_table[:requests]
        )
        if warm_lookup:
            for slot, table in enumerate(tables):
                indices = hashes[:, slot].contiguous()
                out = torch.zeros(
                    (len(ids), table.part_n_hash_cols, table.dim),
                    dtype=torch.bfloat16, device=device,
                )
                table.lookup(indices, out)

    # Prefill fills both private blocks. Decode uses the -1 prompt window,
    # forcing history reads from those blocks for generated positions.
    length = depth + 1
    try:
        run_case(
            [1] * length + [2] * length,
            list(range(length)) * 2,
            [0, length, 2 * length],
            list(range(length)) + list(range(block_size, block_size + length)),
        )
        # A single token also exercises the singleton stride in hashes[:, slot].
        run_case([1], [length], [0, 1], [length])
    finally:
        # Scratch and UVA-backed table reads must finish before returning.
        torch.npu.synchronize()
    return {"cases": 2, "tables": len(tables), "lookups": 2 * len(tables) if warm_lookup else 0}
