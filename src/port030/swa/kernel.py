# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Adapted from vllm-ascend 0.30 packed_cache_slot_mapping.py.

A2 SWA has no request-end filter, compressed addressing or position inputs.
"""

from vllm.triton_utils import tl, triton


@triton.jit(do_not_specialize=["num_tokens"])
def _swa_slots(slots_ptr, coordinates_ptr, flat_slots_ptr, num_tokens, slot_stride,
               PAGE_SIZE: tl.constexpr, BLOCK_SIZE: tl.constexpr):
    tokens = tl.program_id(0) * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = tokens < num_tokens
    slots = tl.load(slots_ptr + tokens * slot_stride, mask=mask, other=-1).to(tl.int64)
    valid = slots >= 0
    physical = tl.maximum(slots, 0)
    pages = tl.where(valid, physical // PAGE_SIZE, -1)
    rows = tl.where(valid, physical % PAGE_SIZE, -1)
    tl.store(flat_slots_ptr + tokens, tl.where(valid, slots, -1), mask=mask)
    tl.store(coordinates_ptr + tokens * 2, pages, mask=mask)
    tl.store(coordinates_ptr + tokens * 2 + 1, rows, mask=mask)


def launch(slots, coordinates, flat, page):
    n = flat.shape[0]
    block = 256
    _swa_slots[(triton.cdiv(n, block),)](
        slots, coordinates, flat, n, slots.stride(0), PAGE_SIZE=page, BLOCK_SIZE=block,
    )
