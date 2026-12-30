"""Isolated C2 launch check. All tensor arguments are allocated privately."""

import time

import torch


@torch.inference_mode()
def run_c2_probe(*, device, width, num_blocks, num_cores, synchronize, pool_kernel, update_kernel):
    """Exercise the projected C2 kernel pair with a two-page scratch ring.

    ``num_blocks`` is the real cache's compile-time bound only. No live cache
    tensor or block table is accepted by this function.
    """
    if type(width) is not int or width != 512:
        raise ValueError("C2 probe requires width 512")
    if type(num_blocks) is not int or not 2 <= num_blocks <= 2**31 - 1:
        raise ValueError("Invalid C2 cache block count")
    if type(num_cores) is not int or not 1 <= num_cores <= 65535:
        raise ValueError("Invalid C2 core count")

    # All values are exactly representable in BF16. Scores match within each
    # pair, so the softmax is exactly (1/2, 1/2).
    token = torch.arange(34, dtype=torch.int32, device="cpu")[:, None]
    lane = torch.arange(width, dtype=torch.int32, device="cpu")[None, :]
    kv_cpu = (1 + ((token // 2 * 3 + token % 2 * 2 + lane % 7) % 12)).float()
    score_cpu = (((token // 2 + lane % 5) % 7) - 3).float()
    expected_out = torch.zeros((34, width), dtype=torch.bfloat16, device="cpu")
    expected_out[1::2] = ((kv_cpu[0::2] + kv_cpu[1::2]) * 0.5).to(torch.bfloat16)
    expected_cache = torch.full((2, 32, 2 * width), -123.0, dtype=torch.float32, device="cpu")
    for t in range(2, 34):
        slot = t % 32
        expected_cache[1, slot, :width] = kv_cpu[t]
        expected_cache[1, slot, width:] = score_cpu[t]

    kv = kv_cpu.to(device=device)
    scores = score_cpu.to(device=device)
    metadata = torch.tensor([[0], [34], [0], [0], [1]], dtype=torch.int32, device=device)
    cache = torch.empty((2, 32, 2 * width), dtype=torch.float32, device=device)
    out = torch.empty((34, width), dtype=torch.bfloat16, device=device)
    block_table = metadata[4]
    times = []
    for _ in range(2):
        cache.fill_(-123.0)
        out.zero_()
        synchronize()
        start = time.perf_counter()
        try:
            # Match compressor_from_projected, including its unused norm pointer.
            pool_kernel[(min(num_cores, 17),)](
                out, kv, scores, cache, out, metadata, block_table, 17, 17, 1,
                CACHE_SIZE=32, HEAD_DIM=width, RATIO=2, RATIO_PAD=2,
                CHUNK_ROWS=2, eps=0.0, SINGLE_BLOCK=True, NO_PAD=True,
                TOKEN_ALIGNED=True, NUM_CACHE_BLOCKS=num_blocks,
            )
            update_kernel[(min(num_cores, 32),)](
                kv, scores, cache, metadata, block_table, 32, 32, 1,
                CACHE_SIZE=32, HEAD_DIM=width, PROTECT_NULL=True,
                NUM_CACHE_BLOCKS=num_blocks,
            )
        finally:
            # Keep every scratch allocation alive until even a partial launch
            # has finished, including when the second launch raises.
            synchronize()
        times.append((time.perf_counter() - start) * 1000)
        if not torch.equal(out.cpu(), expected_out):
            raise RuntimeError("C2 probe BF16 output mismatch")
        actual_cache = cache.cpu()
        if not torch.equal(actual_cache[0], expected_cache[0]):
            raise RuntimeError("C2 probe null guard page changed")
        if not torch.equal(actual_cache[1], expected_cache[1]):
            raise RuntimeError("C2 probe ring cache mismatch")

    return {
        "status": "ok", "tokens": 34, "first_ms": times[0], "repeat_ms": times[1],
        "width": width, "num_blocks": num_blocks,
        "details": "BF16 output, wrapped FP32 ring and null guard verified",
    }
