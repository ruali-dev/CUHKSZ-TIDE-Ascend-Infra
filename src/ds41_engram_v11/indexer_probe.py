"""P-side fused indexer scratch probes for the observed schedule shapes."""

from time import perf_counter

import torch


@torch.inference_mode()
def warmup_indexer(worker, rows=127):
    from vllm_ascend.ops.triton.prepare_indexer_indices import (
        _FUSED_LENGTHS_MAX_ELEMENTS,
        prepare_indexer_indices,
    )

    cfg = worker.model_config.hf_text_config
    ratios = sorted(set(cfg.compress_ratios[:cfg.num_hidden_layers]) - {0})
    if cfg.index_topk != 512 or ratios != [1, 2]:
        raise RuntimeError("Expected the 1214 indexer layout (topk=512, ratios 1 and 2)")
    if rows not in (41, 127, 255):
        raise ValueError("unreviewed indexer rows")
    topk = cfg.index_topk
    if rows * max(32, topk) > _FUSED_LENGTHS_MAX_ELEMENTS:
        raise RuntimeError("target does not select fused length writes")

    # Include a fully masked row and an unsorted row where the two ratios
    # have different visible lengths. No tensor from the real request is used.
    sample = torch.full((rows, topk), -1, dtype=torch.int32, device="cpu")
    sample[:, :4] = torch.tensor([3, 0, -1, 1], dtype=torch.int32, device="cpu")
    selected = sample.to(worker.device)
    positions = torch.full((rows,), 3, dtype=torch.int64, device="cpu")
    positions[0] = -1
    positions = positions.to(worker.device)
    indices = torch.full_like(selected, -7)
    lengths = torch.full((rows, 1), -7, dtype=torch.int32, device=worker.device)
    elapsed = []
    for ratio in ratios:
        indices.fill_(-7)
        lengths.fill_(-7)
        worker.synchronize_device()
        start = perf_counter()
        prepare_indexer_indices(selected, positions, ratio, indices_output=indices,
                                lengths_output=lengths)
        worker.synchronize_device()
        elapsed.append((perf_counter() - start) * 1000)
        valid = [0, 1, 3] if ratio == 1 else [0, 1]
        expected = torch.full_like(sample, -1)
        expected[1:, :len(valid)] = torch.tensor(valid, dtype=torch.int32, device="cpu")
        if not torch.equal(indices.cpu(), expected) or lengths.cpu().flatten().tolist() != (
                [0] + [len(valid)] * (rows-1)):
            raise RuntimeError("indexer scratch output validation failed")
    return {"rows": rows, "topk": topk, "ratios": ratios,
            "fused_lengths": True, "elapsed_ms": elapsed}
