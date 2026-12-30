"""CPU-only safety and dispatch checks for P-only warmup."""

import os
from pathlib import Path
import sys
from types import SimpleNamespace as NS, ModuleType
import unittest
from unittest.mock import patch

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE / "src"))
from ds41_engram_v11 import slot_probe


def fake_worker(role="kv_producer"):
    return NS(kv_transfer_config=NS(kv_role=role))


class Gates(unittest.TestCase):
    def test_disabled_gate_and_legacy_off_gate(self):
        with patch.dict(os.environ, {"DS41_V9_WARMUP": "0"}, clear=False):
            self.assertEqual(slot_probe.warmup_extra(fake_worker()), {"status": "off"})
        with patch.dict(os.environ, {"DS41_V9_WARMUP": "1", "ENGRAM_WARMUP": "off"}, clear=False):
            self.assertEqual(slot_probe.warmup_extra(fake_worker()), {"status": "off"})

    def test_consumer_is_skipped(self):
        with patch.dict(os.environ, {"DS41_V9_WARMUP": "1", "ENGRAM_WARMUP": "full"}, clear=False):
            self.assertEqual(slot_probe.warmup_extra(fake_worker("kv_consumer")),
                             {"status": "not_prefill"})

    def test_invalid_gate_rejected(self):
        with patch.dict(os.environ, {"DS41_V9_WARMUP": "yes"}, clear=False):
            with self.assertRaisesRegex(ValueError, "DS41_V9_WARMUP"):
                slot_probe.warmup_extra(fake_worker())


class Layout(unittest.TestCase):
    def fixture(self, *, limit=4096, strides=(128, 128), circular=(False, True)):
        import torch
        groups = []
        for stride, circ in zip(strides, circular):
            table = torch.empty((1, stride), dtype=torch.int32)
            slots = torch.empty((limit,), dtype=torch.int32)
            groups.append(NS(is_mamba_group=False, dcp_world_size=1,
                             block_table=NS(gpu=table), slot_mapping=NS(gpu=slots),
                             max_num_batched_tokens=limit, block_size=16,
                             is_circular=circ))
        return NS(_can_fuse_slot_mapping=True, block_tables=groups,
                   _fused_slot_mapping_group_count=2,
                   _fused_max_num_batched_tokens=limit, _fused_min_block_size=16)

    def test_long_shape_and_circular_capacity(self):
        layout = slot_probe._layout(NS(input_batch=NS(block_table=self.fixture())), 2048)
        self.assertEqual(layout[3], 2048)
        self.assertEqual(layout[0], [(16, 128, False), (16, 128, True)])

    def test_rejects_capacity_and_non_circular_table_shortfall(self):
        with self.assertRaisesRegex(slot_probe._Unsupported, "capacity"):
            slot_probe._layout(NS(input_batch=NS(block_table=self.fixture(limit=2047))), 2048)
        with self.assertRaisesRegex(slot_probe._Unsupported, "table cannot hold"):
            slot_probe._layout(NS(input_batch=NS(block_table=self.fixture(strides=(127, 128)))), 2048)

    def test_scratch_probe_checks_long_output_and_padding(self):
        import torch
        layout = ([(16, 128, False), (16, 128, True)], 2050, 16, 2048)
        calls = []
        scratch_by_ptr = {}
        original_full = torch.full

        def tracked_full(*args, **kwargs):
            tensor = original_full(*args, **kwargs)
            scratch_by_ptr[tensor.data_ptr()] = tensor
            return tensor

        def compute(groups, requests, tokens, maximum, query, positions,
                    table_addrs, slot_addrs, strides, sizes, minimum, *, pad_id,
                    is_circular_ptr=None):
            calls.append((groups, requests, tokens))
            for ptr, size, circ in zip(slot_addrs.cpu().tolist(), sizes.cpu().tolist(),
                                       is_circular_ptr.cpu().tolist()):
                target = scratch_by_ptr[ptr]
                target[:tokens] = torch.tensor(
                    [(size + p % size) if circ else ((1 + p // size) * size + p % size)
                     for p in range(tokens)], dtype=torch.int32)
                target[tokens:].fill_(pad_id)

        with patch.object(slot_probe.torch, "full", side_effect=tracked_full):
            result = slot_probe._run_probe(layout, "cpu", compute, -1, lambda: None)
        self.assertEqual(result["tokens"], 2048)
        self.assertEqual(calls, [(2, 1, 2048), (2, 1, 2048)])


class Indexer(unittest.TestCase):
    def test_127_rows_ratios_and_output_validation(self):
        import torch
        from ds41_engram_v11 import indexer_probe

        calls = []
        def prepare(selected, positions, ratio, *, indices_output, lengths_output):
            calls.append((selected.shape, ratio, indices_output.shape, lengths_output.shape))
            self.assertEqual(positions.dtype, torch.int64)
            valid = (selected >= 0) & (selected < (positions[:, None] + 1) // ratio)
            values = torch.sort(selected.masked_fill(~valid, 2**31-1), dim=1).values
            indices_output.copy_(values.masked_fill(values == 2**31-1, -1))
            lengths_output.copy_(valid.sum(dim=1, keepdim=True))

        root = ModuleType("vllm_ascend")
        ops = ModuleType("vllm_ascend.ops")
        triton = ModuleType("vllm_ascend.ops.triton")
        module = ModuleType("vllm_ascend.ops.triton.prepare_indexer_indices")
        module._FUSED_LENGTHS_MAX_ELEMENTS = 1024 * 512
        module.prepare_indexer_indices = prepare
        cfg = NS(compress_ratios=[1, 2], num_hidden_layers=2, index_topk=512)
        worker = NS(model_config=NS(hf_text_config=cfg), device="cpu",
                    synchronize_device=lambda: None)
        with patch.dict(sys.modules, {"vllm_ascend": root, "vllm_ascend.ops": ops,
                                     "vllm_ascend.ops.triton": triton,
                                     "vllm_ascend.ops.triton.prepare_indexer_indices": module}):
            result = indexer_probe.warmup_indexer(worker)
        self.assertEqual(result["rows"], 127)
        self.assertEqual(result["ratios"], [1, 2])
        self.assertTrue(result["fused_lengths"])
        self.assertEqual([c[1] for c in calls], [1, 2])
        self.assertTrue(all(c[0] == (127, 512) for c in calls))


if __name__ == "__main__":
    unittest.main()
