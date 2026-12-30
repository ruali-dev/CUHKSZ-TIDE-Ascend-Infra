"""Exercise the original Ascend launch selectors; capture, don't run, Triton grids."""
import ast
import hashlib
import math
import os
from pathlib import Path
import sys
import tarfile
from types import SimpleNamespace as NS
import unittest
from unittest.mock import patch

import torch

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE / "src"))
from ds41_engram_v11 import slot_probe

PINS = {"compute_slot_mapping": "f349fdd683bc36ef3f13b78b91c0e84b930d4850f172220e2627e5ea98de996b",
        "prepare_indexer_indices": "c5e8e475c560fb5187d2f51e2b88384fdeebd69a5cee5bd931992a818f577197"}


class Launch:
    def __init__(self, output=None):
        self.calls = []
        self.output = output

    def __getitem__(self, grid):
        def run(*args, **kw):
            self.calls.append((grid, kw))
            if self.output:
                self.output(*args, **kw)
        return run


def upstream():
    path = Path(os.environ["DS41_SOURCES"]) / "a.tar.gz"
    env = {"torch": torch, "math": math,
           "triton": NS(next_power_of_2=lambda x: 1 << (x-1).bit_length(), cdiv=lambda x, y: -(-x//y))}
    with tarfile.open(path) as tar:
        for name, pin in PINS.items():
            src = tar.extractfile(f"vllm-ascend-0.30.0/vllm_ascend/ops/triton/{name}.py").read()
            if hashlib.sha256(src).hexdigest() != pin:
                raise ValueError("unexpected launch source")
            funcs = [n for n in ast.parse(src).body if
                     (isinstance(n, ast.FunctionDef) and n.name in (
                         "_next_power_of_2", "_select_slot_mapping_launch_config",
                         "compute_slot_mapping_fused_groups", "prepare_indexer_indices"))
                     or (isinstance(n, ast.Assign) and getattr(n.targets[0], "id", None)
                         == "_FUSED_LENGTHS_MAX_ELEMENTS")]
            exec(compile(ast.Module(body=funcs, type_ignores=[]), name, "exec"), env)
    return env


class Dispatch(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.env = upstream()

    def test_short_and_long_launch(self):
        slot = self.env["_compute_slot_mapping_fused_groups_kernel"] = Launch()
        for tokens in (16, 2048):
            self.env["compute_slot_mapping_fused_groups"](
                12, 1, tokens, 2048, None, None, None, None, None, None, 32,
                pad_id=-1, is_circular_ptr=object())
        self.assertEqual([g for g, params in slot.calls], [(12, 2), (12, 3)])
        self.assertEqual([kw["PARALLEL_TILES"] for _, kw in slot.calls], [1, 2])
        for _, kw in slot.calls:
            self.assertEqual((kw["TILE_BLOCK_SIZE"], kw["BLOCK_TABLE_WINDOW_SIZE"],
                              kw["HAS_CIRCULAR"]), (1024, 64, True))

    def test_extra_dispatch_and_bad_output(self):
        def kernel(selected, positions, indices, lengths, rows, **kw):
            self.assertEqual((rows, positions.dtype, lengths.dtype), (127, torch.int64, torch.int32))
            cutoff = (positions[:, None] + 1) // kw["COMPRESS_RATIO"]
            mask = (selected >= 0) & (selected < cutoff)
            valid = torch.sort(selected.masked_fill(~mask, kw["SENTINEL"]), dim=1).values
            indices.copy_(valid.masked_fill(valid == kw["SENTINEL"], -1))
            lengths.copy_(mask.sum(1, keepdim=True))
        launch = self.env["_prepare_indexer_indices_kernel"] = Launch(kernel)
        cfg = NS(compress_ratios=[0, 1, 2], num_hidden_layers=3, index_topk=512)
        worker = NS(kv_transfer_config=NS(kv_role="kv_producer"),
                    device="cpu", model_config=NS(hf_text_config=cfg), synchronize_device=lambda: None)
        module = NS(**self.env)
        path = "vllm_ascend.ops.triton.prepare_indexer_indices"
        slot = dict(status="ok", groups=12, tokens=2048, first_ms=5, repeat_ms=0.02)
        with patch.dict(os.environ, DS41_V9_WARMUP="1", ENGRAM_WARMUP="full"), \
                patch.dict(sys.modules, {path: module}), \
                patch.object(slot_probe, "warmup_slot_mapping", return_value=slot) as call:
            for cores in (32, 40, 48, 64):
                self.env["get_vectorcore_num"] = lambda: cores
                self.assertEqual(slot_probe.warmup_extra(worker)["status"], "ok")
                call.assert_called_with(worker, token_count=2048)
                self.assertEqual([kw["COMPRESS_RATIO"] for _, kw in launch.calls[-2:]], [1, 2])
                for grid, kw in launch.calls[-2:]:
                    self.assertTrue(kw["WRITE_LENGTHS"])
                    self.assertEqual((kw["TOPK"], kw["BLOCK_COLS"]), (512, 512))
                    self.assertEqual(kw["BLOCK_ROWS"], 2 if cores == 64 else 4)
            launch.output = None
            with self.assertRaisesRegex(RuntimeError, "validation failed"):
                slot_probe.warmup_extra(worker)
