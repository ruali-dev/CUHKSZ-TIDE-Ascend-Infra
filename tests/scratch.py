"""Execute the pinned Triton function bodies with a one-request CPU interpreter."""
import ast
import os
from pathlib import Path
import sys
from types import SimpleNamespace as NS
import unittest
from unittest.mock import patch

import torch

HERE = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(HERE / "src"), str(HERE)]
from ds41_engram_v11 import dspark_probe as probe
from fixtures import fixture


class Address:
    def __init__(self, data, offset=0):
        self.data, self.offset = data.reshape(-1), offset

    def __add__(self, off):
        return Address(self.data, self.offset + off)


class TL:
    constexpr = object()
    int32, int64 = torch.int32, torch.int64
    arange = staticmethod(torch.arange)
    where = staticmethod(lambda cond, x, y: torch.where(torch.as_tensor(cond), x, y))
    zeros = staticmethod(lambda n, dtype: torch.zeros(n, dtype=dtype))
    sum = staticmethod(lambda x, axis: x.sum(dim=axis))
    maximum = staticmethod(lambda x, y: torch.maximum(torch.as_tensor(x), torch.as_tensor(y)))

    @staticmethod
    def load(ptr, mask=True, other=0):
        idx = torch.as_tensor(ptr.offset)
        valid = torch.as_tensor(mask).expand_as(idx)
        return torch.where(valid, ptr.data[torch.where(valid, idx, 0)], other)

    @staticmethod
    def store(ptr, value, mask=True):
        idx = torch.as_tensor(ptr.offset)
        valid = torch.as_tensor(mask).expand_as(idx)
        ptr.data[idx[valid]] = torch.as_tensor(value).expand_as(idx)[valid].to(ptr.data.dtype)


class Grid:
    def __init__(self, fn):
        self.fn = fn
        self.calls = []
        self.corrupt = False

    def __getitem__(self, grid):
        def run(*args, **kw):
            self.calls.append((grid, kw))
            tl = self.fn.__globals__["tl"]
            tl.num_programs = lambda axis: grid[axis]
            def wrap(x):
                return Address(x) if isinstance(x, torch.Tensor) else x
            for i in range(grid[0]):
                tl.program_id = lambda axis: (i, 0)[axis]
                self.fn(*map(wrap, args), **{k: wrap(v) for k, v in kw.items()})
            if self.corrupt:
                (args[2] if args else kw["out_input_ids_ptr"]).fill_(-1)
        return run


def upstream():
    root = Path(os.environ["DS41_SOURCE_030"]) / "vllm_ascend/ops/triton/spec_decode"
    scripts = [(root / (n + ".py")).read_text("utf8") for n in ("utils", "dspark_swa_indices")]
    if not probe.reviewed(*scripts):
        raise RuntimeError("pinned source mismatch")
    env = dict(torch=torch, tl=TL(), triton=NS(cdiv=lambda x,y: -(-x//y),
               next_power_of_2=lambda x: 1 << (x-1).bit_length()))
    for source in scripts:
        for node in ast.parse(source).body:
            if isinstance(node, ast.FunctionDef) and node.name in probe.PINS:
                node.decorator_list = []
                exec(compile(ast.Module(body=[node], type_ignores=[]), node.name, "exec"), env)
                if node.name in (probe.EXPAND, probe.SWA):
                    env[node.name] = Grid(env[node.name])
    return env


class Probes(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.env = upstream()

    def test_scratch_layout(self):
        worker = fixture()
        worker.use_v2_model_runner = False
        worker.model_config.hf_text_config.sliding_window = 128
        worker.vllm_config.speculative_config.disable_padded_drafter_batch = False
        i32 = torch.zeros(1, dtype=torch.int32)
        draft = type("AscendDSparkProposer", (), {})()
        vars(draft).update(num_speculative_tokens=5, num_query_per_req=5,
            sample_from_anchor=True, input_ids=i32, positions=i32,
            _context_positions_buffer=i32, backup_next_token_ids=NS(gpu=i32),
            parallel_drafting_token_id=128799, draft_attn_groups=[NS(kv_cache_group_id=0)],
            _per_group_kernel_block_sizes={0: 32})
        table = NS(block_table=NS(gpu=i32.expand(1, 17).contiguous()), slot_mapping=NS(gpu=i32))
        worker.model_runner = NS(positions=i32.long(), drafter=draft, input_batch=NS(block_table=[table]))
        self.assertEqual(probe.layout(worker), ([(32, 17)], 128799, True))
        draft.num_query_per_req = 6
        with self.assertRaises(ValueError):
            probe.layout(worker)
