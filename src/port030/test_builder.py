"""Run the actual V1 A2 noncausal metadata builder with CPU stubs at device boundaries."""
import ast
import sys
import unittest
from types import SimpleNamespace as NS
from unittest.mock import patch

import torch

from . import query
from .test_query import ASC


def _builder_type(width):
    path = ASC / "attention/dsa_v41.py"
    tree = ast.parse(path.read_text("utf8"))
    methods = {"_build_batch_metadata", "build", "build_for_drafting", "_publish_task",
               "take_device_metadata_tasks", "_request_counts", "_config_value"}
    body = [node for node in ast.walk(tree) if isinstance(node, ast.FunctionDef) and node.name in methods]
    rope = torch.zeros(width)
    def rot(pos, use_cache):
        assert use_cache
        rope.copy_(pos)
        return {"rope": rope}, {"rope": rope}

    def indices(table, k, window, page, start, lengths, n, use_logical_indices):
        assert use_logical_indices and k == width and n == width
        return lengths.expand(n, 1, 8).clone(), lengths.expand(n).clone()

    ns = dict(torch=torch, Any=object, DeviceMetadataStage=NS(ATTENTION=1), DeviceMetadataTask=lambda s, f, i: NS(run=f),
              get_storage_block_size=lambda s: 128, get_kv_cache_compression_ratio=lambda s: 1,
              AscendDSAV41Metadata=NS, get_cos_and_sin_dsa=rot, build_dspark_swa_indices=indices)
    exec(compile(ast.Module(body, []), str(path), "exec"), ns)
    return type("AscendDSAV41MetadataBuilder", (), {k: ns[k] for k in methods})


def _builder(cls, async_metadata, k):
    b = cls()
    b._cache_kind, b.kv_cache_spec = "swa", NS(block_size=128)
    b._uses_a5_packed_cache = b._device_metadata_in_graph = False
    b._device_metadata_enabled = async_metadata
    b._supports_device_ops = b._build_query_metadata = b._build_compressor_metadata = True
    b._max_tokens = 8
    b._slot_mapping_2d = torch.zeros((8, 2), dtype=torch.int32)
    b._flat_slot_mapping = torch.zeros(8, dtype=torch.int64)
    b._seq_lens = torch.zeros(2, dtype=torch.int32)
    b._smla_metadata = torch.zeros(8, dtype=torch.int32)
    b._dspark_swa_indices = b._dspark_swa_lengths = None
    text = NS(sliding_window=128, num_attention_heads=64, head_dim=512, index_topk=512)
    b.vllm_config = NS(model_config=NS(hf_text_config=text), parallel_config=NS(tensor_parallel_size=8),
                       speculative_config=NS(num_speculative_tokens=k))
    return b


class BuilderTest(unittest.TestCase):
    def test_active_fixture_to_decode(self):
        self._compare(4)

    def test_k5_active_fixture_to_decode(self):
        self._compare(5)

    def _compare(self, k):
        cls = _builder_type(k)
        for deferred in (True, False):
            with self.subTest(deferred=deferred), patch.dict(sys.modules, {
                "vllm_ascend.attention.dsa_v41": NS(AscendDSAV41MetadataBuilder=cls)
            }), patch.object(torch.ops._C_ascend, "npu_sparse_flash_mla_metadata",
                             lambda *a, **kw: kw["seqused_ori_kv"].expand(8), create=True):
                builders = [_builder(cls, deferred, k) for _ in range(3)]
                tables = [torch.full((1, 8192), i + 1, dtype=torch.int32) for i in range(3)]
                input_batch = NS(block_table=[NS(get_device_tensor=lambda t=t: t) for t in tables])
                groups = [NS(get_metadata_builder=lambda b=b: b, kv_cache_group_id=i, layer_names=[str(i)])
                          for i, b in enumerate(builders)]
                draft = NS(device="cpu", positions=torch.zeros(k, dtype=torch.int32),
                           runner=NS(input_batch=input_batch), draft_attn_groups=groups,
                           query_start_loc_group=[torch.zeros(2, dtype=torch.int32)],
                           seq_lens_group=[torch.zeros(1, dtype=torch.int32)],
                           _per_group_query_slot_mapping_buffers=[torch.zeros(k, dtype=torch.int32)] * 3)
                fixture = query._fixture(draft, k)
                signatures = [query._metadata_signature(fixture[str(i)], "rope") for i in range(3)]
                shifted = query._fixture(draft, k, offset=7)
                for i in range(3):
                    new, old = shifted[str(i)], fixture[str(i)]
                    self.assertEqual(signatures[i], query._metadata_signature(new, "rope"))
                    self.assertEqual(old.cos["rope"][0].item(), 7)
                    self.assertEqual(old.smla_metadata[0].item(), k + 7)
                    self.assertEqual(old.seq_lens[0].item(), k + 7)
                    self.assertNotEqual(new.block_table.data_ptr(), old.block_table.data_ptr())
                    self.assertTrue((old.slot_mapping == -1).all())
                query._fixture(draft, k)
                for i, b in enumerate(builders):
                    old = fixture[str(i)]
                    self.assertTrue((old.slot_mapping == -1).all())
                    self.assertEqual(old.smla_metadata[0].item(), k)
                    self.assertFalse(old.block_table.any())
                    self.assertTrue((tables[i] == i + 1).all())
                    for length in (129, 1048575, 5):
                        common = NS(num_reqs=1, num_actual_tokens=k, num_input_tokens=k, causal=False,
                                    max_query_len=k, max_seq_len=length,
                                    slot_mapping=torch.arange(k) + 127 + i, block_table_tensor=tables[i],
                                    positions=torch.arange(k) + length - k, seq_lens=torch.tensor([length]),
                                    query_start_loc=draft.query_start_loc_group[0],
                                    query_start_loc_cpu=torch.tensor([0, k]), is_prefilling=torch.tensor([False]))
                        new = b.build_for_drafting(common, 1)
                        tasks = b.take_device_metadata_tasks()
                        self.assertEqual(len(tasks), int(deferred))
                        for task in tasks:
                            task.run()
                        self.assertEqual(signatures[i], query._metadata_signature(new, "rope"))
                        self.assertEqual(old.seq_lens[0].item(), length)
                        self.assertEqual(old.smla_metadata[0].item(), length)
                        self.assertEqual(old.ori_sparse_indices[0, 0, 0].item(), length)
                        self.assertEqual(old.cos["rope"][0].item(), length - k)
                        self.assertEqual(old.slot_mapping[1].tolist(), [1, i])
