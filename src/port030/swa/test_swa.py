"""CPU checks using the local 0.30 builder and the actual kernel body."""
import ast
import os
from pathlib import Path
from types import SimpleNamespace as NS
import unittest

import torch

from . import _Hook, _matches, _prepare, install

SOURCE = Path(os.environ["DS41_SOURCE_030"]) / "vllm_ascend"
API = NS(get_kv_cache_compression_ratio=lambda spec: spec.ratio, get_storage_block_size=lambda spec: spec.page)


def _baseline():
    path = SOURCE / "attention/dsa_v41.py"
    tree = ast.parse(path.read_text(encoding="utf8"))
    cls = next(c for c in tree.body if getattr(c, "name", "") == "AscendDSAV41MetadataBuilder")
    fn = next(f for f in cls.body if getattr(f, "name", "") == "build")
    ns = dict(torch=torch, **vars(API))
    exec(compile(ast.Module([fn], []), str(path), "exec"), ns)
    assert _matches(ns["build"])
    # Execute the original build through the slot branch, excluding later RoPE/CANN work.
    fn.body = [stmt for stmt in fn.body if stmt.lineno < 1035]
    fn.body.append(ast.parse("return slots, flat_slots").body[0])
    exec(compile(ast.Module([fn], []), str(path), "exec"), ns)
    return ns["build"]


class _Ptr:
    def __init__(self, t, i=0):
        self.t, self.i = t, i

    def __add__(self, i):
        return _Ptr(self.t, self.i + i)


def _store(ptr, value, mask):
    ptr.t[ptr.i[mask]] = value[mask].to(ptr.t.dtype)


def _emulate(slots, coords, flat, page):
    tl = NS(program_id=lambda _: pid, arange=torch.arange, int64=torch.int64, constexpr=int,
            where=torch.where, maximum=torch.clamp_min, store=_store,
            load=lambda p, mask, other: torch.where(mask, p.t[p.i.masked_fill(~mask, 0)], other))
    tree = ast.parse(Path(__file__).with_name("kernel.py").read_text(encoding="utf-8-sig"))
    fn = next(f for f in tree.body if getattr(f, "name", "") == "_swa_slots")
    fn.decorator_list = []
    ns = dict(tl=tl)
    exec(compile(ast.Module([fn], []), "kernel.py", "exec"), ns)
    for pid in range((flat.numel() + 255) // 256):
        ns["_swa_slots"](_Ptr(slots.as_strided((slots.numel() * 2,), (1,))), _Ptr(coords.flatten()),
                         _Ptr(flat), flat.numel(), slots.stride(0), page, 256)


class _Carrier:
    """Expose only device and layout metadata to the dispatch guard."""
    device = NS(type="npu")

    def __init__(self, t):
        self.t = t

    def __getattr__(self, name):
        return getattr(self.t, name)

    def __getitem__(self, key):
        return self.t[key]


def _builder(n):
    return NS(_cache_kind="swa", _uses_a5_packed_cache=False, _device_metadata_in_graph=False,
              kv_cache_spec=NS(ratio=1, page=128), _slot_mapping_2d=torch.full((n + 2, 2), -9, dtype=torch.int32),
              _flat_slot_mapping=torch.full((n + 2,), -9, dtype=torch.int64))


def _opts():
    return dict(full_graph_mode=True, common_v41_metadata={},
                common_v41_batch_metadata={"batch": dict(seq_lens=None, positions=None)})


class SWATest(unittest.TestCase):
    def test_groups(self):
        baseline = _baseline()
        groups = []
        calls = []

        def launch(slots, coords, flat, page):
            calls.append(page)
            _emulate(slots.t, coords, flat, page)

        for i in range(21):
            n = 259
            slots = (torch.arange(n * 2) + i * 128)[::2]
            slots[:6] = torch.tensor([-8, -1, 0, 127, 128, 2**32 + 13])
            common = NS(causal=True, num_input_tokens=n, num_actual_tokens=n - 2,
                        slot_mapping=slots, seq_lens=torch.tensor([n - 2]))
            expected = baseline(_builder(n), 0, common, **_opts())
            builder, opts = _builder(n), _opts()
            groups.append(builder)
            for name in ("_slot_mapping_2d", "_flat_slot_mapping"):
                setattr(builder, name, _Carrier(getattr(builder, name)))
            common.slot_mapping = _Carrier(slots)
            _prepare(builder, common, opts, API, launch, torch)
            _prepare(builder, common, opts, API, launch, torch)
            actual = baseline(builder, 0, common, **opts)
            for got, ref, storage in zip(actual, expected, [builder._slot_mapping_2d, builder._flat_slot_mapping]):
                self.assertTrue(torch.equal(got, ref))
                self.assertEqual(got.data_ptr(), storage.data_ptr())
                self.assertTrue((storage[n:] == -9).all())
        self.assertEqual(calls, [128] * 21)
        self.assertEqual(len({b._flat_slot_mapping.data_ptr() for b in groups}), 21)

    def test_fallback(self):
        class Builder:
            def build(self, prefix, common, fast_build=False, **kw):
                return "original"

        obj = Builder()
        obj.vllm_config = config = object()
        original = Builder.build
        self.assertFalse(_matches(original))
        hook = _Hook(Builder, obj.vllm_config, lambda b, c, opts: _prepare(b, c, opts, API, self.fail, torch))
        try:
            for case in ("dynamic", "draft", "other", "fast", "noncausal", "a5", "compressed", "long", "cpu"):
                opts = _opts()
                obj.__dict__.update(vars(_builder(8)))
                common = NS(causal=True, slot_mapping=torch.arange(8), num_input_tokens=8)
                if case != "cpu":
                    common.slot_mapping = _Carrier(common.slot_mapping)
                    obj._slot_mapping_2d = _Carrier(obj._slot_mapping_2d)
                    obj._flat_slot_mapping = _Carrier(obj._flat_slot_mapping)
                if case == "dynamic":
                    opts["full_graph_mode"] = False
                elif case == "draft":
                    opts = {}
                elif case == "fast":
                    opts["fast_build"] = True
                elif case == "noncausal":
                    common.causal = False
                elif case == "a5":
                    obj._uses_a5_packed_cache = True
                elif case == "compressed":
                    obj.kv_cache_spec.ratio = 2
                elif case == "long":
                    obj._cache_kind = "long_kv"
                elif case == "other":
                    obj.vllm_config = object()
                self.assertEqual(obj.build(0, common, **opts), "original")
                obj.vllm_config = config
                self.assertFalse(opts.get("common_v41_metadata"))
        finally:
            hook.close()
            hook.close()
        self.assertIs(Builder.build, original)
        with self.assertRaises(RuntimeError):
            install(NS(is_kv_consumer=True, is_kv_producer=True))
