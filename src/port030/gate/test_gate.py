"""Run with python -B -m unittest gate.test_gate from port030/."""
import ast
import os
from pathlib import Path
from types import SimpleNamespace
import unittest

import torch

from . import _bind, install


class _Vector(torch.Tensor):
    def to(self, dtype, *, bitcast=False):
        return self.view(dtype) if bitcast else super().to(dtype)


class _Ptr:
    def __init__(self, data, index=0):
        self.data, self.index = data, index

    def __add__(self, i):
        return _Ptr(self.data, self.index + i)


def _load(ptr, valid=None, other=0):
    if valid is None:
        return ptr.data[ptr.index]
    return torch.where(valid, ptr.data[ptr.index.masked_fill(~valid, 0)], other).as_subclass(_Vector)


def _store(ptr, value, valid):
    ptr.data[ptr.index[valid]] = value[valid].as_subclass(torch.Tensor).to(ptr.data.dtype)


def _function(path, name, **extra):
    # Execute only the named function, without importing NPU runtime packages.
    tree = ast.parse(path.read_text(encoding="utf-8-sig"))
    fn = next(f for f in tree.body if isinstance(f, ast.FunctionDef) and f.name == name)
    fn.decorator_list = []
    scope = dict(torch=torch, **extra)
    exec(compile(ast.Module([fn], []), str(path), "exec"), scope)
    return scope[name]


def _emulate(h, kv, q, k, rotation, mask, eps):
    n, hc, dim = h.shape
    original = (h.float().reshape(n, hc, dim // 32, 32) @ rotation.T).flatten(-2)
    out = torch.empty_like(h.contiguous())
    tl = SimpleNamespace(
        program_id=lambda i: (token, branch)[i], constexpr=int, load=_load, store=_store,
        zeros=torch.zeros, float32=torch.float32, int32=torch.int32, arange=torch.arange,
        sum=torch.sum, rsqrt=torch.rsqrt, sqrt=torch.sqrt, maximum=torch.clamp_min,
        abs=torch.abs, where=torch.where, sigmoid=torch.sigmoid,
    )
    tl.zeros = lambda shape, dtype: torch.zeros(shape, dtype=dtype).as_subclass(_Vector)
    fn = _function(Path(__file__).with_name("kernel.py"), "_engram_gate_a3_kernel", tl=tl)
    ptrs = [_Ptr(t.as_strided((t.untyped_storage().nbytes() // t.element_size() - t.storage_offset(),), (1,)))
            for t in (h, original, kv, q, k, mask, out)]
    for token in range(n):
        for branch in range(hc):
            fn(*ptrs, *h.stride()[:2], *original.stride()[:2], kv.stride(0),
               *q.stride(), *k.stride(), mask.stride(0), eps, dim, hc, min(1024, 1 << (dim - 1).bit_length()))
    return out


class GateTest(unittest.TestCase):
    def test_math(self):
        source = Path(os.environ["DS41_SOURCE_030"])
        baseline = _function(source / "vllm_ascend/models/deepseek_v41/engram/common.py", "engram_gate")
        rng = torch.Generator().manual_seed(1214)
        rand = lambda *s: torch.randn(*s, generator=rng)
        rot = torch.linalg.qr(rand(32, 32)).Q
        for dim, dtype in ((32, torch.float32), (1056, torch.float32), (4096, torch.bfloat16)):
            with self.subTest(dim=dim):
                n, hc = 3, 4
                h = rand(n, hc, dim + 16).to(dtype)[..., :dim]
                kv = rand(n, (hc + 1) * dim + 16).to(dtype)[:, : (hc + 1) * dim]
                kv[0, :dim] = 0
                q, k = [rand(dim, hc).to(dtype).T for _ in range(2)]
                mask = torch.tensor([True, False, False, False, True])[::2]
                key = kv[:, :hc * dim].view(n, hc, dim)
                expected = baseline(h, key, kv[:, hc * dim:], q.float() * k.float(), rot, mask, 1e-6)
                actual = _emulate(h, kv, q, k, rot, mask, 1e-6)
                torch.testing.assert_close(actual, expected, atol=2e-5, rtol=1e-5)
                self.assertTrue(torch.equal(actual[1], h[1]))

    def test_binding(self):
        class Layer(torch.nn.Module):
            def forward(self, h, rows, mask, rot):
                return h

        one, two = Layer(), Layer()
        handle = _bind([one], Layer, None)
        self.assertEqual(handle.count, 1)
        self.assertNotIn("forward", vars(two))
        x = torch.ones(1)
        self.assertIs(one(x, None, None, x), x)
        with self.assertRaises(RuntimeError):
            _bind([one], Layer, None)
        handle.close()
        handle.close()
        self.assertNotIn("forward", vars(one))
        for consumer, producer in ((False, False), (True, True), (False, True)):
            with self.assertRaises(RuntimeError):
                install(SimpleNamespace(is_kv_consumer=consumer, is_kv_producer=producer))
