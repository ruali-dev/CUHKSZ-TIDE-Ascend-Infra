"""Replay pinned upstream loading code with real small CPU safetensors, no NPU."""
import argparse
import ast
import ctypes
from math import prod
from contextlib import nullcontext
import hashlib
import json
import logging
import os
from pathlib import Path
import re
import shutil
import sys
import tarfile
from types import ModuleType, SimpleNamespace as NS
from unittest.mock import patch
import uuid

import torch
from safetensors import safe_open
from safetensors.torch import save

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parent / "src")]
from ds41_engram_v11 import engram_pipeline as pipeline
from ds41_engram_v11 import load_probe, weight_io, dspark_guard
from fixtures import configure
import audit_loader
from audit_loader import function, read_sources, simulate_destinations, simulated_modules
BOUNDARIES = {
    1: (0, 48000217, 96000564, 144001069, 192001740, 240002613,
        288003654, 336004849, 384006168),
    14: (0, 48001463, 96003054, 144004957, 192007016, 240009215,
         288011564, 336014037, 384016682),
}



def stock_class(archive, folder):
    prefix = "vllm_ascend.models.deepseek_v41.engram"
    modules = {}
    with tarfile.open(archive) as tar:
        for name, pin in pipeline.PINS.items():
            module = ModuleType(prefix + "." + name)
            data = tar.extractfile("vllm-ascend-0.30.0/" + module.__name__.replace(".", "/") + ".py").read()
            assert hashlib.sha256(data).hexdigest() == pin
            module.__file__ = str(folder / (name + ".py"))
            Path(module.__file__).write_bytes(data)
            modules[name] = module
    tree = ast.parse(Path(modules["embedding"].__file__).read_bytes())
    cls = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == "AscendParallelEngramEmbedding")
    cls.bases = [ast.parse("torch.nn.Module", mode="eval").body]
    methods = {"bind_checkpoint", "_weight_loader", "load_checkpoint", "_checkpoint_index", "_load_into_storage"}
    cls.body = [n for n in cls.body if (isinstance(n, ast.FunctionDef) and n.name in methods)
                or (isinstance(n, ast.Assign) and getattr(n.targets[0], "id", "") == "_INDEX_FILES")]
    env = dict(json=json, Path=Path, safe_open=safe_open, logger=logging.getLogger("audit"), torch=torch)
    exec(compile(ast.Module(body=[cls], type_ignores=[]), "embedding.py", "exec"), env)
    modules["embedding"].AscendParallelEngramEmbedding = env[cls.name]
    modules["npu"].HostUvaBuffer = Buffer
    return {prefix: NS(**modules)}, env[cls.name]


class Buffer:
    def __init__(self, shape, dtype):
        self.buffer = (ctypes.c_char * (prod(shape)*torch.empty((), dtype=dtype).element_size()))()
        self.tensor = torch.frombuffer(self.buffer, dtype=dtype).reshape(shape)
        self.pointer = NS(value=ctypes.addressof(self.buffer))


def fixture(cls, folder, slot, layer, bounds, rank):
    start, end = bounds[rank:rank + 2]
    obj = cls()
    obj.vocab_start_idx, obj.vocab_end_idx = start, end
    obj.part_num_embeddings = end - start
    obj.tp_size, obj.dp_size = 8, 1
    obj.layer_hash_index = slot
    obj.cpu_offload = True
    obj._shared_group = None
    obj.num_embeddings = bounds[-1]
    obj.dim, obj.block_size = 256, 32
    obj.bind_checkpoint(str(folder), f"layers.{layer}.engram.embed.weight")
    obj._codes_uva = Buffer((end - start, 256), torch.int8)
    obj._scales_uva = Buffer((end - start, 8), torch.float32)
    obj.weight = torch.nn.Parameter(obj._codes_uva.tensor, requires_grad=False)
    obj.weight_scale_inv = torch.nn.Parameter(obj._scales_uva.tensor, requires_grad=False)
    for param in (obj.weight, obj.weight_scale_inv):
        param.weight_loader = obj._weight_loader
    return obj


def make_files(folder, index):
    data = index.read_bytes()
    assert hashlib.sha256(data).hexdigest() == load_probe.INDEX_SHA
    (folder / load_probe.INDEX).write_bytes(data)
    mapping = json.loads(data)["weight_map"]
    layout = []
    generator = torch.Generator().manual_seed(41)
    for slot, (layer, size, actual) in enumerate(pipeline.LAYOUT):
        assert actual == BOUNDARIES[layer] and (size - actual[-1] * 264) in (256, 264)
        bounds = [0]
        for rank in range(8):
            # A non-zero start, a complete chunk and a partial final chunk.
            count = (2*65536 if rank == 3 else 0) + 139 + rank + slot
            bounds.append(bounds[-1] + count)
        key = f"layers.{layer}.engram.embed.weight"
        scale = key.removesuffix(".weight") + ".scale"
        name = load_probe.FILES[81 + slot]
        assert mapping[key] == mapping[scale] == name
        codes = torch.randint(-128, 128, (bounds[-1], 256), generator=generator, dtype=torch.int8)
        # Include all E8M0 patterns, including the NaN encoding.
        scales = torch.arange(bounds[-1] * 8, dtype=torch.int32).byte().reshape(-1, 8)
        path = folder / name
        path.write_bytes(save({key: codes, scale: scales.view(torch.float8_e8m0fnu)}))
        layout.append((layer, path.stat().st_size, tuple(bounds)))
    # Small ordinary safetensors with both nodes' experts and a shared entry.
    data = save({"layers.0.ffn.experts.1.w1.weight": torch.zeros(70000, dtype=torch.int8),
                 "layers.0.ffn.experts.230.w1.weight": torch.zeros(70000, dtype=torch.int8),
                 "shared": torch.zeros(10, dtype=torch.int8)})
    for name in load_probe.FILES[:81]:
        (folder / name).write_bytes(data)
    return tuple(layout)


def run_one(folder, rank, cls, trees, ep, modules, layout):
    local = frozenset(range(24 * rank, 24 * rank + 24))
    llm, dispatch, _, params, routed, manager, wrapper = simulate_destinations(trees, local)
    llm.config.num_attention_heads = 64
    dispatch.__globals__.update(maybe_remap_kv_scale_name=lambda name, _: name, default_weight_loader=None)
    tables = []
    layers = {}
    golden = []
    for slot, (layer, _, bounds) in enumerate(layout):
        t = fixture(cls, folder, slot, layer, bounds, rank % 8)
        layers[layer] = NS(engram=NS(embed_tokens=t))
        tables.append(t)
        for key in ("weight", "weight_scale_inv"):
            params[f"model.layers.{layer}.engram.embed_tokens.{key}"] = getattr(t, key)
        t.load_checkpoint(t._checkpoint_path, t._checkpoint_key)
        golden.append([p.detach().clone() for p in (t.weight, t.weight_scale_inv)])
        t.weight.zero_()
        t.weight_scale_inv.zero_()
    llm.model = NS(layers=layers, engram_dp_shared_memory=False)
    model = NS(language_model=llm)
    worker = NS(model_config=NS(model=str(folder), quantization="ascend"), local_rank=rank % 8,
                kv_transfer_config=NS(kv_role="kv_producer"), use_v2_model_runner=False,
                vllm_config=NS(speculative_config=None),
                parallel_config=NS(data_parallel_rank=rank // 8, data_parallel_size=2, data_parallel_size_local=1,
                                   tensor_parallel_size=8, pipeline_parallel_size=1, prefill_context_parallel_size=1,
                                   decode_context_parallel_size=1, enable_expert_parallel=True,
                                   enable_ep_weight_filter=True, enable_eplb=False, expert_placement_strategy="linear"))
    configure(worker)
    utils = ModuleType("mock_weight_utils")
    paths = [str(folder / f) for f in load_probe.FILES]
    schedules = []
    env = vars(utils)
    env.update(os=os, re=re, DEFAULT_SAFETENSORS_PREFETCH_NUM_THREADS=1,
               DEFAULT_SAFETENSORS_PREFETCH_BLOCK_SIZE=16 << 20, _BAR_FORMAT="",
               _get_fs_type=lambda _: "epc", _get_checkpoints_size_bytes=lambda _: 1,
               _get_available_ram_bytes=lambda: 2, logger=NS(info_once=lambda *args: None),
               _prefetch_all_checkpoints=lambda paths, **kw: schedules.append(paths),
               tqdm=lambda items, **kw: items, enable_tqdm=lambda _: False,
               safe_open=lambda p, **kw: safe_open(p, **kw) if p in paths[-2:] else nullcontext(NS(keys=lambda: [])),
               should_skip_weight=ep["should_skip_weight"])
    function(trees["weight_utils"], "_natural_sort_key", env)
    iterator = function(trees["weight_utils"], "safetensors_weights_iterator", env)

    class Loader:
        local_expert_ids = local
        enable_weights_track = None
        load_config = NS(safetensors_load_strategy="prefetch")

        def get_all_weights(self, config, model):
            yield from iterator(paths[::-1], False, "prefetch", local)

        def load_weights(self, model, model_config):
            return dispatch(llm, self.get_all_weights(model_config, model))

    default = NS(DefaultModelLoader=Loader)
    original = Loader.load_weights, Loader.get_all_weights, utils.safe_open, utils._prefetch_all_checkpoints
    fake = simulated_modules(folder, model, routed, manager, wrapper)
    with patch.dict(sys.modules, {**fake, **modules}), patch.object(pipeline, "LAYOUT", layout), \
            patch.object(dspark_guard, "ROOT", folder):
        assert dspark_guard.profile(worker.vllm_config) == "dspark"
        run = pipeline.Pipeline(worker, "auto", True)
        # Exercise both the claimed early read and the v7 fallback.
        if rank != 15:
            run.early = weight_io.EarlyRead(folder, rank//8, rank%8)
            run.early.run()
            assert run.early.state == "done" and run.early.total == run.early.count * 70010
        with pipeline.pipeline_scope(run, default, utils):
            loaded = Loader().load_weights(model, worker.model_config)
        assert run.mode == "aux" and run.why == "verified", run.summary()
        expected_reader = "stream" if os.getenv("DS41_TABLE_MODE", "stream") == "stream" else "stock"
        assert all(run.copies.stats[f"reader{i}"] == expected_reader for i in (1, 14)), run.summary()
        assert len(run.files) == 83 and run.kept == 4 and len(loaded) == 4
        assert run.claimed == (rank != 15)
        assert schedules == ([] if run.claimed else [paths[:81]]) and run.copies.done == 2
        assert original == (Loader.load_weights, Loader.get_all_weights, utils.safe_open,
                            utils._prefetch_all_checkpoints)
        for t, expected in zip(tables, golden):
            assert "load_checkpoint" not in vars(t)
            for param, ref in zip((t.weight, t.weight_scale_inv), expected):
                assert torch.equal(param.view(torch.uint8), ref.view(torch.uint8))
        # A single incompatible table must disable both jobs before prefetch.
        tables[1]._shared_group = object()
        try:
            pipeline.tables_for(model, folder, rank % 8)
        except load_probe.Incompatible as exc:
            assert str(exc) == "table_layout"
        else:
            raise AssertionError("shared group was accepted")
    return sum(t.part_num_embeddings for t in tables)


def check_main_filter(args, folder):
    """Reuse the full-index fault injection with the *packaged* v11 probe."""
    class SpecProbe(load_probe.Probe):
        def __init__(self, worker, request):
            configure(worker)
            assert dspark_guard.profile(worker.vllm_config) == "dspark"
            super().__init__(worker, request)

    with patch.object(audit_loader, "probe", load_probe), patch.object(load_probe, "Probe", SpecProbe), \
            patch.object(dspark_guard, "ROOT", args.index.parent):
        audit_loader.replay(args.ascend, args.vllm, args.index, folder)


def main():
    if not __debug__:
        raise RuntimeError("run without -O")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--threads", type=int, choices=(1, 10), default=1)
    for arg in ("ascend", "vllm", "index"):
        parser.add_argument(arg, type=Path)
    args = parser.parse_args()
    folder = HERE / (".audit-" + uuid.uuid4().hex)
    folder.mkdir()
    try:
        torch.set_num_threads(args.threads)
        check_main_filter(args, folder)
        trees, ep = read_sources(args.ascend, args.vllm, folder)
        modules, cls = stock_class(args.ascend, folder)
        layout = make_files(folder, args.index)
        with torch.inference_mode():
            rows = sum(run_one(folder, r, cls, trees, ep, modules, layout) for r in range(16))
        print(f"PASS: {os.getenv('DS41_TABLE_MODE', 'stream')}, 16 ranks, 32 table loads, {rows:,} rows, {rows*288:,} output bytes match stock.")
    finally:
        shutil.rmtree(folder)


if __name__ == "__main__":
    main()
