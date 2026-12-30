"""Replay v0.30.0 EP iterator + nonlocal ModelSlim branch, without model weights."""

from __future__ import annotations

import argparse
import ast
from collections import defaultdict
from contextlib import nullcontext
from functools import wraps
import hashlib
import os
from pathlib import Path
import re
import sys
import tarfile
import uuid
from types import ModuleType, SimpleNamespace as NS
import typing
from typing import Callable
from unittest.mock import patch

import json
from ds41_engram_v11 import load_probe as probe

BASE = "vllm-0.30.0/vllm/model_executor/model_loader/"
PINS = {
    "ep_weight_filter.py": "a4bb08ae4f39efbff778943a434e51ce732c47a29edcd17c229a53a2c26776d3",
    "weight_utils.py": "7443e55184777dcc99f621b0d97d9149d52c2ea8b4304c6621eb4902e1c8ba5b",
}


def source(archive, name):
    data = archive.extractfile(BASE + name).read()
    if hashlib.sha256(data).hexdigest() != PINS[name]:
        raise ValueError("v0.30.0 source mismatch: " + name)
    return data


def read_sources(ascend, vllm, folder):
    data = {}
    with tarfile.open(ascend) as a, tarfile.open(vllm) as v:
        for name, digest in probe.PINS.items():
            tar, root = (a, "vllm-ascend-0.30.0/") if name.startswith("vllm_ascend") else (v, "vllm-0.30.0/")
            path = root + name.replace(".", "/") + ".py"
            body = tar.extractfile(path).read()
            if hashlib.sha256(body).hexdigest() != digest:
                raise ValueError("unreviewed source " + path)
            (folder / name).write_bytes(body)
            data[name.split(".")[-1]] = ast.parse(body)
        ep = {}
        exec(source(v, "ep_weight_filter.py"), ep)
    return data, ep


def function(tree, name, env, cls=None):
    body = tree.body if cls is None else next(n.body for n in tree.body if isinstance(n, ast.ClassDef)
                                             and n.name == cls)
    node = next(n for n in reversed(body) if isinstance(n, ast.FunctionDef) and n.name == name)
    assert not node.decorator_list
    exec(compile(ast.Module(body=[node], type_ignores=[]), name, "exec"), env)
    return env[name]


def simulate_destinations(trees, local):
    """Real map lookup, wrapper, weight_loader and dispatcher. Stand-in tables only."""
    rows = [n - min(local) if n in local else -1 for n in range(384)]
    calls = []

    class Table:
        def tolist(self):
            return rows

        def __getitem__(self, index):
            calls.append(index)
            return NS(item=lambda: rows[index])

    class Manager:
        _expert_map = expert_map = Table()
        map_global_to_local = function(trees["expert_map_manager"], "map_global_to_local", {}, "ExpertMapManager")

    class Routed:
        expert_map_manager = Manager()
        quant_config = NS(get_name=lambda: "ascend")
        quant_method = NS(use_global_sf=True)
        _map_global_expert_id_to_local_expert_id = function(
            trees["routed_experts"], "_map_global_expert_id_to_local_expert_id", {}, "RoutedExperts")
        weight_loader = function(trees["routed_experts"], "weight_loader", {}, "RoutedExperts")

    ms = trees["modelslim_config"]
    rename = next(ast.literal_eval(n.value) for n in ms.body if isinstance(n, ast.Assign)
                  and getattr(n.targets[0], "id", "") == "_MOE_WEIGHT_LOADER_NAME_MAP")
    wrapper = function(ms, "_make_modelslim_moe_weight_loader",
                       dict(wraps=wraps, _MOE_WEIGHT_LOADER_NAME_MAP=rename))
    params = {}
    for layer in range(40):
        callback = wrapper(Routed().weight_loader)
        for proj in ("w13", "w2"):
            for suffix in ("weight_scale", "weight_offset", "scale_bias"):
                name = f"model.layers.{layer}.mlp.experts.routed_experts.{proj}_{suffix}"
                params[name] = NS(weight_loader=callback)
    mapping = [(f"experts.routed_experts.{p}_", f"experts.{i}.{w}.", i, s)
               for i in range(384) for p, w, s in (("w13", "gate_proj", "w1"), ("w2", "down_proj", "w2"),
                                                   ("w13", "up_proj", "w3"))]
    class Language(NS):
        pass
    llm = Language(num_redundant_experts=0, config=NS(n_routed_experts=384, num_hidden_layers=40,
                   num_attention_heads=64), named_parameters=params.items, get_expert_mapping=lambda: mapping, model=None)
    probe.verify_maps(llm, local, Routed, Manager, callback.__code__)
    env = dict(get_ascend_config=lambda: NS(mix_placement=False),
               fused_moe_make_expert_params_mapping=lambda *a, **kw: mapping,
               get_tensor_model_parallel_rank=lambda: 0, get_tensor_model_parallel_world_size=lambda: 8,
               get_spec_layer_idx_from_weight_name=lambda *a: None, is_pp_missing_parameter=lambda *a: False,
               typing=typing, Callable=Callable)
    dispatch = function(trees["model"], "_load_model_weights", env, "AscendDeepseekV41LLMForCausalLM")
    return llm, dispatch, calls, params, Routed, Manager, wrapper


def simulated_modules(folder, model, routed, manager, wrapper):
    modules = {name: NS(__file__=str(folder / name)) for name in probe.PINS}
    modules["vllm_ascend.ascend_config"] = NS(get_ascend_config=lambda: NS(
        mix_placement=False, eplb_config=NS(dynamic_eplb=False, expert_map_path=None)))
    modules["vllm_ascend.models.deepseek_v41.model"].AscendDeepseekV41LLMForCausalLM = type(model.language_model)
    modules["vllm_ascend.models.deepseek_v41.vl_model"].AscendDeepseekV41ForCausalLM = type(model)
    modules["vllm_ascend.quantization.configs.modelslim_config"]._make_modelslim_moe_weight_loader = wrapper
    modules["vllm.model_executor.layers.fused_moe.routed_experts"].RoutedExperts = routed
    modules["vllm.model_executor.layers.fused_moe.expert_map_manager"].ExpertMapManager = manager
    return modules


def replay(ascend, vllm, index, folder):
    if not __debug__:
        raise RuntimeError("run without -O")
    trees, ep = read_sources(ascend, vllm, folder)
    raw = index.read_bytes()
    if len(raw) != 18068587 or hashlib.sha256(raw).hexdigest() != probe.INDEX_SHA:
        raise ValueError("unexpected checkpoint index")
    weights = json.loads(raw)["weight_map"]
    by_file = defaultdict(list)
    for key, path in weights.items():
        by_file[path].append(key)
    assert set(by_file) == set(probe.FILES)
    # Keep the original iterator's global references so the real scoped hook runs.
    utils = ModuleType("replay_weight_utils")
    paths = [str(index.parent / f) for f in reversed(probe.FILES)]
    prefetch = []
    env = vars(utils)
    env.update(os=os, re=re, DEFAULT_SAFETENSORS_PREFETCH_NUM_THREADS=1,
               DEFAULT_SAFETENSORS_PREFETCH_BLOCK_SIZE=16 << 20, _BAR_FORMAT="",
               _get_fs_type=lambda _: "epc", _get_checkpoints_size_bytes=lambda _: 1,
               _get_available_ram_bytes=lambda: 2, logger=NS(info_once=lambda *args: None),
               _prefetch_all_checkpoints=lambda paths, **kw: prefetch.append(paths),
               tqdm=lambda items, **kw: items, enable_tqdm=lambda _: False,
               safe_open=lambda path, **kw: nullcontext(NS(keys=lambda: by_file[Path(path).name],
                                                         get_tensor=lambda name: name)),
               should_skip_weight=ep["should_skip_weight"])
    function(trees["weight_utils"], "_natural_sort_key", env)
    iterator = function(trees["weight_utils"], "safetensors_weights_iterator", env)

    class Loader:
        enable_weights_track = None
        load_config = NS(safetensors_load_strategy="prefetch")

        def get_all_weights(self, config, model):
            yield from iterator(paths, False, "prefetch", self.local_expert_ids)

    default = NS(DefaultModelLoader=Loader)
    original = Loader.get_all_weights, utils.safe_open
    for rank in range(16):
        local = ep["compute_local_expert_ids"](384, 16, rank)
        p = NS(data_parallel_rank=rank // 8, data_parallel_size=2, data_parallel_size_local=1,
               tensor_parallel_size=8, pipeline_parallel_size=1, prefill_context_parallel_size=1,
               decode_context_parallel_size=1, enable_expert_parallel=True, enable_ep_weight_filter=True,
               enable_eplb=False, expert_placement_strategy="linear")
        worker = NS(model_config=NS(model=str(index.parent), quantization="ascend"), local_rank=rank % 8,
                    kv_transfer_config=NS(kv_role="kv_producer"), parallel_config=p, use_v2_model_runner=False,
                    vllm_config=NS(speculative_config=None))
        loader = Loader()
        loader.local_expert_ids = local
        run = probe.Probe(worker, "auto")
        llm, dispatch, calls, params, routed, manager, wrapper = simulate_destinations(trees, local)
        model = NS(language_model=llm)
        modules = simulated_modules(folder, model, routed, manager, wrapper)
        with patch.dict(sys.modules, modules), probe.observe(run, default, utils):
            got = list(loader.get_all_weights(worker.model_config, model))
            assert run.mode == "aux", run.reason
            if rank == 0:
                # Even a single contradictory EP entry must disable the extension.
                manager.expert_map.tolist()[-1] = 0
                fallback = probe.Probe(worker, "auto")
                fallback.configure(loader, model, index.parent)
                assert fallback.local is None and fallback.reason == "expert_map"
                manager.expert_map.tolist()[-1] = -1
        assert original == (Loader.get_all_weights, utils.safe_open)
        assert prefetch.pop() == [str(index.parent / f) for f in probe.FILES]
        expected, removed = [], []
        for file in probe.FILES:
            for key in by_file[file]:
                if ep["should_skip_weight"](key, local):
                    continue
                parts = key.split(".")
                if parts[0] == "layers" and parts[2:4] == ["ffn", "experts"] and int(parts[4]) not in local:
                    removed.append(key)
                else:
                    expected.append((key, key))
        assert got == expected and len(removed) == run.aux == 129600
        assert len(run.files) == 83 and run.seen == 187076 and run.kept == len(got)
        assert sum(".ffn.experts." in k and k.startswith("layers.") for k, _ in got) == 11520
        assert run.files[56][-1] == (2844 if rank == 11 else 0)
        assert run.files[71][-1] == (2844 if rank == 14 else 0)
        # All removed keys must return False before touching a tensor. No
        # shape, data, or storage is available on the sentinel object.
        for key in removed:
            _, layer, _, _, expert, shard, suffix = key.split(".")
            dest = "w2" if shard == "w2" else "w13"
            name = f"model.layers.{layer}.mlp.experts.routed_experts.{dest}_{suffix}"
            param = params[name]
            assert param.weight_loader(param, object(), name, shard, int(expert), True) is False
        assert len(calls) == len(removed)
        if rank == 0:
            calls.clear()
            dispatch(llm, ((k, object()) for k in removed))
            assert calls == [int(k.split(".")[4]) for k in removed]
        print(f"EP{rank:02d} kept={run.kept} aux={run.aux} rejected={len(calls)}")
    print("PASS: 16 ranks, 83 opens/rank, ordered retained keys, 2,073,600 remote auxiliary rejects,"
          " full EP0 remote auxiliary dispatch. No actual weights, NPU or timing claims.")
