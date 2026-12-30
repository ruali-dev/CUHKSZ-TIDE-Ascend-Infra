"""CPU metadata replay of pinned v0.30.0 functions, without vLLM or a device.

Tensors are names. Parameter destinations are simulated, NOT evidence that
the device model has those parameters or that its loaded bytes are correct.
"""
from __future__ import annotations

import argparse
import ast
from collections import defaultdict
from contextlib import contextmanager, nullcontext
import hashlib
import json
import os
from pathlib import Path
import re
import sys
import tarfile
from types import SimpleNamespace as NS
import typing

UPSTREAM_PATH = "vllm-0.30.0/vllm/model_executor/model_loader/ep_weight_filter.py"
UPSTREAM_SHA256 = "a4bb08ae4f39efbff778943a434e51ce732c47a29edcd17c229a53a2c26776d3"
from ds41_engram_v11 import load_probe
V = "vllm-0.30.0/vllm/"
A = "vllm-ascend-0.30.0/vllm_ascend/"
IO = V + "model_executor/model_loader/weight_utils.py"
SPEC = A + "patch/platform/patch_speculative_config.py"
DRAFT = A + "models/deepseek_v41/dspark.py"
PINS = {
    UPSTREAM_PATH: UPSTREAM_SHA256,
    IO: load_probe.PINS["vllm.model_executor.model_loader.weight_utils"],
    SPEC: "afdb32f354469434384a3ac71202f242c5be10d5b31663fc9b27c9ce548a7793",
    DRAFT: "fcee256905928917154d8dac94d6611bb83d02da441e8aa154a525ef51e6a601",
}


def require(condition, message):
    if not condition:
        raise ValueError(message)


def functions(archive, path, names, env, cls=None):
    data = archive.extractfile(path).read()
    require(hashlib.sha256(data).hexdigest() == PINS[path], path)
    nodes = ast.parse(data).body
    if cls:
        nodes = next(n.body for n in nodes if isinstance(n, ast.ClassDef) and n.name == cls)
    funcs = [n for n in nodes if isinstance(n, ast.FunctionDef) and n.name in names]
    require({n.name for n in funcs} == set(names), "missing pinned function")
    exec(compile(ast.Module(body=funcs, type_ignores=[]), path, "exec"), env)


class Config(NS):
    def update(self, values):
        vars(self).update(values)


def normalized(env, raw, nested):
    # Only the Ascend normalization function is real. Simulate HF containers,
    # the model registry and the vLLM dataclass around it.
    if nested:
        text = Config(**raw["text_config"])
        hf = Config(model_type=raw["model_type"], text_config=text)
    else:
        # vLLM's own V4.1 config promotes text fields onto the root.
        hf = text = Config(**{**raw["text_config"], "model_type": raw["model_type"]})
    cfg = NS(hf_config=hf, model_arch_config=NS(num_experts=text.n_routed_experts),
             registry=NS(inspect_model_cls=lambda names, _: (None, names[0])))
    env["_normalize_deepseek_dspark_draft"](cfg)
    require((cfg._architecture, cfg.model_arch_config.num_experts, text.n_routed_experts,
             text.num_experts_per_tok, text.n_mtp_layers, text.dspark_block_size,
             text.num_hidden_layers, text.num_attention_heads, text.dspark_target_layer_ids)
            == ("DeepseekV41DSparkModel", 128, 128, 3, 3, 5, 40, 64, [37, 38, 39]),
            "unexpected draft config")
    return text


def load_source(directory):
    noop = lambda *args, **kwargs: None
    env = dict(re=re, typing=typing, _BAR_FORMAT="", _EXPERT_ID_RE=re.compile(r"\.experts\.(\d+)\."),
               DEFAULT_SAFETENSORS_PREFETCH_NUM_THREADS=1,
               DEFAULT_SAFETENSORS_PREFETCH_BLOCK_SIZE=16 << 20,
               _natural_sort_key=lambda name: name, _get_fs_type=lambda _: "nfs",
               _get_checkpoints_size_bytes=lambda _: 100, _get_available_ram_bytes=lambda: 200,
               logger=NS(info_once=noop, warning_once=noop), enable_tqdm=lambda _: False,
               tqdm=lambda files, **kwargs: files, torch=NS(no_grad=nullcontext),
               get_tensor_model_parallel_world_size=lambda: 8, enable_dsa_cp=lambda: False,
               process_eagle_weight=noop, default_weight_loader=noop,
               is_deepseek_v41=lambda cfg: cfg.model_type == "deepseek_v41",
               replace=lambda base, **updates: NS(**{**vars(base), **updates}))
    with tarfile.open(directory / "v.tar.gz") as v, tarfile.open(directory / "a.tar.gz") as a:
        functions(v, UPSTREAM_PATH, ["compute_local_expert_ids", "parse_expert_id",
                                     "should_skip_weight"], env)
        functions(v, IO, ["safetensors_weights_iterator"], env)
        functions(a, SPEC, ["_normalize_deepseek_dspark_draft"], env)
        methods = ["load_weights", "_remap_checkpoint_name", "_remap_dspark_name"]
        functions(a, DRAFT, methods, env, "DSparkDeepseekV41ForCausalLM")
    env["draft"] = type("Draft", (), {key: env[key] for key in methods})
    return env


def relevant(key):
    # Preserve both rotation paths, including the original order of aliases.
    return key.startswith("mtp.") or key in {
        "embed.weight", "head.weight", "hc_head_fn", "hc_head_base", "hc_head_scale"}


def iterate(env, files, local, strategy):
    seen, scheduled = [], []

    @contextmanager
    def opened(name, framework):
        require(framework == "pt", "unexpected framework")
        seen.append(name)
        yield NS(keys=files[name].__iter__, get_tensor=lambda key: key)

    env.update(safe_open=opened, _prefetch_all_checkpoints=lambda paths, **kw: scheduled.extend(paths))
    stream = env["safetensors_weights_iterator"](list(files), False, strategy, local)
    keys = [key for key, _ in stream]
    require(seen == sorted(files), "unexpected shard order")
    require(scheduled == (seen if strategy == "prefetch" else []), "unexpected prefetch")
    return keys


def writes(env, text, keys, rank, rotation):
    # Record calls from the original load_weights. Mock the plain, stacked,
    # routed and attn_sink destinations, bypassing all tensor arithmetic.
    out = []
    mapping = [(f"experts.routed_experts.{dest}_", f"experts.{i}.{proj}.", i, shard)
               for i in range(128) for dest, proj, shard in
               (("w13", "gate_proj", "w1"), ("w2", "down_proj", "w2"), ("w13", "up_proj", "w3"))]
    obj = env["draft"]()
    obj.config = text
    obj.model = NS(num_dspark_layers=3, get_expert_mapping=lambda: mapping)
    obj.rotation_path = rotation
    env["get_tensor_model_parallel_rank"] = lambda: rank % 8

    def destination(name):
        def load(param, src, *args, **kwargs):
            out.append((name, src, args, kwargs))
            return True
        return NS(weight_loader=load, copy_=lambda src: out.append((name, src)))

    def parameters():
        for k in keys:
            if not relevant(k) or k.endswith(".bias_vl"):
                continue
            name = obj._remap_dspark_name(k)
            if not name:
                name = {"embed.weight": "model.embed_tokens.weight", "head.weight": "lm_head.weight"}.get(k)
            if not name:
                continue
            if ".experts." in name:
                dest, source, _, _ = next(m for m in mapping if m[1] in name)
                name = name.replace(source, dest)
            else:
                name = re.sub(r"\.(gate|up)_proj\.", ".gate_up_proj.", name)
            yield name, destination(name)

    obj.named_parameters = parameters

    class Symbol(str):
        def __getitem__(self, idx):
            return (str(self), idx.start, idx.stop)

    loaded = obj.load_weights((k, Symbol(k)) for k in keys)
    return out, loaded
