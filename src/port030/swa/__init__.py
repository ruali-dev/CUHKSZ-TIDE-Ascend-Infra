# SPDX-License-Identifier: Apache-2.0
"""Opt-in V1 FULL causal SWA metadata preparation for the 0.30 A2 worker."""

import hashlib
import inspect
from functools import wraps

_BUILD_SHA256 = "246744207764c983bb89761de11e2808730f6da5e625f843f36d4f361ee7d767"


def _matches(build):
    return (
        not hasattr(build, "__wrapped__")
        and hashlib.sha256(inspect.getsource(build).encode()).hexdigest() == _BUILD_SHA256
    )


def _prepare(builder, common, opts, api, launch, torch):
    shared = opts.get("common_v41_metadata")
    batch = opts.get("common_v41_batch_metadata")
    if (
        opts.get("full_graph_mode") is not True
        or getattr(common, "causal", None) is not True
        or type(shared) is not dict or type(batch) is not dict or shared is batch
        or builder._cache_kind != "swa" or builder._uses_a5_packed_cache
        or api.get_kv_cache_compression_ratio(builder.kv_cache_spec) != 1
    ):
        return
    page = api.get_storage_block_size(builder.kv_cache_spec)
    coord_key = f"slot:coordinates:c1:b{page}"
    flat_key = f"slot:flat:c1:b{page}"
    if shared.get(coord_key) is not None and shared.get(flat_key) is not None:
        return
    slots = common.slot_mapping
    coords, flat = builder._slot_mapping_2d, builder._flat_slot_mapping
    n = getattr(common, "num_input_tokens", None)
    if (
        type(n) is not int or n <= 0 or type(page) is not int or page <= 0
        or slots.device.type != "npu" or coords.device != slots.device or flat.device != slots.device
        or slots.ndim != 1 or slots.dtype not in (torch.int32, torch.int64)
        or coords.ndim != 2 or coords.shape[1] != 2 or coords.dtype != torch.int32
        or flat.ndim != 1 or flat.dtype != torch.int64
        or not coords.is_contiguous() or not flat.is_contiguous()
        or min(slots.shape[0], coords.shape[0], flat.shape[0]) < n
    ):
        return
    coordinates, flat_view = coords[:n], flat[:n]
    launch(slots, coordinates, flat_view, page)
    shared[coord_key], shared[flat_key] = coordinates, flat_view


class _Hook:
    def __init__(self, cls, config, prepare):
        original = cls.build

        @wraps(original)
        def build(builder, common_prefix_len, common_attn_metadata, fast_build=False, **kwargs):
            if type(builder) is cls and builder.vllm_config is config and not fast_build:
                prepare(builder, common_attn_metadata, kwargs)
            return original(builder, common_prefix_len, common_attn_metadata, fast_build, **kwargs)

        self.cls, self.original, self.installed = cls, original, build
        cls.build = build

    def close(self):
        if self.cls.build is self.installed:
            self.cls.build = self.original


def install(runner):
    """Install after load_model, before KV initialization. One runner per process."""
    if not runner.is_kv_consumer or runner.is_kv_producer:
        raise RuntimeError("SWA slots require a dedicated KV consumer")
    import torch
    from vllm_ascend.attention import dsa_v41 as api
    from vllm_ascend.device.hardware import AscendDeviceType
    from vllm_ascend.device.hardware_profile import get_current_hardware_profile, get_hardware_profile
    from vllm_ascend.worker.model_runner_v1 import NPUModelRunner

    if type(runner) is not NPUModelRunner or get_current_hardware_profile() is not get_hardware_profile(AscendDeviceType.A2):
        raise RuntimeError("SWA slots require an A2 V1 NPUModelRunner")
    cls = api.AscendDSAV41MetadataBuilder
    if not _matches(cls.build):
        raise RuntimeError("Unexpected or already wrapped 0.30 AscendDSAV41MetadataBuilder.build")
    from .kernel import launch

    return _Hook(cls, runner.vllm_config, lambda b, c, opts: _prepare(b, c, opts, api, launch, torch))
