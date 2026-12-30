# SPDX-License-Identifier: Apache-2.0
"""Opt-in, instance-local D worker adapter. Importing this package changes nothing."""

from types import MethodType


class _Handle:
    def __init__(self):
        self._owned = []

    @property
    def count(self):
        return len(self._owned)

    def close(self):
        while self._owned:
            layer, method = self._owned.pop()
            if vars(layer).get("forward") is method:
                del layer.forward


def _bind(layers, layer_type, fused):
    if not layers:
        raise RuntimeError("No AscendEngram layers on the rotated decoder")
    if any(type(m) is not layer_type or "forward" in vars(m) for m in layers):
        raise RuntimeError("Expected unmodified 0.30 AscendEngram instances")

    baseline = layer_type.forward

    def forward(self, hidden_states, rows, token_mask, rotation):
        h = hidden_states
        if rotation is None or h.device.type != "npu":
            return baseline(self, h, rows, token_mask, rotation)
        n, hc, dim = h.shape
        if (
            (hc, dim) != (self.hc_mult, self.dim)
            or dim % 32 or rotation.shape != (32, 32)
            or h.stride(-1) != 1 or token_mask.shape != (n,)
            or self.q_weight.shape != (hc, dim) or self.k_weight.shape != (hc, dim)
            or any(t.device != h.device for t in (rows, rotation, token_mask, self.q_weight, self.k_weight))
        ):
            raise ValueError("Unsupported rotated Engram layout")
        kv = self.wkv(rows)
        if kv.shape != (n, (hc + 1) * dim) or kv.stride(-1) != 1 or kv.device != h.device:
            raise ValueError("Expected packed Engram keys and shared value")
        return fused(h, kv, self.q_weight, self.k_weight, rotation, token_mask, self.eps)

    handle = _Handle()
    try:
        for layer in layers:
            method = MethodType(forward, layer)
            layer.forward = method
            handle._owned.append((layer, method))
    except BaseException:
        handle.close()
        raise
    return handle


def install(runner):
    """Call only on explicit opt-in, after load and before warmup/capture."""
    if not runner.is_kv_consumer or runner.is_kv_producer:
        raise RuntimeError("Rotated gate requires a dedicated KV consumer")
    from vllm_ascend.device.hardware import AscendDeviceType
    from vllm_ascend.device.hardware_profile import get_current_hardware_profile, get_hardware_profile
    from vllm_ascend.models.deepseek_v41.engram.layer import AscendEngram

    if get_current_hardware_profile() is not get_hardware_profile(AscendDeviceType.A2):
        raise RuntimeError("This experiment targets the 910B profile only")
    root = runner.get_model()
    model = getattr(root, "language_model", root).model
    if not model.engram_rotated or model.engram_rotation.shape != (32, 32):
        raise RuntimeError("Expected rotated block32 Engram checkpoint")
    from .kernel import fused_engram_gate_a3

    layers = [m for m in model.modules() if isinstance(m, AscendEngram)]
    return _bind(layers, AscendEngram, fused_engram_gate_a3)

