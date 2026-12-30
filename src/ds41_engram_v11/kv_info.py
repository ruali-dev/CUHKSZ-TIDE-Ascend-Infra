"""Observe V1 worker KV configuration without changing allocation decisions."""

from collections import Counter
import logging


_kv_logger = logging.getLogger("vllm.engram_warmup")


def _kv_layer_specs(group):
    spec = group.kv_cache_spec
    wrapped = getattr(spec, "kv_cache_specs", None)
    return list(wrapped.values()) if wrapped is not None else [spec]


def _kv_config_fields(config):
    groups = list(config.kv_cache_groups)
    specs = [spec for group in groups for spec in _kv_layer_specs(group)]
    # A group may wrap heterogeneous per-layer specs. Count each distinct
    # geometry once per group, retaining the number of groups with that geometry.
    geometries = Counter()
    for group in groups:
        shapes = sorted({
            (int(spec.block_size), int(spec.page_size_bytes))
            for spec in _kv_layer_specs(group)
        })
        shape = "+".join(f"{tokens}/{page}" for tokens, page in shapes) or "empty"
        host = "h" if getattr(group, "host_resident", False) else "d"
        geometries[f"{host}:{shape}"] += 1
    group_text = ",".join(f"{shape}*{count}" for shape, count in sorted(geometries.items())) or "none"
    tensors = list(config.kv_cache_tensors)
    # Descriptor sizes can refer to a common backing in upstream layouts.
    # The Ascend 0.30.0 V4.1 branch allocates one backing per descriptor,
    # with layers in that descriptor aliasing it.
    v41 = any(getattr(spec, "model_version", None) == "deepseek_v41" for spec in specs)
    sizes = Counter(int(tensor.size) for tensor in tensors)
    size_text = ",".join(f"{size}*{count}" for size, count in sorted(sizes.items())) or "none"
    fields = [
        f"kvblocks={int(config.num_blocks)}",
        f"kvg={group_text}",
        f"kvdesc={size_text}",
    ]
    if v41:
        device = [t for t in tensors if not getattr(t, "host_resident", False)]
        host = [t for t in tensors if getattr(t, "host_resident", False)]
        strides = Counter(int(t.block_stride) for t in device if getattr(t, "block_stride", None) is not None)
        stride_text = ",".join(f"{stride}*{count}" for stride, count in sorted(strides.items())) or "none"
        fields.extend((
            f"kvphys={sum(int(t.size) for t in device)}",
            f"kvhost={sum(int(t.size) for t in host)}",
            f"kvslot={stride_text}",
        ))
    else:
        fields.append("kvphys=unknown")
    return ";".join(fields)


def _kv_record_error(worker, exc):
    # Observation must never mask a successful worker operation.
    worker._kv_echo = "kvobserve=error"
    try:
        _kv_logger.warning("KV observation failed (%s)", type(exc).__name__)
    except Exception:
        pass


class KVInfoMixin:
    def determine_available_memory(self):
        result = super().determine_available_memory()
        try:
            self._kv_available = int(result)
            self._kv_echo = f"kvavail={self._kv_available}"
        except Exception as exc:
            _kv_record_error(self, exc)
        return result

    def initialize_from_config(self, kv_cache_config):
        result = super().initialize_from_config(kv_cache_config)
        try:
            available = getattr(self, "_kv_available", None)
            prefix = f"kvavail={available}" if available is not None else "kvavail=unknown"
            self._kv_echo = f"{prefix};{_kv_config_fields(kv_cache_config)}"
            _kv_logger.info("KV config rank=%s %s", getattr(self, "rank", "unknown"), self._kv_echo)
        except Exception as exc:
            _kv_record_error(self, exc)
        return result
