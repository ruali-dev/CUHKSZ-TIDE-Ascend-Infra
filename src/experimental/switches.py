# Inserted into FastExecutor and the D worker. No imports from vLLM or torch here.
import os
from hashlib import sha256
from pathlib import Path


def _v12_options():
    features = []
    for name in ("query", "gate", "swa"):
        key = "DS41_V12_" + name.upper()
        value = os.environ.get(key, "1")
        if value not in ("0", "1"):
            raise ValueError(f"{key} must be 0 or 1")
        if value == "1":
            features.append(name)
    return tuple(features)


def _v12_cache_id(features):
    content = Path(__file__).with_name("experimental.py").read_bytes()
    return f"ds41-v12-k{_PACKAGE_K}-" + sha256(content).hexdigest()[:16] + "-" + ("-".join(features) or "off")


def _v12_check_width(config):
    spec = config.speculative_config
    if (type(getattr(spec, "num_speculative_tokens", None)) is not int
            or spec.num_speculative_tokens != _PACKAGE_K or spec.method != "dspark"
            or getattr(spec, "num_speculative_tokens_per_batch_size", None) is not None):
        raise RuntimeError(f"Expected the paired static DSpark K{_PACKAGE_K} YAML")
