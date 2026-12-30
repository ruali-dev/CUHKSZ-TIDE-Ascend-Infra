"""Offline checks for a staged, in-memory v12-alpha config bundle."""
from baseline import validate

import yaml

NAME = "ds41_engram_v12"
PYTHON_FILES = {"affinity.py", "fast_executor.py", "spawn_payload.py", "load_worker.py", "experimental.py"}


def check(files, k=5):
    """Validate seven staged files without writing or deploying anything."""
    if type(k) is not int or k not in (4, 5):
        raise ValueError("expected K4/K5")
    names = PYTHON_FILES | {f"prefill-k{k}.yaml", f"decode-k{k}.yaml"}
    if set(files) != names or any(not isinstance(v, bytes) for v in files.values()):
        raise ValueError("files must contain exactly the seven named byte strings")
    for name in PYTHON_FILES:
        compile(files[name], name, "exec", dont_inherit=True)
    for name, data in files.items():
        if b"ds41_engram_v11" in data or b"[ds41-v11]" in data:
            raise ValueError(f"stale v11 reference in {name}")
    for name in ("fast_executor.py", "spawn_payload.py", "load_worker.py", "experimental.py"):
        if b"[ds41-v12]" not in files[name]:
            raise ValueError(f"missing v12 log marker in {name}")
    for name in ("experimental.py", "fast_executor.py"):
        if files[name].splitlines().count(f"_PACKAGE_K = {k}".encode()) != 1:
            raise ValueError(f"wrong width in {name}")

    experimental = files["experimental.py"].decode("utf-8")
    if "class ExperimentalDWorker" not in experimental:
        raise ValueError("experimental.py must define ExperimentalDWorker")

    expected_configs = {
        f"prefill-k{k}.yaml": ("P", True, f"{NAME}.load_worker.LoadWorker"),
        f"decode-k{k}.yaml": ("D", False, f"{NAME}.experimental.ExperimentalDWorker"),
    }
    for name, (role, middleware, worker) in expected_configs.items():
        raw = files[name]
        config = yaml.safe_load(raw)
        baseline = validate()[name]
        expected = yaml.safe_load(baseline.replace(b"ds41_engram_v11.", NAME.encode() + b"."))
        if role == "D":
            expected["worker-cls"] = worker
        if config != expected:
            raise ValueError(f"config drift from v11 K{k} baseline in {name}")
        if config.get("worker-cls") != worker:
            raise ValueError(f"wrong worker class in {name}")
        if config.get("distributed-executor-backend") != f"{NAME}.fast_executor.FastExecutor":
            raise ValueError(f"wrong executor in {name}")
        if (config.get("middleware") == f"{NAME}.affinity.PrefillAffinityMiddleware") is not middleware:
            raise ValueError(f"wrong middleware in {name}")
        spec = config["speculative-config"]
        if (spec["num_speculative_tokens"] != k or spec["method"] != "dspark"
                or spec.get("enforce_eager", False) != (role == "D")
                or "kv-cache-metrics" in config or ("middleware" in config) != middleware):
            raise ValueError(f"unexpected draft or middleware in {name}")
