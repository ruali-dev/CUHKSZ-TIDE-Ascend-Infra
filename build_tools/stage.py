"""Assemble one pinned K5 or K4 package in memory without modifying v11."""
import ast
from hashlib import sha256
from pathlib import Path
import re
from textwrap import indent

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
PORT = ROOT / "src/port030"
from baseline import NAME as BASELINE_NAME, validate
from compact import compact
import middleware

AFFINITY_SHA256 = "855b3e8baef4ca1c3aeff31b26cc592690556db96fd87988019af9f44c34ea47"
NAME = "ds41_engram_v12"
PINS = {
    "__init__.py": "c46aa2c55193a079e83e2bb91d495d7620ef44464bdec218b7660b7b6effd1ac",
    "query.py": "cd6f08025a40201700e4da040437d7bea6ea02ef82646520da744a73c0082a9f",
    "gate/__init__.py": "7fc27b122514026b540cc8c2b9827a8edb09903e3cabe5070e3b1278bd22006c",
    "gate/kernel.py": "e55246d3fd89c167baaa3032c0f6e3de45f9e5d14dc97eb3523dbcccc645802a",
    "swa/__init__.py": "b86fd5f256182966f52cd9ac97c310c208bd1caf828f410ac8ad13828603fd01",
    "swa/kernel.py": "953f980bc18c1a91725534708ef1bea7ad1e8a64aac644bd9f02dec5e1e008e3",
}
BASE = NAME + ".load_worker.LoadWorker"
EXPERIMENT = NAME + ".experimental.ExperimentalDWorker"


def once(text, old, new):
    if text.count(old) != 1:
        raise ValueError(f"unexpected number of matches for {old!r}")
    return text.replace(old, new)


def source(name):
    data = (PORT / name).read_bytes()
    if sha256(data).hexdigest() != PINS[name]:
        raise ValueError("review port030 changes before staging: " + name)
    return f"# ---- port030/{name} ----\n" + data.decode("utf8")


def local(name):
    return (ROOT / "src/experimental" / name).read_text("utf8")


def switches(k):
    return f"_PACKAGE_K = {k}\n" + local("switches.py")


def experimental(k):
    # The campus file picker has a flat mount. Keep real source locations
    # for inspect/Triton. No runtime unpacking, import hooks or synthetic files.
    parts = [switches(k), "_FEATURES = _v12_options()"]
    mixin = source("__init__.py")
    for feature, kernel in (("gate", "fused_engram_gate_a3"), ("swa", "launch")):
        adapter = source(feature + "/__init__.py")
        adapter = once(adapter, f"    from .kernel import {kernel}\n", "")
        adapter = once(adapter, "def install(runner):", f"def _install_{feature}(runner):")
        if feature == "gate":
            adapter = re.sub(r"\b_bind\b", "_bind_gate", adapter)
        mixin = once(mixin, f"                from . import {feature}\n", "")
        mixin = once(mixin, f"{feature}.install(runner)", f"_install_{feature}(runner)")
        # Keep tl.constexpr annotations concrete and avoid even JIT decoration
        # of a disabled kernel. Both kernels retain upstream SPDX notices.
        parts.append(f'if "{feature}" in _FEATURES:\n' + indent(source(feature + "/kernel.py"), "    "))
        parts.append(adapter)
    query = once(source("query.py"), "from __future__ import annotations", "import __future__")
    query = once(query, '"<port030:verified-draft>", "exec")',
                 '"<port030:verified-draft>", "exec", flags=__future__.annotations.compiler_flag)')
    mixin = once(mixin, "                from .query import QueryGraph\n", "")
    parts.extend((query, mixin, local("worker_tail.py")))
    text = "\n\n".join(parts)
    names = [n.name for n in ast.parse(text).body if isinstance(n, (ast.FunctionDef, ast.ClassDef))]
    if len(names) != len(set(names)):
        raise ValueError("colliding helper names")
    return text.encode("utf8")


def candidate(k=5):
    if type(k) is not int or k not in (4, 5):
        raise ValueError("expected K5 or K4")
    sources = validate()
    files = compact(sources, k=k)
    # Rebase the generated outputs only. Both the original v11 sources and
    # the separately pinned Affinity artifact must remain byte-identical.
    for name, raw in files.items():
        if name != "affinity.py":
            files[name] = raw.replace(BASELINE_NAME.encode(), NAME.encode()).replace(
                b"[ds41-v11]", b"[ds41-v12]").replace(b"v11 phase measurements", b"v12 phase measurements")
    files["experimental.py"] = experimental(k)
    ex = files["fast_executor.py"].decode("utf8")
    ex = once(ex, f'if p.worker_cls != "{BASE}":',
              f'if p.worker_cls not in ("{BASE}", "{EXPERIMENT}"):')
    ex = once(ex, "        _handshakes.close()",
              "        _handshakes.close()\n        _v12_isolate(self.vllm_config)")
    files["fast_executor.py"] = "\n\n".join((ex, switches(k), local("cache.py"))).encode("utf8")
    decode = f"decode-k{k}.yaml"
    files[decode] = once(files[decode], BASE.encode(), EXPERIMENT.encode())
    return files


def with_affinity(files, expected_sha256):
    # The expected value comes from the separate release handoff, never from
    # rehashing the current file or auto-accepting a working-directory manifest.
    if not re.fullmatch("[0-9a-fA-F]{64}", expected_sha256):
        raise ValueError("require the supplied Affinity v1.1 SHA-256")
    raw = middleware.candidate()
    if sha256(raw).hexdigest() != expected_sha256.lower():
        raise ValueError("Affinity v1.1 digest mismatch")
    compile(raw, "affinity.py", "exec", dont_inherit=True)
    if raw == files["affinity.py"]:
        raise ValueError("expected a distinct Affinity v1.1 artifact")
    return {**files, "affinity.py": raw}


def release(k=5):
    files = candidate(k)
    result = with_affinity(files, AFFINITY_SHA256)
    if {n for n in files if files[n] != result[n]} != {"affinity.py"}:
        raise ValueError("unexpected side effects of middleware integration")
    return result
