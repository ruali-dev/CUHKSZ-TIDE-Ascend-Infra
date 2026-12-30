"""Build a single upload file from frozen Affinity v1 and the monitor sources."""

from hashlib import sha256
from pathlib import Path


HERE = Path(__file__).resolve().parents[1] / "src/monitor"
V1 = HERE.parent / "ds41_engram_v11" / "affinity.py"
V1_HASH = "0f813011718e870d3044ac4d54d82e7d05ebd46e06ae652deca47eed8710ea06"
HOOK = b'    async def __call__(self, scope, receive, send):\n'
LIFESPAN = (
    b'        if scope["type"] == "lifespan":\n'
    b'            return await _monitor_lifespan(self.app, scope, receive, send)\n'
)
RESIDENCE = b"kv-cache-metrics: true\nkv-cache-metrics-sample: 0.01\n"


def candidate():
    base = V1.read_bytes()
    if sha256(base).hexdigest() != V1_HASH or base.count(HOOK) != 1:
        raise ValueError("unreviewed v1 middleware")
    raw = base.replace(HOOK, HOOK + LIFESPAN)
    for name in ("prefix_monitor.py", "service.py"):
        raw += b"\n\n# ---- " + name.encode() + b" ----\n" + (HERE / name).read_bytes()
    compile(raw, "affinity.py", "exec", dont_inherit=True)
    return raw


def overlay(files, *, residence=False):
    """Take a flat compact package (str -> bytes), preserving all worker edits."""
    if files["affinity.py"] != V1.read_bytes():
        raise ValueError("unexpected Affinity base, refusing to overwrite")
    prefill = files["prefill-k4.yaml"]
    marker = b".affinity.PrefillAffinityMiddleware"
    if prefill.count(marker) != 1 or marker in files["decode-k4.yaml"]:
        raise ValueError("expected P-only middleware")
    result = dict(files, **{"affinity.py": candidate()})
    if residence:
        if b"kv-cache-metrics" in prefill:
            raise ValueError("KV metrics already configured")
        result["prefill-k4.yaml"] = prefill.rstrip(b"\n") + b"\n" + RESIDENCE
    return result
