"""Read the maintained baseline without any historical release or framework."""
from pathlib import Path

from compact import BOOT, WORKER

ROOT = Path(__file__).resolve().parents[1]
NAME = "ds41_engram_v11"


def validate():
    folder = ROOT / "src" / NAME
    names = {m + ".py" for m in BOOT + WORKER} | {"affinity.py", "fast_executor.py"}
    if {p.name for p in folder.glob("*.py")} != names:
        raise ValueError("missing or unassigned baseline module")
    files = {}
    for name in sorted(names):
        data = (folder / name).read_bytes()
        compile(data, name, "exec", dont_inherit=True)
        files[name] = data
    for side in ("prefill", "decode"):
        name = side + "-k4.yaml"
        data = (ROOT / "configs" / name).read_bytes()
        field = b"num_speculative_tokens: 4"
        if data.count(field) != 1:
            raise ValueError("expected exactly one K4 setting in " + name)
        files[name] = data
        files[side + "-k5.yaml"] = data.replace(field, field[:-1] + b"5")
    return files
