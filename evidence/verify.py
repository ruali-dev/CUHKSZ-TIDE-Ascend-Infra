"""Recompute startup and host-call observations from anonymous per-rank values."""
import csv
import json
from pathlib import Path
from statistics import mean, median

HERE = Path(__file__).resolve().parent


def rows(name, version, count):
    with (HERE / (name + ".csv")).open(encoding="utf8", newline="") as stream:
        group = [r for r in csv.DictReader(stream) if r["release"] == version]
    assert len(group) == len({(r["node"], r["tp"]) for r in group}) == count
    return [{k: int(v) if k not in ("release", "node") else v for k, v in r.items()} for r in group]


def verify():
    if not __debug__:
        raise RuntimeError("assertions required")
    for version, events in [("v3", 2), ("v4", 0)]:
        data = rows("first-step", version, 16)
        assert all(r["step"] == 1 and r["events"] == events and r["tokens"] in (33, 34) for r in data)
        for node in ("P0", "P1"):
            calls = [r["cpu_call_us"] for r in data if r["node"] == node]
            assert len(calls) == 8
            print(version, node, "CPU first step, median s", median(calls) / 1e6)
    for version, count in (("v5", 32), ("v6", 32), ("R3", 27)):
        data = rows("loader", version, count)
        assert all(r["aux"] == 40 * (384 - 24) * 3 * 3 for r in data)
        wall = [r["wall_ms"] / 1000 for r in data]
        tables = [(r["eng1_ms"] + r["eng14_ms"]) / 1000 for r in data]
        print(version, count, "workers, load s (median/max), foreground tables median s",
              median(wall), max(wall), median(tables))
    graphs = rows("graphs", "R3", 16)
    assert all((r["package_k"], r["gate_layers"], r["swa_hook"], r["query_graphs"]) == (5,2,1,2)
               for r in graphs)
    size = [r["query_extra_bytes"] / 2**20 for r in graphs]
    print("D graphs MiB", min(size), max(size), "min free GiB", min(r["hbm_free"] for r in graphs) / 2**30)
    data = json.loads((HERE / "startup.json").read_bytes())
    times = [max(row) for row in data["v8_api_ready_s"]]
    assert times == [599, 593, 594] and max(data["r3_api_ready_s"]) == 792
    assert data["r3_warm_ranks"] == 32 and data["r3_runtime_misses"] == 0
    print("Pod to last compute API, s · v8 mean", mean(times), "R3", max(data["r3_api_ready_s"]))
    for dp in range(2):
        for idle in range(2):
            key = f"D{dp}-idle{idle}"
            r = data["last_counters"][key]
            assert r["attempts"] == r["replay"] > 0 and r["fallback"] == 0
            print(key, "last visible replay submissions", r["replay"])


if __name__ == "__main__":
    verify()
