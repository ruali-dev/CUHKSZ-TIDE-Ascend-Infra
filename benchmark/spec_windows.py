"""Offline parser for vLLM speculative decoding log windows."""

from __future__ import annotations

import re
from pathlib import Path

_STAMP = re.compile(r"^(\d{4}-\d\d-\d\d \d\d:\d\d:\d\d)\s*\|")
_FILE_D = re.compile(r"decode-\d+-(\d+)\.txt$")
_SPEC_K = 5
_METRICS = re.compile(
    r"SpecDecoding metrics:\s*Mean acceptance length:\s*([\d.]+),\s*"
    r"Accepted throughput:\s*[\d.]+ tokens/s,\s*Drafted throughput:\s*[\d.]+ tokens/s,\s*"
    r"Accepted:\s*(\d+) tokens,\s*Drafted:\s*(\d+) tokens,\s*"
    r"Per-position acceptance rate:\s*(.+?),\s*"
    r"Avg Draft acceptance rate:\s*([\d.]+)%"
)


def _parse_metrics(line: str, k: int):
    match = _METRICS.search(line)
    stamp = _STAMP.search(line)
    if not match or not stamp:
        return None
    positions_text = match.group(4).strip()
    try:
        positions = [float(value.strip()) for value in positions_text.split(",") if value.strip()]
        mean_length = float(match.group(1))
        accepted, drafted = int(match.group(2)), int(match.group(3))
        printed_rate = float(match.group(5))
    except ValueError:
        return None
    result = {
        "timestamp": stamp.group(1),
        "accepted_tokens": accepted,
        "drafted_tokens": drafted,
        "acceptance_rate": accepted / drafted if drafted else None,
        "mean_acceptance_length": mean_length,
        "position_acceptance_rates": positions,
    }
    drafts = drafted // k
    # Metrics print rates to 3 decimals. Only use counts uniquely
    # recoverable within that rounding interval for the specified width.
    counts = [round(p * drafts) for p in positions]
    result["verified"] = bool(
        drafted % k == 0
        and 0 < drafts < 1000
        and abs(100 * accepted / drafted - printed_rate) <= .050001
        and len(positions) == k and all(0 <= p <= 1 for p in positions)
        and all(abs(n / drafts - p) <= .000500001 for n, p in zip(counts, positions))
        and counts == sorted(counts, reverse=True) and sum(counts) == accepted
        and abs((1 + accepted / drafts) - mean_length) <= 0.0051
        and abs(sum(positions) - accepted / drafts) <= 0.0051
    )
    if result["verified"]:
        result["drafts"] = drafts
        result["position_counts"] = counts
    return result


def summarize(log_dir, *, k=None):
    """Return observed SpecDecoding windows grouped by decode D index.

    Window values remain individual log intervals. Repeated timestamps for a D
    are retained once, since the same interval can be echoed by multiple workers.
    """
    # Resolve at call time for the v11 report.py adapter and older K5 runs.
    k = _SPEC_K if k is None else k
    if type(k) is not int or k <= 0:
        raise ValueError("K must be a positive integer")
    root = Path(log_dir)
    by_d = {}
    for path in sorted(root.glob("*decode-*-*.txt")):
        file_match = _FILE_D.search(path.name)
        if not file_match:
            continue
        d = f"D{int(file_match.group(1))}"
        for num, line in enumerate(path.read_text(encoding="utf-8-sig", errors="replace").splitlines(), 1):
            item = _parse_metrics(line, k)
            if item is None:
                if "SpecDecoding metrics:" in line:
                    raise ValueError(f"Unrecognized window in {path.name}:{num}")
                continue
            # A timestamp denotes one aggregated logging window. Do not sum
            # duplicated worker/file copies of that same window.
            dest = by_d.setdefault(d, {})
            old = dest.get(item["timestamp"])
            if old is not None:
                if any(old[k] != v for k, v in item.items()):
                    raise ValueError("Conflicting speculative metrics within one second")
                continue
            dest[item["timestamp"]] = dict(item, file=path.name, line=num, engine=d)

    def summarize_windows(windows):
        if not windows:
            return {"windows": [], "window_count": 0, "accepted_tokens": None,
                    "drafted_tokens": None, "accepted_drafted_ratio": None}
        accepted = sum(w["accepted_tokens"] for w in windows)
        drafted = sum(w["drafted_tokens"] for w in windows)
        result = {"windows": windows, "window_count": len(windows),
                  "accepted_tokens": accepted, "drafted_tokens": drafted,
                  "accepted_drafted_ratio": accepted / drafted if drafted else None}
        if all(w["verified"] for w in windows):
            drafts = sum(w["drafts"] for w in windows)
            result["drafts"] = drafts
            result["mean_acceptance_length"] = 1 + accepted / drafts
            counts = [sum(w["position_counts"][i] for w in windows) for i in range(k)]
            result["position_counts"] = counts
            result["position_acceptance_rates"] = [n / drafts for n in counts]
        return result

    groups = {d: summarize_windows([rows[t] for t in sorted(rows)])
              for d, rows in sorted(by_d.items())}
    all_windows = [w for group in groups.values() for w in group["windows"]]
    overall = summarize_windows(all_windows)
    return {"by_d": groups, "overall": overall}
