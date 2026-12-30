"""Read the paired cumulative counters emitted by Affinity v1.1 locally.

Only complete, structured monitor lines are considered. A reset, resync,
warning or inconsistent sequence invalidates the pair until two fresh
baseline records arrive. No log content or process identifiers are returned.
"""

import os
from pathlib import Path
import re


_HEADER = re.compile(
    rb"^.*?\(ApiServer_\d+ pid=(\d+)\) (?:INFO|WARNING) .*?"
    rb"\[affinity\.py:\d+\] prefix_cache_v1 (.*?)\r?\n$"
)
_RECORD = re.compile(
    rb"engine=([01]) queries=(\d{1,20}) hits=(\d{1,20}) "
    rb"delta_queries=(\d{1,20}) delta_hits=(\d{1,20}) "
    rb"reset=([01]) baseline=([01])(?: resync=([01]))?"
)
_START = re.compile(
    rb"version=1\.1 pid=(\d+) api=\d+ interval_s=\d+(?:\.\d+)? residency=[01]"
)


def read_prefix_log(path: Path) -> dict | None:
    """Return totals since the latest trustworthy paired baseline, or None.

    An unterminated final line is ignored until the next read. Percent is in
    the range 0–100 and is None when no queries have occurred.
    """
    previous = {}
    last_records = {}
    totals = [0, 0]  # queries, hits
    pid = None
    paired = False

    def clear():
        nonlocal paired
        previous.clear()
        last_records.clear()
        totals[:] = [0, 0]
        paired = False

    try:
        with Path(path).open("rb") as stream:
            before = os.fstat(stream.fileno())
            for line in stream:
                if b"prefix_cache_v1" not in line or not line.endswith(b"\n"):
                    continue
                header = _HEADER.fullmatch(line)
                if not header:
                    # An unrelated line mentioning the marker is not a record.
                    continue
                current_pid, body = header.groups()
                if current_pid != pid:
                    clear()
                    pid = current_pid
                start = _START.fullmatch(body)
                if start:
                    clear()
                    if start.group(1) != pid:
                        pid = None
                    continue
                record = _RECORD.fullmatch(body)
                if not record:
                    # Includes monitor warnings and unsupported versions.
                    clear()
                    continue
                engine = int(record[1])
                q, h, dq, dh, reset, baseline = map(int, record.groups()[1:7])
                resync = record[8] is not None
                signature = (q, h, dq, dh, reset, baseline, resync)
                if last_records.get(engine) == signature:
                    continue
                if h > q or dh > dq or reset or resync:
                    clear()
                    continue
                if baseline:
                    if dq or dh:
                        clear()
                        continue
                    if paired or engine in previous:
                        clear()
                    previous[engine] = (q, h)
                    last_records[engine] = signature
                    paired = len(previous) == 2
                    continue
                if not paired or engine not in previous or not dq:
                    clear()
                    continue
                old_q, old_h = previous[engine]
                if q < old_q or h < old_h or (q - old_q, h - old_h) != (dq, dh):
                    clear()
                    continue
                totals[0] += dq
                totals[1] += dh
                previous[engine] = (q, h)
                last_records[engine] = signature
            after = os.fstat(stream.fileno())
            if (before.st_size, before.st_mtime_ns) != (after.st_size, after.st_mtime_ns):
                return None
    except (OSError, ValueError):
        return None
    if not paired:
        return None
    queries, hits = totals
    return {
        "hits": hits,
        "queries": queries,
        "pct": 100.0 * hits / queries if queries else None,
        "at": after.st_mtime,
        "source": "prefix_cache_v1",
    }
