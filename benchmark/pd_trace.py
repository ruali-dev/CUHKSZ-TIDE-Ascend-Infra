"""Read-only, offline P/D request tracing for archived vLLM/Mooncake logs.

Usage: python -B benchmark/pd_trace.py --logs DIR --client result.json
       python -B benchmark/pd_trace.py --logs DIR --request-id UUID

Only filename-labelled prefill/decode text snapshots are considered. A
Mooncake scheduling suffix (-8 hex digits) is kept as an internal identity.
Worker req= values can be eight-character UUID prefixes; these are accepted
only if unambiguous across the supplied IDs and full IDs in the archive.
Startup messages are observations of a replica, not request timings.
"""

import argparse
import ast
import json
import re
import sys
import uuid
from collections import defaultdict
from pathlib import Path

UUID_TEXT = r"[0-9a-fA-F]{8}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{12}"
FULL_ID = re.compile(r"chatcmpl-(" + UUID_TEXT + r")(?:-([0-9a-fA-F]{8}))?(?![\w-])")
CLIENT_ID = re.compile(r"(?:chatcmpl-)?(" + UUID_TEXT + r")\Z", re.I)
SNAPSHOT = re.compile(r"^\d{6}-(prefill|decode)-\d+-(\d+)\.txt$", re.I)
WORKER = re.compile(r"\[ds41-v\d+\] role=(kv_producer|kv_consumer) dp=(\d+) rank=(\d+) pid=(\d+)\b")
FIELDS = re.compile(r"\b([a-zA-Z_][a-zA-Z_0-9]*)=([^\s,]+)")
TRANSFER = re.compile(r"KV cache transfer for requests (\[.*?\]) took (\d+(?:\.\d+)?) ms \((\d+) ranges, (\d+) bytes\)")
TP = re.compile(r"\(Worker_DP(\d+)_TP(\d+)_EP\d+ pid=(\d+)\)")


def request_uuid(value):
    """Accept a UUID or its public chatcmpl- form, never a prefix."""
    if not isinstance(value, str):
        raise ValueError("request_id must be a UUID string")
    m = CLIENT_ID.fullmatch(value.strip())
    if not m:
        raise ValueError("request_id must be a UUID or chatcmpl-UUID")
    return str(uuid.UUID(m.group(1)))


def number(fields, key):
    value = fields.get(key, "")
    return int(value) if re.fullmatch(r"\d+", value) else None


def boolean(fields, key):
    return {"True": True, "False": False}.get(fields.get(key))


def trace(log_dir, request_ids):
    root = Path(log_dir)
    if not root.is_dir():
        raise ValueError("logs must be an existing directory")
    wanted = list(dict.fromkeys(request_uuid(r) for r in request_ids))
    if not wanted:
        raise ValueError("at least one request ID is required")

    # Full internal IDs and public IDs are separate. Never merge two internal
    # suffixes merely because they have the same public UUID.
    internals = defaultdict(set)
    prefixes = defaultdict(set)
    for r in wanted:
        prefixes[r[:8]].add(r)
    records = []
    seen = set()
    files = sorted(p for p in root.rglob("*.txt") if SNAPSHOT.fullmatch(p.name))
    for path in files:
        match = SNAPSHOT.fullmatch(path.name)
        kind = match.group(1).lower()
        replica = ("P" if kind == "prefill" else "D") + match.group(2)
        with path.open(encoding="utf-8-sig", errors="strict") as stream:
            for lineno, line in enumerate(stream, 1):
                line = line.rstrip("\r\n")
                for m in FULL_ID.finditer(line):
                    rid = m.group(1).lower()
                    internals[rid].add(m.group(0).lower())
                    prefixes[rid[:8]].add(rid)
                # Snapshot exports overlap. Deduplicate identical original
                # lines on the same replica; preserve distinct events.
                identity = (replica, line)
                if identity in seen:
                    continue
                seen.add(identity)
                source = {"file": path.relative_to(root).as_posix(), "line": lineno}
                stamp = re.match(r"\d{4}-\d\d-\d\d \d\d:\d\d:\d\d", line)
                if stamp:
                    source["time"] = stamp.group()
                rec = {"replica": replica, "source": source}
                if (re.search(r"\[pull_scheduler\.py:\d+\]", line) and "Delaying free of " in line
                        and " blocks for request " in line and kind == "prefill"):
                    m = FULL_ID.search(line)
                    if m:
                        records.append(dict(rec, type="handoff", internal=m.group().lower()))
                    continue
                t = TRANSFER.search(line)
                if t and kind == "decode" and re.search(r"\[pull_worker\.py:\d+\]", line):
                    try:
                        ids = ast.literal_eval(t.group(1))
                    except (ValueError, SyntaxError, MemoryError, RecursionError):
                        continue
                    if not isinstance(ids, list) or not ids or not all(isinstance(x, str) and FULL_ID.fullmatch(x) for x in ids):
                        continue
                    tp = TP.search(line)
                    records.append(dict(rec, type="pull", internals=[x.lower() for x in ids],
                                        rank=int(tp.group(2)) if tp else None,
                                        dp=int(tp.group(1)) if tp else None,
                                        ms=float(t.group(2)), ranges=int(t.group(3)), bytes=int(t.group(4))))
                    continue
                if ("Mooncake scheduler sending thread listening on " in line and kind == "prefill"
                        and re.search(r"\[pull_scheduler\.py:\d+\]", line)):
                    records.append(dict(rec, type="listening"))
                    continue
                w = WORKER.search(line)
                if not w:
                    continue
                role, dp, rank, pid = w.groups()
                if (kind, role) not in (("prefill", "kv_producer"), ("decode", "kv_consumer")):
                    continue
                fields = dict(FIELDS.findall(line[w.end():]))
                base = dict(rec, role=role, dp=int(dp), rank=int(rank), pid=int(pid))
                if "first_dispatch" in line and fields.get("req"):
                    records.append(dict(base, type="dispatch", req=fields["req"],
                                        c2_status=fields.get("c2_status") if fields.get("c2_status") in ("ok", "not_prefill", "failed") else None))
                elif fields.get("phase") == "runtime":
                    if "cpu_call_us" in fields:
                        records.append(dict(base, type="runtime", req=fields.get("req"),
                                            step=number(fields, "step"), tokens=number(fields, "tokens"),
                                            cpu_call_us=number(fields, "cpu_call_us"),
                                            events=number(fields, "events"), listener_ok=boolean(fields, "listener_ok"),
                                            end_ms=number(fields, "end_ms")))
                    elif "compiler_us" in fields and "key" in fields:
                        kernel = fields.get("kernel", "")
                        digest = fields["key"]
                        records.append(dict(base, type="compile", step=number(fields, "step"),
                                            compiler_us=number(fields, "compiler_us"), end_ms=number(fields, "end_ms"),
                                            disk_hit=boolean(fields, "disk_hit"),
                                            kernel_key_prefix=digest[:8] if re.fullmatch(r"[a-f0-9]{64}", digest) else None,
                                            kernel=kernel if re.fullmatch(r"[A-Za-z_][A-Za-z_0-9]*", kernel) else None))
                # No request identity on other startup or kernel lines.

    def worker_matches(req, rid):
        if not req:
            return False
        if re.fullmatch(r"[0-9a-fA-F]{8}", req):
            return (bool(internals[rid]) and req.lower() == rid[:8]
                    and prefixes[req.lower()] == {rid})
        m = FULL_ID.fullmatch(req)
        return bool(m and m.group(1).lower() == rid and
                    (not m.group(2) or m.group().lower() in internals[rid]))

    results = []
    for rid in wanted:
        identities = sorted(internals[rid])
        # P and D engines independently append scheduling suffixes. The
        # public UUID joins them, but two identities *within* either side
        # cannot be distinguished safely.
        p_ids = {r["internal"] for r in records if r["type"] == "handoff"
                 and FULL_ID.fullmatch(r["internal"]).group(1).lower() == rid}
        d_ids = {i for r in records if r["type"] == "pull" for i in r["internals"]
                 if FULL_ID.fullmatch(i).group(1).lower() == rid}
        ambiguous = len(p_ids) > 1 or len(d_ids) > 1
        result = {"request_id": rid, "internal_ids": identities,
                  "identity_ambiguous": ambiguous, "prefill": None, "decode": None,
                  "kv_pull": None, "worker_first_runtime": None,
                  "worker_later_runtime": None,
                  "worker_first_dispatch": None, "replica_listening": None,
                  }
        if ambiguous:
            results.append(result)
            continue
        p = [r for r in records if r["type"] == "handoff" and r["internal"] in p_ids]
        pulls = [r for r in records if r["type"] == "pull" and any(x in d_ids for x in r["internals"])]
        dispatch = [r for r in records if r["type"] == "dispatch" and worker_matches(r["req"], rid)]
        runtime = [r for r in records if r["type"] == "runtime" and r["step"] and worker_matches(r["req"], rid)]
        # A worker-only prefix is evidence of a worker dispatch, but cannot
        # establish a P/D handoff by itself.
        p_replicas = sorted({r["replica"] for r in p})
        d_replicas = sorted({r["replica"] for r in pulls})
        result["prefill"] = {"replicas": p_replicas, "evidence": [r["source"] for r in p]} if p else None
        result["decode"] = {"replicas": d_replicas, "evidence": [r["source"] for r in pulls]} if pulls else None

        def public_record(r):
            return {k: v for k, v in r.items() if k not in ("type", "req", "role", "internal", "internals")}

        if pulls:
            single = [r for r in pulls if len(r["internals"]) == 1]
            shared = [r for r in pulls if len(r["internals"]) != 1]
            result["kv_pull"] = {"single_request_events": [public_record(r) for r in single],
                                 "max_single_request_ms": max((r["ms"] for r in single), default=None),
                                 "shared_batch_events": [public_record(r) for r in shared]}
        if dispatch:
            result["worker_first_dispatch"] = [public_record(r) for r in dispatch]
        if runtime:
            enriched = []
            for r in runtime:
                item = public_record(r)
                end, cpu = r["end_ms"], r["cpu_call_us"]
                candidates = []
                if end is not None and cpu is not None:
                    for c in records:
                        if c["type"] != "compile" or any(c[k] != r[k] for k in ("replica", "role", "dp", "rank", "pid", "step")):
                            continue
                        if c["end_ms"] is None or not end * 1000 - cpu <= c["end_ms"] * 1000 <= end * 1000:
                            continue
                        if c["compiler_us"] is None or c["end_ms"] * 1000 - c["compiler_us"] < end * 1000 - cpu:
                            continue
                        # Reject a compile if another runtime summary on the
                        # same worker could contain it, including unknown IDs.
                        owners = [s for s in records if s["type"] == "runtime"
                                  and all(s[k] == c[k] for k in ("replica", "role", "dp", "rank", "pid", "step"))
                                  and s["end_ms"] is not None and s["cpu_call_us"] is not None
                                  and s["end_ms"] * 1000 - s["cpu_call_us"] <= c["end_ms"] * 1000 <= s["end_ms"] * 1000]
                        if len(owners) == 1:
                            candidates.append(public_record(c))
                item["compile_events_in_cpu_interval"] = candidates if candidates or r["events"] == 0 else None
                item["compile_event_count_matches"] = (len(candidates) == r["events"]
                    if r["events"] is not None else None)
                enriched.append(item)
            result["worker_first_runtime"] = [r for r in enriched if r["step"] == 1] or None
            result["worker_later_runtime"] = [r for r in enriched if r["step"] > 1] or None
        observed_replicas = set(p_replicas) | set(d_replicas) | {r["replica"] for r in runtime + dispatch}
        listeners = [r for r in records if r["type"] == "listening" and r["replica"] in observed_replicas]
        if listeners:
            result["replica_listening"] = [{"replica": r["replica"], "source": r["source"]} for r in listeners]
        # Compile lines without an attributable interval are deliberately not
        # attributed to this request. Null does not mean zero events.
        results.append(result)
    return {"requests": results, "snapshot_files": len(files),
            "notes": ["Worker short IDs require a unique UUID prefix in the supplied archive.",
                      "Compile events are linked only by worker identity, step and CPU interval; parallel durations are never summed.",
                      "Listening observations are replica startup evidence, not proof of request-time health.",
                      "Shared batch pull times are not individual request times; missing evidence is null."]}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--logs", required=True, help="Explicit archive directory")
    parser.add_argument("--client", action="append", default=[], metavar="JSON", help="Client result JSON; repeatable")
    parser.add_argument("--request-id", action="append", default=[], metavar="UUID", help="Public request UUID; repeatable")
    args = parser.parse_args(argv)
    try:
        ids = list(args.request_id)
        for client in args.client:
            with open(client, encoding="utf-8-sig") as stream:
                data = json.load(stream)
            if not isinstance(data, dict) or not data.get("request_id"):
                raise ValueError("client JSON must be an object with request_id")
            ids.append(data["request_id"])
        report = trace(args.logs, ids)
    except (ValueError, OSError, UnicodeError) as exc:
        print("pd_trace: " + str(exc), file=sys.stderr)
        return 2
    json.dump(report, sys.stdout, indent=2, ensure_ascii=True)
    print()
    return 0


if __name__ == "__main__":
    sys.exit(main())
