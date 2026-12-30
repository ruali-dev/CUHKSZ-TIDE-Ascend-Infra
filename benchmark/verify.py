"""Recompute the published metrics offline with Python 3.10+."""
from collections import Counter
import csv
from decimal import Decimal, ROUND_HALF_UP
import json
import math
from pathlib import Path
from statistics import median, mean
import sys

DATA = Path(__file__).resolve().parent / "data"
VERSIONS = ("v9-B", "v9-C", "v10", "v11", "v11-1M", "diag1", "diag2", "R3")


def require(condition, message):
    if not condition:
        raise ValueError(message)


def read_csv(name):
    with (DATA / f"{name}.csv").open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def read_json(name):
    return json.loads((DATA / f"{name}.json").read_text(encoding="utf-8"))


def display(value):
    return Decimal(str(value)).quantize(Decimal("0.01"), rounding=ROUND_HALF_UP)


def rate(row):
    span = float(row["last_output_ms"]) - float(row["ttft_ms"])
    tokens = int(row["completion_tokens"])
    if span <= 0 or tokens <= 1:
        return None
    return (tokens - 1) * 1000 / span


def ordered(rows, key, count):
    require([int(r[key]) for r in rows] == list(range(1, count + 1)), f"Invalid {key} sequence")


def regression(rows, windows):
    require(len(rows) == 144 and {r["version"] for r in rows} == set(VERSIONS), "Regression coverage")
    complete = sum(int(r["kv_ranks_seen"]) == 8 for r in rows)
    snapshots = windows["snapshot_counts"]
    require(set(snapshots) == set(VERSIONS) and sum(snapshots.values()) == 140 and complete == 142,
            "Snapshot or TP coverage")
    print(f"Regression: {len(rows)} requests, {sum(snapshots.values())} snapshots, {complete} full TP sets")
    print("Version   32K tok/s  128K tok/s")
    results = {}
    for tag in VERSIONS:
        group = [r for r in rows if r["version"] == tag]
        ordered(group, "sequence", 18)
        for r in group:
            require(r["ok"] == "True" and r["prefill"] in ("P0", "P1") and r["decode"] in ("D0", "D1"),
                    "Failed check or missing route")
            require(0 < float(r["sent_ms"]) <= float(r["ttft_ms"]) <= float(r["last_output_ms"])
                    <= float(r["total_ms"]), "Timing order")
        require(all(int(r["prompt_tokens"]) == 42 and 0 < int(r["completion_tokens"]) <= 32
                    for r in group[:6]), "Short request count")
        require([r["finish_reason"] for r in group[14:]] == ["stop", "tool_calls", "tool_calls", "stop"],
                "Chat or tool finish reason")
        speeds = []
        for n, k in ((6, 32), (10, 128)):
            tests = group[n:n+4]
            for r in tests:
                require(int(r["prompt_tokens"]) == k * 1024 and int(r["completion_tokens"]) == 512
                        and r["finish_reason"] == "length", "Generation budget")
                # The archive stored each rate and timestamp rounded to 3 decimals.
                require(rate(r) is not None and abs(rate(r) - float(r["decode_tps"])) < .001, "Rate mismatch")
            speeds.append(median(Decimal(r["decode_tps"]) for r in tests))
        if tag in ("R3", "diag2"):
            hosts = windows["host_cycles"][tag.lower()]
            require(Counter(h["sequence"] for h in hosts) == {n: 2 for n in range(7, 15)}, "Host coverage")
            for host in hosts:
                r = group[host["sequence"] - 1]
                require(host["decode"] == r["decode"] and host["context_k"] * 1024 == int(r["prompt_tokens"]),
                        "Host association")
                if tag == "diag2":
                    require(host["forward_n"] == host["fw_aot_n"] == 64, "AOT coverage")
            require(group[10]["prefill"] != group[11]["prefill"]
                    and {r["prefill"] for r in group[12:14]} == {"P0", "P1"}, "128K route balance")
        if tag == "R3":
            require(all(r["finish_reason"] == "length" and not r["first_text_ms"] for r in group[:14]),
                    "Unexpected R3 finish")
        results[tag] = speeds
        print(f"{tag:9} {display(speeds[0]):>9} {display(speeds[1]):>11}")
    for k, prior, current in zip((32, 128), results["diag2"], results["R3"]):
        print(f"R3 vs diag2, {k}K: +{display(100 * (current / prior - 1))}%")
    for tag in ("diag2", "R3"):
        ttft = [float(r["ttft_ms"]) for r in rows if r["version"] == tag and int(r["sequence"]) in (13, 14)]
        print(f"{tag} 128K same-P repeat TTFT: {median(ttft)/1000:.3f} s")
    return [r for r in rows if r["version"] == "R3"]


def check_windows(r3, windows):
    require(set(windows["prefix"]) == {"0", "1"}, "Missing Prefill engine")
    for engine, deltas in windows["prefix"].items():
        group = [r for r in r3 if r["prefill"] == "P" + engine]
        require(len(group) == len(deltas) == 9, "Prefix record count")
        queries = hits = 0
        seen = set()
        for row, delta in zip(group, deltas):
            q, h = delta["delta_queries"], delta["delta_hits"]
            require(0 <= h <= q == int(row["prompt_tokens"]) - 1 and row["cached_tokens"] == "0",
                    "Prefix sequence or API cache mismatch")
            queries += q
            hits += h
            require((queries, hits) == (delta["queries"], delta["hits"]), "Counter discontinuity")
            if q in (32767, 131071):
                if q in seen:
                    require(h == q - 127, "Repeat hit count")
                    print(f"P{engine} repeat: {h}/{q} = {100*h/q:.2f}% (API cached_tokens=0)")
                else:
                    require(h == 0, "First occurrence already cached")
                seen.add(q)
    totals = [sum(item[field] for group in windows["prefix"].values() for item in group)
              for field in ("delta_hits", "delta_queries")]
    require(totals == [327424, 656848], "R3 batch prefix counters")
    print(f"R3 all prompts: {totals[0]}/{totals[1]} = {100 * totals[0] / totals[1]:.2f}%")
    expected = {"D0-idle0": 512, "D0-idle1": 1280, "D1-idle0": 960, "D1-idle1": 768}
    require(set(windows["graph"]) == set(expected), "Graph modes")
    for lane, records in windows["graph"].items():
        previous = 0
        for point in records:
            require(previous < point["attempts"] == point["replay"] and point["fallback"] == 0,
                    "Graph counter inconsistency")
            previous = point["attempts"]
        require(previous == expected[lane], "Graph last sample")
        print(f"{lane}: last visible replay={previous}, fallback=0")
    for tag, width in (("diag2", 4), ("r3", 5)):
        for k in ("32", "128"):
            observed = windows["speculation"][tag][k]
            periods = [h["cycle_us"] for h in windows["host_cycles"][tag] if h["context_k"] == int(k)]
            cycle_ms = median(periods) / 1000
            require(len(periods) == observed["host_windows"] == 8
                    and cycle_ms == observed["cycle_ms"], "Host cycle median")
            counts = observed["position_counts"]
            rounds, remainder = divmod(observed["drafted"], width)
            require(not remainder and rounds > 0 and len(counts) == width
                    and counts == sorted(counts, reverse=True) and rounds >= counts[0] >= counts[-1] >= 0
                    and sum(counts) == observed["accepted"], "Speculation counts")
            print(f"{tag} {k}K: {rounds} draft rounds, {1+sum(counts)/rounds:.3f} tokens/round, "
                  f"median host cycle {cycle_ms} ms")


def affinity(rows):
    ordered(rows, "sequence", 18)
    for r in rows:
        require(r["expected_rank"] == r["preferred"] == r["injected"] == r["prefill"][1:]
                and r["prefill"] == {"A": "P0", "B": "P1"}[r["session"]], "Affinity disagreement")
        require(float(r["score_p0"]) == float(r["score_p1"]) == 0, "Nonzero load")
    require(Counter(r["session"] for r in rows) == {"A": 11, "B": 7}, "Session groups")
    pairs = rows[10:14]
    require(all(r["decode"] == "D0" and int(r["prompt_tokens"]) == 131072 for r in pairs)
            and [r["prefill"] for r in pairs] == ["P1", "P1", "P0", "P0"], "128K pair order")
    first, repeat = [mean(float(r["ttft_ms"]) for r in pairs[i::2]) / 1000 for i in (0, 1)]
    print(f"v10 affinity: 18/18, 128K mean TTFT {first:.2f} -> {repeat:.2f} s (-{100*(1-repeat/first):.1f}%)")


def context(data):
    for name, sizes in (("retrieval", [262144, 524288, 786432, 1048064]), ("replay", [1048064]*3)):
        rows = data[name]
        ordered(rows, "sequence", len(sizes))
        for row, size in zip(rows, sizes):
            require(row["prompt_tokens"] == row["local_prompt_tokens"] == size
                    and 0 < row["completion_tokens"] <= row["output_budget"] == 512
                    and size + row["output_budget"] <= 1048576, "Context budget")
            require(row["retrieval_hits"] == [True]*3 and row["kv_ranks_seen"] == 8, "Retrieval or ranks")
            require(len(row["needle_token_offsets"]) == 3 and all(abs(x/size-f) <= .035 for x, f in zip(
                row["needle_token_offsets"], (.05, .50, .95))), "Needle position")
        print(f"v11 {name}: {sum(sum(r['retrieval_hits']) for r in rows)}/{3*len(rows)} hits, "
              f"TTFT (s) {[round(r['ttft_ms']/1000, 3) for r in rows]}")
    require([r["lcp_tokens"] for r in data["replay"]] == [1048064, 1048064, 1048018], "Prefix lengths")
    for r in data["replay"]:
        require(r["prefill"] == "P1" and sorted(p["rank"] for p in r["pulls"]) == list(range(8))
                and max(p["ms"] for p in r["pulls"]) == r["kv_max_observed_ms"], "Replay transfers")
        amount = sum(p["bytes"] for p in r["pulls"])
        print(f"  {r['prefill']}->{r['decode']}: LCP {r['lcp_tokens']}, {amount/2**30:.2f} GiB")


def agent(rows, evidence):
    ordered(rows, "ordinal", 505)
    outcomes = Counter(r["outcome"] for r in rows)
    require(outcomes == {"ok": 496, "client_gone": 7, "upstream_rejected": 1, "socks_eof": 1}, "Outcomes")
    ok = [r for r in rows if r["outcome"] == "ok"]
    finishes = Counter(r["finish"] for r in ok)
    require(finishes == {"tool_calls": 457, "stop": 39}, "Finish counts")
    require(sum(r["status"] == "200" for r in rows) == 503, "HTTP 200 count")
    require(all(r["status"] == "200" and r["api_cached_tokens"] == "0"
                and 0 <= int(r["prefix_matched_tokens"]) <= int(r["prompt_tokens"]) and rate(r) is not None
                for r in ok), "Usage and timing")
    prompt, output, matched = [sum(int(r[key]) for r in ok) for key in (
        "prompt_tokens", "completion_tokens", "prefix_matched_tokens")]
    require((prompt, output, matched) == (78390025, 904127, 74318275), "Agent totals")
    elapsed = max(int(r["end_ms"]) for r in rows) - min(int(r["start_ms"]) for r in rows)
    require(elapsed == 10827600, "End-to-end workload duration")
    print(f"  Wall-clock delivery: {output} tokens / {elapsed/1000:.2f} s = {output*1000/elapsed:.2f} tok/s")
    ttft = sorted(float(r["ttft_ms"]) / 1000 for r in ok)
    tools = [float(r["first_tool_ms"])/1000 for r in ok if r["first_tool_ms"]]
    require(len(tools) == 457, "First tool samples")
    rates = [rate(r) for r in ok]
    rounded = median(display(x) for x in rates)
    peak = max(int(r["in_flight"]) for r in rows)
    require(peak == 8, "In-flight peak")
    print(f"Agent: {len(ok)}/{len(rows)} = {100*len(ok)/len(rows):.2f}%, {dict(outcomes)}, {dict(finishes)}")
    print(f"  TTFT median {median(ttft):.2f} s, P95 {ttft[math.ceil(.95*len(ttft))-1]:.2f} s, "
          f"first tool median {median(tools):.2f} s")
    print(f"  Request rate median {display(rounded)} tok/s (two-decimal rates), "
          f"{median(rates):.4f} before per-request rounding")
    print(f"  {prompt} input, {output} output, max input {max(int(r['prompt_tokens']) for r in ok)}, "
          f"local prefix {matched}/{prompt} = {100*matched/prompt:.2f}%")
    require(max(int(r["prompt_tokens"]) for r in ok) == 451891
            and max(int(r["completion_tokens"]) for r in ok) == 65324
            and sum(int(r["prefix_matched_tokens"]) > 0 for r in ok) == 451, "Usage distribution")
    require(Counter(r["effort"] for r in ok) == {"low": 270, "high": 226}
            and sum(float(r["total_ms"]) > 600000 for r in ok) == 9, "Effort or duration")
    big = [r for r in rows if int(r["body_bytes"]) > 8*1024**2]
    require(len(big) == 22 and sum(r["outcome"] == "ok" for r in big) == 21, "Large body count")
    for ordinal in (275, 337):
        r = rows[ordinal-1]
        gap = (float(r["total_ms"])-float(r["last_output_ms"]))/1000
        require(r["outcome"] == "client_gone" and 300 <= gap < 301, "Idle gap")
        print(f"  #{ordinal}: {gap:.2f} s since last output at disconnect")
    begin, end = evidence["window_ms"]
    subset = [r for r in ok if begin <= int(r["start_ms"]) <= int(r["end_ms"]) <= end]
    amount = sum(int(r["completion_tokens"]) for r in subset)
    require((end-begin, len(subset), amount) == (1800000, 142, 278478), "Fixed window")
    print(f"  {len(subset)} fully contained: {amount}/1800 = {amount/1800:.2f} tok/s lower bound")
    start, stop = evidence["overlap_ms"]
    width = evidence["bucket_seconds"]
    offsets = evidence["output_offsets_s"]
    require(width == 5 and stop-start == 25000 and len(offsets) == 7, "Overlap shape")
    speeds = []
    for key, samples in offsets.items():
        require(key.isdecimal() and 1 <= int(key) <= len(rows), "Unknown stream")
        r = rows[int(key)-1]
        require(r["outcome"] == "ok" and set(math.floor(x/width) for x in samples) == set(range(5))
                and all(int(r["start_ms"]) <= start + 1000*x <= int(r["end_ms"]) for x in samples),
                "Incomplete overlap buckets")
        speeds.append(rate(r))
    require(math.isclose(sum(speeds), 234.34, abs_tol=.005), "Seven full-request rates")
    print(f"  Peak in flight {peak}, 7 streams in all 5 buckets, full-request rate sum {sum(speeds):.2f} tok/s")
    qa = evidence["qa"]
    require(len(qa) == len({x["name"] for x in qa}) == 33 and all(x["passed"] is True for x in qa), "QA")
    print("  Recorded game QA: 33/33")


def main():
    windows = read_json("windows")
    check_windows(regression(read_csv("regression"), windows), windows)
    affinity(read_csv("affinity"))
    context(read_json("context"))
    agent(read_csv("agent"), read_json("agent-samples"))


if __name__ == "__main__":
    try:
        main()
    except (OSError, ValueError, KeyError, TypeError, ArithmeticError) as exc:
        sys.exit(f"Verification failed: {exc}")
