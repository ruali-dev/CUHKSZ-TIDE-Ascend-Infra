"""Read one v11 deployment's archived startup and/or runtime directories."""
import argparse
from collections import Counter
import json
from pathlib import Path
import re
from statistics import median
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "benchmark"))
import spec_windows
import load_checks as prev

LABEL = re.compile(r"\[ds41-v11\] role=(kv_producer|kv_consumer) dp=([01]) rank=([0-7])\b")


def fields(line):
    return dict(re.findall(r"(?<!\S)(\w+)=(\S+)", line))


def kv_fields(line):
    match = re.search(r"(?<!\S)kvavail=(\S+)", line)
    if not match:
        return None
    values = fields("kvavail=" + match[1].replace(";", " "))
    if not all(values.get(x,"").isdigit() for x in ("kvblocks","kvphys")):
        return None
    return {key: int(value) if value.isdigit() else value
            for key,value in values.items() if key.startswith("kv")}


def speculation(folder, k):
    # Keep the benchmark owner's K5 module unmodified, even on exceptions.
    summary = spec_windows.summarize(folder, k=k)
    total = summary["overall"]
    if total["windows"] and not all(r["verified"] for r in total["windows"]):
        raise ValueError("Wrong K or ambiguous, clipped, or inconsistent acceptance windows. Inspect raw logs.")
    return summary


def collect(folders, k):
    ranks, windows, seen, cold, modes, loads, bad, keys = {}, {}, set(), set(), {}, {}, set(), {}
    pauses = set()
    kv = {}
    for folder in folders:
        for path in sorted(folder.glob("*.txt")):
            for line in path.read_text(encoding="utf-8-sig",errors="replace").splitlines():
                if "[ds41-v11] round_pause " in line:
                    f = fields(line)
                    if int(f["k"]) != k:
                        raise ValueError("mixed K in pause records")
                    pauses.add((int(f["end_ms"]),int(f["dp"]),int(f["cycle_us"])))
                if "[ds41-v11] round_window " in line:
                    f = fields(line)
                    if int(f["k"]) != k or int(f["n"]) != 64:
                        raise ValueError("unexpected round window")
                    row = {x:int(f[x]) for x in ("dp","n","cycle_us","execute_us","sample_us","other_us",
                                                 "max_cycle_us","desc_min","desc_max","end_ms")}
                    row["req"] = f["req"] if re.fullmatch("[0-9a-fA-F]{8}", f["req"]) else "-"
                    wid = row["dp"],row["end_ms"]
                    if windows.setdefault(wid,row) != row:
                        raise ValueError("conflicting round timing")
                m = LABEL.search(line)
                if not m:
                    continue
                role,dp,tp = m.groups()
                pid = fields(line).get("pid", "").rstrip(")")
                group = ("P" if role=="kv_producer" else "D")+dp
                slot = group+"-TP"+tp
                if pid.isdigit() and ranks.setdefault(slot,pid) != pid:
                    raise ValueError("mixed worker lifetimes: "+slot)
                f = fields(line)
                if " phase=runtime " in line and f.get("disk_hit") == "False":
                    cold.add((slot, f.get("step"), f.get("kernel"), f.get("key"), f.get("end_ms")))
                if " load_echo " not in line and " first_dispatch " not in line:
                    continue
                seen.add(slot)
                cache = kv_fields(line)
                if cache is not None and kv.setdefault(slot,cache) != cache:
                    raise ValueError("conflicting KV geometry: "+slot)
                if (f.get("spark_k") != str(k) or f.get("spark_ctx") != str(41 if group.startswith("P") else k+1)
                        or f.get("spark_q") not in (str(k),str(k+1)) or f.get("spark_warm")!="ok"
                        or f.get("warm_trace")!="1" or f.get("slot")!="ok"
                        or any(f.get(x)!=("ok" if group.startswith("P") else "not_prefill") for x in ("c2","warmup"))):
                    bad.add(slot)
                keys[slot] = (f.get("warm_keys","-"),f.get("spark_keys","-"))
                if tp=="0":
                    modes[group] = {x:f.get(x) for x in ("timing","graph_cfg","draft_graph","async_sched",
                                                        "shared_overlap","engram_overlap","spark_q")}
                if " load_echo " in line:
                    for x in ("target_ms","draft_ms"):
                        f[x] = int(f.get(x,"-1"))
                    loads[slot] = [f["target_ms"],f["draft_ms"]]
                    if (not prev.accepted(group,int(tp),f,False,True) or f.get("mode")!="aux"
                            or f.get("transport")!="memfd" or f.get("pipeline")!="overlap"
                            or f.get("aux")!="129600"
                            or f.get("reader1")!="stream" or f.get("reader14")!="stream"
                            or f.get("prefetch")!="local" or f.get("early") not in ("done","reading","stopped")):
                        bad.add(slot)
    expected = {g+"-TP"+str(i) for g in ("P0","P1","D0","D1") for i in range(8)}
    rows = sorted(windows.values(),key=lambda row:row["end_ms"])
    return dict(k=k, startup_echo_count=len(loads), missing_load=sorted(expected-loads.keys()),
                kv_by_worker=kv, missing_kv=sorted(expected-kv.keys()),
                warm_evidence_count=len(seen), missing_warm=sorted(expected-seen),
                invalid=sorted(bad), settings=modes,
                startup_key_counts=dict(Counter(key for pair in keys.values() for key in
                    set(",".join(pair).split(",")) if key!="-")),
                runtime_misses=sorted(cold,key=str),
                pauses=[dict(end_ms=t,dp=d,cycle_us=u) for t,d,u in sorted(pauses)],
                host_median_ms={x[:-3]:median(r[x] for r in rows)/1000 for x in
                   ("cycle_us","execute_us","sample_us","other_us")} if rows else None,
                host_windows=rows)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--k", type=int, required=True, choices=(3,4,5))
    parser.add_argument("--startup", type=Path)
    parser.add_argument("--logs", type=Path)
    args=parser.parse_args()
    folders=[p for p in (args.startup,args.logs) if p is not None]
    if not folders or not all(p.is_dir() and any(p.glob("*.txt")) for p in folders):
        parser.error("supply at least one valid snapshot folder")
    result=collect(folders,args.k)
    if args.logs:
        result["speculation"]=speculation(args.logs,args.k)
    print(json.dumps(result,indent=2))
    if (result["invalid"] or result["runtime_misses"] or result["missing_warm"]
            or args.logs and (not result["host_windows"] or not result["speculation"]["overall"]["window_count"])):
        raise SystemExit(1)
