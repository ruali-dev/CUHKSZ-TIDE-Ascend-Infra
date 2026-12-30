def accepted(group, rank, row, control, extra):
    producer = group.startswith("P")
    wanted = ("ok" if producer else "not_prefill") if extra else "off"
    if (row.get("spec_gate") != ("base" if control else "dspark")
            or row.get("warmup") != wanted or row.get("slot") != "ok"
            or row.get("c2") != ("ok" if producer else "not_prefill")):
        return False
    if not control:
        if (row.get("draft_ep") != str(int(group[1])*8 + rank)
                or row.get("draft_writes") != "72" or row.get("draft_other") != "76"
                or row.get("draft_strategy") != "lazy"
                or min(row["target_ms"], row["draft_ms"]) < 0):
            return False
    return True
