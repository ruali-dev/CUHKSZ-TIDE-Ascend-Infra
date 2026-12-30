"""Offline plan by default. Use send only with an authorized HTTPS endpoint."""
import argparse
import json
import sys
import time

import probe
from retrieval import Retrieval, LONG_STAGES, WINDOW_1M
from warmup_check import COUNT, SEED, prepare, steps
from baseline import paired
import replay

BUDGETS = {"smoke": 1, "tools": 2, "regression": COUNT, "retrieval": 1, "replay": 3}


def build(suite, k):
    if suite == "smoke":
        return [("arithmetic", "once", None, 0)]
    if suite == "tools":
        return (("pair-" + mode, mode, case, 0) for mode, case in paired([], 0))
    if suite == "regression":
        return steps(prepare())
    if suite == "retrieval":
        return [(f"retrieval-{k}k", "retrieval", Retrieval(k, SEED+k, window=WINDOW_1M), 0)]
    return [(name, "retrieval", case, 0) for name, case in zip(
        ("first", "repeat", "reverse"), replay.prepare(), strict=True)]


def plan(suite, k):
    summary = {"suite": suite, "requests": BUDGETS[suite], "network": False}
    if suite == "regression":
        cases = prepare()
        summary.update(seed=SEED, short=6, long=[c.metadata["local_prompt_tokens"] for c in cases.values()],
                       repeats_per_length=4, chat=1, tool_turns=3)
    elif suite in ("retrieval", "replay"):
        summary["inputs"] = [{k: v for k, v in c.metadata.items() if k in (
            "seed", "local_prompt_tokens", "needle_token_offsets", "distractors", "lcp_tokens",
            "output_budget", "body_bytes")} for _, _, c, _ in build(suite, k)]
    else:
        summary["output_budget_per_request"] = 128 if suite == "smoke" else 512
    print(json.dumps(summary, ensure_ascii=False))
    return 0


def execute(target, suite, cases, private_ids=False):
    seen = set()
    count = 0
    for count, (label, mode, case, pause) in enumerate(cases, 1):
        if count > BUDGETS[suite]:
            raise ValueError("Request budget exceeded")
        if pause:
            time.sleep(pause)
        result = probe.run(target, mode, case)
        request_id = result.pop("request_id", None)
        if result["ok"] and (not request_id or request_id in seen):
            result.update(ok=False, error="missing_or_duplicate_id")
        seen.add(request_id)
        if private_ids:
            result["request_id"] = request_id
        result.pop("chunk_gaps_ms", None)
        result.update(sequence=count, scenario=label)
        print(json.dumps(result, allow_nan=False), flush=True)
        if not result["ok"]:
            return 1
    return int(count != BUDGETS[suite])


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("plan", "send"), nargs="?", default="plan")
    parser.add_argument("--suite", choices=BUDGETS, default="smoke")
    parser.add_argument("--k", type=int, choices=LONG_STAGES, help="required for retrieval only")
    parser.add_argument("--include-request-id", action="store_true", help="for private log correlation only")
    args = parser.parse_args(argv)
    if (args.suite == "retrieval") != (args.k is not None):
        parser.error("--k is required only with --suite retrieval")
    try:
        if args.action == "plan":
            return plan(args.suite, args.k)
        target = probe.Target.from_env()
        return execute(target, args.suite, build(args.suite, args.k), args.include_request_id)
    except (ValueError, OSError, ImportError) as error:
        # Environment and tokenizer paths may contain personal information.
        print(f"{type(error).__name__}: check configuration and local assets", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
