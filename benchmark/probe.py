"""One HTTPS POST per case. Only runner.py's explicit send action calls this module."""
from __future__ import annotations

from dataclasses import dataclass, field
import hashlib
import http.client
import json
import os
from pathlib import Path
import re
import ssl
import time
from urllib.parse import urlsplit

from diagnostics import error_category
from quality import Quality
from stream_metrics import StreamError, measure

ROOT = Path(__file__).resolve().parent
SMOKE = {
    "model": os.getenv("BENCHMARK_MODEL", "example-model"),
    "temperature": 0, "stream": True, "max_tokens": 128,
    "stream_options": {"include_usage": True},
    "messages": [{"role": "user", "content": "请计算 17 × 23，只输出计算结果。"}],
}


@dataclass(frozen=True)
class Target:
    host: str
    port: int
    path: str
    context: ssl.SSLContext = field(repr=False)
    key: str = field(repr=False)

    @classmethod
    def from_env(cls):
        url = os.getenv("BENCHMARK_ENDPOINT", "")
        model = os.getenv("BENCHMARK_MODEL", "")
        key = os.getenv("BENCHMARK_API_KEY", "")
        # Reject userinfo, query parameters and fragments before creating a socket.
        if not re.fullmatch(r"https://[A-Za-z0-9.-]+(?::[0-9]+)?/(?:[\w.-]+/)*chat/completions",
                            url, flags=re.ASCII):
            raise ValueError("Set BENCHMARK_ENDPOINT to a complete HTTPS Chat Completions URL")
        parsed = urlsplit(url)
        if not parsed.hostname or parsed.port == 0 or ".." in parsed.path.split("/"):
            raise ValueError("Invalid HTTPS endpoint")
        if model != SMOKE["model"] or not model.strip() or not model.isprintable():
            raise ValueError("Set BENCHMARK_MODEL before starting the process")
        if not key or not key.isascii() or not key.isprintable() or " " in key:
            raise ValueError("Missing or invalid BENCHMARK_API_KEY")
        context = ssl.create_default_context(cafile=os.getenv("BENCHMARK_CA") or None)
        return cls(parsed.hostname, parsed.port or 443, parsed.path, context, key)


def bounded_lines(response):
    # Model budgets are small. Bound hostile or malformed responses independently.
    remaining = 16 * 1024 * 1024
    while True:
        line = response.readline(min(remaining, 1024 * 1024) + 1)
        if not line:
            return
        if len(line) > min(remaining, 1024 * 1024):
            raise StreamError("Oversized SSE data")
        remaining -= len(line)
        yield line


def score(mode, case, report):
    if mode in ("sustain", "short-check"):
        case.validate_usage(report)
        if mode == "short-check" and report["finish_reason"] == "stop" and not report["answer_ok"]:
            report["ok"] = False
    else:
        expected = "tool_calls" if mode == "tool" else "stop"
        report["ok"] = report["answer_ok"] and report["finish_reason"] == expected
        if mode == "retrieval":
            case.validate_usage(report)
    if (report.get("dsml_detected") or report.get("quality", {}).get("flags")
            or (mode == "tool" and report["first_text_ms"] is not None)
            or report["completion_tokens"] > report["max_tokens"]):
        report["ok"] = False
    if not report["ok"]:
        report["error"] = "case_validation_failed"


def run(target, mode, case=None):
    """Return a bounded result. The caller removes the ID before public output."""
    payload = case.payload if case else SMOKE
    body = json.dumps(payload, ensure_ascii=False).encode("utf8")
    report = dict(ok=False, stage="prepare", max_tokens=payload["max_tokens"], body_bytes=len(body))
    long = mode == "retrieval" and case.metadata.get("case_version") == 2
    if long and (len(body) != case.metadata["body_bytes"]
                 or hashlib.sha256(body).hexdigest() != case.metadata["body_sha256"]):
        return dict(report, error="body_changed_after_calibration")
    if case:
        for k in ("local_prompt_tokens", "lcp_tokens", "needle_token_offsets", "distractors"):
            if k in case.metadata:
                report[k] = case.metadata[k]
    conn = http.client.HTTPSConnection(target.host, target.port, timeout=10, context=target.context)
    start = time.perf_counter()

    def elapsed():
        return round((time.perf_counter() - start) * 1000, 3)

    try:
        report["stage"] = "connect"
        conn.connect()
        conn.auto_open = False
        report["connect_ms"] = elapsed()
        conn.sock.settimeout(1200 if long else 600 if case else 120)
        report["stage"] = "upload"
        conn.request("POST", target.path, body, {
            "Authorization": "Bearer " + target.key,
            "Content-Type": "application/json", "Accept": "text/event-stream", "Connection": "close",
        })
        report.update(sent_ms=elapsed(), stage="await_headers")
        with conn.getresponse() as response:
            report.update(http_status=response.status, headers_ms=elapsed(), stage="headers")
            if response.status != 200:
                report["error"] = error_category(response.status, response.read(16384))
                return report
            if response.headers.get_content_type() != "text/event-stream":
                return dict(report, error="expected_sse")
            report["stage"] = "stream"
            opts = {}
            if mode == "retrieval":
                opts["grade"] = case.grade
            else:
                delegate = case if mode in ("tool", "tool-result", "chat-check") else None
                opts["tool"] = Quality(mode, case, delegate)
            report.update(measure(bounded_lines(response), start, strict=True, **opts))
            report["stage"] = "done"
            score(mode, case, report)
    except (OSError, http.client.HTTPException, StreamError) as exc:
        report.update(ok=False, error=type(exc).__name__, failure_elapsed_ms=elapsed())
    finally:
        conn.close()
    return report
