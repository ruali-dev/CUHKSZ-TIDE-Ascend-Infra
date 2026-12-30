"""Measure a single OpenAI-compatible SSE completion without returning its text."""
import json
import http.client
import math
import re
import time


class StreamError(RuntimeError):
    """The stream was invalid or incomplete."""


_ID = re.compile(
    r"(?:chatcmpl-[A-Za-z0-9_-]{8,128}|(?:chatcmpl-|req-|req_)?(?:[0-9a-fA-F]{8,64}|"
    r"[0-9a-fA-F]{8}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-"
    r"[0-9a-fA-F]{4}-[0-9a-fA-F]{12}))\Z"
)
_FINISH = {"stop", "length", "content_filter", "tool_calls", "function_call", "insufficient_system_resource"}


def percentile(values, fraction):
    if not values:
        return None
    ordered = sorted(values)
    pos = (len(ordered) - 1) * fraction
    low = math.floor(pos)
    return round(ordered[low] + (ordered[math.ceil(pos)] - ordered[low]) * (pos - low), 3)


def _count(value):
    if value is None:
        return None
    if type(value) is not int or value < 0:
        raise StreamError("Invalid stream")
    return value


def measure(lines, start, clock=time.perf_counter, expected_text="391", *, grade=None, tool=None, partial=None, strict=False):
    """Return timings in ms, token rates in tokens/s, and no generated text.

    TPOT and decode TPS estimate the interval from first to last output chunk
    using completion_tokens - 1. Chunks may contain multiple tokens. Percentiles
    describe inter-output-chunk gaps, not token latencies.
    """
    first = first_text = first_tool = last = previous = None
    first_event = first_reasoning = None
    gaps = []
    text = []
    usage = {}
    request_id = finish = None
    try:
        for line in lines:
            if not isinstance(line, bytes):
                raise StreamError("Invalid stream")
            line = line.rstrip(b"\r\n")
            if line.startswith(b"event:") and line[6:].strip() == b"error":
                raise StreamError("Invalid stream")
            if not line or line.startswith((b":", b"event:", b"id:", b"retry:")):
                continue
            if not line.startswith(b"data:"):
                raise StreamError("Invalid stream")
            data = line[5:].strip()
            now = clock() - start
            if not math.isfinite(now) or now < 0 or (previous is not None and now < previous):
                raise StreamError("Invalid stream")
            previous = now
            if data == b"[DONE]":
                if finish is None:
                    raise StreamError("Incomplete stream")
                duration = now
                break
            chunk = json.loads(data)
            if first_event is None:
                first_event = now
            if not isinstance(chunk, dict) or "error" in chunk:
                raise StreamError("Invalid stream")
            ident = chunk.get("id")
            if strict and ident is not None and (not isinstance(ident, str) or not _ID.fullmatch(ident)):
                raise StreamError("Invalid identifier")
            if isinstance(ident, str) and _ID.fullmatch(ident):
                if request_id is not None and ident != request_id:
                    raise StreamError("Invalid stream")
                request_id = ident
                if partial is not None:
                    partial["request_id"] = ident
            if chunk.get("usage") is not None:
                if strict and (usage or finish is None or chunk.get("choices")):
                    raise StreamError("Expected one terminal usage event")
                u = chunk["usage"]
                if not isinstance(u, dict):
                    raise StreamError("Invalid stream")
                details = u.get("completion_tokens_details")
                if details is None:
                    details = {}
                if not isinstance(details, dict):
                    raise StreamError("Invalid stream")
                prompt_details = u.get("prompt_tokens_details")
                if prompt_details is None:
                    prompt_details = {}
                if not isinstance(prompt_details, dict):
                    raise StreamError("Invalid stream")
                usage = {
                    "prompt_tokens": _count(u.get("prompt_tokens")),
                    "cached_tokens": _count(prompt_details.get("cached_tokens")),
                    "completion_tokens": _count(u.get("completion_tokens")),
                    "reasoning_tokens": _count(details.get("reasoning_tokens")),
                    "total_tokens": _count(u.get("total_tokens")),
                }
                if partial is not None:
                    partial.update(usage)
            choices = chunk.get("choices", [])
            if not isinstance(choices, list) or len(choices) > 1:
                raise StreamError("Invalid stream")
            for choice in choices:
                if not isinstance(choice, dict) or choice.get("index", 0) != 0:
                    raise StreamError("Invalid stream")
                delta = choice.get("delta")
                if delta is None:
                    delta = {}
                if not isinstance(delta, dict):
                    raise StreamError("Invalid stream")
                pieces = [delta.get(key) for key in ("reasoning", "reasoning_content", "content")]
                if any(p is not None and not isinstance(p, str) for p in pieces):
                    raise StreamError("Invalid stream")
                if first_reasoning is None and any(pieces[:2]):
                    first_reasoning = now
                if tool is not None:
                    tool.observe(delta)
                has_tool = bool(delta.get("tool_calls"))
                if has_tool and first_tool is None:
                    first_tool = now
                if any(pieces) or has_tool:
                    if finish is not None or (last is not None and now < last):
                        raise StreamError("Invalid stream")
                    if first is None:
                        first = now
                        if partial is not None:
                            partial["ttft_ms"] = round(first * 1000, 3)
                    if last is not None:
                        gaps.append(round((now - last) * 1000, 3))
                    last = now
                if pieces[2]:
                    if first_text is None:
                        first_text = now
                    text.append(pieces[2])
                reason = choice.get("finish_reason")
                if reason is not None:
                    if not isinstance(reason, str) or reason not in _FINISH:
                        raise StreamError("Invalid stream")
                    if finish is not None and finish != reason:
                        raise StreamError("Invalid stream")
                    finish = reason
        else:
            raise StreamError("Incomplete stream")
    except (StreamError, OSError, http.client.HTTPException):
        raise
    except Exception:
        raise StreamError("Invalid stream") from None

    tokens = usage.get("completion_tokens")
    if strict and (not request_id or not tokens or not usage.get("prompt_tokens")
                   or usage.get("total_tokens") != tokens + usage["prompt_tokens"] or first is None):
        raise StreamError("Incomplete usage or identity")
    span = None if first is None else last - first
    can_decode = tokens is not None and tokens > 1 and span is not None and span > 0
    def ms(value):
        return None if value is None else round(value * 1000, 3)
    answer = "".join(text).strip()
    score = {"answer_ok": answer == expected_text}
    if tool is not None:
        score = tool.score()
        score["first_tool_ms"] = ms(first_tool)
    elif grade is not None:
        hits = grade(answer)
        if len(hits) != 3 or any(type(v) is not bool for v in hits):
            raise StreamError("Invalid scores")
        score = {"answer_ok": all(hits), "retrieval_hits": hits}
    return {
        "request_id": request_id,
        "finish_reason": finish,
        "ttft_ms": ms(first),
        "first_event_ms": ms(first_event),
        "first_reasoning_ms": ms(first_reasoning),
        "output_chunks": len(gaps) + int(first is not None),
        "first_text_ms": ms(first_text),
        "last_output_ms": ms(last),
        "total_ms": ms(duration),
        "tpot_ms": round(span * 1000 / (tokens - 1), 3) if can_decode else None,
        "e2e_tps": round(tokens / duration, 3) if tokens is not None and duration > 0 else None,
        "decode_tps": round((tokens - 1) / span, 3) if can_decode else None,
        "chunk_gaps_ms": gaps,
        "chunk_gap_p50_ms": percentile(gaps, .50),
        "chunk_gap_p95_ms": percentile(gaps, .95),
        "chunk_gap_p99_ms": percentile(gaps, .99),
        "prompt_tokens": usage.get("prompt_tokens"),
        "cached_tokens": usage.get("cached_tokens"),
        "completion_tokens": tokens,
        "reasoning_tokens": usage.get("reasoning_tokens"),
        "total_tokens": usage.get("total_tokens"),
        **score,
    }
