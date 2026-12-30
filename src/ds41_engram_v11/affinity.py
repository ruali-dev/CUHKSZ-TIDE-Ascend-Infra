"""Optional Prefill affinity for the vLLM 0.30.0 internal DP2 balancer."""

from collections import deque
from hashlib import sha256
import json
import logging
import math
import os
import re


_LOG = logging.getLogger("vllm.ds41_affinity")
_RANK = b"x-data-parallel-rank"
_UUID = re.compile(rb"[0-9a-fA-F]{8}-(?:[0-9a-fA-F]{4}-){3}[0-9a-fA-F]{12}")
_MAX_BYTES = 8 * 1024 * 1024
_MAX_EVENTS = 1024
_MAX_READERS = 16
# Tentative tolerance in vLLM load score units, not a time estimate.
_SCORE_GAP = 3.0


def _count(value):
    if type(value) is not int or value < 0:
        raise ValueError("invalid counter")
    return value


def _scores(core):
    """Mirror DPLBAsyncMPClient.get_core_engine_for_request without writes."""
    if list(core.engine_ranks_managed) != [0, 1] or list(core.core_engines) != [
        b"\x00\x00", b"\x01\x00"
    ]:
        raise ValueError("expected internal DP2")
    counts = core.lb_engines
    clients = _count(core.client_count)
    if not clients or len(counts) != 2:
        raise ValueError("unexpected load snapshot")
    scores = []
    for i, engine in enumerate(core.core_engines):
        waiting, running, kv = counts[i]
        if type(kv) not in (float, int) or not 0 <= kv <= 1:
            raise ValueError("invalid KV fraction")
        inflight = _count(core.engine_inflight.get(engine, 0))
        load = max(clients * inflight, _count(waiting) + _count(running))
        score = load + waiting * 6.0 * max(0.0, kv - 0.5)
        if not math.isfinite(score):
            raise ValueError("invalid load")
        scores.append(score)
    return scores


def _route(state, raw):
    """Return reason, opaque session tag, preferred rank and score snapshot."""
    try:
        data = json.loads(raw)
        params = data.get("kv_transfer_params") if isinstance(data, dict) else None
        if (not isinstance(params, dict)
                or params.get("do_remote_decode") is not True
                or params.get("do_remote_prefill", False) is not False):
            return "not_prefill", "-", None, None
        sid = data.get("session_id")
        if not isinstance(sid, str) or not 1 <= len(sid) <= 128 or not sid.strip():
            return "no_valid_session", "-", None, None
        digest = sha256(sid.encode("utf-8")).digest()
    except (ValueError, RecursionError):
        return "invalid_body", "-", None, None

    tag, target = digest.hex()[:12], digest[0] % 2
    try:
        scores = _scores(state.engine_client.engine_core)
    except Exception:
        # Private vLLM attributes may change across builds. Leave routing native.
        return "no_snapshot", tag, target, None
    gap = scores[target] - scores[1 - target]
    return ("overload" if gap >= _SCORE_GAP else "affinity"), tag, target, scores


def _prefill_state(scope):
    try:
        state = scope["app"].state
        cfg = state.vllm_config
        if (cfg.kv_transfer_config.kv_role == "kv_producer"
                and cfg.parallel_config.data_parallel_size == 2):
            return state
    except Exception:
        # Access to the engine state is optional and version-specific.
        pass
    return None


def _skip_reason(headers):
    if _RANK in headers:
        return "existing_rank"
    mime = headers.get(b"content-type", b"").split(b";", 1)[0].strip().lower()
    if mime != b"application/json" or headers.get(b"content-encoding", b"identity") != b"identity":
        return "unsupported_body"
    length = headers.get(b"content-length", b"0")
    if not length.isdigit() or len(length) > 12 or int(length) > _MAX_BYTES:
        return "size_limit"
    return None


async def _read_body(receive, events):
    size = 0
    while len(events) < _MAX_EVENTS:
        event = await receive()
        events.append(event)
        if event["type"] != "http.request":
            return "interrupted"
        size += len(event.get("body", b""))
        if size > _MAX_BYTES:
            return "size_limit"
        if not event.get("more_body", False):
            return None
    return "event_limit"


class PrefillAffinityMiddleware:
    """Inject only the local P-side hint. Never rewrite JSON or select Decode."""

    def __init__(self, app):
        self.app = app
        self.enabled = os.environ.get("DS41_AFFINITY_ENABLED", "1") == "1"
        self.readers = 0
        _LOG.info("affinity_v1 pid=%d enabled=%d gap=%.1f", os.getpid(),
                  self.enabled, _SCORE_GAP)

    async def __call__(self, scope, receive, send):
        if (not self.enabled or scope["type"] != "http"
                or scope["method"] != "POST" or scope["path"] != "/v1/chat/completions"):
            return await self.app(scope, receive, send)
        state = _prefill_state(scope)
        if state is None:
            _LOG.info("affinity_v1 pid=%d reason=not_dp2_producer_or_missing_state", os.getpid())
            return await self.app(scope, receive, send)

        headers = {k.lower(): v for k, v in scope["headers"]}
        rid = headers.get(b"x-request-id", b"")
        request_id = rid.decode("ascii") if _UUID.fullmatch(rid) else "-"
        reason = _skip_reason(headers)
        tag, target, scores = "-", None, None
        events = deque()
        # Custom middleware runs before vLLM authentication. Bound both per-body
        # buffering and the number of simultaneous readers per API process.
        if not reason and self.readers >= _MAX_READERS:
            reason = "reader_limit"
        if not reason:
            self.readers += 1
            try:
                reason = await _read_body(receive, events)
                if not reason:
                    reason, tag, target, scores = _route(
                        state, b"".join(e.get("body", b"") for e in events)
                    )
            finally:
                self.readers -= 1

        if reason == "affinity":
            header = (_RANK, str(target).encode("ascii"))
            scope = dict(scope, headers=[*scope["headers"], header])
        _LOG.info(
            "affinity_v1 pid=%d request=%s sid_hash=%s reason=%s preferred=%s "
            "injected=%s scores=%s",
            os.getpid(), request_id, tag, reason, target,
            target if reason == "affinity" else None, scores,
        )
        if not events:
            return await self.app(scope, receive, send)

        async def replay():
            if events:
                return events.popleft()
            return await receive()

        return await self.app(scope, replay, send)
