"""Optional P-side KV residence summaries and ASGI lifespan hooks."""

import math
import os
import threading


_KV_FIELDS = {
    "vllm:kv_block_lifetime_seconds": "lifetime",
    "vllm:kv_block_idle_before_evict_seconds": "idle",
    "vllm:kv_block_reuse_gap_seconds": "gap",
}


class _Residence:
    """Report cumulative histogram counts and seconds, never per-session TTL."""

    def __init__(self):
        self.last = {}

    def __call__(self, families):
        rows = {}
        models = set()
        for family in families:
            field = _KV_FIELDS.get(family.name)
            if field is None:
                continue
            for sample in family.samples:
                if sample.name not in (family.name + "_sum", family.name + "_count"):
                    continue
                engine = sample.labels.get("engine")
                if engine not in ("0", "1"):
                    continue
                models.add(sample.labels.get("model_name"))
                row = rows.setdefault(engine, {})
                key = field + ("_n" if sample.name.endswith("_count") else "_s")
                value = float(sample.value)
                if (key in row or not math.isfinite(value) or value < 0
                        or (key.endswith("_n") and not value.is_integer())):
                    raise ValueError("invalid KV histogram")
                row[key] = int(value) if key.endswith("_n") else value

        if len(models) != 1 or not next(iter(models)):
            return
        for engine, row in rows.items():
            # An eviction updates two histograms in sequence. Avoid torn counts.
            if len(row) != 6 or row["lifetime_n"] != row["idle_n"]:
                continue
            if row == self.last.get(engine):
                continue
            self.last[engine] = row
            _PREFIX_LOG.info(
                "kv_residency_v1 engine=%s evictions=%d lifetime_s=%.6f "
                "idle_s=%.6f gaps=%d gap_s=%.6f",
                engine, row["lifetime_n"], row["lifetime_s"], row["idle_s"],
                row["gap_n"], row["gap_s"],
            )


def _start_monitor(scope):
    if os.environ.get("DS41_PREFIX_MONITOR", "1") != "1":
        return None
    state = _prefill_state(scope)
    if state is None:
        return None
    core = state.engine_client.engine_core
    if core.client_index != 0:
        return None
    if not getattr(state, "log_stats", True):
        _PREFIX_LOG.warning("prefix_cache_v1 reason=stats_disabled")
        return None
    cfg = getattr(state.vllm_config, "observability_config", None)
    residence = bool(getattr(cfg, "kv_cache_metrics", False))
    stop = threading.Event()
    thread = threading.Thread(
        target=_run_prefix_monitor, args=(stop,),
        kwargs={"observe": _Residence() if residence else None},
        name="ds41-prefix-monitor", daemon=True,
    )
    thread.start()
    _PREFIX_LOG.info(
        "prefix_cache_v1 version=1.1 pid=%d api=0 interval_s=5 residency=%d",
        os.getpid(), residence,
    )
    return stop


async def _monitor_lifespan(app, scope, receive, send):
    # Wait for the application to finish startup. Never poll from an HTTP handler.
    stop = None

    async def forward(message):
        nonlocal stop
        await send(message)
        if message["type"] == "lifespan.startup.complete" and stop is None:
            try:
                stop = _start_monitor(scope)
            except Exception as exc:
                _PREFIX_LOG.warning("prefix_cache_v1 startup_error=%s", type(exc).__name__)

    try:
        return await app(scope, receive, forward)
    finally:
        if stop is not None:
            stop.set()
