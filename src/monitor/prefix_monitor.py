"""Low-cardinality prefix-cache counter monitor for the API process."""

import logging
import math
import os
import threading
import time


_PREFIX_LOG = logging.getLogger("vllm.ds41_prefix_monitor")
_PREFIX_METRICS = {
    "vllm:prefix_cache_queries_total": "queries",
    "vllm:prefix_cache_hits_total": "hits",
}
_PREFIX_WARNING_PERIOD = 60.0


def _prefix_snapshot(families):
    """Return {engine: (model, queries, hits)} from one unambiguous scrape."""
    found = {}
    for family in families:
        if getattr(family, "type", "counter") != "counter":
            continue
        for sample in family.samples:
            metric = _PREFIX_METRICS.get(sample.name)
            if metric is None:
                continue
            labels = sample.labels
            engine, model = labels.get("engine"), labels.get("model_name")
            if engine not in ("0", "1") or not isinstance(model, str) or not model:
                continue
            try:
                value = float(sample.value)
            except (TypeError, ValueError, OverflowError):
                continue
            if not math.isfinite(value) or value < 0 or not value.is_integer():
                continue
            key = (engine, metric)
            # A duplicate series is ambiguous. Never sum raw registry samples.
            if key in found:
                found[key] = None
            else:
                found[key] = (model, int(value))

    valid = {}
    models = set()
    for engine in ("0", "1"):
        q = found.get((engine, "queries"))
        h = found.get((engine, "hits"))
        if q is None or h is None:
            continue
        if q[0] != h[0] or h[1] > q[1]:
            continue
        models.add(q[0])
        valid[engine] = (q[0], q[1], h[1])
    if len(models) != 1:
        return {}
    return valid


def _run_prefix_monitor(stop, interval=5.0, observe=None):
    """Log changed cumulative counter snapshots until the elected thread stops."""
    if not isinstance(stop, threading.Event):
        raise TypeError("stop must be threading.Event")
    try:
        interval = float(interval)
    except (TypeError, ValueError, OverflowError):
        interval = 5.0
    if not math.isfinite(interval) or interval <= 0:
        interval = 5.0

    # Prometheus multiprocess mode must be explicitly configured. Import vLLM
    # only in the background worker so disabled installs remain unaffected.
    if not os.environ.get("PROMETHEUS_MULTIPROC_DIR"):
        _PREFIX_LOG.info("prefix_cache_v1 reason=multiprocess_mode_missing")
        return
    try:
        from vllm.v1.metrics.prometheus import get_prometheus_registry
        registry = get_prometheus_registry()
    except Exception as exc:
        _PREFIX_LOG.warning("prefix_cache_v1 warning=%s", type(exc).__name__)
        return

    previous = {}
    last_warning = float("-inf")
    inconsistent = {}
    while not stop.is_set():
        try:
            families = list(registry.collect())
            if observe is not None:
                try:
                    observe(families)
                except Exception as exc:
                    now = time.monotonic()
                    if now - last_warning >= _PREFIX_WARNING_PERIOD:
                        _PREFIX_LOG.warning("prefix_cache_v1 warning=%s", type(exc).__name__)
                        last_warning = now
            current = _prefix_snapshot(families)
            if len(current) != 2:
                now = time.monotonic()
                if now - last_warning >= _PREFIX_WARNING_PERIOD:
                    _PREFIX_LOG.warning("prefix_cache_v1 warning=incomplete_snapshot")
                    last_warning = now
            for engine in inconsistent.keys() - current.keys():
                inconsistent.pop(engine)
            for engine, (model, queries, hits) in current.items():
                old = previous.get(engine)
                if old is None or old[0] != model:
                    inconsistent.pop(engine, None)
                    _PREFIX_LOG.info(
                        "prefix_cache_v1 engine=%s queries=%d hits=%d "
                        "delta_queries=0 delta_hits=0 reset=0 baseline=1",
                        engine, queries, hits,
                    )
                else:
                    old_queries, old_hits = old[1], old[2]
                    if queries < old_queries or hits < old_hits:
                        inconsistent.pop(engine, None)
                        _PREFIX_LOG.info(
                            "prefix_cache_v1 engine=%s queries=%d hits=%d "
                            "delta_queries=0 delta_hits=0 reset=1 baseline=0",
                            engine, queries, hits,
                        )
                    else:
                        dq, dh = queries - old_queries, hits - old_hits
                        # Multiprocess files can be observed at slightly
                        # different instants. Keep the old baseline until the
                        # split counters form a consistent pair.
                        if dh <= dq:
                            inconsistent.pop(engine, None)
                            if dq or dh:
                                _PREFIX_LOG.info(
                                    "prefix_cache_v1 engine=%s queries=%d hits=%d "
                                    "delta_queries=%d delta_hits=%d reset=0 baseline=0",
                                    engine, queries, hits, dq, dh,
                                )
                        else:
                            streak = inconsistent.get(engine, 0) + 1
                            if streak >= 2:
                                _PREFIX_LOG.info(
                                    "prefix_cache_v1 engine=%s queries=%d hits=%d "
                                    "delta_queries=0 delta_hits=0 reset=0 baseline=0 resync=1",
                                    engine, queries, hits,
                                )
                                previous[engine] = (model, queries, hits)
                                inconsistent.pop(engine, None)
                            else:
                                inconsistent[engine] = streak
                            continue
                previous[engine] = (model, queries, hits)
        except Exception as exc:
            now = time.monotonic()
            if now - last_warning >= _PREFIX_WARNING_PERIOD:
                _PREFIX_LOG.warning("prefix_cache_v1 warning=%s", type(exc).__name__)
                last_warning = now
        if stop.wait(interval):
            break
