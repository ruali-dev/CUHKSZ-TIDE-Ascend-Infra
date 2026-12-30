"""Overlap stock CPU Engram copies with v5's ordinary weight stream on 1214 only."""
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
import hashlib
import logging
import multiprocessing
from .weight_io import stream_table
from pathlib import Path
import sys
from threading import get_ident
from time import perf_counter_ns as clock, thread_time_ns

from .load_probe import FILES, Incompatible, Probe, check, faults, observe

logger = logging.getLogger("vllm.engram_warmup")
LAYOUT = (
    (1, 101377628608, (0, 48000217, 96000564, 144001069, 192001740,
                       240002613, 288003654, 336004849, 384006168)),
    (14, 101380404312, (0, 48001463, 96003054, 144004957, 192007016,
                        240009215, 288011564, 336014037, 384016682)),
)
PINS = {
    "embedding": "a7741ed16522be4fe607e062e1c988c4e2435af7d258fe7db99f672d4508c4c9",
    "npu": "47e5a7dd37c7bf3fdca17ace95d4b7385a4d95ea0c79f3e0b717ed1d919a8d35",
    "parallel": "8db3d5ca64cd5dfc8c2a61ab26dc2d403687475ffce81dfc2962c3df86fabdb1",
}


def tables_for(model, root, rank):
    import torch
    from vllm_ascend.models.deepseek_v41.engram import embedding, npu, parallel

    for module in (embedding, npu, parallel):
        name = module.__name__.split(".")[-1]
        check(hashlib.sha256(Path(module.__file__).read_bytes()).hexdigest() == PINS[name],
              "source_" + name)
    return verify_tables(model.language_model.model, root, rank,
                         embedding.AscendParallelEngramEmbedding, npu.HostUvaBuffer, torch)


def verify_tables(base, root, rank, cls, storage, torch):
    from safetensors import safe_open

    check(not base.engram_dp_shared_memory and 0 <= rank < 8, "local_only")
    tables = []
    ranges = []
    for slot, (layer, size, bounds) in enumerate(LAYOUT):
        table = base.layers[layer].engram.embed_tokens
        start, end = bounds[rank:rank + 2]
        key = f"layers.{layer}.engram.embed.weight"
        check(type(table) is cls and table._shared_group is None and table.cpu_offload
              and table.tp_size == 8 and table.dp_size == 1
              and table.layer_hash_index == slot and table.dim == 256 and table.block_size == 32
              and (table.vocab_start_idx, table.vocab_end_idx) == (start, end)
              and table.num_embeddings == bounds[-1] and table.part_num_embeddings == end - start,
              "table_layout")
        check(table._checkpoint_key == key and Path(table._checkpoint_path) == root
              and all(name not in vars(table) for name in
                      ("load_checkpoint", "_load_into_storage", "_checkpoint_index", "_weight_loader")),
              "binding")
        for param, buf, dtype, width in (
            (table.weight, table._codes_uva, torch.int8, 256),
            (table.weight_scale_inv, table._scales_uva, torch.float32, 8),
        ):
            check(type(buf) is storage and param.device.type == "cpu" and param.dtype == dtype
                  and tuple(param.shape) == (end - start, width) and param.is_contiguous()
                  and param.data_ptr() == buf.tensor.data_ptr() == buf.pointer.value
                  and not param.requires_grad and param.weight_loader.__self__ is table
                  and param.weight_loader.__func__ is cls._weight_loader, "cpu_target")
            ranges.append((param.data_ptr(), param.data_ptr() + param.numel() * param.element_size()))
        path = root / FILES[81 + slot]
        check(path.stat().st_size == size, "file_size")
        with safe_open(str(path), framework="pt", device="cpu") as handle:
            scale = key.removesuffix(".weight") + ".scale"
            check(set(handle.keys()) == {key, scale}, "keys")
            for name, dtype, width in ((key, "I8", 256), (scale, "F8_E8M0", 8)):
                src = handle.get_slice(name)
                check(src.get_dtype() == dtype and tuple(src.get_shape()) == (bounds[-1], width),
                      "source_layout")
        tables.append(table)
    ordered = sorted(ranges)
    check(all(a[1] <= b[0] for a, b in zip(ordered, ordered[1:])), "alias")
    return tables


class Copies:
    """One CPU producer. The two original weight callbacks remain the consumers."""
    def __init__(self, tables):
        self.tables = tables
        self.owner = get_ident()
        self.pool = None
        self.hooks = []
        self.jobs = []
        self.done = 0
        self.stats = {}

    def start(self):
        import torch
        self.pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="ds41-cpu")
        self.stats["omp"] = torch.get_num_threads()
        self.start_ns = clock()
        for i, table in enumerate(self.tables):
            # Capture the original bound method BEFORE installing the per-instance wait.
            original = table.load_checkpoint
            path, key = table._checkpoint_path, table._checkpoint_key
            job = self.pool.submit(self.copy, original, path, key,
                                   self.jobs[-1] if self.jobs else None)
            self.jobs.append(job)
            hook = self.waiter(i, path, key, job)
            self.hooks.append((table, hook))
            table.load_checkpoint = hook

    @staticmethod
    def copy(original, path, key, previous):
        import torch
        if previous is not None:
            previous.result()  # Already finished on this one-thread executor.
        with torch.inference_mode():
            start, cpu, major = clock(), thread_time_ns(), faults()
            table = original.__self__
            method = stream_table(table, path, key)
            if method != "stream":
                original(path, key)
            else:
                logger.info("[ds41-v11] Engram stream key=%s rows=[%d,%d)",
                            key, table.vocab_start_idx, table.vocab_end_idx)
            end = clock()
            delta = thread_time_ns() - cpu
            last = faults()
            return (start, end, delta, None if major is None or last is None else last - major, method)

    def waiter(self, i, path, key, job):
        def wait(model_path, checkpoint_key, chunk_rows=65536):
            if (get_ident() != self.owner or i != self.done or model_path != path
                    or checkpoint_key != key or chunk_rows != 65536):
                raise RuntimeError("unexpected Engram callback sequence or binding")
            enter = clock()
            start, end, cpu, major, method = job.result()
            leave = clock()
            self.done += 1
            layer = LAYOUT[i][0]
            self.stats[f"reader{layer}"] = method
            self.stats[f"bg{layer}_ms"] = (end - start) // 10**6
            self.stats[f"bg{layer}_cpu_ms"] = cpu // 10**6
            self.stats[f"wait{layer}_ms"] = (leave - enter) // 10**6
            self.stats[f"lead{layer}_ms"] = max(0, enter - end) // 10**6
            if major is not None:
                self.stats[f"bg{layer}_major"] = major
            if i == 1:
                self.stats["bg_span_ms"] = (end - self.start_ns) // 10**6
        return wait

    def close(self, success):
        try:
            if self.pool is not None:
                self.pool.shutdown(wait=True, cancel_futures=not success)
            if success:
                for job in self.jobs:
                    job.result()
                if self.done != 2:
                    raise RuntimeError("incomplete Engram callbacks")
        finally:
            for table, hook in self.hooks:
                if vars(table).get("load_checkpoint") is hook:
                    del table.load_checkpoint
            self.hooks.clear()
            self.tables = ()


class Pipeline(Probe):
    def __init__(self, worker, request, enabled):
        super().__init__(worker, request)
        self.enabled = enabled
        self.early = getattr(multiprocessing.current_process(), "early_read", None)
        self.claimed = False
        self.scope_loader = self.plan = self.copies = None
        self.why = "no_iterator" if enabled else "disabled"

    def configure(self, loader, model, root):
        super().configure(loader, model, root)
        if not self.enabled:
            return
        if self.mode != "aux" or self.scope_loader is not loader:
            self.why = "v5_guard"
            return
        try:
            tables = tables_for(model, root, self.worker.local_rank)
        except Incompatible as error:
            self.why = str(error)
        except (ImportError, AttributeError, TypeError, ValueError, KeyError, IndexError,
                OSError, RuntimeError, NotImplementedError) as error:
            self.why = type(error).__name__
        else:
            self.plan = root, tables
            self.why = "no_prefetch"

    def summary(self):
        mode = "overlap" if self.copies else "serial"
        fields = dict(pipeline=mode, gate=self.why,
                      prefetch="local" if self.claimed else "native")
        if self.early:
            fields.update(self.early.stats())
        if len(self.files) == 83:
            fields["first41_ms"] = sum(x[0] for x in self.files[:41]) // 10**6
        if self.copies:
            fields.update(self.copies.stats)
        return super().summary() + " " + " ".join(f"{k}={v}" for k, v in fields.items())


@contextmanager
def pipeline_scope(run, default, utils):
    """Limit changes to the verified model on the calling worker thread."""
    cls = default.DefaultModelLoader
    if not run.enabled or not hasattr(utils, "_prefetch_all_checkpoints"):
        with observe(run, default, utils):
            yield
        return
    load = cls.load_weights
    prefetch = utils._prefetch_all_checkpoints
    owner = get_ident()
    iterator_code = getattr(utils.safetensors_weights_iterator, "__code__", None)

    def load_weights(loader, model, model_config):
        if (get_ident() != owner or run.scope_loader is not None or type(loader) is not cls
                or model_config is not run.worker.model_config or run.copies is not None):
            return load(loader, model, model_config)
        run.scope_loader = loader
        ok = False
        try:
            result = load(loader, model, model_config)
            ok = True
            return result
        finally:
            run.scope_loader = run.plan = None
            if run.copies:
                run.copies.close(ok)

    def schedule(sorted_files, *args, **kwargs):
        if (get_ident() == owner and run.plan is not None and run.scope_loader is not None
                and sys._getframe(1).f_code is iterator_code):
            root, tables = run.plan
            run.plan = None
            if (not args and kwargs.get("num_prefetch_threads") == 1
                    and tuple(map(Path, sorted_files)) == tuple(root / n for n in FILES)):
                run.copies = Copies(tables)
                run.copies.start()
                run.why = "verified"
                logger.info("%s overlap_begin tables=2 prefetch_files=81", run.label)
                if run.early and run.early.claim(root, run.worker.parallel_config.data_parallel_rank,
                                                 run.worker.local_rank):
                    run.claimed = True
                    return None
                # No matching early reader. Preserve v7's 81-file schedule.
                return prefetch(sorted_files[:81], **kwargs)
            run.why = "prefetch_layout"
        return prefetch(sorted_files, *args, **kwargs)

    with observe(run, default, utils):
        cls.load_weights = load_weights
        try:
            utils._prefetch_all_checkpoints = schedule
            yield
        finally:
            if utils._prefetch_all_checkpoints is schedule:
                utils._prefetch_all_checkpoints = prefetch
            if run.early:
                run.early.stop.set()
            if cls.load_weights is load_weights:
                cls.load_weights = load
