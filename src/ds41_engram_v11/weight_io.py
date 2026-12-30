"""1214-only startup I/O. No torch import from the page-cache thread."""
import hashlib
import json
import os
from pathlib import Path
import re
import threading
from time import monotonic_ns

from .load_probe import FILES, INDEX, INDEX_SHA

from .dspark_guard import ROOT, profile

EXPERT = re.compile(r"layers\.([0-9]{1,2})\.ffn\.experts\.([0-9]{1,3})\.w[123]\."
                    r"(weight|weight_scale|weight_offset|scale_bias)")
BLOCK = 16 << 20


def read_exact(file, view):
    while view:
        n = file.readinto(view)
        if not n:
            raise EOFError("short checkpoint read")
        view = view[n:]


def header(file):
    size = os.fstat(file.fileno()).st_size
    length = int.from_bytes(file.read(8), "little")
    if not 0 < length <= min(4 << 20, size - 8):
        raise ValueError("header length")
    data = bytearray(length)
    read_exact(file, memoryview(data))
    entries = json.loads(data)
    entries.pop("__metadata__", None)
    start = length + 8
    last = start
    spans = {}
    for key, item in sorted(entries.items(), key=lambda pair: pair[1]["data_offsets"]):
        a, b = item["data_offsets"]
        if (type(a) is not int or type(b) is not int or start + a != last
                or not a <= b <= size - start):
            raise ValueError("non-contiguous tensor offsets")
        last = start + b
        spans[key] = (start + a, last)
    if last != size:
        raise ValueError("checkpoint size")
    return entries, spans


def wanted(spans, dp):
    # Each item in the ordered mapping corresponds to a validated byte range.
    # Unknown tensors and MTP stay included. This only schedules speculative
    # reads and has no authority to change the real weight iterator.
    ranges = []
    for key, (a, b) in spans.items():
        m = EXPERT.fullmatch(key)
        if m and int(m[1]) < 40 and int(m[2]) < 384 and int(m[2]) // 192 != dp:
            continue
        if ranges and a - ranges[-1][1] <= 65536:
            ranges[-1] = (ranges[-1][0], b)
        else:
            ranges.append((a, b))
    return ranges


class EarlyRead:
    def __init__(self, root, dp, rank):
        self.identity = (root, dp, rank)
        self.stop = threading.Event()
        self.state = "starting"
        self.count = self.total = self.initial = self.lead = 0
        self.start = monotonic_ns()
        self.finish = None

    def run(self):
        root, dp, rank = self.identity
        try:
            index = root / INDEX
            if index.stat().st_size != 18068587 or hashlib.sha256(index.read_bytes()).hexdigest() != INDEX_SHA:
                self.state = "index"
                return
            self.state = "reading"
            buf = memoryview(bytearray(BLOCK))
            for name in FILES[:81][rank::8]:
                if self.stop.is_set():
                    self.state = "stopped"
                    return
                with (root / name).open("rb", buffering=0) as f:
                    _, spans = header(f)
                    for a, b in wanted(spans, dp):
                        f.seek(a)
                        while a < b:
                            if self.stop.is_set():
                                self.state = "stopped"
                                return
                            size = min(BLOCK, b-a)
                            read_exact(f, buf[:size])
                            self.total += size
                            a += size
                self.count += 1
            self.state = "done"
        except Exception as e:
            # Advisory only. The original iterator still validates every file.
            self.state = "error_" + type(e).__name__
        finally:
            self.finish = monotonic_ns()

    def claim(self, root, dp, rank):
        if self.identity != (root, dp, rank) or self.state not in ("reading", "done"):
            self.stop.set()
            return False
        self.initial = self.total
        self.lead = (monotonic_ns() - self.start) // 10**6
        return True

    def stats(self):
        return dict(early=self.state, early_files=self.count, early_bytes=self.total,
                    early_initial=self.initial, early_lead_ms=self.lead,
                    early_ms=((self.finish or monotonic_ns()) - self.start) // 10**6)


def start_early(kwargs):
    try:
        if (os.getenv("DS41_PREFETCH_MODE", "local") != "local"
                or os.getenv("DS41_ENGRAM_MODE", "overlap") != "overlap"
                or os.getenv("DS41_LOAD_MODE", "auto") != "auto"):
            return None
        cfg, rank = kwargs["vllm_config"], kwargs["local_rank"]
        p = cfg.parallel_config
        dp = p.data_parallel_rank
        if (cfg.load_config.safetensors_prefetch_num_threads != 1
                or dp not in (0, 1) or rank not in range(8) or Path(cfg.model_config.model) != ROOT
                or cfg.load_config.safetensors_load_strategy != "prefetch"
                or not p.enable_ep_weight_filter or p.expert_placement_strategy != "linear"
                or p.enable_eplb or profile(cfg) not in ("base", "dspark")):
            return None
        job = EarlyRead(ROOT, dp, rank)
        threading.Thread(target=job.run, name="ds41-read", daemon=True).start()
        return job
    except (AttributeError, TypeError, KeyError, RuntimeError, OSError):
        return None


def stream_table(table, path, key):
    """After verify_tables only. Fall back before writing, never after a partial write."""
    if os.getenv("DS41_TABLE_MODE", "stream") != "stream":
        return "stock"
    import torch
    scale = key.removesuffix(".weight") + ".scale"
    start, end = table.vocab_start_idx, table.vocab_end_idx
    rows = table.num_embeddings
    try:
        root = Path(path)
        slot = table.layer_hash_index
        name = FILES[81 + slot]
        index = table._checkpoint_index(root, key)
        if index[key] != name or index[scale] != name:
            return "binding"
        source = root / name
        with source.open("rb", buffering=0) as f:
            entries, spans = header(f)
        if set(entries) != {key, scale} or not 0 <= start < end <= rows:
            return "layout"
        for k, width, dtype in ((key, 256, "I8"), (scale, 8, "F8_E8M0")):
            if (entries[k]["dtype"] != dtype or entries[k]["shape"] != [rows, width]
                    or spans[k][1] - spans[k][0] != rows * width):
                return "layout"
        # A zero-copy NumPy view only, confined to this TP's registered CPU
        # tensor. No ctypes pointers and no NPU or collective calls here.
        dest = table.weight.detach().numpy()
        if (not dest.flags.c_contiguous or not dest.flags.writeable
                or dest.ctypes.data != table.weight.data_ptr() or dest.nbytes != (end-start)*256):
            return "target"
        codes = memoryview(dest).cast("B")
        raw = torch.empty((65536, 8), device="cpu", dtype=torch.uint8)
        scales = raw.view(torch.float8_e8m0fnu)
        buf = memoryview(raw.numpy()).cast("B")
    except (ImportError, AttributeError, RuntimeError, TypeError, KeyError, IndexError,
            ValueError, OSError, EOFError, BufferError) as exc:
        return "fallback_" + type(exc).__name__

    # Separate sequential file cursors for codes and scales. Each read is
    # bounded by the tensor span above. Preserve stock E8M0 -> FP32 copy_.
    with source.open("rb", buffering=0) as wf, source.open("rb", buffering=0) as sf:
        wf.seek(spans[key][0] + start*256)
        sf.seek(spans[scale][0] + start*8)
        for i in range(0, end-start, 65536):
            n = min(65536, end-start-i)
            read_exact(wf, codes[i*256:(i+n)*256])
            read_exact(sf, buf[:n*8])
            table.weight_scale_inv.data[i:i+n].copy_(scales[:n])
    return "stream"
