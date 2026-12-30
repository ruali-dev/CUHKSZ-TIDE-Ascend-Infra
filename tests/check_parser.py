"""Offline checks using the unmodified vLLM 0.30.0 argument parser."""

import argparse
import hashlib
import json
import os
from pathlib import Path
import sys
import tarfile
import types
from unittest.mock import patch

SOURCE = "vllm-0.30.0/vllm/utils/argparse_utils.py"
SHA256 = "3c99367eb8a5462d3cfd1c5f41732279ca977bbb57bd6b50d7f337e849b0941e"
MODEL = "/workspace/DeepSeek-V4.1-Flash-1214-w4a8"
ARCHIVE = Path(os.environ["DS41_SOURCES"]) / "v.tar.gz"


class Logger:
    def __init__(self):
        self.warnings = []

    def warning(self, *args):
        self.warnings.append(args)

    warning_once = warning
    error = warning


def load_parser(archive):
    with tarfile.open(archive, "r:gz") as tar:
        source = tar.extractfile(SOURCE).read()
    if hashlib.sha256(source).hexdigest() != SHA256:
        raise ValueError("Unexpected vLLM argparse_utils.py SHA-256")
    logger = Logger()
    package = types.ModuleType("vllm")
    module = types.ModuleType("vllm.logger")
    module.init_logger = lambda name: logger
    scope = {"__name__": "offline_argparse_utils"}
    with patch.dict(sys.modules, {"vllm": package, "vllm.logger": module}):
        exec(compile(source, SOURCE, "exec"), scope)
    return scope["FlexibleArgumentParser"], logger


def original_args(role):
    return [
        "serve", MODEL,
        "--host", "example.invalid", "--port", "8001" if role == "P" else "8002",
        "--data-parallel-size", "2", "--data-parallel-rpc-port", "13389",
        "--tensor-parallel-size", "8",
        "--served-model-name", "DeepSeek-V4.1-Flash-1214-w4a8",
        "--trust-remote-code", "--quantization", "ascend",
        "--gpu-memory-utilization", "0.85", "--enable-chunked-prefill",
        "--max-model-len", "1048576", "--max-num-seqs", "8",
        "--config", "candidate.yaml",
    ]


def make_parser():
    parser = PARSER(add_help=False)
    parser.add_argument("command")
    parser.add_argument("model")
    for key in ("host", "served-model-name", "quantization", "tokenizer-mode",
                "reasoning-parser", "worker-cls", "safetensors-load-strategy",
                "distributed-executor-backend", "tool-call-parser"):
        parser.add_argument("--" + key)
    for key in ("port", "data-parallel-size", "data-parallel-rpc-port",
                "tensor-parallel-size", "max-model-len", "max-num-seqs",
                "prefill-context-parallel-size", "block-size",
                "safetensors-prefetch-num-threads", "nnodes", "api-server-count"):
        parser.add_argument("--" + key, type=int)
    parser.add_argument("--gpu-memory-utilization", type=float)
    parser.add_argument("--engram-config", type=json.loads)
    for key in ("trust-remote-code", "enable-chunked-prefill",
                "enable-expert-parallel", "enable-ep-weight-filter", "enable-auto-tool-choice"):
        parser.add_argument("--" + key, action="store_true")
    parser.add_argument("--middleware", action="append", default=[])
    parser.add_argument("--headless", action="store_true")
    parser.add_argument("--speculative-config", type=json.loads)
    return parser


if __name__ == "__main__":
    from io import StringIO
    if not __debug__:
        raise RuntimeError("assertions required")
    PARSER, LOGGER = load_parser(ARCHIVE)
    for profile in ("v11-k4", "v12-k4", "v12-k5"):
        package = "ds41_engram_" + profile[:3]
        k = int(profile[-1])
        path = Path(__file__).resolve().parents[1] / "dist" / profile / package
        for role, headless in (("prefill", True), ("prefill", False), ("decode", False)):
            raw = (path / f"{role}-k{k}.yaml").read_text("utf8")
            argv = original_args("P" if role == "prefill" else "D")
            if headless:
                argv.append("--headless")
            parser = make_parser()
            with patch("builtins.open", return_value=StringIO(raw)):
                p = parser.parse_args(argv)
            assert not LOGGER.warnings and p.headless == headless
            assert p.speculative_config["num_speculative_tokens"] == k
            assert (p.data_parallel_size, p.tensor_parallel_size, p.max_model_len,
                    p.max_num_seqs, p.gpu_memory_utilization) == (2,8,1048576,8,0.85)
            worker = "experimental.ExperimentalDWorker" if role=="decode" and profile.startswith("v12") else "load_worker.LoadWorker"
            assert p.worker_cls == package + "." + worker
            assert p.distributed_executor_backend == package + ".fast_executor.FastExecutor"
            assert p.middleware == ([package + ".affinity.PrefillAffinityMiddleware"] if role=="prefill" else [])
            assert p.enable_expert_parallel and p.enable_ep_weight_filter and p.enable_auto_tool_choice
        print("PASS", profile, "upstream parser P / P headless / D")
