# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
# SPDX-FileCopyrightText: 2026 ruali
# Modified by ruali: use the vLLM v0.30.0 deepseek_v41_encoding.py prompt
# fragments for length calibration of a single high-effort user turn only.
"""Exact and approximate retrieval calibration for the 1214 tokenizer."""
import hashlib
import json
import os
from pathlib import Path
import re

from context_case import build_case, check_answer
from probe import ROOT, SMOKE

TOKENIZER_SHA = "c90dfa01249db1be4245780a052ede752e1361c612ac6d08e2bdada7d599476b"
# vLLM 0.30.0 deepseek_v41_encoding.py, one user turn, default high, no tools.
PREFIX = ("<｜begin▁of▁sentence｜><｜System｜>Reasoning Effort: 50 "
          "(range 1-100, the higher the value, the more thorough the reasoning)\n\n<｜User｜>")
SUFFIX = "<｜Assistant｜><think>"
WINDOW, OUTPUT = 262144, 512
WINDOW_1M = 1048576
LONG_STAGES = (256, 512, 768, 1024)


TOKENIZER_PATH = Path(os.getenv("BENCHMARK_TOKENIZER") or ROOT / ".local" / "tokenizer.json")


def tokenizer():
    from tokenizers import Tokenizer
    data = TOKENIZER_PATH.read_bytes()
    if hashlib.sha256(data).hexdigest() != TOKENIZER_SHA:
        raise ValueError("Unexpected 1214 tokenizer digest")
    tok = Tokenizer.from_buffer(data)
    tok.no_truncation()
    tok.no_padding()
    return tok


def encode(tok, text):
    return tok.encode(PREFIX + text + SUFFIX, add_special_tokens=False)


class Retrieval:
    def __init__(self, kib, seed, *, window=WINDOW):
        exact = window == WINDOW_1M
        if (exact and kib not in LONG_STAGES) or (not exact and (window != WINDOW or not 8 <= kib <= 256)):
            raise ValueError("Unsupported stage for this retrieval window")
        tok = tokenizer()
        target = min(kib * 1024, window - OUTPUT)

        def count(text):
            return len(encode(tok, text))

        if count(SMOKE["messages"][0]["content"]) != 42:
            raise ValueError("Historical 42-token calibration failed")
        prompt, self.expected = build_case(target, count, seed, exact=exact)
        encoding = encode(tok, prompt)
        n = len(encoding)
        positions = []
        for code in self.expected:
            pos = len(PREFIX) + prompt.index(code)
            positions.append(encoding.char_to_token(pos))
        if not target - (0 if exact else 16) <= n <= target or n + OUTPUT > window:
            raise ValueError("Invalid request length")
        if any(abs(pos / n - frac) > .035 for pos, frac in zip(positions, (.05, .5, .95))):
            raise ValueError("Unexpected needle positions")
        self.payload = dict(SMOKE, max_tokens=OUTPUT, messages=[{"role": "user", "content": prompt}])
        self.description = f"单条中文三点检索，预计输入 {n} tokens，最多生成 {OUTPUT} tokens"
        self.metadata = dict(
            case_version=1, seed=seed, context_k=kib, target_prompt_tokens=target,
            local_prompt_tokens=n, output_budget=OUTPUT, needle_token_offsets=positions,
            distractors=len(re.findall(r"[0-9]{6}", prompt)) - 3,
            user_utf8_bytes=len(prompt.encode()), user_sha256=hashlib.sha256(prompt.encode()).hexdigest(),
        )
        if exact:
            raw = json.dumps(self.payload, ensure_ascii=False).encode("utf8")
            self.metadata.update(case_version=2, window_tokens=window, body_bytes=len(raw),
                                 body_sha256=hashlib.sha256(raw).hexdigest(), user_chars=len(prompt),
                                 tokenizer_sha256=TOKENIZER_SHA, client_idle_timeout_s=1200)

    def grade(self, text):
        return check_answer(text, self.expected)

    def validate_usage(self, report):
        actual = report.get("prompt_tokens")
        diff = None if actual is None else actual - self.metadata["local_prompt_tokens"]
        report["prompt_token_delta"] = diff
        report["count_match"] = None if diff is None else diff == 0
        report["ok"] = report["ok"] and diff == 0
