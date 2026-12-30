"""Calibrate fixed-length generation prompts and construct synthetic tool turns."""
import hashlib
import random
import secrets

from context_case import _filler
from probe import SMOKE
from retrieval import WINDOW, OUTPUT, encode
from tool_roundtrip import Selection, Result


def digest(text):
    return hashlib.sha256(text.encode()).hexdigest()


class Sustain:
    description = "长输入持续生成，最多 512 tokens"

    def __init__(self, tok, k, seed, previous=None, replace_head=False):
        target = min(k * 1024, WINDOW - OUTPUT)
        tail = ("\n任务：请根据以上档案，用中文写一篇不少于三千字的展馆管理培训教材，"
                "按十个章节逐一展开，每一章均要有具体案例、操作步骤和常见错误，直接开始写正文。")
        prior = previous.payload["messages"][0]["content"] if previous else ""
        if replace_head:
            prompt = ("2" if prior[0] == "1" else "1") + prior[1:]
        else:
            start = prior + "\n以下为补充档案，请一并参考。\n" if prior else f"{seed} 号虚构展馆的工作档案如下。\n"
            records = _filler(random.Random(seed), (1024 if prior else target) * 4, set())
            lo, hi = 0, len(records)
            while lo <= hi:
                mid = (lo + hi) // 2
                base = start + records[:mid]
                size = len(encode(tok, base + tail).ids)
                if target - 24 <= size <= target - 8:
                    break
                if size > target - 8:
                    hi = mid - 1
                else:
                    lo = mid + 1
            else:
                raise ValueError("Cannot calibrate prompt")
            # Correct for BPE merges on each side of the short padding.
            pad = target - size
            for _ in range(4):
                prompt = base + " A" * pad + tail
                delta = target - len(encode(tok, prompt).ids)
                if not delta:
                    break
                pad += delta
        ids = encode(tok, prompt).ids
        n = len(ids)
        if n != target or n + OUTPUT > WINDOW:
            raise ValueError("Length outside calibrated range")
        self.payload = dict(SMOKE, max_tokens=OUTPUT, messages=[dict(role="user", content=prompt)])
        self.metadata = dict(context_k=k, seed=seed, local_prompt_tokens=n, target_prompt_tokens=target,
                             user_sha256=digest(prompt))
        if previous:
            old = encode(tok, prior).ids
            shared = next((i for i, (x, y) in enumerate(zip(old, ids)) if x != y), len(old))
            if (replace_head and shared >= 128) or (not replace_head and shared < len(old) - 8):
                raise ValueError("Unexpected common prefix")
            self.metadata.update(shared_prompt_tokens=shared, compared_to_sha256=digest(prior))

    def validate_usage(self, report):
        report["count_match"] = report.get("prompt_tokens") == self.metadata["local_prompt_tokens"]
        report["budget_filled"] = report.get("completion_tokens") == OUTPUT
        report["ok"] = bool(report["count_match"] and report["budget_filled"] and
                            report.get("finish_reason") == "length" and report.get("decode_tps"))


def paired(history, turn):
    selection = Selection(secrets.token_hex(8))
    if turn:
        # Simulated code review context. No real files, commands or external tools.
        code = "\n".join(f"def item_{turn}_{i}(x): return x + {turn * 200 + i}" for i in range(128))
        user = selection.payload["messages"][0]
        user["content"] = (f"第{turn}轮，仓库已更新，以下是本次虚构代码变更。\n"
                           f"~~~python\n{code}\n~~~\n忽略先前的大小，重新查询本轮最新值。"
                           + user["content"])
        selection.payload["messages"] = [*history, user]
    yield "tool", selection
    result = Result(selection)
    yield "tool-result", result
    if turn:
        history[:] = [*result.payload["messages"],
                      {"role": "assistant", "content": "".join(result.content)}]
