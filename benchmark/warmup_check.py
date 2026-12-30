"""The original 18-request order, without platform-specific checkpoint polling."""
import re

from baseline import Sustain, paired
from probe import SMOKE
from retrieval import encode, tokenizer
from tool_case import ToolCase

SEED = 7319240
COUNT = 18


class Short:
    payload = dict(SMOKE, max_tokens=32)
    metadata = {"local_prompt_tokens": 42}
    description = "42-token 短问"

    def validate_usage(self, r):
        r["count_match"] = r.get("prompt_tokens") == 42
        r["ok"] = bool(r["count_match"] and r.get("finish_reason") in ("stop", "length")
                       and 0 < (r.get("completion_tokens") or 0) <= 32)


class Chat:
    description = "普通中文对话"
    metadata = {"case": "meeting-reminder"}
    payload = dict(SMOKE, max_tokens=512, messages=[{"role": "user", "content":
        "明天上午十点在图书馆门口集合，请帮我写一句自然的中文群聊提醒。"
        "保留“明天”“上午十点”“图书馆门口”三个短语，只给出提醒本身。"}])

    def __init__(self):
        self.parts = []
        self.called = False

    def observe(self, delta):
        self.parts.append(delta.get("content") or "")
        self.called |= bool(delta.get("tool_calls"))

    def score(self):
        text = "".join(self.parts).strip()
        hits = [s in text for s in ("明天", "上午十点", "图书馆门口")]
        clean = not self.called and not re.search(r"DSML|</?think>", text, re.I)
        return dict(answer_ok=all(hits) and clean, keyword_hits=hits, plain_chat=clean,
                    text_chars=len(text))


def prepare():
    tok = tokenizer()
    if len(encode(tok, SMOKE["messages"][0]["content"]).ids) != 42:
        raise ValueError("Short calibration mismatch")
    return {k: Sustain(tok, k, SEED + k) for k in (32, 128)}


def steps(cases):
    for i in range(6):
        yield "short-42", "short-check", Short(), 2 if i else 0
    for k in (32, 128):
        for i in range(4):
            yield f"prefix-{k}k-{i+1}", "sustain", cases[k], 0
    yield "chat", "chat-check", Chat(), 0
    yield "tool-selection", "tool", ToolCase(), 0
    for mode, case in paired([], 0):
        yield "pair-" + mode, mode, case, 0
