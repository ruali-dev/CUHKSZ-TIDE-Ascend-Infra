"""R3 heuristic checks for cross-topic output, parser leaks and loops."""
from collections import Counter
import re


class Quality:
    """Inspect deltas in memory. Retain only counts and flags."""
    def __init__(self, mode, case, delegate):
        self.mode, self.case, self.delegate = mode, case, delegate
        self.reason, self.text = [], []
        self.calls = 0

    def observe(self, delta):
        self.reason.append(delta.get("reasoning") or delta.get("reasoning_content") or "")
        self.text.append(delta.get("content") or "")
        self.calls += bool(delta.get("tool_calls"))
        if self.delegate is not None:
            self.delegate.observe(delta)

    def score(self):
        reason, text = "".join(self.reason), "".join(self.text).strip()
        full = reason + "\n" + text
        compact = re.sub(r"\s+", "", full)
        common = Counter(compact[i:i+32] for i in range(len(compact)-31))
        peak = max(common.values(), default=0)
        flags = []
        if re.search(r"[\ufffd\x00-\x08\x0b\x0c\x0e-\x1f\ud800-\udfff]|[|｜]DSML[|｜]", full):
            flags.append("invalid_text")
        if peak >= 6 or re.search(r"(.)\1{23,}|(.{2,16})\2{9,}", compact):
            flags.append("loop")
        if self.mode != "tool" and (not compact or self.calls):
            flags.append("empty_or_unexpected_call")
        if self.mode == "short-check" and text and not "391".startswith(text):
            flags.append("arithmetic_mismatch")
        markers = {
            "short-check": r"(?<!\d)17\D{0,15}23(?!\d)|(?<!\d)391(?!\d)",
            "sustain": r"展馆|培训教材|展厅|博物馆|档案|exhibition|museum|training manual",
            "chat-check": r"图书馆门口|上午十点",
            "tool": r"get_file_metadata|atlas-note\.md",
        }
        topics = [k for k, pattern in markers.items() if re.search(pattern, full, re.I)]
        allowed = "tool" if self.mode == "tool-result" else self.mode
        if any(k != allowed and (k != "short-check" or re.search(r"17\s*[×*xX]\s*23", full))
               for k in topics):
            flags.append("foreign_topic")
        if self.mode == "sustain":
            other = 128 if self.case.metadata["context_k"] == 32 else 32
            if str(self.case.metadata["seed"] - self.case.metadata["context_k"] + other) in full:
                flags.append("foreign_seed")
            if "sustain" not in topics:
                flags.append("missing_long_topic")
        q = dict(reason_chars=len(reason), text_chars=len(text), call_chunks=self.calls,
                 repeated_32char_peak=peak, topics=topics, flags=flags)
        if self.mode == "short-check":
            q["answer_391"] = text == "391" if text else None
        score = self.delegate.score() if self.delegate is not None else {"answer_ok": text == "391"}
        return dict(score, quality=q)
