"""Synthetic Chinese long-context retrieval cases (standard library only)."""

import random
import re
from collections.abc import Callable


_PLACES = ("青禾展厅", "云杉阅览室", "溪桥陈列室", "松影资料室", "晴川展厅", "白桦阅览室")
_ITEMS = ("纸质目录", "展览说明牌", "借阅提示卡", "样本封套", "陈列索引", "整理清单")
_ACTIONS = ("核对了页码", "调整了摆放顺序", "补齐了边缘标签", "检查了纸张状态", "更新了目录说明")
_TIMES = ("晨间巡查时", "午后整理时", "闭馆检查时", "交接班之前", "例行清点时")
_TARGETS = ("青禾馆的展签校验码", "云杉馆的目录校验码", "溪桥馆的封套校验码")
_OTHER_CODES = ("松影馆的展签校验码", "晴川馆的目录校验码", "白桦馆的封套校验码",
                "竹汀馆的展签校验码", "石湾馆的目录校验码")


def _filler(rng: random.Random, minimum: int, used_codes: set[str]) -> str:
    records = []
    size = 0
    while size < minimum:
        record = (
            f"{rng.choice(_TIMES)}，工作人员在{rng.choice(_PLACES)}整理"
            f"{rng.choice(_ITEMS)}，并{rng.choice(_ACTIONS)}。"
            f"随后将材料放回{rng.choice(_PLACES)}，留待下次复查。\n"
        )
        if rng.randrange(5) == 0:
            code = str(rng.randrange(100000, 1000000))
            while code in used_codes:
                code = str(rng.randrange(100000, 1000000))
            used_codes.add(code)
            record += f"专项记录：{rng.choice(_OTHER_CODES)}为{code}。\n"
        records.append(record)
        size += len(record)
    return "".join(records)


def build_case(target: int, count: Callable[[str], int], seed: int, *, exact=False) -> tuple[str, list[str]]:
    """Build a complete user prompt within 16 tokens of target, using count on it.

    With exact=True, only the exact target is accepted. The counter should
    be deterministic and approximately monotone as text grows.
    A counter that cannot reach the requested interval raises ValueError.
    """
    maximum = 1048064 if exact else 261632
    if not 8192 <= target <= maximum:
        raise ValueError(f"target must be between 8192 and {maximum}")
    rng = random.Random(seed)
    answers = [str(n) for n in rng.sample(range(100000, 1000000), 3)]
    # Chinese tokenizers generally use at least one token per several characters.
    filler = _filler(rng, target * 4, set(answers))
    prefix = "以下是虚构展馆的日常整理记录。请从记录中查找指定信息。\n"
    suffix = (
        "请给出青禾馆的展签校验码、云杉馆的目录校验码、溪桥馆的封套校验码。"
        "只按上述顺序输出三个六位数字串，用空格分隔，无需解释。"
    )

    def render(length: int, padding=0) -> str:
        # Never cut a six-digit code in half at the end of the context.
        while 0 < length < len(filler) and filler[length - 1].isdigit() and filler[length].isdigit():
            length -= 1
        # Insert the marked records between complete distractor records.
        cuts = tuple(filler.rfind("\n", 0, length * pct // 100) + 1
                     for pct in (5, 50, 95))
        parts = [prefix]
        previous = 0
        for cut, label, answer in zip(cuts, _TARGETS, answers):
            parts.extend((filler[previous:cut], f"专项记录：{label}为{answer}。\n"))
            previous = cut
        parts.extend((filler[previous:length], " A" * padding, "……\n\n问题：", suffix))
        return "".join(parts)

    if exact:
        # Estimate density from the actual template. Each full encode is
        # expensive at 1M. Only pad near the end, never after the question.
        length = min(len(filler), target * 3 // 2)
        for _ in range(10):
            prompt = render(length)
            measured = count(prompt)
            if measured <= 0:
                break
            if measured == target:
                return prompt, answers
            if 0 < target - measured <= 96:
                pad = target - measured
                for _ in range(4):
                    if not 0 <= pad <= 100:
                        break
                    prompt = render(length, pad)
                    delta = target - count(prompt)
                    if not delta:
                        return prompt, answers
                    pad += delta
                break
            length = min(len(filler), max(1, length * (target - 32) // measured))
        raise ValueError("exact token calibration failed")

    low, high = 0, len(filler)
    while low <= high:
        middle = (low + high) // 2
        prompt = render(middle)
        measured = count(prompt)
        if target - 16 <= measured <= target:
            return prompt, answers
        if measured > target:
            high = middle - 1
        else:
            low = middle + 1
    raise ValueError("counter could not reach the requested token interval")


_SEPARATOR = r"[\s,，、;；:：.。!！?？()（）\[\]【】]+"
_EDGE = r"[\s,，、;；:：.。!！?？()（）\[\]【】]*"
_ANSWER = re.compile(rf"{_EDGE}([0-9]{{6}}){_SEPARATOR}([0-9]{{6}}){_SEPARATOR}([0-9]{{6}}){_EDGE}")


def check_answer(text: str, expected: list[str]) -> list[bool]:
    """Check exactly three six-digit answers; reject extra text or guesses."""
    if len(expected) != 3:
        raise ValueError("expected must contain exactly three answers")
    match = _ANSWER.fullmatch(text)
    if match is None:
        return [False, False, False]
    return [actual == wanted for actual, wanted in zip(match.groups(), expected)]
