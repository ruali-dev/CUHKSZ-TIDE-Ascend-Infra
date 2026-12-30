"""Build two identical inputs and a reversed tail under one fresh session."""
from copy import deepcopy
import hashlib
import json
import secrets

from retrieval import Retrieval, encode, tokenizer, WINDOW_1M


def common_prefix(a, b):
    count = 0
    for left, right in zip(a, b):
        if left != right:
            break
        count += 1
    return count


def prepare():
    original = Retrieval(1024, 7319240 + 1024, window=WINDOW_1M)
    tok = tokenizer()
    session = secrets.token_hex(12)
    prompts = [original.payload["messages"][0]["content"]] * 3
    old = "请给出青禾馆的展签校验码、云杉馆的目录校验码、溪桥馆的封套校验码。只按上述顺序输出三个六位数字串，用空格分隔，无需解释。"
    new = "请给出溪桥馆的封套校验码、云杉馆的目录校验码、青禾馆的展签校验码。只按上述顺序输出三个六位数字串，用空格分隔，无需解释。"
    if not prompts[0].endswith(old):
        raise ValueError("Unexpected original question")
    prompts[2] = prompts[2][:-len(old)] + new

    # No padding changes are required for this permutation.
    target = 1048064
    original_ids = encode(tok, prompts[0]).ids
    ids = [original_ids, original_ids, encode(tok, prompts[2]).ids]
    if any(len(item) != target for item in ids):
        raise ValueError("Unexpected templated length")

    cases = []
    for index, prompt in enumerate(prompts):
        case = deepcopy(original)
        case.payload["messages"][0]["content"] = prompt
        case.expected = original.expected if index < 2 else list(reversed(original.expected))
        case.description = f"1M retrieval cache calibration request {index + 1}"
        case.payload["session_id"] = session
        body_raw = json.dumps(case.payload, ensure_ascii=False).encode("utf8")
        lcp = common_prefix(ids[index], original_ids)
        case.metadata.update(user_utf8_bytes=len(prompt.encode("utf8")),
                             user_sha256=hashlib.sha256(prompt.encode("utf8")).hexdigest(),
                             body_sha256=hashlib.sha256(body_raw).hexdigest(), body_bytes=len(body_raw),
                             local_prompt_tokens=len(ids[index]), target_prompt_tokens=target,
                             lcp_tokens=lcp)
        if len(ids[index]) + case.payload["max_tokens"] > 1048576 or not all(case.grade(" ".join(case.expected))):
            raise ValueError("Invalid budget or answer")
        cases.append(case)
    if cases[0].payload != cases[1].payload or all(cases[2].grade(" ".join(cases[1].expected))):
        raise ValueError("Bad repeat or missing reversal")
    return cases
