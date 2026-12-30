"""Synthetic, read-only tool-call benchmark. No tools are executed."""
from copy import deepcopy
import json
import re

from probe import SMOKE


_NAME = "get_file_metadata"
_PATH = "docs/atlas-note.md"
_DSML = re.compile(r"<[|｜]DSML[|｜]\s*(?:tool_calls|calls|invoke|parameter)\b", re.IGNORECASE)
_ID = re.compile(r"[A-Za-z0-9_-]{1,128}\Z")


def _unique_object(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError("duplicate key")
        result[key] = value
    return result


class ToolCase:
    description = "单次模拟只读文件元数据工具调用，最多生成 512 tokens"
    metadata = {"case": "tool", "tool_case_version": 1}

    def __init__(self):
        self.payload = deepcopy(SMOKE)
        self.payload.update(
            temperature=0, stream=True, max_tokens=512,
            stream_options={"include_usage": True}, tool_choice="auto",
            messages=[{"role": "user", "content": (
                f"请调用 {_NAME} 查询虚构仓库中相对路径 {_PATH} 的文件元数据。"
                "只调用一次工具，传入该路径，不要输出解释或模拟结果。"
            )}],
            tools=[{"type": "function", "function": {
                "name": _NAME, "description": "模拟只读查询仓库内文件的元数据。",
                "parameters": {"type": "object", "properties": {
                    "path": {"type": "string", "description": "仓库内相对文件路径"},
                }, "required": ["path"], "additionalProperties": False},
            }}],
        )
        self._calls = {}
        self._invalid = False
        self._dsml = False
        self._tail = ""

    def observe(self, delta: dict):
        """Consume a streamed delta, retaining only bounded call fields."""
        content = delta.get("content")
        if isinstance(content, str):
            text = self._tail + content
            self._dsml |= bool(_DSML.search(text))
            self._tail = text[-32:]
        calls = delta.get("tool_calls")
        if calls is None:
            return
        if not isinstance(calls, list):
            self._invalid = True
            return
        for part in calls:
            if not isinstance(part, dict) or type(part.get("index")) is not int or not 0 <= part["index"] < 128:
                self._invalid = True
                continue
            call = self._calls.setdefault(part["index"], {"id": "", "type": "", "name": "", "arguments": ""})
            function = part.get("function")
            if function is not None and not isinstance(function, dict):
                self._invalid = True
                continue
            for key, value in (("id", part.get("id")), ("type", part.get("type")),
                               ("name", (function or {}).get("name")),
                               ("arguments", (function or {}).get("arguments"))):
                if value is None:
                    continue
                if not isinstance(value, str) or len(call[key]) + len(value) > 4096:
                    self._invalid = True
                else:
                    call[key] += value

    def score(self):
        count = len(self._calls)
        call = next(iter(self._calls.values())) if count == 1 else {}
        single = count == 1 and set(self._calls) == {0} and not self._invalid
        id_ok = bool(_ID.fullmatch(call.get("id", "")))
        type_ok = call.get("type") == "function"
        name_ok = call.get("name") == _NAME
        try:
            args = json.loads(call.get("arguments", ""), object_pairs_hook=_unique_object)
            args_ok = args == {"path": _PATH}
        except (ValueError, RecursionError):
            args_ok = False
        return {"answer_ok": bool(single and id_ok and type_ok and name_ok and args_ok),
                "tool_call_count": count, "single_call_ok": single, "id_ok": id_ok,
                "type_ok": type_ok, "name_ok": name_ok, "arguments_ok": args_ok,
                "dsml_detected": self._dsml}

    def validated_call(self):
        """Return a validated tool call for replay in memory only."""
        if not self.score()["answer_ok"]:
            raise ValueError("Invalid tool selection")
        call = self._calls[0]
        return {"id": call["id"], "type": "function",
                "function": {"name": call["name"], "arguments": call["arguments"]}}
