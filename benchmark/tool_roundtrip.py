"""Construct two in-memory tool turns. No tool or request is run here."""
import json
import secrets

from tool_case import ToolCase


class Selection(ToolCase):
    def __init__(self, pair):
        super().__init__()
        self.metadata = {"case": "roundtrip_selection", "pair": pair, "tool_case_version": 2}
        self.payload["messages"][0]["content"] = (
            "请调用一次 get_file_metadata 查询虚构仓库中 docs/atlas-note.md 的文件大小。"
            "必须先调用工具，不能猜测。收到工具返回后，只输出 size_bytes 的十进制整数，"
            "不要添加千位分隔符、单位、说明或代码块，不要重复调用。"
        )
        self.reasoning = []
        self.content = []

    def observe(self, delta):
        super().observe(delta)
        self.reasoning.append(delta.get("reasoning") or delta.get("reasoning_content") or "")
        self.content.append(delta.get("content") or "")

    def assistant_message(self):
        message = {"role": "assistant", "content": "".join(self.content) or None,
                   "tool_calls": [self.validated_call()]}
        if any(self.reasoning):
            message["reasoning"] = "".join(self.reasoning)
        return message


class Result(ToolCase):
    def __init__(self, selection):
        super().__init__()
        assistant = selection.assistant_message()
        call = assistant["tool_calls"][0]
        self.expected = str(10_000_000 + secrets.randbelow(90_000_000))
        result = {"role": "tool", "tool_call_id": call["id"],
                  "content": json.dumps({"size_bytes": int(self.expected)})}
        self.payload = {**selection.payload, "messages": [
            *selection.payload["messages"], assistant, result]}
        self.metadata = {"case": "roundtrip_result", "pair": selection.metadata["pair"],
                         "tool_case_version": 2, "reasoning_replayed": "reasoning" in assistant,
                         "call_id_linked": result["tool_call_id"] == call["id"]}
        self.content = []

    def observe(self, delta):
        super().observe(delta)
        self.content.append(delta.get("content") or "")

    def score(self):
        matches = "".join(self.content).strip() == self.expected
        no_calls = not self._calls and not self._invalid
        return {"answer_ok": matches and no_calls, "size_match": matches,
                "no_repeat_call": no_calls, "tool_call_count": len(self._calls),
                "dsml_detected": self._dsml}
