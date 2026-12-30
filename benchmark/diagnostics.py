"""Recognize bounded HTTP error categories without printing response text."""


def error_category(status, data):
    """Map bounded error bodies to fixed diagnostics. Never persist response text."""
    msg = data.lower()
    if status == 413 or any(x in msg for x in (b"request entity too large", b"payload too large",
                                                b"request body too large")):
        return "payload_too_large"
    if b"upstream request timeout" in msg or b"upstream timed out" in msg or status == 504:
        return "gateway_timeout"
    if any(x in msg for x in (b"npu out of memory", b"npu oom", b"acl_error_rt_memory_allocation")):
        return "npu_oom_reported"
    if (b"kv cache" in msg or b"kv_cache" in msg) and any(x in msg for x in (
            b"insufficient", b"not enough", b"no available", b"larger than", b"exceeds")):
        return "kv_capacity_reported"
    if (b"maxlength" in msg or b"max length" in msg or b"too many characters" in msg
            or "字符".encode() in msg and "长度".encode() in msg):
        return "possible_character_limit"
    if b"--enable-auto-tool-choice" in msg and b"--tool-call-parser" in msg:
        return "auto_tool_choice_requires_flags"
    if b"--tool-call-parser" in msg:
        return "tool_parser_required"
    if b"tool_choice" in msg or b"tool choice" in msg:
        return "tool_choice_rejected"
    if any(x in msg for x in (b"context length", b"maximum context", b"max_model_len",
                               b"max-model-len", b"context_length_exceeded")):
        return "context_limit"
    return "http_status"
