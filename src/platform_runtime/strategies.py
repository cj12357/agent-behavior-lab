"""Cognition policies produce work records; W only stores them."""
def feedback_batch(actions, classify):
    kinds = {classify(item) for item in actions}
    if not kinds or kinds == {"end"} and len(actions) == 1:
        return "end"
    if kinds == {"information"}:
        return "information"
    if kinds == {"modify"}:
        return "modify"
    raise ValueError("A+ 批次须全为信息获取、全为环境修改，或单独结束")


def incomplete_reasoning(message, finish_reason):
    thought = message.get("thinking")
    content = message.get("content", "")
    if finish_reason == "length" and isinstance(thought, str) and thought.strip() and isinstance(content, str) and not content.strip():
        return {"kind": "incomplete_reasoning", "thinking": thought, "content": content,
                "truncation_reason": "length", "thinking_complete": False}
    return None
