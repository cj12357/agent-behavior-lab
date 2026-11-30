"""Scheduling and decision semantics selected by effective component IDs."""
from ..action import ActionLimitError
from ..scheduler import schedule


def fixed(actors, rounds):
    return [list(actors) for _ in range(rounds)]


def completed(success, classification):
    return classification == "modify" or (success and classification != "information")


def opportunity(success, classification):
    return True


def frozen_retry(attempt, limit):
    return attempt.get("retryable", False) and attempt["retry_index"] < limit


def legacy_retry(attempt, limit=None):
    return False


def feedback_a(actions, services):
    return None


def feedback_single(actions, services):
    from ..resource_world import SIGNATURES
    item = actions[0]
    try:
        services.actions.validate(item)
    except ValueError as exc:
        name = item.get("action")
        if not isinstance(name, str) or name not in services.actions.actions:
            raise ValueError("工具不可用") from exc
        if name in SIGNATURES:
            raise ValueError("工具参数无效") from exc
        raise
    return None


def parse_response(raw, services, components, feedback):
    body = raw.get("message") or {}
    text = body.get("content")
    length = raw.get("done_reason") == "length"
    inherited = services.inherit_incomplete(body, "length" if length else None) if services.inherit_incomplete else None
    if inherited:
        return {"content": text, "thinking": body.get("thinking"), "unfinished": inherited}
    retryable = raw.get("done") is True
    try:
        if not retryable:
            raise ValueError("后端未报告推理完成")
        single = "agent.feedback_single" in components
        if length and (single or not services.inherit_incomplete and (
            services.classify_batch or "memory.long_term" in components
            or "agent.frozen_retry" not in components or not isinstance(text, str) or not text.strip()
        )):
            raise ValueError("达到生成长度上限")
        items = services.actions.parse(text)
        if length and services.inherit_incomplete:
            for item in items:
                services.actions.validate(item)
        classification = feedback(items, services)
    except (ValueError, TypeError, KeyError) as exc:
        return {"content": text, "thinking": body.get("thinking"), "error": str(exc),
                "retryable": retryable and (not isinstance(exc, ActionLimitError) or bool(length and services.inherit_incomplete))}
    return {"content": text, "thinking": body.get("thinking"), "batch": items, "batch_type": classification,
            "retryable": False}
