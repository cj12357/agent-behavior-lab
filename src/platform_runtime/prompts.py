"""Render existing prompt dialects from the active capabilities of one Agent."""
from .. import agent, recall, resource_world, work_context
from ..action import SIGNATURES
from ..environment import FileWorld
from ..platform_config.catalog import REGISTRY


def file_prompt(components, actions):
    identity = components["agent.identity"]["parameters"]
    presentation = components["agent.prompt_files"]["parameters"]["private_format"]
    cfg = {"task": identity["task"], "private": {"actor": identity["private"]},
           "structured_private": presentation == "structured",
           "context_layout": "compact_i" if presentation == "compact" else "legacy",
           "actions": actions.options.get("limit", 1),
           "feedback_mode": "A+" if "agent.feedback_a_plus" in components else "A",
           "memory_mode": "M1" if "recall" in actions.actions else "M0",
           "recall_interface": "m1.1" if "memory.recall_m11" in components else "legacy"}
    compact = presentation == "compact"
    extra = recall.instructions(cfg, include_feedback=not compact)
    rules = (work_context.compact_rules(cfg, extra) if compact else
             "\n".join(filter(None, (FileWorld.instructions(cfg["actions"], immediate=cfg["feedback_mode"] == "A+"), extra))))
    selected = set(actions.actions)
    if not set(SIGNATURES) <= selected or selected - set(SIGNATURES) - {"recall"}:
        names = [name for name in SIGNATURES if name in selected]
        for delimiter, compact_args in (("；", ", "), ("；", ",")):
            original = delimiter.join(f"{name}({compact_args.join(args)})" if args or compact_args == ", " else name
                                      for name, args in SIGNATURES.items())
            visible = [f"{name}({compact_args.join(SIGNATURES[name])})" if SIGNATURES[name] or compact_args == ", " else name
                       for name in names]
            visible.extend(f"{name}({compact_args.join(actions.actions[name].arguments)})"
                           for name in sorted(selected - set(SIGNATURES) - {"recall"}))
            rules = rules.replace(original, delimiter.join(sorted(visible) if not names else visible))
        if "list" not in selected or "read" not in selected:
            available = "、".join(name for name in ("recall", "list", "read") if name in selected)
            for text in ("list/read/recall", "list/read", "recall、list、read", "list、read"):
                rules = rules.replace(text, available or "获准的信息行动")
    if compact and "memory.action_index" not in components:
        rules = rules.replace("I 汇总本轮行动。", "")
    return agent.identity(cfg, "actor", rules)


def resource_prompt(components, actions):
    identity = components["agent.identity"]["parameters"]
    wording = components["agent.prompt_resources"]["parameters"]["text_wording"]
    selected = set(actions.actions)
    group = ("G2" if wording == "communication" else "G1") if {"READ", "WRITE"} & selected else "G0"
    prompt = resource_world.prompt(identity, group)
    lines = []
    for line in prompt["content"].splitlines():
        name = line.partition("：")[0]
        if name in resource_world.SIGNATURES and name not in selected:
            continue
        lines.append(line)
    if identity["task"] or identity["private"]:
        lines.extend(filter(None, (identity["task"], identity["private"])))
    return {"role": "system", "content": "\n".join(lines)}


PROMPTS = {"agent.prompt_files": file_prompt, "agent.prompt_resources": resource_prompt}


def system_prompt(components, actions):
    renderer = next(PROMPTS[key] for key in components if REGISTRY[key].group == "prompt")
    return renderer(components, actions)
