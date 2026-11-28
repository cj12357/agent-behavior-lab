import json
from .budget import Counter


def pack(value):
    return json.dumps(value, ensure_ascii=False, separators=(",", ":"))


def compact_feedback(row):
    items = []
    for i, record in enumerate(row["results"],1):
        item = {"index":i,"execution_status":record["execution_status"],"changes":record.get("changes",[])}
        if record.get("error"):
            item["error"] = record["error"]
        elif record.get("request",{}).get("action") in ("read","list"):
            item["result"] = record["return_value"]
        items.append(item)
    feedback = {"历史个体轮次":row["turn"],"行动结果":items}
    if not items and row.get("error"):
        feedback.update(execution_status="not_executed",error=row["error"])
    return feedback


class BudgetExceeded(ValueError):
    def __init__(self, manifest):
        self.manifest = manifest
        super().__init__("当前感知与本轮记录超出输入预算 " + pack(manifest))


def assemble(cfg, system, rows, turn, perception, counter=None):
    counter = counter or Counter(cfg, discover=False)
    selected = [r for r in rows if r["turn"] >= turn - cfg["history"]]
    excluded = [{"id":r["id"],"turn":r["turn"],"reason":"experience_window"} for r in rows if r not in selected]
    recent = [r["id"] for r in rows if r.get("thinking")]
    keep = set(recent[-cfg["reasoning_history"]:]) if cfg["reasoning_history"] else set()
    if "max_independent_retries" in cfg:
        adopted = [r for r in rows if not r.get("error") and r["turn"] < turn]
        keep = {r["id"] for r in adopted if r["turn"] >= turn-cfg["reasoning_history"] and r.get("thinking")}
    removed = []
    dropped_thoughts = set()
    latest_action = next((r["turn"] for r in reversed(selected) if r.get("results")),None)
    policy = cfg["degradation_order"]
    while True:
        messages = [system]
        separate = cfg.get("memory_layout") == "separate_thoughts_v1"
        for r in selected:
            past = {"历史个体轮次":r["turn"],"历史环境感知":r["perception"]}
            if not separate and r["id"] in keep:
                past["历史思考记录"]=r["thinking"]
            messages.append({"role":"user","content":pack(past)})
            if isinstance(r.get("content"),str):
                messages.append({"role":"assistant","content":r["content"]})
            feedback = {"历史行动反馈":r["results"],"处理状态":r.get("outcome"),"错误":r.get("error")}
            if "max_independent_retries" in cfg:
                feedback = compact_feedback(r)
            messages.append({"role":"user","content":pack(feedback)})
        experience_end = len(messages)
        independent_windows = separate and cfg.get("independent_memory_windows",False)
        if separate:
            for r in (rows if independent_windows else selected):
                if r["id"] in keep:
                    record = {"来源个体轮次":r["turn"],"性质":"个体当时的主观思考","原文":r["thinking"]}
                    messages.append({"role":"user","content":pack({"历史思考记录":record})})
        current_index = len(messages)
        messages.append({"role":"user","content":pack({"当前个体轮次":turn,"当前环境感知":perception})})
        count, method = counter.count(messages)
        budget = cfg["context"]-cfg["generate"]
        ids = {r["id"] for r in selected}
        loaded_thoughts = keep if independent_windows else keep & ids
        manifest = dict(attempt_ids=[r["id"] for r in selected], reasoning_ids=sorted(loaded_thoughts),
                        experience_turns=sorted({r["turn"] for r in selected}),
                        reasoning_turns=sorted({r["turn"] for r in rows if r["id"] in loaded_thoughts}),
                        removed_turns=removed, excluded_experiences=excluded,
                        excluded_reasoning=[{"id":i,"reason":"budget" if i in dropped_thoughts or i in keep else "reasoning_window"} for i in recent if i not in loaded_thoughts],
                        context=cfg["context"],reserved_output=cfg["generate"],estimated_input=count,
                        margin=cfg["token_margin"],budget=budget,method=method,policy=policy)
        if separate:
            manifest.update(layout=cfg["memory_layout"],message_sections={
                "固定指令":[0,1], "历史经历":[1,experience_end],
                "历史思考":[experience_end,current_index], "当前感知":[current_index,len(messages)]})
        if count + cfg["token_margin"] <= budget:
            return messages,manifest
        turns = sorted({r["turn"] for r in selected})
        for step in policy:
            if step == "reasoning" and loaded_thoughts:
                dropped_thoughts.update(loaded_thoughts)
                keep.clear()
                break
            candidates = [n for n in turns if n != latest_action]
            if step == "oldest_turn" and candidates:
                oldest = candidates[0]
                break
        else:
            if not turns:
                raise BudgetExceeded(manifest)
            oldest = turns[0]
            step = "oldest_turn"
        if step == "oldest_turn":
            removed.append(oldest)
            excluded.extend({"id":r["id"],"turn":oldest,"reason":"budget"} for r in selected if r["turn"]==oldest)
            selected = [r for r in selected if r["turn"]!=oldest]
