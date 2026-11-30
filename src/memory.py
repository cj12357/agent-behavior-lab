import json
from .budget import Counter
from . import work_context


def pack(value):
    return json.dumps(value, ensure_ascii=False, separators=(",", ":"))


def compact_feedback(row):
    items = []
    for i, record in enumerate(row["results"],1):
        item = {"index":i,"execution_status":record["execution_status"],"changes":record.get("changes",[])}
        if record.get("error"):
            item["error"] = record["error"]
        elif record.get("request",{}).get("action") in ("read","list","recall"):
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


def step_messages(step, label, thinking=False):
    messages = []
    if thinking and step.get("thinking"):
        messages.append({"role":"user","content":pack({"本轮先前思考（主观记录）":step["thinking"]})})
    if isinstance(step.get("content"),str):
        messages.append({"role":"assistant","content":step["content"]})
    messages.append({"role":"user","content":pack({label:compact_feedback(step)})})
    return messages


def assemble(cfg, system, rows, turn, perception, counter=None, work=(), *,
             include_index=True, include_experience=True):
    counter = counter or Counter(cfg, discover=False)
    selected = [r for r in rows if include_experience and r["turn"] >= turn - cfg["history"]]
    excluded = [{"id":r["id"],"turn":r["turn"],"reason":"experience_window"} for r in rows if r not in selected]
    recent = [r["id"] for r in rows if r.get("thinking")]
    keep = set(recent[-cfg["reasoning_history"]:]) if cfg["reasoning_history"] else set()
    if "max_independent_retries" in cfg:
        adopted = [r for r in rows if r.get("final_decision",not r.get("error")) and r["turn"] < turn]
        keep = {r["id"] for r in adopted if r["turn"] >= turn-cfg["reasoning_history"] and r.get("thinking")}
    removed = []
    dropped_thoughts = set()
    latest_action = next((r["turn"] for r in reversed(selected) if r.get("results")),None)
    plus = cfg.get("feedback_mode")=="A+"
    expanded = plus or cfg.get("inherit_incomplete",False)
    policy = ["reasoning","oldest_turn","oldest_work"] if expanded else cfg["degradation_order"]
    compact_i = cfg.get("context_layout")=="compact_i"
    full_index = work_context.action_index(work) if compact_i and include_index else []
    shown_index = list(full_index)
    if compact_i:
        policy = ["work_thought","reasoning","oldest_turn","oldest_feedback","action_copy","index_refs","index"]
    dropped_actions, dropped_feedback = set(),set()
    retained = list(work)
    latest_incomplete = next((s["id"] for s in reversed(work) if s.get("kind")=="incomplete_reasoning"),None)
    latest_info = next((s["id"] for s in reversed(work) if s.get("kind")!="incomplete_reasoning"),None)
    removed_work = []
    removed_work_thoughts = []
    while True:
        messages = [system]
        separate = cfg.get("memory_layout") == "separate_thoughts_v1"
        for r in selected:
            past = {"历史个体轮次":r["turn"],"历史环境感知":r["perception"]}
            if not separate and r["id"] in keep:
                past["历史思考记录"]=r["thinking"]
            messages.append({"role":"user","content":pack(past)})
            for step in r.get("steps", ()):
                messages.extend(step_messages(step,"历史信息获取反馈"))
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
        index_start = len(messages)
        if compact_i and include_index:
            index_message = {"I":shown_index}
            if full_index:
                index_message["coverage"] = work_context.coverage(shown_index,full_index)
            messages.append({"role":"user","content":pack(index_message)})
        work_start = len(messages)
        if removed_work:
            ids = [mid for entry in removed_work for mid in entry["memory_ids"]]
            refs = {"已移除的工作记录数":len(removed_work)}
            if ids:
                refs["原始记忆编号范围"] = [ids[0],ids[-1]]
            messages.append({"role":"user","content":pack({"本轮已移出的原始记忆引用":refs})})
        inherited = []
        for step in (() if compact_i else retained):
            if step.get("kind")=="incomplete_reasoning":
                record = {"认知步骤":step["cognitive_step"],"未完成思考原文":step["thinking"],
                          "状态":"此推理因达到单次生成长度上限而中断。当时未执行行动，当前个体轮次尚未结束。"}
                inherited.append(len(messages))
                messages.append({"role":"user","content":pack({"本轮未完成的主观思考":record})})
            else:
                messages.extend(step_messages(step,"本轮信息获取反馈",thinking=step["id"] not in removed_work_thoughts))
        if compact_i:
            w_messages,w_inherited = work_context.messages(retained,set(removed_work_thoughts),dropped_actions,dropped_feedback)
            inherited = [len(messages)+i for i in w_inherited]
            messages.extend(w_messages)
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
                "历史思考":[experience_end,current_index], "当前感知":[current_index,index_start]})
        if expanded:
            manifest.update(inherited_attempts=[s["id"] for s in retained if s.get("kind")=="incomplete_reasoning"],work_attempts=[step["id"] for step in retained],removed_work=removed_work,
                            work_steps=len(work),removed_work_thoughts=removed_work_thoughts)
            if separate:
                if compact_i and include_index:
                    manifest["message_sections"]["本轮行动索引 I"]=[index_start,work_start]
                manifest["message_sections"]["本轮工作记忆"]=[work_start,len(messages)]
        if compact_i:
            manifest.update(context_layout="compact_i",index_coverage=work_context.coverage(shown_index,full_index),
                            removed_work_actions=sorted(dropped_actions),removed_work_feedback=sorted(dropped_feedback))
        if count + cfg["token_margin"] <= budget:
            if expanded or cfg.get("memory_mode")=="M1":
                boundaries=[1,experience_end,current_index,index_start,work_start,len(messages)]
                totals=[counter.count(messages[:end])[0] for end in boundaries[:-1]]+[count]
                manifest["module_tokens"] = dict(zip(("E","R","perception","I","W"),
                    (max(0,b-a) for a,b in zip(totals,totals[1:]))))
                manifest["module_tokens"]["P"] = totals[0]
                if inherited:
                    manifest["inherited_tokens"] = sum(max(0,counter.count(messages[:i+1])[0]-counter.count(messages[:i])[0])
                                                       for i in inherited)
            return messages,manifest
        turns = sorted({r["turn"] for r in selected})
        for step in policy:
            if step=="work_thought":
                old = next((r for r in work if r.get("thinking") and r["id"]!=latest_incomplete
                            and r["id"] not in removed_work_thoughts),None)
                if old:
                    removed_work_thoughts.append(old["id"])
                    break
            if step=="oldest_feedback":
                key = next(((r["id"],v["index"]) for r in work if r["id"]!=latest_info
                            for v in r.get("results",()) if (r["id"],v["index"]) not in dropped_feedback),None)
                if key:
                    dropped_feedback.add(key)
                    break
            if step=="action_copy":
                old = next((r for r in work if r.get("results") and r["id"] not in dropped_actions and
                            all((r["id"],v["index"]) in dropped_feedback for v in r["results"])),None)
                if old:
                    dropped_actions.add(old["id"])
                    break
            if step=="index_refs":
                position = next((i for i,e in enumerate(shown_index) if len(e["memory_ids"])>4),None)
                if position is not None:
                    item = shown_index[position]
                    ids = item["memory_ids"]
                    shown_index[position] = item | {"memory_ids":[*ids[:2],*ids[-2:]],"total_memory_ids":len(ids)}
                    break
            if step=="index" and shown_index:
                shown_index.pop(0)
                break
            if step == "reasoning" and loaded_thoughts:
                dropped_thoughts.update(loaded_thoughts)
                keep.clear()
                break
            if step=="oldest_work":
                old = next((s for s in retained if s["id"] not in (latest_info,latest_incomplete)),None)
                if old:
                    retained.remove(old)
                    removed_work.append({"step":old["work_step"],"attempt_id":old["id"],"memory_ids":old.get("references",[])})
                    break
                info = next((s for s in retained if s["id"]==latest_info and s.get("thinking")
                             and s["id"] not in removed_work_thoughts),None)
                if info:
                    removed_work_thoughts.append(info["id"])
                    break
            candidates = turns if expanded else [n for n in turns if n != latest_action]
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
