"""Lossless references for the compact W context and the deterministic action index."""
from .action import RELATIVE_PATH_INSTRUCTIONS, SIGNATURES


def compact_rules(cfg,recall_rules, *, clarify_paths=False):
    actions = "；".join(name+"("+",".join(args)+")" if args else name for name,args in SIGNATURES.items())
    output = (f"输出单个 JSON 对象，actions 含 0～{cfg['actions']} 项。每项以 action 指定名称，不带括号；参数同级。"
              "按顺序执行。")
    if cfg.get("feedback_mode")=="A+":
        names = "list/read/recall" if cfg.get("memory_mode")=="M1" else "list/read"
        output += (f"{names} 属信息批次，逐项反馈后同轮继续；修改批次遇错停止，执行后结束，反馈留待下轮。"
                   "各批次仅含同类行动；wait 单用，或空数组结束。I 汇总本轮行动。same_payload_as 指向相同反馈正文。")
    else:
        output += "遇错停止。"
    paths = RELATIVE_PATH_INSTRUCTIONS if clarify_paths else "相对路径用 /，list 根路径为 ."
    return "\n".join(filter(None,[
        "【行动】"+actions,
        f"【文件】{paths}；to 是完整目标路径。UTF-8；write 创建或覆盖，append 创建或追加。"
        "父目录须存在；rename 限同目录；move/copy 可跨目录，目标须不存在；delete 可递归。",
        "【Recall】"+recall_rules if recall_rules else "",
        "【输出与反馈】"+output,
    ]))


def action_refs(step,result):
    return step.get("action_refs",{}).get(str(result["index"]),[])


def status(result):
    state = result["execution_status"]
    value = result.get("return_value")
    req = result["request"]
    if isinstance(req,dict) and req.get("action")=="recall" and isinstance(value,dict):
        matches = value.get("matches",value.get("total_matches"))
        if matches==0:
            return "no_match"
        return "partial" if value.get("incomplete") else "match"
    return state


def action_index(work):
    from .memory import pack
    items = {}
    for step in work:
        number = step.get("cognitive_step",step.get("work_step"))
        for result in step.get("results",()):
            req = result["request"]
            name = req.get("action") if isinstance(req,dict) else None
            params = {k:req[k] for k in sorted(req) if k!="action"} if isinstance(req,dict) else {"value":req}
            state = status(result)
            key = pack([name,params,state])
            entry = items.setdefault(key,{"action":name,"params":params,"status":state,"count":0,"executed":0,
                                          "first_step":number,"last_step":number,"memory_ids":[]})
            entry["count"] += 1
            entry["executed"] += int(result["execution_status"] in ("success","failed"))
            entry["last_step"] = number
            entry["memory_ids"].extend(action_refs(step,result))
    return sorted(items.values(),key=lambda x:x["last_step"] or 0)


def coverage(shown,full):
    visible_refs = sum(len(r["memory_ids"]) for r in shown)
    original_refs = sum(len(r["memory_ids"]) for r in full)
    return {"complete":len(shown)==len(full) and visible_refs==original_refs,
            "references":visible_refs,"total_references":original_refs,"groups":len(shown),"total_groups":len(full),"actions":sum(r["count"] for r in shown),
            "total_actions":sum(r["count"] for r in full),
            "first_step":min((r["first_step"] for r in shown if r["first_step"] is not None),default=None),
            "last_step":max((r["last_step"] for r in shown if r["last_step"] is not None),default=None)}


def messages(work,dropped_thoughts,dropped_actions,dropped_feedback):
    from .memory import pack
    out,inherited,refs = [],[],{}
    for step in work:
        attempt = step["id"]
        number = step.get("cognitive_step",step.get("work_step"))
        if step.get("thinking") and attempt not in dropped_thoughts:
            pending = step.get("kind")=="incomplete_reasoning"
            field = "本轮未完成的主观思考" if pending else "本轮主观思考"
            if pending:
                inherited.append(len(out))
            thought = {"step":number,field:step["thinking"]}
            if pending:
                thought["状态"] = "生成超限，未执行行动；本轮未结束。"
            out.append({"role":"user","content":pack(thought)})
        results = step.get("results",[])
        if not results:
            continue
        if attempt not in dropped_actions:
            out.append({"role":"assistant","content":pack({"actions":[r["request"] for r in results]})})
        rows = []
        for result in results:
            index = result["index"]
            if (attempt,index) in dropped_feedback:
                continue
            mids = action_refs(step,result)
            row = {"i":index,"status":status(result)}
            if mids:
                row["ids"] = mids
            # A feedback row remains interpretable if its separate assistant message is clipped.
            if attempt in dropped_actions:
                row["request"] = result["request"]
            preserved = {"result":result["return_value"],"error":result.get("error"),
                         "changes":result.get("changes",[])}
            key = pack([result["request"],row["status"],preserved])
            if mids and key in refs:
                row["same_payload_as"] = refs[key]
            else:
                row.update({k:v for k,v in preserved.items() if v is not None and (k!="changes" or v)})
                if mids:
                    refs[key] = mids[-1]
            rows.append(row)
        if rows:
            out.append({"role":"user","content":pack({"step":number,"本轮信息获取反馈":rows})})
    return out,inherited
