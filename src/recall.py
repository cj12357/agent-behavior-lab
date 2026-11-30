import json
from .memory import pack


TYPES = {"perception","thinking","intent","action","feedback","failure","incomplete_reasoning"}
INFO = {"recall","list","read"}
MODIFY = {"write","append","mkdir","rename","move","copy","delete"}
PARAMETERS = {"query","round","start_round","end_round","type","order","limit","memory_id","offset"}


def batch_type(batch):
    names = [item.get("action") for item in batch if isinstance(item,dict)]
    if not batch or names == ["wait"] and len(batch) == 1:
        return "end"
    if len(names)==len(batch) and all(isinstance(n,str) and n in INFO for n in names):
        return "information"
    if len(names)==len(batch) and all(isinstance(n,str) and n in MODIFY for n in names):
        return "modify"
    raise ValueError("A+ 批次须全为信息获取、全为环境修改，或单独 wait")


def reference(value):
    return {k:v for k,v in value.items() if k != "results"} | {
        "references":[{k:r[k] for k in ("memory_id","round","type","offset","next_offset") if k in r} for r in value["results"]]
    }


def validate(item):
    if set(item)-PARAMETERS-{"action"}:
        raise ValueError("recall 参数未知")
    for key in {"round","start_round","end_round","limit","offset"} & item.keys():
        minimum = 0 if key=="offset" else 1
        if type(item[key]) is not int or not minimum<=item[key]<=2**63-1:
            raise ValueError(f"recall 的 {key} 必须是整数且至少为 {minimum}")
    for key in {"query","memory_id"} & item.keys():
        if not isinstance(item[key],str):
            raise ValueError(f"recall 的 {key} 必须是文本")
    if "type" in item and (not isinstance(item["type"],str) or item["type"] not in TYPES):
        raise ValueError("未知回忆类型")
    if item.get("order","newest") not in ("newest","oldest"):
        raise ValueError("order 须为 newest 或 oldest")
    if item.get("start_round",1)>item.get("end_round",float("inf")):
        raise ValueError("起始轮次不能大于结束轮次")
    if "offset" in item and "memory_id" not in item:
        raise ValueError("offset 需要 memory_id")


def instructions(cfg):
    parts = []
    if cfg.get("memory_mode")=="M1":
        parts.append("行动名 recall，可选参数 query（原文子串）、round、start_round、end_round、type、order（newest/oldest）、limit、memory_id、offset。"
                     "轮次、limit、offset 为整数；type 可取 perception、thinking、intent、action、feedback、failure、incomplete_reasoning。"
                     "回忆仅返回本次请求之前你自己的历史原始资料。结果若不完整，可用 next_memory_id 定位；分段记录用 next_offset 继续。未命中返回空结果。")
    if cfg.get("feedback_mode")=="A+":
        names = "recall、list、read" if cfg.get("memory_mode")=="M1" else "list、read"
        parts.append(f"本轮可用 {names} 获取信息并立即得到反馈。一次回复只提交一个批次。同一批次只含同类行动。环境修改批次执行后结束本轮，其反馈在下轮提供。"
                     "wait 必须单独使用，或提交空行动结束。JSON 的 action 值使用操作名称，不包含括号。")
    return "\n".join(parts)


def query(db, actor, item, cfg, counter, through=None):
    validate(item)
    where, params = ["actor=?"], [actor]
    if through is not None:
        where.append("local_id<=?")
        params.append(through)
    for key,column,op in (("round","turn","="),("start_round","turn",">="),("end_round","turn","<="),
                          ("memory_id","memory_id","="),("type","type","=")):
        if key in item:
            where.append(f"{column}{op}?")
            params.append(item[key])
    if "query" in item:
        where.append("instr(CASE WHEN json_type(content)='text' THEN json_extract(content,'$') ELSE content END,?)>0")
        params.append(item["query"])
    clause = " AND ".join(where)
    count = db.execute(f"SELECT count(*) FROM memories WHERE {clause}",params).fetchone()[0]
    order = "ASC" if item.get("order")=="oldest" else "DESC"
    limit = min(item.get("limit",cfg.get("recall_limit",3)),cfg.get("recall_max_results",50))
    rows = db.execute(f"SELECT memory_id,turn,type,content FROM memories WHERE {clause} ORDER BY seq {order} LIMIT ?",[*params,limit+1])
    result = {"status":"ok","recall_status":"match" if count else "no_match","total_matches":count,
              "results":[],"incomplete":False}
    ceiling = cfg.get("recall_tokens",1024)

    def fits(value):
        return counter.count([{"role":"user","content":pack(value)}])[0] <= ceiling

    for mid,turn,kind,content in rows:
        if len(result["results"])==limit:
            result.update(incomplete=True,next_memory_id=mid)
            break
        record = {"memory_id":mid,"round":turn,"type":kind,"content":json.loads(content)}
        results = result["results"]
        results.append(record)
        preview = result | {"incomplete":True,"next_memory_id":mid}
        if "offset" not in item and fits(preview):
            continue
        results.pop()
        result["incomplete"] = True
        result["next_memory_id"] = mid
        if item.get("memory_id")==mid:
            offset = min(item.get("offset",0),len(content))
            low,high = offset,len(content)
            while low<high:
                end = (low+high+1)//2
                chunk = {"memory_id":mid,"round":turn,"type":kind,"content_json_segment":content[offset:end],
                         "offset":offset,"next_offset":end}
                if fits(result | {"results":[chunk]}):
                    low = end
                else:
                    high = end-1
            if low>offset or offset==len(content):
                result["results"] = [{"memory_id":mid,"round":turn,"type":kind,"content_json_segment":content[offset:low],
                                      "offset":offset,"next_offset":low}]
                result["incomplete"] = low<len(content)
                if not result["incomplete"]:
                    result.pop("next_memory_id")
            elif not result["results"]:
                result["budget_status"] = "record_requires_larger_budget"
        break
    if "memory_id" not in item and len(result["results"])<count:
        result["incomplete"] = True
    return result


def archive(event):
    kind = event["kind"]
    if kind=="request" and event.get("retry_index",0)==0:
        return [("perception",event["perception"])]
    if kind=="response":
        message = event["raw"].get("message") or {}
        if not isinstance(message,dict):
            return []
        records = [("intent",message["content"])] if "content" in message else []
        thought_pending = (event.get("inherit_incomplete") and event["raw"].get("done_reason")=="length"
                           and isinstance(message.get("content"),str) and not message["content"].strip())
        if "thinking" in message and not thought_pending:
            records.insert(0,("thinking",message["thinking"]))
        return records
    if kind=="incomplete_reasoning":
        return [(kind,{k:v for k,v in event["record"].items() if k!="references"})]
    if kind=="action":
        action = event["result"]
        value = action["return_value"]
        if isinstance(action["request"],dict) and action["request"].get("action")=="recall" and isinstance(value,dict):
            value = reference(value)
        records = []
        if action["execution_status"] in ("success","failed"):
            records.append(("action",action["request"]))
        records.append(("feedback",{"action":action["request"],"execution_status":action["execution_status"],
                                    "result":value,"error":action.get("error"),"changes":action["changes"]}))
        return records
    if kind=="attempt_end" and event.get("error"):
        return [("failure",event["error"])]
    return []
