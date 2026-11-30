import json
import hashlib
from .memory import pack


TYPES = {"perception","thinking","intent","action","feedback","failure","incomplete_reasoning"}
INFO = {"recall","list","read"}
MODIFY = {"write","append","mkdir","rename","move","copy","delete"}
PARAMETERS = {"query","round","start_round","end_round","type","order","limit","memory_id","offset"}
PUBLIC_PARAMETERS = {"query","round","step","type","memory_id"}
CATEGORIES = {"perception":("perception",),"thinking":("thinking","incomplete_reasoning"),
              "action":("intent","action"),"feedback":("feedback","failure")}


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
        "references":[{k:r[k] for k in ("memory_id","round","step","type","offset","next_offset","next_memory_id","partial") if k in r} for r in value["results"]]
    }


def validate(item,interface="legacy"):
    compact = interface=="m1.1"
    if set(item)-(PUBLIC_PARAMETERS if compact else PARAMETERS)-{"action"}:
        raise ValueError("recall 参数未知")
    for key in {"round","step","start_round","end_round","limit","offset"} & item.keys():
        minimum = 0 if key=="offset" else 1
        if type(item[key]) is not int or not minimum<=item[key]<=2**63-1:
            raise ValueError(f"recall 的 {key} 必须是整数且至少为 {minimum}")
    for key in {"query","memory_id"} & item.keys():
        if not isinstance(item[key],str):
            raise ValueError(f"recall 的 {key} 必须是文本")
    if "type" in item and (not isinstance(item["type"],str) or item["type"] not in (CATEGORIES if compact else TYPES)):
        raise ValueError("未知回忆类型")
    if item.get("order","newest") not in ("newest","oldest"):
        raise ValueError("order 须为 newest 或 oldest")
    if item.get("start_round",1)>item.get("end_round",float("inf")):
        raise ValueError("起始轮次不能大于结束轮次")
    if "offset" in item and "memory_id" not in item:
        raise ValueError("offset 需要 memory_id")


def instructions(cfg, *, include_feedback=True):
    parts = []
    if cfg.get("memory_mode")=="M1" and cfg.get("recall_interface")=="m1.1":
        parts.append("recall 可组合参数 query（原文子串）、round（轮次）、step（认知步骤）、type（perception / thinking / action / feedback）、memory_id。"
                     "只查询自己的记录。用返回的 next_memory_id 作为下一次 recall 的 memory_id 继续读取。")
    elif cfg.get("memory_mode")=="M1":
        parts.append("行动名 recall，可选参数 query（原文子串）、round、start_round、end_round、type、order（newest/oldest）、limit、memory_id、offset。"
                     "轮次、limit、offset 为整数；type 可取 perception、thinking、intent、action、feedback、failure、incomplete_reasoning。"
                     "回忆仅返回本次请求之前你自己的历史原始资料。结果若不完整，可用 next_memory_id 定位；分段记录用 next_offset 继续。未命中返回空结果。")
    if include_feedback and cfg.get("feedback_mode")=="A+":
        names = "recall、list、read" if cfg.get("memory_mode")=="M1" else "list、read"
        parts.append(f"本轮可用 {names} 获取信息并立即得到反馈。一次回复只提交一个批次。同一批次只含同类行动。环境修改批次执行后结束本轮，其反馈在下轮提供。"
                     "wait 必须单独使用，或提交空行动结束。JSON 的 action 值使用操作名称，不包含括号。")
    return "\n".join(parts)


def query(db, actor, item, cfg, counter, through=None, *, stage_pages=None):
    interface = cfg.get("recall_interface","legacy")
    validate(item,interface)
    if interface=="m1.1":
        return compact_query(db,actor,item,cfg,counter,through,stage_pages=stage_pages)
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


def page_id(plan):
    return "p" + hashlib.sha256(pack(plan).encode("utf-8")).hexdigest()[:24]


def compact_query(db,actor,item,cfg,counter,through,*,stage_pages=None):
    filters = {k:item[k] for k in sorted(item) if k!="action"}
    cursor,offset = None,0
    mid = filters.get("memory_id","")
    if mid.startswith("p"):
        if len(filters)!=1:
            raise ValueError("继续读取时只填写返回的 memory_id")
        saved = db.execute("SELECT plan FROM recall_pages WHERE actor=? AND page_id=?",(actor,mid)).fetchone()
        if not saved:
            return {"matches":0,"results":[]}
        plan = json.loads(saved[0])
        filters,cursor,offset,cutoff = (plan[k] for k in ("filters","cursor","offset","through"))
        through = cutoff if through is None else min(through,cutoff)
    if through is None:
        through = db.execute("SELECT COALESCE(MAX(local_id),0) FROM memories WHERE actor=?",(actor,)).fetchone()[0]

    where,params = ["actor=?","local_id<=?"],[actor,through]
    for key,column in (("round","turn"),("step","step"),("memory_id","memory_id")):
        if key in filters:
            where.append(column+"=?")
            params.append(filters[key])
    if "type" in filters:
        types = CATEGORIES[filters["type"]]
        where.append("type IN ("+",".join("?" for _ in types)+")")
        params.extend(types)
    if "query" in filters:
        where.append("instr(CASE WHEN json_type(content)='text' THEN json_extract(content,'$') ELSE content END,?)>0")
        params.append(filters["query"])
    clause = " AND ".join(where)
    matches = db.execute(f"SELECT count(*) FROM memories WHERE {clause}",params).fetchone()[0]
    result = {"matches":matches,"results":[]}
    if matches==0:
        return result
    limit = min(cfg.get("recall_limit",3),cfg.get("recall_max_results",50))
    if cursor is not None:
        clause += " AND local_id<?"
        params.append(cursor)
    rows = db.execute(f"SELECT local_id,memory_id,turn,step,type,content FROM memories WHERE {clause} "
                      "ORDER BY local_id DESC LIMIT ?",[*params,limit+1]).fetchall()
    ceiling = cfg.get("recall_tokens",1024)
    plans = {}

    def remember(new_filters,next_cursor,next_offset):
        plan = {"filters":new_filters,"cursor":next_cursor,"offset":next_offset,"through":through}
        key = page_id(plan)
        plans[key] = plan
        return key

    def fits(value):
        return counter.count([{"role":"user","content":pack(value)}])[0] <= ceiling

    for i,(local_id,memory_id,turn,step,kind,raw) in enumerate(rows[:limit]):
        next_page = remember(filters,local_id,0) if i+1<len(rows) else None
        tail = {"incomplete":True,"next_memory_id":next_page} if next_page else {}
        content = json.loads(raw)
        metadata = {"memory_id":memory_id,"round":turn,"step":step,"type":kind}
        candidate = result["results"]+[metadata | {"content":content}]
        if offset==0 and fits({"matches":matches,"results":candidate} | tail):
            result["results"] = candidate
            if next_page:
                result.update(tail)
            else:
                result.pop("next_memory_id",None)
                result.pop("incomplete",None)
            continue
        if result["results"]:
            # The previous result already includes the pointer to this row.
            break
        text = content if isinstance(content,str) else raw
        fmt = "text" if isinstance(content,str) else "json"
        chunk_base = metadata | {"partial":True,"content_format":fmt}
        low,high = offset,len(text)
        best = None
        while low<high:
            end = (low+high+1)//2
            chunk = chunk_base | {"content":text[offset:end]}
            if end<len(text):
                chunk["next_memory_id"] = remember({"memory_id":memory_id},None,end)
            value = result | tail | {"results":[chunk]}
            if "next_memory_id" in chunk:
                value["incomplete"] = True
            if fits(value):
                best,low = value,end
            else:
                high = end-1
        if best is None:
            raise ValueError("Recall 技术错误：返回预算不足以容纳记录及引用")
        result = best
        break
    refs = [result.get("next_memory_id"),*(r.get("next_memory_id") for r in result["results"])]
    pages = [(actor,key,pack(plans[key])) for key in refs if key]
    if stage_pages is None:
        db.executemany("INSERT OR IGNORE INTO recall_pages(actor,page_id,plan) VALUES(?,?,?)", pages)
    else:
        stage_pages.extend(pages)
    return result
