import json
import time
from datetime import datetime
from .observer import create_run_folder
from . import model, memory, agent, recall, work_context
import sqlite3
from .action import ActionLimitError, clean, parse
from .budget import Counter
from urllib.error import HTTPError, URLError
from .backends import redact_error
from .environment import FileWorld
from .observer import Journal, now
from .scheduler import schedule


def run_config(cfg, condition, settings):
    if condition not in ("SMOKE","E01-A","E01-B"):
        raise ValueError("实验条件无效")
    option_keys = {"memory_mode","feedback_mode","recall_limit","recall_tokens","recall_interface","context_layout","context","generate","structured_private","inherit_incomplete","temperature","thinking"}
    if not isinstance(settings,dict) or settings.keys()-({"history","reasoning_history","agent_count","rounds","profiles","default_model_profile","agent_models"} | option_keys):
        raise ValueError("启动参数无效")
    short = condition == "SMOKE"
    values = {"history":cfg["history"],"reasoning_history":cfg["reasoning_history"],
              "agent_count":1 if short else len(cfg["agents"]), "rounds":2 if short else cfg["rounds"]}
    values.update({k:v for k,v in settings.items() if k not in {"profiles","default_model_profile","agent_models"} and k not in option_keys})
    options = {k:settings.get(k,cfg.get(k,default)) for k,default in
               (("memory_mode","M0"),("feedback_mode","A"),("recall_limit",3),("recall_tokens",1024),("recall_interface","legacy"),("context_layout","legacy"),("context",8192),("generate",2048),
                ("structured_private",False),("inherit_incomplete",False),("temperature",0.6),("thinking",True))}
    if options["memory_mode"] not in ("M0","M1") or options["feedback_mode"] not in ("A","A+"):
        raise ValueError("记忆或反馈模式无效")
    if options["context_layout"] not in ("legacy","compact_i"):
        raise ValueError("上下文组织模式无效")
    if options["recall_interface"] not in ("legacy","m1.1"):
        raise ValueError("Recall 接口无效")
    for key in ("structured_private","inherit_incomplete","thinking"):
        if type(options[key]) is not bool:
            raise ValueError(f"{key} 须为布尔值")
    if type(options["temperature"]) not in (int,float) or not 0<=options["temperature"]<=2:
        raise ValueError("temperature 须介于 0 与 2")
    for key in ("context","generate"):
        if type(options[key]) is not int or options[key]<1:
            raise ValueError(f"{key} 须为正整数")
    if options["generate"]+cfg["token_margin"]>=options["context"]:
        raise ValueError("上下文须容纳生成预算与安全余量")
    for key,max_value in (("recall_limit",50),("recall_tokens",options["context"]-options["generate"])):
        if type(options[key]) is not int or not 1<=options[key]<=max_value:
            raise ValueError(f"{key} 须为 1 至 {max_value} 的整数")
    for key,value in values.items():
        if type(value) is not int or value < (1 if key in ("rounds","agent_count") else 0):
            raise ValueError("数量与轮次须为整数，记忆可为零，人数和目标轮数至少为一")
    limits = cfg["web_limits"]
    if values["rounds"]>limits["rounds"] or values["agent_count"]>(1 if short else limits["agents"]):
        raise ValueError("目标轮数或个体数量超过本实验条件范围")
    count = values.pop("agent_count")
    actors = list(cfg["agents"][:count])
    private = dict(cfg["private"])
    serial = 1
    while len(actors)<count:
        name = f"Agent-{serial}"
        serial += 1
        if name not in actors and name not in private:
            actors.append(name)
            private[name] = ""
    tasks = cfg.get("agent_tasks", {})
    if "profiles" in settings:
        profiles = settings["profiles"]
        if not isinstance(profiles,list) or len(profiles) != count:
            raise ValueError("Agent 配置数量须与人数一致")
        actors, private, tasks = [], {}, {}
        for spec in profiles:
            if not isinstance(spec,dict) or spec.keys() != {"id","task","private"}:
                raise ValueError("Agent 配置格式无效")
            name, task, info = spec["id"], spec["task"], spec["private"]
            if not isinstance(name,str) or not name.strip() or name != name.strip() or len(name)>64 or name in private:
                raise ValueError("Agent 标识须唯一且为 1～64 个字符，首尾不能有空白")
            if not isinstance(info,str) or (task is not None and (not isinstance(task,str) or not task.strip())):
                raise ValueError("私人信息须为文本，自定义任务不能为空")
            actors.append(name)
            private[name] = info
            tasks[name] = task
    if short:
        values["short_target"] = values["rounds"]
    mapping = settings.get("agent_models",cfg.get("agent_models",{}))
    if not isinstance(mapping,dict):
        raise ValueError("agent_models 须将 Agent 标识映射到模型配置名称")
    if "agent_models" in settings and mapping.keys()-set(actors):
        raise ValueError("模型路由包含不存在的 Agent")
    effective = cfg | options | values | {"agents":actors, "private":{a:private.get(a,"") for a in actors},
                           "agent_tasks":{a:tasks[a] for a in actors if tasks.get(a) is not None},
                           "default_model_profile":settings.get("default_model_profile",cfg.get("default_model_profile")),
                           "agent_models":{a:mapping[a] for a in actors if a in mapping and mapping[a] is not None}}
    for actor in actors:
        routed = model.route(effective,actor)
        model.request(routed,[])
        if effective["recall_tokens"]>routed["context"]-routed["generate"]:
            raise ValueError(f"{actor} 的模型窗口不能容纳所配置的 Recall 预算")
    return effective


def create(root, cfg, condition, metadata):
    if condition not in ("E01-A", "E01-B", "SMOKE"):
        raise ValueError("未知实验")
    actors = cfg["agents"][:1] if condition == "SMOKE" else cfg["agents"]
    rounds = cfg.get("short_target",2) if condition == "SMOKE" else cfg["rounds"]
    folder = create_run_folder(root, condition, datetime.now())
    s = dict(config=cfg, condition=condition, metadata=metadata, created=now(), agents=actors,
             rounds=rounds, order=schedule(actors, rounds, cfg["schedule_seed"]), slot=0,
             status="ready", reason="", count=0, streak=0, active=None, history=[], worlds={})
    if "max_independent_retries" in cfg:
        s.update(pending=list(s["order"][0]), frozen=None, versions={})
    for actor in actors:
        s["worlds"]["shared" if condition == "E01-B" else actor] = {}
    journal = Journal(folder)
    journal.save(s, "created", configuration=cfg, metadata=metadata, schedule=s["order"],
                 agent_profiles=[agent.profile(cfg, actor) for actor in actors],
                 retry_protocol="frozen_request_v1" if "pending" in s else "legacy_reassemble")
    journal.db.close()
    return folder


def history_step(step):
    results = []
    for result in step["results"]:
        value = result.get("return_value")
        item = result.get("request")
        if isinstance(item,dict) and item.get("action")=="recall" and isinstance(value,dict):
            refs = recall.reference(value)
            result = result | {"return_value":refs,"feedback":refs}
        results.append(result)
    entry = step | {"results":results}
    entry.pop("thinking",None)
    return entry


def run(folder, stop, infer=None, abandon=False, terminate=None):
    j = Journal(folder)
    try:
        _run(j, stop, infer, abandon, terminate)
    finally:
        j.db.close()


def _run(j, stop, infer, abandon, terminate):
    s = j.load()
    cfg = s["config"]
    if s["status"] in ("complete","terminated"):
        return
    if "max_independent_retries" in cfg and "pending" not in s:
        raise ValueError("配置声明独立重试，但存档缺少对应调度状态；请保留此历史样本并新建运行。")
    j.rebuild()
    if "token_calibration" not in cfg:
        # Explicit resume of a legacy run retains its task, sampling and schedule.
        from pathlib import Path
        defaults = json.loads((Path(__file__).resolve().parents[1] / "configs/lab.json").read_text(encoding="utf8"))
        added = {k:defaults[k] for k in ("token_model_blob","token_calibration","token_margin","degradation_order")}
        cfg.update(added)
        j.save(s, "protocol_upgrade", added_settings=added, revision="fidelity-1")
    counters = {}
    plus = cfg.get("feedback_mode")=="A+"
    long_memory = cfg.get("memory_mode")=="M1"
    compact_i = cfg.get("context_layout")=="compact_i"
    extra_rules = recall.instructions(cfg,include_feedback=not compact_i)
    rules = (work_context.compact_rules(cfg,extra_rules) if compact_i else
             "\n".join(filter(None,(FileWorld.instructions(cfg["actions"],immediate=plus),extra_rules))))
    inherit = cfg.get("inherit_incomplete",False)
    work = s.setdefault("work",[]) if plus or inherit else []

    def interruption():
        if terminate is not None and terminate.is_set():
            s.update(status="terminated",reason="研究者终止")
            return j.save(s,"terminated",reason=s["reason"])
        return pause("研究者暂停")
    def pause(reason, **detail):
        s.update(status="paused", reason=reason, pause_type=detail.get("error_type"))
        j.save(s, "paused", reason=reason, **detail)

    active = s["active"]
    if active and active["phase"] == "sent":
        if not abandon:
            return pause("请求已发送，响应未持久化；请核对后选择结束不确定尝试")
        active.update(phase="finish", error="研究者结束不确定尝试，响应未知",
                      outcome={"parse_status":"not_parsed","validation_status":"not_checked",
                               "execution_status":"not_executed","changes":[]})
        j.save(s, "uncertain_closed")
    if s["status"] == "paused":
        s["streak"] = 0
    s.update(status="running", reason="", pause_type=None)
    j.save(s, "running")
    while s["slot"] < len(s["agents"]) * s["rounds"]:
        if stop.is_set():
            return interruption()
        idx, position = divmod(s["slot"], len(s["agents"]))
        turn = idx + 1
        independent = "pending" in s
        actor = s["pending"][0] if independent else s["order"][idx][position]
        world = "shared" if s["condition"] == "E01-B" else actor
        tree = s["worlds"][world]
        versions = s["versions"].setdefault(world,{}) if independent else None
        model_cfg = model.route(cfg,actor)
        name = model_cfg.get("route_id","default")
        if name not in counters:
            counters[name] = Counter(model_cfg, discover=infer is None)
        counter = counters[name]
        a = s["active"]
        step = 1+sum(entry.get("kind")!="incomplete_reasoning" for entry in work)
        if a is not None:
            a.setdefault("cognitive_step",step)
        if a is None:
            frozen = s.get("frozen")
            if not frozen:
                perception = FileWorld.snapshot(tree, versions)
                prev = [r for r in s["history"] if r["actor"] == actor]
                try:
                    msgs, manifest = memory.assemble(model_cfg, agent.identity(cfg, actor, rules),
                                                     prev, turn, perception, counter, work)
                except HTTPError as exc:
                    return pause("模型分词服务失败",error_type="tokenizer_http_error",http_status=exc.code,actor=actor,turn=turn)
                except (URLError,TimeoutError) as exc:
                    return pause(f"模型分词服务不可用：{exc}",error_type="tokenizer_transport",actor=actor,turn=turn)
                except memory.BudgetExceeded as exc:
                    resource = "context_resource_insufficient" if inherit else "budget_precheck"
                    return pause(str(exc), error_type=resource, memory=exc.manifest, actor=actor, turn=turn)
                req = model.request(model_cfg, msgs)
                if independent:
                    frozen = dict(request=req, perception=perception, memory=manifest, retry=0, first=s["count"]+1)
                    s["frozen"] = frozen
            else:
                perception, manifest, req = frozen["perception"], frozen["memory"], frozen["request"]
            s["count"] += 1
            a = dict(id=s["count"], actor=actor, turn=turn, perception=perception, phase="sent", results=[], cognitive_step=step)
            s["active"] = a
            if long_memory:
                a["recall_through"] = j.db.execute("SELECT COALESCE(MAX(local_id),0) FROM memories WHERE actor=?",(actor,)).fetchone()[0]
            if independent:
                a.update(opportunity=frozen["first"],retry_index=frozen["retry"])
            j.save(s, "request", request=req, memory=manifest, perception=perception,
                   opportunity=a.get("opportunity",a["id"]),retry_index=a.get("retry_index",0),
                   model_route=name,backend=model_cfg.get("backend","ollama"),
                   requested_parameters={k:model_cfg[k] for k in ("context","generate","temperature","thinking")},
                   cognitive_step=step,
                   continuation_sequence=sum(step.get("kind")=="incomplete_reasoning" for step in work),
                   continuation=bool(work and work[-1].get("kind")=="incomplete_reasoning" and not a.get("retry_index")))
            start = time.monotonic()
            try:
                result = model.complete(model_cfg,req) if infer is None else model.normalized(model_cfg,infer(model_cfg,"/api/chat" if model_cfg.get("backend","ollama")=="ollama" else "/chat/completions",req))
                raw = result.compatibility_response()
            except HTTPError as exc:
                detail = redact_error(model_cfg,exc)
                low = detail.lower()
                overflow = any(x in low for x in ("context length","context window","exceeds the context","prompt is too long"))
                kind = "backend_context_limit" if overflow else "backend_http_error"
                a.update(phase="finish", error=detail, outcome={"parse_status":"not_parsed",
                         "validation_status":"not_checked","execution_status":"not_executed","changes":[],"error":detail})
                j.save(s, "backend_error", error_type=kind, http_status=exc.code, error=detail,
                       backend=model_cfg.get("backend","ollama"),model_route=name,
                       estimated_input=manifest["estimated_input"],actual_input=None,estimate_error=None)
                return pause(detail,error_type=kind)
            except Exception as exc:
                return pause(f"请求已发送，响应不确定：{exc}",error_type="transport_unknown")
            a.update(raw=raw, phase="parse")
            actual = raw.get("prompt_eval_count")
            j.save(s, "response", raw=raw, elapsed_seconds=time.monotonic()-start,
                   actual_input=actual, estimated_input=manifest["estimated_input"], inherit_incomplete=inherit,
                   inference=result.observation(), provider_raw=result.raw if result.backend!="ollama" else None,
                   continuation=bool(work and work[-1].get("kind")=="incomplete_reasoning" and not a.get("retry_index")),
                   estimate_error=None if actual is None else manifest["estimated_input"]-actual)
        if a["phase"] == "parse":
            raw = a["raw"]
            try:
                if raw.get("done") is not True:
                    raise ValueError("后端未报告推理完成")
                message = raw["message"]
                a.update(content=message["content"], thinking=message.get("thinking"))
                a["retryable"] = True
                a["cleaned_content"] = clean(a["content"], cfg.get("allow_json_fence", True))
                length = raw.get("done_reason") == "length"
                if inherit and length and isinstance(a.get("thinking"),str) and a["thinking"].strip() and not a["content"].strip():
                    record = {"id":a["id"],"turn":turn,"work_step":len(work)+1,"kind":"incomplete_reasoning",
                            "cognitive_step":step,
                            "thinking":a["thinking"],"content":a["content"],"generated_tokens":raw.get("eval_count"),
                            "truncation_reason":"length","thinking_complete":False,"references":a.get("references",[])}
                    work.append(record)
                    s["frozen"] = None
                    s["active"] = None
                    j.save(s,"incomplete_reasoning",actor=actor,turn=turn,attempt_id=a["id"],cognitive_step=step,record=record)
                    continue
                if length and not inherit and (plus or long_memory or not independent or not a["cleaned_content"]):
                    raise ValueError("达到生成长度上限")
                a["batch"] = parse(a["cleaned_content"], cfg["actions"])
                if inherit and length:
                    for item in a["batch"]:
                        if long_memory and isinstance(item,dict) and item.get("action")=="recall":
                            recall.validate(item,cfg.get("recall_interface","legacy"))
                        else:
                            FileWorld.validate_request(item)
                if plus:
                    a["batch_type"] = recall.batch_type(a["batch"])
                a["retryable"] = False
                a["phase"] = "execute"
            except (ValueError, KeyError, TypeError) as exc:
                if inherit and raw.get("done_reason")=="length":
                    a.pop("batch",None)
                    failure = "action_output_truncated" if a.get("content") else "generation_limit_without_thinking"
                    a.update(error_type=failure,retryable=True)
                elif isinstance(exc, ActionLimitError):
                    a["retryable"] = False
                a.update(error=str(exc), phase="finish")
            a["outcome"] = {"parse_status":"failed" if a.get("error") else "success",
                            "validation_status":"not_checked","execution_status":"not_executed",
                            "error":a.get("error"),"changes":[]}
            j.save(s, "parsed", actions=a.get("batch"), raw_content=a.get("content"),
                   cleaned_content=a.get("cleaned_content"), error_type=a.get("error_type"), **a["outcome"])
        if a["phase"] == "execute":
            for index in range(len(a["results"]), len(a["batch"])):
                if stop.is_set():
                    return interruption()
                item = a["batch"][index]
                before = tree.copy()
                if a.get("error"):
                    result = {"status":"skipped","validation_status":"not_checked","execution_status":"skipped",
                              "error":"先前行动失败"}
                else:
                    validation = "failed"
                    try:
                        is_recall = isinstance(item,dict) and item.get("action")=="recall"
                        if is_recall and long_memory:
                            recall.validate(item,cfg.get("recall_interface","legacy"))
                            validation = "passed"
                            value = recall.query(j.db,actor,item,model_cfg,counter,through=a["recall_through"])
                        else:
                            FileWorld.validate_request(item)
                            validation = "passed"
                            value = FileWorld.act(tree, item)
                        if versions is not None and item["action"] == "list":
                            for entry in value:
                                if entry["type"] == "file":
                                    entry["内容版本"] = versions[entry["path"]]
                        result = {"status":"ok","validation_status":validation,"execution_status":"success",
                                  "return_value":value,"feedback":value,"error":None}
                    except sqlite3.Error as exc:
                        return pause(f"长期记忆查询失败：{exc}",error_type="recall_storage")
                    except (ValueError, TypeError, UnicodeError) as exc:
                        tree.clear()
                        tree.update(before)
                        if a.get("batch_type")!="information":
                            a["error"] = str(exc)
                        result = {"status":"failed","validation_status":validation,
                                  "execution_status":"failed" if validation=="passed" else "not_executed",
                                  "feedback":str(exc),"error":str(exc)}
                record = {"index":index+1,"request":item,"return_value":None,**result}
                changes = [{"path": k, "before_exists": k in before, "before": before.get(k),
                            "after_exists": k in tree, "after": tree.get(k)} for k in sorted(before.keys() | tree.keys())
                           if k not in before or k not in tree or before[k] != tree[k]]
                record["changes"] = [{"path":c["path"],"type":"deleted" if not c["after_exists"] else
                                      "modified" if c["before_exists"] else "created"} for c in changes]
                if versions is not None:
                    for change in changes:
                        path = change["path"]
                        change["before_version"] = versions.get(path) if isinstance(before.get(path),str) else None
                        if isinstance(tree.get(path),str):
                            versions[path] = versions.get(path,0) + 1
                            change["after_version"] = versions[path]
                        else:
                            change["after_version"] = None
                a["results"].append(record)
                j.save(s, "action", index=index, result=record, changes=changes)
            a["phase"] = "finish"
        if a["phase"] == "finish":
            success = not a.get("error")
            if a.get("batch") is not None:
                results = a["results"]
                a["outcome"] = {"parse_status":"success","error":a.get("error"),
                                "validated_items":sum(r.get("validation_status")=="passed" for r in results),
                                "executed_items":sum(r.get("execution_status") in ("success","failed") for r in results),
                                "execution_status":"completed" if success else "stopped_on_error"}
            summary = {k:v for k,v in a.items() if k not in ("raw","phase","batch","cleaned_content")}
            index_record = {}
            retry = (independent and a.get("retryable") and not success
                     and s["frozen"]["retry"] < cfg["max_independent_retries"])
            informational = plus and a.get("batch_type")=="information" and success
            completed = success and not informational or plus and a.get("batch_type")=="modify"
            continued = bool(completed and work and work[-1].get("kind")=="incomplete_reasoning")
            if retry:
                s["frozen"]["retry"] += 1
            elif informational:
                summary["work_step"] = len(work)+1
                work.append(summary)
                delta = {"index_delta":work_context.action_index([summary])} if compact_i else {}
                s["frozen"] = None
                s["active"] = None
                j.save(s,"work_update",actor=actor,turn=turn,attempt_id=a["id"],
                       cognitive_step=step,references=summary.get("references",[]),
                       inputs=[r["request"] for r in summary["results"]],
                       continued_to_valid_action=len(work)>1 and work[-2].get("kind")=="incomplete_reasoning", **delta)
                continue
            elif (plus or inherit) and work and not completed:
                s["active"] = None
                s["frozen"] = None
                j.save(s,"attempt_end",actor=actor,turn=turn,attempt_id=a["id"],
                       success=False,error=a.get("error"),round_completed=False,end_reason="technical_failure",cognitive_step=step)
                return pause("本轮技术失败，工作记忆已保存",error_type="cognitive_step_failed",actor=actor,turn=turn)
            else:
                index_record = {"action_index":work_context.action_index([*work,summary])} if compact_i else {}
                if plus or inherit:
                    summary["steps"] = [history_step(step) for step in work if step.get("kind")!="incomplete_reasoning"]
                    summary["final_decision"] = completed
                    work.clear()
                s["history"].append(summary)
                s["streak"] = 0 if completed else s["streak"] + 1
                if independent:
                    s["frozen"] = None
                    s["pending"].pop(0)
                    if not completed:
                        s["pending"].append(actor)
                    if not s["pending"] and turn < s["rounds"]:
                        s["pending"] = list(s["order"][turn])
            s["active"] = None
            s["slot"] += int(completed)
            ending = ("environment_modified" if success else "environment_modification_failed") if a.get("batch_type")=="modify" else (
                "wait" if a.get("batch_type")=="end" and a.get("batch") else
                "empty_actions" if not a.get("batch") else "decision") if completed else "technical_failure"
            j.save(s, "attempt_end", global_round=turn, turn=turn, actor=actor, attempt_id=a["id"],
                   success=success, error=a.get("error"), outcome=a.get("outcome"), environment=FileWorld.snapshot(tree,versions),
                   round_completed=completed, end_reason=ending, continued_to_valid_action=continued,cognitive_step=step,
                   retry_scheduled=bool(retry), yielded=bool(independent and not retry and not completed), **index_record)
            if s["streak"] >= cfg["fail_limit"]:
                return pause("达到连续未完成尝试上限")
    s.update(status="complete", reason="")
    j.save(s, "complete", global_round=s["rounds"])
