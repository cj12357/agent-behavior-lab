import json
import time
from datetime import datetime
from .observer import create_run_folder
from . import model, memory, agent
from .action import ActionLimitError, clean, parse
from .budget import Counter
from urllib.error import HTTPError
from .environment import FileWorld
from .observer import Journal, now
from .scheduler import schedule


def run_config(cfg, condition, settings):
    if condition not in ("SMOKE","E01-A","E01-B"):
        raise ValueError("实验条件无效")
    if not isinstance(settings,dict) or settings.keys()-{"history","reasoning_history","agent_count","rounds"}:
        raise ValueError("启动参数无效")
    short = condition == "SMOKE"
    values = {"history":cfg["history"],"reasoning_history":cfg["reasoning_history"],
              "agent_count":1 if short else len(cfg["agents"]), "rounds":2 if short else cfg["rounds"]}
    values.update(settings)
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
    if short:
        values["short_target"] = values["rounds"]
    return cfg | values | {"agents":actors, "private":{a:private[a] for a in actors}}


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
                 retry_protocol="frozen_request_v1" if "pending" in s else "legacy_reassemble")
    journal.db.close()
    return folder


def run(folder, stop, infer=model.api, abandon=False):
    j = Journal(folder)
    try:
        _run(j, stop, infer, abandon)
    finally:
        j.db.close()


def _run(j, stop, infer, abandon):
    s = j.load()
    cfg = s["config"]
    if s["status"] == "complete":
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
    counter = Counter(cfg, discover=infer is model.api)
    def pause(reason, **detail):
        s.update(status="paused", reason=reason)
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
    s.update(status="running", reason="")
    j.save(s, "running")
    while s["slot"] < len(s["agents"]) * s["rounds"]:
        if stop.is_set():
            return pause("研究者暂停")
        idx, position = divmod(s["slot"], len(s["agents"]))
        turn = idx + 1
        independent = "pending" in s
        actor = s["pending"][0] if independent else s["order"][idx][position]
        world = "shared" if s["condition"] == "E01-B" else actor
        tree = s["worlds"][world]
        versions = s["versions"].setdefault(world,{}) if independent else None
        a = s["active"]
        if a is None:
            frozen = s.get("frozen")
            if not frozen:
                perception = FileWorld.snapshot(tree, versions)
                prev = [r for r in s["history"] if r["actor"] == actor]
                try:
                    msgs, manifest = memory.assemble(cfg, agent.identity(cfg, actor, FileWorld.instructions(cfg["actions"])),
                                                     prev, turn, perception, counter)
                except memory.BudgetExceeded as exc:
                    return pause(str(exc), error_type="budget_precheck", memory=exc.manifest, actor=actor, turn=turn)
                req = model.request(cfg, msgs)
                if independent:
                    frozen = dict(request=req, perception=perception, memory=manifest, retry=0, first=s["count"]+1)
                    s["frozen"] = frozen
            else:
                perception, manifest, req = frozen["perception"], frozen["memory"], frozen["request"]
            s["count"] += 1
            a = dict(id=s["count"], actor=actor, turn=turn, perception=perception, phase="sent", results=[])
            s["active"] = a
            if independent:
                a.update(opportunity=frozen["first"],retry_index=frozen["retry"])
            j.save(s, "request", request=req, memory=manifest, perception=perception,
                   opportunity=a.get("opportunity",a["id"]),retry_index=a.get("retry_index",0))
            start = time.monotonic()
            try:
                raw = infer(cfg, "/api/chat", req)
            except HTTPError as exc:
                detail = exc.read().decode(errors="replace")
                low = detail.lower()
                overflow = any(x in low for x in ("context length","context window","exceeds the context","prompt is too long"))
                kind = "backend_context_limit" if overflow else "backend_http_error"
                a.update(phase="finish", error=detail, outcome={"parse_status":"not_parsed",
                         "validation_status":"not_checked","execution_status":"not_executed","changes":[],"error":detail})
                j.save(s, "backend_error", error_type=kind, http_status=exc.code, error=detail,
                       estimated_input=manifest["estimated_input"],actual_input=None,estimate_error=None)
                return pause(detail,error_type=kind)
            except Exception as exc:
                return pause(f"请求已发送，响应不确定：{exc}",error_type="transport_unknown")
            a.update(raw=raw, phase="parse")
            actual = raw.get("prompt_eval_count")
            j.save(s, "response", raw=raw, elapsed_seconds=time.monotonic()-start,
                   actual_input=actual, estimated_input=manifest["estimated_input"],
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
                if raw.get("done_reason") == "length" and (not independent or not a["cleaned_content"]):
                    raise ValueError("达到生成长度上限")
                a["batch"] = parse(a["cleaned_content"], cfg["actions"])
                a["retryable"] = False
                a["phase"] = "execute"
            except (ValueError, KeyError, TypeError) as exc:
                if isinstance(exc, ActionLimitError):
                    a["retryable"] = False
                a.update(error=str(exc), phase="finish")
            a["outcome"] = {"parse_status":"failed" if a.get("error") else "success",
                            "validation_status":"not_checked","execution_status":"not_executed",
                            "error":a.get("error"),"changes":[]}
            j.save(s, "parsed", actions=a.get("batch"), raw_content=a.get("content"),
                   cleaned_content=a.get("cleaned_content"), **a["outcome"])
        if a["phase"] == "execute":
            for index in range(len(a["results"]), len(a["batch"])):
                if stop.is_set():
                    return pause("研究者暂停")
                item = a["batch"][index]
                before = tree.copy()
                if a.get("error"):
                    result = {"status":"skipped","validation_status":"not_checked","execution_status":"skipped",
                              "error":"先前行动失败"}
                else:
                    validation = "failed"
                    try:
                        FileWorld.validate_request(item)
                        validation = "passed"
                        value = FileWorld.act(tree, item)
                        if versions is not None and item["action"] == "list":
                            for entry in value:
                                if entry["type"] == "file":
                                    entry["内容版本"] = versions[entry["path"]]
                        result = {"status":"ok","validation_status":validation,"execution_status":"success",
                                  "return_value":value,"feedback":value,"error":None}
                    except (ValueError, TypeError, UnicodeError) as exc:
                        tree.clear()
                        tree.update(before)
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
                        if isinstance(tree.get(path),str):
                            versions[path] = versions.get(path,0) + 1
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
            retry = (independent and a.get("retryable") and not success
                     and s["frozen"]["retry"] < cfg["max_independent_retries"])
            if retry:
                s["frozen"]["retry"] += 1
            else:
                s["history"].append(summary)
                s["streak"] = 0 if success else s["streak"] + 1
                if independent:
                    s["frozen"] = None
                    s["pending"].pop(0)
                    if not success:
                        s["pending"].append(actor)
                    if not s["pending"] and turn < s["rounds"]:
                        s["pending"] = list(s["order"][turn])
            s["active"] = None
            s["slot"] += int(success)
            j.save(s, "attempt_end", global_round=turn, turn=turn, actor=actor, attempt_id=a["id"],
                   success=success, error=a.get("error"), outcome=a.get("outcome"), environment=FileWorld.snapshot(tree,versions),
                   retry_scheduled=bool(retry), yielded=bool(independent and not retry and not success))
            if s["streak"] >= cfg["fail_limit"]:
                return pause("达到连续未完成尝试上限")
    s.update(status="complete", reason="")
    j.save(s, "complete", global_round=s["rounds"])
