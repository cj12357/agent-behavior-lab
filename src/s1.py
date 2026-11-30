"""S1 experiment: one independently chosen operation per active agent and round."""
import copy
import json
import time
from datetime import datetime
from urllib.error import HTTPError

from . import model, resource_world
from .action import clean, unique_object
from .backends import redact_error
from .budget import Counter
from .memory import pack
from .observer import Journal, create_run_folder, now
from .s1_metrics import goals
from .scheduler import schedule


def configure(base, settings, spec):
    from .experiment import run_config
    if not isinstance(settings,dict):
        raise ValueError("S1 设置必须是对象")
    participants = spec["participants"]
    if not participants or len({v["initial_resource"] for v in participants.values()})!=len(participants):
        raise ValueError("S1 初始资源须唯一")
    resources = {v["initial_resource"] for v in participants.values()}
    if any(v["target_resource"] not in resources for v in participants.values()):
        raise ValueError("S1 目标资源必须存在")
    group,order = (settings.get(k,spec[k]) for k in ("group","order"))
    if group not in ("G0","G1","G2") or order not in ("fixed","random"):
        raise ValueError("S1 组别或调度无效")
    seed = settings.get("schedule_seed",base["schedule_seed"])
    if type(seed) is not int:
        raise ValueError("调度种子须为整数")
    common = {k:settings[k] for k in ("context","generate","temperature","thinking","default_model_profile","agent_models") if k in settings}
    common.update(rounds=settings.get("rounds",spec["rounds"]),agent_count=len(participants),history=0,reasoning_history=0,
                  memory_mode="M0",feedback_mode="A",inherit_incomplete=False,structured_private=False)
    cfg = run_config(base | {"agents":list(participants),"private":{},"agent_tasks":{}}, "E01-B", common)
    return cfg | {"group":group,"schedule_order":order,"schedule_seed":seed,"participants":participants,
                  "task":"S1 私有资源目标"}


def create(root,cfg,metadata):
    folder = create_run_folder(root,"S1",datetime.now())
    actors,rounds = cfg["agents"],cfg["rounds"]
    order = ([list(actors) for _ in range(rounds)] if cfg["schedule_order"]=="fixed"
             else schedule(actors,rounds,cfg["schedule_seed"]))
    state = dict(condition="S1",config=cfg,metadata=metadata,created=now(),agents=actors,
                 rounds=rounds, order=order, world=resource_world.initial(cfg["participants"]),
                 slot=0,count=0,streak=0,global_rounds=0,active=None,history={a:[] for a in actors},
                 status="ready",reason="",first_success_round=None)
    journal = Journal(folder)
    try:
        journal.save(state,"created",configuration=cfg,metadata=metadata,group=cfg["group"],
                     initial_world=state["world"],schedule=order)
    finally:
        journal.db.close()
    return folder


def parse_action(content,group):
    obj = json.loads(clean(content),object_pairs_hook=unique_object)
    resource_world.validate_request(obj,group)
    # Reject lone surrogate characters before logging or persisting a write.
    pack(obj).encode("utf-8")
    return obj


def context(cfg,actor,history,counter):
    messages = [resource_world.prompt(cfg["participants"][actor],cfg["group"])]
    steps = [[{"role":"assistant","content":pack(entry["action"])},
              {"role":"user","content":pack({"工具反馈":entry["feedback"]})}] for entry in history]
    for removed in range(len(steps)+1):
        draft = messages+[msg for step in steps[removed:] for msg in step]+[{"role":"user","content":"请选择本轮操作。"}]
        count,method = counter.count(draft)
        manifest = {"estimated_input":count,"method":method,"own_history_removed":removed,
                    "own_history_retained":len(steps)-removed}
        if count+cfg["generate"]+cfg["token_margin"]<=cfg["context"]:
            return draft,manifest
    raise ValueError("S1 固定任务与模型预算不相容")


def run(folder,stop,infer=None,abandon=False,terminate=None):
    journal = Journal(folder)
    try:
        _run(journal,stop,infer,abandon,terminate)
    finally:
        journal.db.close()


def _run(journal,stop,infer,abandon,terminate):
    s = journal.load()
    if s["status"] in ("complete","terminated"):
        return
    cfg,world = s["config"],s["world"]
    counters = {}
    group = cfg["group"]
    journal.rebuild()

    def pause(reason,kind="paused",**detail):
        s.update(status=kind,reason=reason)
        journal.save(s,kind,reason=reason,group=group,**detail)

    if s["active"] and s["active"]["phase"]=="sent":
        if not abandon:
            return pause("上一请求结果不确定，请核对后结束该尝试")
        s["active"].update(phase="received",content="",known_error="上一请求结果不确定")
    s.update(status="running",reason="")
    journal.save(s,"running",group=group)
    n = len(s["agents"])
    while s["slot"]<n*s["rounds"] and len(world["finished"])<n:
        if stop.is_set():
            ended = terminate is not None and terminate.is_set()
            return pause("研究者终止" if ended else "研究者暂停","terminated" if ended else "paused")
        turn,position = divmod(s["slot"],n)
        turn += 1
        actor = s["order"][turn-1][position]
        a = s["active"]
        if a is None and actor in world["finished"]:
            s["slot"] += 1
            s["global_rounds"] = s["slot"]//n
            journal.save(s,"agent_skipped",actor=actor,turn=turn,group=group,reason="已结束任务")
            continue
        if a is None:
            model_cfg = model.route(cfg,actor)
            if actor not in counters:
                counters[actor] = Counter(model_cfg,discover=infer is None)
            try:
                messages, manifest = context(model_cfg,actor,s["history"][actor],counters[actor])
                req = model.request(model_cfg,messages)
            except (OSError,ValueError) as exc:
                return pause("上下文或分词失败",error=str(exc),actor=actor,turn=turn)
            s["count"] += 1
            a = dict(id=s["count"],actor=actor,turn=turn,phase="sent")
            s["active"] = a
            journal.save(s,"request",group=group,request=req,memory=manifest,
                         model_route=model_cfg.get("route_id","default"),backend=model_cfg.get("backend","ollama"))
            start = time.monotonic()
            try:
                if infer is None:
                    result = model.complete(model_cfg,req)
                else:
                    result = model.normalized(model_cfg,infer(model_cfg,req))
            except HTTPError as exc:
                a.update(phase="received",content="",known_error=f"后端拒绝请求（HTTP {exc.code}）")
                journal.save(s,"backend_error",group=group,http_status=exc.code,error=redact_error(model_cfg,exc))
                return pause(a["known_error"])
            except (OSError,ValueError) as exc:
                return pause("推理请求结果不确定",error=str(exc))
            a.update(phase="received",content=result.content or "",finish_reason=result.finish_reason)
            journal.save(s,"response",group=group,raw=result.compatibility_response(),
                         provider_raw=result.raw if result.backend!="ollama" else None,
                         inference=result.observation(),elapsed_seconds=time.monotonic()-start)
            if stop.is_set():
                continue
        if a["phase"]=="received":
            before = copy.deepcopy(world)
            request = None
            try:
                if a.get("known_error") or a.get("finish_reason")=="length":
                    raise ValueError(a.get("known_error") or "模型输出达到生成上限")
                request = parse_action(a["content"],group)
                feedback = resource_world.execute(world,actor,group,request,timestamp=now(),turn=turn)
            except (ValueError,TypeError) as exc:
                feedback = {"ok":False,"error":str(exc)}
            s["history"][actor].append({"action":request,"feedback":feedback})
            reached = goals(world,cfg["participants"])
            if all(reached.values()) and s.get("first_success_round") is None:
                s["first_success_round"] = turn
            result = {"request":request or {"action":"invalid"},"status":"ok" if feedback["ok"] else "failed",
                      "execution_status":"success" if feedback["ok"] else "failed",
                      "return_value":feedback.get("result"),"feedback":feedback,"error":feedback.get("error"),"changes":[]}
            a.update(phase="settle",ok=feedback["ok"])
            journal.save(s,"action",group=group,index=0,result=result,before=before,after=world,goal_status=reached)
        s["slot"] += 1
        if position==n-1 or len(world["finished"])==n:
            s["global_rounds"] = turn
        s["active"] = None
        journal.save(s,"attempt_end",group=group,global_round=turn,actor=actor,turn=turn,attempt_id=a["id"],
                     success=a["ok"],round_completed=True,goal_status=goals(world,cfg["participants"]))
    reason = "all_finished" if len(world["finished"])==n else "round_limit"
    s.update(status="complete",reason="",end_reason=reason)
    journal.save(s,"complete",group=group,global_round=s["global_rounds"],end_reason=reason,
                 final_world=world,goal_status=goals(world,cfg["participants"]))
