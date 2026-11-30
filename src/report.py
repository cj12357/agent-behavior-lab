import json
from contextlib import closing
import sqlite3
from .evaluation import evaluate
from .agent import profile
from .model import route
from collections import Counter
from .recall import INFO
from .s1_metrics import summarize as summarize_s1


def report(folder, full=False):
    with closing(sqlite3.connect(folder / "state.sqlite")) as db:
        db.execute("BEGIN")
        s = json.loads(db.execute("SELECT data FROM state WHERE id=1").fetchone()[0])
        cfg = s["config"]
        data = {k:s[k] for k in ("created","condition","status","reason","rounds","agents","slot","count","streak")}
        data.update(pause_type=s.get("pause_type"),history=cfg["history"],reasoning_history=cfg["reasoning_history"],
                    memory_mode=cfg.get("memory_mode","M0"),feedback_mode=cfg.get("feedback_mode","A"),
                    context_layout=cfg.get("context_layout","legacy"),recall_interface=cfg.get("recall_interface","legacy"),inherit_incomplete=cfg.get("inherit_incomplete",False),structured_private=cfg.get("structured_private",False),
                    context=cfg["context"],generate=cfg["generate"])
        if s["condition"]=="S1":
            data.update(group=cfg["group"],global_rounds=s["global_rounds"],end_reason=s.get("end_reason"))
        a = s["active"] or {}
        data.update(id=folder.name, model=cfg["model"], uncertain=a.get("phase") == "sent", active=a.get("actor"))
        data["last_event"] = db.execute("SELECT MAX(id) FROM events").fetchone()[0]
        if not full:
            return data
        events = [dict(seq=i, **json.loads(raw)) for i,raw in db.execute("SELECT id,data FROM events ORDER BY id")]
        if s["condition"]=="S1":
            return s1_report(data,s,cfg,events)
        completed = Counter(e["actor"] for e in events if e["kind"] == "attempt_end" and e.get("round_completed",e.get("success")))
        data["agent_profiles"] = []
        for actor in s["agents"]:
            model = route(cfg,actor)
            data["agent_profiles"].append(profile(cfg,actor) | {"completed":completed[actor],
                "model_route":model.get("route_id","default"),"backend":model.get("backend","ollama"),"model":model["model"]})
        if data["memory_mode"]=="M1" or data["feedback_mode"]=="A+" or data["inherit_incomplete"]:
            requests = [e for e in events if e["kind"]=="request"]
            last = requests[-1] if requests else {}
            actor, turn = last.get("actor"),last.get("turn")
            attempts = [e for e in events if e.get("actor")==actor and e.get("turn")==turn]
            model_responses = [e for e in attempts if e["kind"]=="response"]
            information = [e for e in attempts if e["kind"]=="action" and isinstance(e["result"]["request"],dict)
                           and isinstance(e["result"]["request"].get("action"),str)
                           and e["result"]["request"]["action"] in INFO and e["result"]["execution_status"]!="skipped"]
            keys = {json.dumps(e["result"]["request"],sort_keys=True) for e in information}
            counts = {a:0 for a in s["agents"]}
            if data["memory_mode"]=="M1":
                counts.update(dict(db.execute("SELECT actor,count(*) FROM memories GROUP BY actor")))
            budget = next((e["memory"] for e in reversed(attempts) if e["kind"] in ("request","paused") and "memory" in e),{})
            unfinished = [e for e in attempts if e["kind"]=="incomplete_reasoning"]
            continuations = [e for e in model_responses if e.get("continuation")]
            thought_text = {e["record"]["thinking"] for e in unfinished}
            if last.get("retry_index",0)>0:
                mode = "technical_retry"
            elif last.get("continuation"):
                mode = "continuation"
            else:
                mode = "exploration"
            data["cognition"] = dict(actor=actor,turn=turn,calls=sum(e["kind"]=="request" for e in attempts),
                                     mode=mode,incomplete=len(unfinished),
                                     continuation_calls=sum(e["kind"]=="request" and bool(e.get("continuation")) for e in attempts),
                                     technology_retries=sum(e["kind"]=="request" and e.get("retry_index",0)>0 for e in attempts),
                                     identical_thoughts=len(unfinished)-len(thought_text),
                                     inherited_tokens=budget.get("inherited_tokens",0),
                                     continuation_tokens=sum(e["raw"].get("eval_count") or 0 for e in continuations),
                                     continuation_seconds=round(sum(e["elapsed_seconds"] for e in continuations),1),
                                     unfinished=[e["record"] for e in unfinished],
                                     continuation_successes=sum(bool(e.get("continued_to_valid_action")) for e in attempts),
                                     step=last.get("cognitive_step",0),info=len(information),repeated=len(information)-len(keys),
                                     module_tokens=budget.get("module_tokens",{}),index_coverage=budget.get("index_coverage"),long_counts=counts,
                                     seconds=round(sum(e["elapsed_seconds"] for e in model_responses),1),
                                     input=sum(e["raw"].get("prompt_eval_count") or 0 for e in model_responses),
                                     output=sum(e["raw"].get("eval_count") or 0 for e in model_responses),
                                     recalls=[{"attempt":e["attempt_id"],"result":e["result"]} for e in information
                                              if e["result"]["request"]["action"]=="recall"])
    if data["memory_mode"]=="M1":
        recalls = [e for e in events if e["kind"]=="action" and isinstance(e["result"]["request"],dict)
                   and e["result"]["request"].get("action")=="recall" and e["result"]["status"]!="skipped"]
        same = Counter((e["actor"],e["turn"],json.dumps(e["result"]["request"],sort_keys=True)) for e in recalls)
        data["recall_metrics"] = {"calls":len(recalls),
                                  "invalid_arguments":sum(e["result"]["validation_status"]=="failed" for e in recalls),
                                  "repeated_identical_queries":sum(v-1 for v in same.values()),
                                  "no_matches":sum(isinstance(e["result"]["return_value"],dict) and
                                       e["result"]["return_value"].get("matches",e["result"]["return_value"].get("total_matches"))==0
                                       for e in recalls)}
    results = [e["result"] for e in events if e["kind"] == "action"]
    responses = [e for e in events if e["kind"] == "response"]
    data.update(versions={w:{k:v for k,v in values.items() if isinstance(s["worlds"][w].get(k),str)}
                          for w,values in s.get("versions",{}).items()},
                evidence=evaluate(events,cfg,s["condition"]), events=events, worlds=s["worlds"], schedule=s["order"],
                coverage={w:[f for f in cfg["fields"] if any(isinstance(v,str) and f in v for v in tree.values())]
                          for w,tree in s["worlds"].items()},
                ok=sum(r["status"]=="ok" for r in results),
                executed=sum(r.get("execution_status",r["status"]) not in ("skipped","not_executed") for r in results),
                rejected=sum(r.get("validation_status")=="failed" for r in results),
                skipped=sum(r["status"]=="skipped" for r in results),
                incomplete=sum(e["kind"]=="attempt_end" and not e["success"] for e in events),
                seconds=round(sum(e["elapsed_seconds"] for e in responses),1),
                usage={k:sum(e["raw"][k] for e in responses) if responses and all(isinstance(e["raw"].get(k),int) for e in responses) else None
                       for k in ("prompt_eval_count","eval_count","thinking_eval_count")})
    return data



def s1_report(data,state,cfg,events):
    metrics = summarize_s1(state,events)
    completed = Counter(e["actor"] for e in events if e["kind"]=="attempt_end")
    profiles = []
    for actor in state["agents"]:
        assigned = route(cfg,actor)
        profiles.append({"id":actor,"task":"S1","effective_task":"获取 "+cfg["participants"][actor]["target_resource"],
                         "private":"初始资源 "+cfg["participants"][actor]["initial_resource"],
                         "completed":completed[actor],"model_route":assigned.get("route_id","default"),
                         "backend":assigned.get("backend","ollama"),"model":assigned["model"],
                         "finished":actor in state["world"]["finished"]})
    actions = [e["result"] for e in events if e["kind"]=="action"]
    return data | {"events":events,"worlds":{},"coverage":{},"versions":{},"schedule":state["order"],
                   "agent_profiles":profiles,"resource_world":state["world"],"s1_metrics":metrics,
                   "ok":sum(a["status"]=="ok" for a in actions),"executed":len(actions),
                   "rejected":metrics["invalid_tools"],"skipped":0,"incomplete":metrics["invalid_tools"],
                   "seconds":metrics["inference_seconds"],
                   "usage":{"prompt_eval_count":metrics["tokens"]["prompt_tokens"],
                            "eval_count":metrics["tokens"]["completion_tokens"]},
                   "evidence":metrics}
