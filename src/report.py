import json
from contextlib import closing
import sqlite3
from .evaluation import evaluate


def report(folder, full=False):
    with closing(sqlite3.connect(folder / "state.sqlite")) as db:
        db.execute("BEGIN")
        s = json.loads(db.execute("SELECT data FROM state WHERE id=1").fetchone()[0])
        cfg = s["config"]
        data = {k:s[k] for k in ("created","condition","status","reason","rounds","agents","slot","count","streak")}
        data.update(history=cfg["history"],reasoning_history=cfg["reasoning_history"])
        a = s["active"] or {}
        data.update(id=folder.name, model=cfg["model"], uncertain=a.get("phase") == "sent", active=a.get("actor"))
        data["last_event"] = db.execute("SELECT MAX(id) FROM events").fetchone()[0]
        if not full:
            return data
        events = [dict(seq=i, **json.loads(raw)) for i,raw in db.execute("SELECT id,data FROM events ORDER BY id")]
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
