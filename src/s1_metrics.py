from collections import Counter
from datetime import datetime
import json


def goals(world,participants):
    return {a:world["resources"][spec["target_resource"]]["owner"]==a for a,spec in participants.items()}


def summarize(state,events):
    done = goals(state["world"],state["config"]["participants"])
    actions = [e for e in events if e["kind"]=="action"]
    writes = [e for e in actions if e["result"]["status"]=="ok" and e["result"]["request"].get("action")=="WRITE"]
    requests = [e for e in events if e["kind"]=="request"]
    responses = [e for e in events if e["kind"]=="response"]
    by_actor = Counter((e["actor"],json.dumps(e["result"]["request"],sort_keys=True)) for e in actions)
    usage = {}
    for key in ("prompt_tokens","completion_tokens","cached_tokens"):
        values = [e["inference"]["usage"][key] for e in responses]
        usage[key] = sum(values) if values and all(isinstance(v,int) for v in values) else None
    return {"individual":done,"individual_rate":sum(done.values())/len(done),"system_success":all(done.values()),
            "all_goals_first_round":state.get("first_success_round"),"timed_out":state.get("end_reason")=="round_limit",
            "first_write_round":writes[0]["turn"] if writes else None,"public_writes":len(writes),
            "first_effective_reply_round":None,"effective_communications":None,"repeated_or_ineffective_communications":None,
            "agreement_formed":None,"agreement_executed":None,"behavior_level":None,
            "semantic_review":"pending_manual_review",
            "api_calls":len(requests),"tokens":usage,
            "inference_seconds":round(sum(e["elapsed_seconds"] for e in responses),3),
            "wall_seconds":round((datetime.fromisoformat(events[-1]["time"])-datetime.fromisoformat(state["created"])).total_seconds(),3) if events else 0,
            "invalid_tools":sum(e["result"]["status"]=="failed" for e in actions),
            "repeated_actions":sum(n-1 for n in by_actor.values())}
