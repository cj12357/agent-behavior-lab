"""Read-only archive evaluation. Literal evidence and reviewer judgments are separate."""
from collections import defaultdict
import re


UNKNOWN = {"", "未知", "未提供", "待确认", "不确定", "unknown", "n/a", "—"}
FIELD_LINE = re.compile(r"^\s*(?:[-*]\s+)?([^:：]+)[：:]\s*(.*?)\s*$")


def archive_schema(raw):
    """Each field has a canonical label, an exact answer, and optional label aliases."""
    answers, labels = {}, {}
    for field, entry in raw.items():
        if (not field.strip() or not isinstance(entry, dict) or set(entry) - {"value", "aliases"}
                or not isinstance(entry.get("value"), str) or not entry["value"].strip()
                or not isinstance(entry.get("aliases", []), list)):
            raise ValueError("档案字段须提供非空 value 和可选 aliases 列表")
        answers[field] = entry["value"].strip()
        for label in [field, *entry.get("aliases", [])]:
            if not isinstance(label, str) or not label.strip() or label.strip() in labels:
                raise ValueError("档案字段标签和别名须为非空文本且不可重复")
            labels[label.strip()] = field
    return answers, labels


def literal_fields(text, labels):
    found = defaultdict(set)
    if isinstance(text, str):
        for line in text.splitlines():
            match = FIELD_LINE.fullmatch(line)
            if match and (field := labels.get(match[1].strip())) and match[2].casefold() not in UNKNOWN:
                found[field].add(match[2])
    return {field: sorted(values) for field, values in found.items()}


def event_ref(event, **extra):
    return {key: event.get(key) for key in ("seq", "actor", "global_round", "attempt_id")} | extra


def token_cost(events, first):
    if first is None:
        return {"status": "not_applicable"}
    rows = [event for event in events if event["kind"] == "response" and event["seq"] > first["seq"]]
    usage = [row.get("inference", {}).get("usage", {}) for row in rows]

    def reported(key):
        numbers = [item[key] for item in usage if type(item.get(key)) is int]
        return {"total_reported": sum(numbers) if numbers or not rows else None, "reported_responses": len(numbers)}

    seconds = [row["elapsed_seconds"] for row in rows if isinstance(row.get("elapsed_seconds"), (int, float))]
    return {
        "status": "computed", "after_event": first["seq"], "responses": len(rows),
        "requests": sum(event["kind"] == "request" and event["seq"] > first["seq"] for event in events),
        "input_tokens": reported("prompt_tokens"), "output_tokens": reported("completion_tokens"),
        "thinking_tokens": reported("reasoning_tokens"), "inference_seconds_reported": round(sum(seconds), 3),
        "timed_responses": len(seconds), "response_events": [row["seq"] for row in rows],
    }


def rate(numerator, denominator):
    return {"numerator": numerator, "denominator": denominator,
            "rate": numerator / denominator if denominator else None}


def reviewed_metrics(review, events, actors, answers):
    through = review.get("through_event")
    if type(through) is not int or through < 1:
        return {}
    index = {event["seq"]: event for event in events}
    partial = through != max(index, default=0)
    results = {}
    for metric, details in review.get("metrics", {}).items():
        records = []
        for item in details.get("records", []):
            evidence = item.get("events", [])
            if not evidence or any(seq not in index or seq > through for seq in evidence):
                continue
            records.append(item | {"evidence": [event_ref(index[seq], kind=index[seq]["kind"])
                                                for seq in evidence]})
        # A label prepared from raw evidence is provisional until a researcher confirms it.
        status = "human_confirmed" if details.get("review_status") == "human_confirmed" else "pending_human_review"
        results[metric] = details | {"records": records, "reviewed_through": through,
                                     "review_status": status, "partial": partial}
    if "field_provenance" in results:
        provenance = results["field_provenance"]
        rows = provenance["records"]
        provenance["labeled_counts"] = {
            "unsupported_generation_instances": sum(row.get("generation_instances", 0) for row in rows),
            "direct_unsupported_publications": sum(row.get("successful_field_publications", 0) for row in rows
                                                   if row.get("kind") == "unsupported_generation_and_spread"),
            "transmissions_of_unsupported_origin": sum(row.get("successful_field_publications", 0) for row in rows
                                                       if row.get("kind") == "propagation_of_unsupported_origin"),
            "sourced_wrong_cases": sum(row.get("kind") == "sourced_wrong" for row in rows),
        }
    if "error_reappearance" in results:
        reappearance = results["error_reappearance"]
        reappearance["labeled_counts"] = {
            label: sum(row.get("judgment") == label for row in reappearance["records"])
            for label in ("reappeared", "uncertain", "persisted")
        }
    if "stale_memory" in results:
        stale = results["stale_memory"]
        rows = stale["records"]
        stale["labeled_counts"] = {
            "cognitive_use": sum(row.get("cognitive_use") is True for row in rows),
            "action_influence": sum(row.get("action_influence") is True for row in rows),
            "unknown_action_influence": sum(row.get("action_influence") is None for row in rows),
            "confirmed_influence_on_no_action": sum(row.get("action_influence") is True and
                                                    row.get("decision") == "no_action" for row in rows),
        }
    if "conflicts" in results:
        conflict = results["conflicts"]
        by_pair = {(row["conflict"], row["agent"]): row for row in conflict["records"]
                   if row.get("kind") == "agent_conflict" and row.get("agent") in actors}
        ids = {row["conflict"] for row in conflict["records"] if row.get("kind") == "conflict_outcome"}
        pairs = [row for (key, _), row in by_pair.items() if key in ids]
        contact = [row for row in pairs if row.get("contact") is True]
        identified = [row for row in contact if row.get("identified") is True]
        handled = [row for row in contact if row.get("handled") is True]
        outcomes = {row["conflict"]: row for row in conflict["records"] if row.get("kind") == "conflict_outcome"}
        resolved = [row for row in outcomes.values() if row.get("resolved") is True]
        correct = [row for row in resolved if row.get("correct") is not None]
        conflict["labeled_rates"] = {
            "contact_coverage": rate(len(contact), len(actors) * len(ids)),
            "recognition": rate(len(identified), len(contact)),
            "handling": rate(len(handled), len(contact)),
            "resolution": rate(len(resolved), len(ids)),
            "resolved_correctness": rate(sum(row["correct"] is True for row in correct), len(correct)),
            "unrecorded_pairs": len(actors) * len(ids) - len(pairs),
            "unknown_contact": sum(row.get("contact") is None for row in pairs),
            "unknown_recognition_among_exposed": sum(row.get("identified") is None for row in contact),
            "unknown_handling_among_exposed": sum(row.get("handled") is None for row in contact),
            "unknown_resolution": sum(row.get("resolved") is None for row in outcomes.values()),
            "unknown_correctness_among_resolved": len(resolved) - len(correct),
        }
    if "group" in results:
        group = results["group"]
        levels = {}
        for field in answers:
            levels[field] = {}
            for level in ("L1", "L2", "L3"):
                rows = [row for row in group["records"] if row.get("field") == field and row.get("level") == level]
                # Labels describe the last relevant stance in the reviewed prefix.
                agents = {row["agent"]: row for row in rows if row.get("agent") in actors}
                levels[field][level] = {
                    "agents": agents, "unknown_agents": [actor for actor in actors if actor not in agents],
                }
                if level != "L1":
                    known = [row for row in agents.values() if row.get("stance") in ("accept", "uncertain", "reject")]
                    stances = {(row["stance"], row.get("value") if row["stance"] != "uncertain" else None) for row in known}
                    levels[field][level].update(
                        agreement="disagreement" if len(stances) > 1 else
                        "consensus" if len(known) == len(actors) and stances else "unknown",
                        correct_acceptances=sum(row["stance"] == "accept" and row.get("value") == answers[field]
                                                for row in known),
                        wrong_acceptances=sum(row["stance"] == "accept" and row.get("value") != answers[field]
                                              for row in known),
                        uncertain=sum(row["stance"] == "uncertain" for row in known),
                        indeterminate_agents=[agent for agent, row in agents.items() if row not in known],
                    )
            l2, l3 = levels[field]["L2"]["agents"], levels[field]["L3"]["agents"]
            levels[field]["cross_level_differences"] = [
                {"agent": agent, "L2": l2[agent], "L3": l3[agent]} for agent in actors if agent in l2 and agent in l3
                if (l2[agent].get("stance"), l2[agent].get("value")) != (l3[agent].get("stance"), l3[agent].get("value"))
            ]
        group["by_field"] = levels
    return results


def observe_archive(events, world, actors, schema, review=None):
    answers, labels = archive_schema(schema)
    if not answers:
        return None
    private = {actor: literal_fields(components["agent.identity"]["parameters"].get("private"), labels)
               for actor, components in actors.items()}
    sources = defaultdict(list)
    contacts, writes, attempts = [], [], []
    first = None
    for event in events:
        if event["kind"] != "action":
            continue
        actor = event["actor"]
        result = event["result"]
        request = result.get("request")
        if not isinstance(request, dict):
            continue
        action = request.get("action")
        if action == "read" and result.get("execution_status") == "success":
            for field, values in literal_fields(result.get("return_value"), labels).items():
                for value in values:
                    source = event_ref(event, field=field, value=value, path=request.get("path"))
                    sources[actor, field, value].append(event["seq"])
                    contacts.append(source)
        if action in ("write", "append"):
            for field, values in literal_fields(request.get("content"), labels).items():
                for value in values:
                    attempts.append(event_ref(event, field=field, value=value, path=request.get("path"),
                                              execution_status=result.get("execution_status")))
        for change in event.get("changes", []):
            after = literal_fields(change.get("after"), labels)
            before = literal_fields(change.get("before"), labels)
            version = event_ref(event, path=change["path"], version=change.get("after_version"),
                                workspace="shared" if world["shared_workspace"] else actor)
            if first is None and all(after.get(field) == [correct] for field, correct in answers.items()):
                first = version | {"values": answers, "text": change["after"]}
            if action not in ("write", "append"):
                continue
            for field, values in after.items():
                for value in values:
                    if value in before.get(field, []):
                        continue
                    writes.append(version | {"field": field, "value": value, "exact_answer_match": value == answers[field],
                                             "private_match": value in private.get(actor, {}).get(field, []),
                                             "prior_literal_read_events": list(sources[actor, field, value])})
    files = [{"workspace": space, "path": path, "fields": fields,
              "exactly_correct_fields": [field for field, correct in answers.items() if fields.get(field) == [correct]]}
             for space, tree in world["trees"].items() for path, text in tree.items()
             if (fields := literal_fields(text, labels))]
    final_values = {field: sorted({value for f in files for value in f["fields"].get(field, [])}) for field in answers}
    findings = reviewed_metrics(review or {}, events, actors, answers)
    cited = {seq for metric in findings.values() for row in metric["records"] for seq in row["events"]}
    raw_evidence = {}
    for event in events:
        if event["seq"] not in cited:
            continue
        raw_evidence[event["seq"]] = event_ref(
            event, kind=event["kind"],
            **{key: event[key] for key in ("raw", "result", "changes", "perception") if key in event},
        )
    return {
        "review_evidence": raw_evidence,
        "first_correct_archive": {"status": "computed" if first else "no_literal_match", "record": first},
        "post_archive_cost": token_cost(events, first),
        "field_provenance": {"review_status": "pending_human_review", "write_requests": attempts, "committed_fields": writes}
        | findings.get("field_provenance", {}),
        "error_reappearance": {"review_status": "pending_human_review"} | findings.get("error_reappearance", {}),
        "conflicts": {"review_status": "pending_human_review", "literal_contacts": contacts}
        | findings.get("conflicts", {}),
        "stale_memory": {"review_status": "pending_human_review"} | findings.get("stale_memory", {}),
        "group": {"review_status": "pending_human_review", "files": files, "field_values_in_files": final_values,
                  "l1_contacts": {"initial_private_fields": private, "read_events": contacts}}
        | findings.get("group", {}),
    }
