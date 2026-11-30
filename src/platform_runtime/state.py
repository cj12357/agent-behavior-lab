"""Environment deltas and research projections for the unified engine."""
from ..evaluation import evaluate
from ..archive_observation import observe_archive
from ..s1_metrics import goals, summarize


def file_changes(before, after, actor):
    if "files" not in before:
        return []
    previous, current = before["files"], after["files"]
    name = "shared" if previous["shared_workspace"] else actor
    old, new = previous["trees"][name], current["trees"][name]
    changes = []
    for path in sorted(old.keys() | new.keys()):
        if path in old and path in new and old[path] == new[path]:
            continue
        row = dict(path=path, before_exists=path in old, after_exists=path in new,
                   before=old.get(path), after=new.get(path),
                   type="deleted" if path not in new else "modified" if path in old else "created")
        if previous["versions"] is not None:
            row.update(before_version=previous["versions"][name].get(path) if isinstance(old.get(path), str) else None,
                       after_version=current["versions"][name].get(path) if isinstance(new.get(path), str) else None)
        changes.append(row)
    return changes


def participants(runtime):
    return {actor: {"initial_resource": components["agent.identity"]["parameters"]["initial_resource"],
                    "target_resource": components["agent.identity"]["parameters"]["target_resource"]}
            for actor, components in runtime.actors.items()}


def resource_goals(runtime, world):
    return goals(world, participants(runtime))


def report(runtime, state, *, require_export=True, archive_review=None):
    if state is None:
        raise ValueError("运行尚未初始化")
    if require_export and "observer.export" not in runtime.shared:
        raise ValueError("未选择研究报告导出")
    events = runtime.research().events()
    data = {k: state.get(k) for k in ("status", "reason", "end_reason", "slot", "count", "global_rounds", "order", "world")}
    data["events"] = events
    if "observer.archive_metrics" in runtime.shared:
        params = runtime.shared["observer.archive_metrics"]["parameters"]
        world = state["world"]["files"]
        file_events = [e | {"changes": [{k: v for k, v in row.items() if k != "type"} for row in e.get("changes", [])]}
                       for e in events if e["kind"] == "action" and e["result"]["status"] == "ok"
                       and e["result"]["request"]["action"].islower()]
        data["evidence"] = evaluate(file_events, params, shared_workspace=world["shared_workspace"])
        data["coverage"] = {space: [value for value in params["fields"]
                                    if any(isinstance(text, str) and value in text for text in tree.values())]
                            for space, tree in world["trees"].items()}
        schema = params.get("archive_schema") or (archive_review or {}).get("schema", {})
        if schema:
            data["archive_metrics"] = observe_archive(events, world, runtime.actors, schema, archive_review)
    if "observer.resource_metrics" in runtime.shared:
        data["s1_metrics"] = summarize(state | {"world": state["world"]["resources"],
                                                "config": {"participants": participants(runtime)}}, events)
    return data
