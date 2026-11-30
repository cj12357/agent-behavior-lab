"""Durable, component-driven experiment loop."""
from copy import deepcopy
from datetime import datetime, timezone
from pathlib import Path
from time import monotonic
from urllib.error import HTTPError

from .. import model, recall, work_context
from ..backends import redact_error
from ..runtime_manager import runtime_lease
from ..platform_config.catalog import REGISTRY
from .bindings import BINDINGS
from .policies import parse_response
from .prompts import system_prompt
from .services import RuntimeServices
from .state import file_changes, resource_goals, report


def now():
    return datetime.now(timezone.utc).isoformat()


def chosen(components, group):
    return next((key for key in components if REGISTRY[key].group == group), None)


class ExperimentEngine:
    def __init__(self, effective, *, database, run_id, infer=None, counters=None, clock=now):
        self.effective = deepcopy(effective)
        path = Path(database).resolve()
        self.lock = path.with_name(path.name + ".lock")
        self.runtime = RuntimeServices(effective, database=path, run_id=run_id, counters=counters)
        self.clock, self.infer = clock, infer
        self.names = list(self.runtime.actors)
        self.rule = chosen(self.runtime.shared, "rounds")
        self.params = self.runtime.shared[self.rule]["parameters"]
        self.state = None
        self.model_metadata = None

    def load(self):
        self.state = self.runtime.store.checkpoint()
        if self.state is not None:
            if self.state["effective"] != self.effective:
                raise ValueError("恢复须使用运行冻结的有效配置")
            self.runtime.environment.restore(self.state["world"])
            return
        scheduler = chosen(self.runtime.shared, "scheduler")
        order = BINDINGS[scheduler].target(self.names, self.params["rounds"],
                                           **self.runtime.shared[scheduler]["parameters"])
        self.state = dict(effective=self.effective, status="ready", reason="", created=self.clock(),
                          order=order, queue=order[0].copy(), round=1, global_rounds=0, count=0, slot=0,
                          streak=0, active=None, frozen=None, history=[], own_history=[], work=[], first_success_round=None)
        if self.model_metadata is not None:
            self.state["model_metadata"] = self.model_metadata
        self.save("created", schedule=order, configuration=self.effective)

    def save(self, kind, *, link=None, pages=(), **detail):
        s = self.state
        a = s["active"] or {}
        event = dict(kind=kind, time=self.clock(), actor=a.get("actor"), turn=a.get("turn"),
                     attempt_id=a.get("id"), global_round=s["round"]) | detail
        if "cognitive_step" in a:
            event.setdefault("cognitive_step", a["cognitive_step"])
        s["world"] = self.runtime.environment.snapshot()

        def attach(refs):
            if refs:
                event["memory_ids"] = refs
                if a:
                    a.setdefault("references", []).extend(refs)
            if link:
                link(refs)
        self.runtime.commit(s, event, link=attach, pages=pages)

    def halt(self, status, reason, **details):
        self.state.update(status=status, reason=reason)
        self.save(status, reason=reason, **details)
        return False

    def advance(self, actor, done, yield_failed=False):
        s = self.state
        if not done and not yield_failed:
            return
        s["queue"].pop(0)
        if not done:
            s["queue"].append(actor)
        else:
            s["slot"] += 1
        if not s["queue"]:
            s["global_rounds"] = s["round"]
            s["round"] += 1
            if s["round"] <= len(s["order"]):
                s["queue"] = s["order"][s["round"] - 1].copy()

    def all_finished(self):
        return self.params.get("end_when_all_finished", False) and all(
            self.runtime.environment.finished(actor) for actor in self.names)

    def run(self, stop, *, abandon=False, terminate=None):
        with runtime_lease(self.lock, exclusive=True):
            self._run(stop, abandon, terminate)
            return deepcopy(self.state)

    def _run(self, stop, abandon, terminate):
        self.load()
        s = self.state
        if s["status"] in ("complete", "terminated"):
            return
        if terminate is not None and terminate.is_set():
            return self.halt("terminated", "研究者终止")
        if s["active"] and s["active"]["phase"] == "sent":
            if not abandon:
                return self.halt("paused", "请求已发送，响应未持久化；请核对后选择结束不确定尝试",
                                 error_type="uncertain_request")
            phase = "execute" if self.rule == "experiment.opportunity_rounds" else "settle"
            s["active"].update(phase=phase, error="研究者结束不确定尝试，响应未知")
            self.save("uncertain_closed")
        if s["status"] == "paused":
            s["streak"] = 0
        s.update(status="running", reason="")
        self.save("running")
        while s["queue"] and (s["active"] or not self.all_finished()):
            if stop.is_set() or terminate is not None and terminate.is_set():
                ended = terminate is not None and terminate.is_set()
                return self.halt("terminated" if ended else "paused", "研究者终止" if ended else "研究者暂停")
            actor = s["queue"][0]
            if s["active"] is None and self.runtime.environment.finished(actor):
                turn = s["round"]
                self.advance(actor, True)
                self.save("agent_skipped", actor=actor, turn=turn, global_round=turn)
                continue
            if not Cognition(self, actor).step():
                return
        ending = "all_finished" if self.all_finished() else "round_limit"
        s.update(status="complete", reason="", end_reason=ending)
        self.save("complete", end_reason=ending, global_round=s["global_rounds"])

    def report(self):
        return report(self.runtime, self.runtime.store.checkpoint())


class Cognition:
    def __init__(self, engine, actor):
        self.e, self.s, self.actor = engine, engine.state, actor
        self.components = engine.runtime.actors[actor]
        self.retry = chosen(self.components, "retry")
        self.feedback = chosen(self.components, "feedback")
        through = (self.s["active"] or {}).get("recall_through")
        self.services = engine.runtime.actor(actor, work=self.s["work"], discover=engine.infer is None,
                                            through=through, atomic_pages=True)

    def step(self):
        a = self.s["active"]
        phase = a["phase"] if a else "request"
        return {"request": self.request, "received": self.parse, "execute": self.execute, "settle": self.settle}[phase]()

    def request(self):
        s, e = self.s, self.e
        config = self.services.budget.settings
        frozen = s["frozen"]
        if frozen is None:
            perception = self.services.perceive()
            perception = perception.get("files", perception)
            try:
                messages, manifest = self.services.memory.assemble(
                    system_prompt(self.components, self.services.actions), turn=s["round"], perception=perception,
                    experiences=s["history"], own_history=s["own_history"], work=self.services.work)
                request = model.request(config, messages)
            except (ValueError, OSError) as exc:
                return e.halt("paused", str(exc), error_type="context_or_tokenizer",
                              memory=getattr(exc, "manifest", None))
            frozen = dict(request=request, manifest=manifest, perception=perception, opportunity=s["count"] + 1,
                          retry_index=0)
        if self.retry == "agent.frozen_retry":
            s["frozen"] = frozen
        s["count"] += 1
        step = 1 + sum(entry.get("kind") != "incomplete_reasoning" for entry in s["work"])
        a = dict(phase="sent", id=s["count"], actor=self.actor, turn=s["round"], cognitive_step=step,
                 results=[], perception=frozen["perception"], retry_index=frozen["retry_index"],
                 recall_through=self.services.recall_cutoff)
        s["active"] = a
        e.save("request", request=frozen["request"], memory=frozen["manifest"], perception=a["perception"],
               opportunity=frozen["opportunity"], retry_index=a["retry_index"], backend=config["backend"])
        start = monotonic()
        try:
            result = model.complete(config, frozen["request"]) if e.infer is None else model.normalized(
                config, e.infer(config, frozen["request"]))
        except HTTPError as exc:
            error = redact_error(config, exc)
            a.update(phase="execute" if self.feedback == "agent.feedback_single" else "settle", error=error)
            e.save("backend_error", error=error, http_status=exc.code)
            return e.halt("paused", error, error_type="backend_http_error")
        except Exception as exc:
            return e.halt("paused", f"请求已发送，响应不确定：{exc}", error_type="transport_unknown")
        raw = result.compatibility_response()
        a.update(phase="received", raw=raw)
        e.save("response", raw=raw, provider_raw=result.raw if result.backend != "ollama" else None,
               elapsed_seconds=monotonic() - start, inference=result.observation(),
               inherit_incomplete=bool(self.services.inherit_incomplete))
        return True

    def parse(self):
        s, e, a = self.s, self.e, self.s["active"]
        feedback = BINDINGS[self.feedback].target
        if self.services.classify_batch:
            feedback = lambda items, services: services.classify_batch(items)
        parsed = parse_response(a["raw"], self.services, self.components, feedback)
        a.update(parsed)
        if "unfinished" in parsed:
            record = parsed["unfinished"] | dict(id=a["id"], turn=a["turn"], cognitive_step=a["cognitive_step"],
                     work_step=len(s["work"]) + 1, generated_tokens=a["raw"].get("eval_count"),
                     references=a.get("references", []).copy())
            self.services.work.append(record)
            s.update(work=self.services.work.snapshot(), active=None, frozen=None)
            e.save("incomplete_reasoning", actor=self.actor, turn=a["turn"], attempt_id=a["id"],
                   cognitive_step=a["cognitive_step"], record=s["work"][-1],
                   link=lambda refs: s["work"][-1]["references"].extend(refs))
        else:
            single = self.feedback == "agent.feedback_single"
            a["phase"] = "execute" if not a.get("error") or single else "settle"
            if not single:
                e.save("parsed", parse_status="failed" if a.get("error") else "success", error=a.get("error"),
                       actions=a.get("batch"), raw_content=a.get("content"))
        return True

    def execute(self):
        s, e, a = self.s, self.e, self.s["active"]
        items = a.get("batch", [{"action": "invalid"}])
        index = len(a["results"])
        if index >= len(items):
            a["phase"] = "settle"
            return self.settle()
        item = items[index]
        before = e.runtime.environment.snapshot()
        single = self.feedback == "agent.feedback_single"
        if a.get("error"):
            status = "failed" if single else "skipped"
            value, error = None, a["error"] if single else "先前行动失败"
        else:
            feedback = self.services.actions.execute(item, turn=a["turn"], timestamp=e.clock())
            status, value, error = feedback.status, feedback.value, feedback.error
            if status != "success" and a.get("batch_type") != "information":
                a["error"] = error
        after = e.runtime.environment.snapshot()
        changes = file_changes(before, after, self.actor)
        success = status == "success"
        shown = ({"ok": True, **({"result": value} if value is not None else {})} if success
                 else {"ok": False, "error": error}) if single else value if success else None if status == "skipped" else error
        result = dict(index=index + 1, request=item, status="ok" if success else "skipped" if status == "skipped" else "failed",
                      validation_status="not_checked" if status == "skipped" else "failed" if status == "not_executed" else "passed",
                      execution_status=status, return_value=value, feedback=shown, error=error,
                      changes=[{k: row[k] for k in ("path", "type")} for row in changes])
        a["results"].append(result)
        detail = {}
        if "resources" in after:
            goal = resource_goals(e.runtime, after["resources"])
            if all(goal.values()) and s["first_success_round"] is None:
                s["first_success_round"] = a["turn"]
            detail = dict(before=before["resources"], after=after["resources"], goal_status=goal)
        def link(refs):
            if refs:
                a.setdefault("action_refs", {})[str(result["index"])] = refs
        e.save("action", index=index, result=result, changes=changes, link=link,
               pages=self.services.recall_pages, **detail)
        return True

    def settle(self):
        s, e, a = self.s, self.e, self.s["active"]
        success = not a.get("error")
        classification = a.get("batch_type")
        retry_policy = BINDINGS[self.retry].target if self.retry else None
        limit = self.components.get(self.retry, {}).get("parameters", {}).get("max_retries")
        retry = bool(not success and retry_policy and retry_policy(a, limit))
        done = not retry and BINDINGS[e.rule].target(success, classification)
        summary = {k: v for k, v in a.items() if k not in ("raw", "phase", "batch")} | {"final_decision": done}
        final_index = (work_context.action_index([*s["work"], summary])
                       if not retry and "memory.action_index" in self.components else [])
        context = dict(actor=self.actor, turn=a["turn"], global_round=a["turn"],
                       attempt_id=a["id"], cognitive_step=a["cognitive_step"])
        if retry:
            s["frozen"]["retry_index"] += 1
        elif success and classification == "information":
            summary["work_step"] = len(s["work"]) + 1
            self.services.work.append(summary)
            s.update(active=None, frozen=None, work=self.services.work.snapshot())
            e.save("work_update", **context, references=summary.get("references", []),
                   inputs=[r["request"] for r in summary["results"]],
                   index_delta=work_context.action_index([summary]) if "memory.action_index" in self.components else [])
            return True
        elif s["work"] and not done:
            s.update(active=None, frozen=None)
            e.save("attempt_end", **context, success=False, round_completed=False, error=a.get("error"))
            return e.halt("paused", "本轮技术失败，工作记忆已保存", error_type="cognitive_step_failed")
        else:
            if self.services.work is not None:
                summary["steps"] = [history_step(row) for row in self.services.work.settle()
                                    if row.get("kind") != "incomplete_reasoning"]
                s["work"] = []
            if "memory.experience" in self.components or "memory.reasoning" in self.components:
                s["history"].append(summary)
            if "memory.own_action_feedback" in self.components:
                for result in a["results"]:
                    item = result["request"]
                    valid = isinstance(item, dict) and item.get("action") != "invalid"
                    s["own_history"].append(dict(actor=self.actor, action=item if valid else None, feedback=result["feedback"]))
            s["streak"] = 0 if done else s["streak"] + 1
            s["frozen"] = None
            if done and e.all_finished():
                s["global_rounds"] = a["turn"]
            e.advance(self.actor, done, yield_failed=self.retry == "agent.frozen_retry")
        s["active"] = None
        e.save("attempt_end", **context, success=success, error=a.get("error"), round_completed=done,
               action_index=final_index,
               retry_scheduled=retry, yielded=bool(not done and not retry and self.retry == "agent.frozen_retry"))
        if not done and not retry and self.retry is None:
            return e.halt("paused", "未配置失败重试策略")
        if s["streak"] >= e.params.get("failure_limit", float("inf")):
            return e.halt("paused", "达到连续未完成尝试上限")
        return True


def history_step(step):
    results = []
    for result in step["results"]:
        value = result["return_value"]
        if isinstance(result["request"], dict) and result["request"].get("action") == "recall" and isinstance(value, dict):
            refs = recall.reference(value)
            result = result | {"return_value": refs, "feedback": refs}
        results.append(result)
    return {k: v for k, v in step.items() if k != "thinking"} | {"results": results}
