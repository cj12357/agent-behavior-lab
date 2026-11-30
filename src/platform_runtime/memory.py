"""Actor memory, existing context algorithms and a shared model budget port."""
from copy import deepcopy
from dataclasses import dataclass

from .. import memory, recall, model, work_context
from ..budget import Counter


class TokenBudget:
    def __init__(self, settings, counter=None, *, discover=True):
        self.settings = deepcopy(settings)
        self.counter = counter if counter is not None else Counter(settings, discover=discover)

    def count(self, messages):
        return self.counter.count(messages)

    def available(self):
        return self.settings["context"] - self.settings["generate"] - self.settings["token_margin"]

    def inspect(self):
        return model.inspect_model(self.settings)


class WorkMemory:
    def __init__(self, records=()):
        self._records = list(deepcopy(records))

    def append(self, record):
        self._records.append(deepcopy(record))

    def snapshot(self):
        return deepcopy(self._records)

    def settle(self):
        settled = self.snapshot()
        self._records.clear()
        return settled


def own_action_feedback(system, history, budget):
    pairs = [[{"role": "assistant", "content": memory.pack(entry["action"])},
              {"role": "user", "content": memory.pack({"工具反馈": entry["feedback"]})}] for entry in history]
    for removed in range(len(pairs) + 1):
        draft = [system, *(msg for pair in pairs[removed:] for msg in pair),
                 {"role": "user", "content": "请选择本轮操作。"}]
        count, method = budget.count(draft)
        if count <= budget.available():
            return draft, {"estimated_input": count, "method": method, "own_history_removed": removed,
                           "own_history_retained": len(pairs) - removed}
    raise ValueError("固定任务与行动反馈回放预算不相容")


class ActorMemory:
    def __init__(self, actor, components, budget):
        self.actor = actor
        self.components = components
        self.budget = budget

    def _parameters(self, key):
        return self.components.get(key, {}).get("parameters", {})

    def index(self, work):
        return work_context.action_index(work.snapshot()) if "memory.action_index" in self.components else []

    def assemble(self, system, *, turn, perception, experiences=(), own_history=(), work=None):
        context = self._parameters("memory.context")
        if context["layout"] == "action_feedback":
            history = ([row for row in own_history if row.get("actor") == self.actor]
                       if "memory.own_action_feedback" in self.components else ())
            return own_action_feedback(system, history, self.budget)
        cfg = self.budget.settings | context | {
            "history": self._parameters("memory.experience").get("rounds", 0),
            "reasoning_history": self._parameters("memory.reasoning").get("rounds", 0),
            "independent_memory_windows": self._parameters("memory.reasoning").get("independent_window", False),
            "memory_layout": "combined" if context["layout"] == "combined" else "separate_thoughts_v1",
            "context_layout": "compact_i" if context["layout"] == "compact" else "legacy",
            "feedback_mode": "A+" if "agent.feedback_a_plus" in self.components else "A",
            "inherit_incomplete": "agent.inherit_incomplete" in self.components,
            "memory_mode": "M1" if "memory.long_term" in self.components else "M0",
        }
        if "agent.frozen_retry" in self.components:
            cfg["max_independent_retries"] = self._parameters("agent.frozen_retry")["max_retries"]
        work_rows = work.snapshot() if work is not None and "memory.working" in self.components else []
        own_experiences = [row for row in experiences if row.get("actor") == self.actor]
        return memory.assemble(cfg, system, own_experiences, turn, perception, self.budget, work_rows,
                               include_index="memory.action_index" in self.components,
                               include_experience="memory.experience" in self.components)


@dataclass(frozen=True)
class PrivateRecord:
    actor: str
    turn: int
    step: int | None
    kind: str
    content: object


def archive_records(event):
    """Compatibility mapping; routing decides whether this actor enables L."""
    return [PrivateRecord(event["actor"], event["turn"], event.get("cognitive_step"), kind, content)
            for kind, content in recall.archive(event)]


class PrivateMemoryView:
    __slots__ = ("_query", "cutoff")

    def __init__(self, query, cutoff):
        self._query = query
        self.cutoff = cutoff

    def recall(self, item):
        return self._query(item)
