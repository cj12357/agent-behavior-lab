"""Compose usable services from effective component choices before engine integration."""
from dataclasses import dataclass
from copy import deepcopy

from ..platform_config.catalog import REGISTRY
from .action import ActionService
from .bindings import BINDINGS
from .environment import Environment
from .memory import ActorMemory, TokenBudget, archive_records
from .storage import RunStore


@dataclass(frozen=True)
class ActorServices:
    actions: ActionService
    memory: ActorMemory
    budget: TokenBudget
    work: object
    perceive: object
    recall_cutoff: int | None
    recall_pages: list
    classify_batch: object
    inherit_incomplete: object


class RuntimeServices:
    """Trusted composition root, with separate ports for each individual and research."""
    def __init__(self, effective, *, database, run_id, counters=None):
        if effective.get("compatibility_warnings"):
            raise ValueError("含兼容警告的旧投影须按原协议恢复")
        self.shared = deepcopy(effective["shared"])
        self.actors = {actor["id"]: deepcopy(actor["components"]) for actor in effective["agents"]}
        self.counters = {} if counters is None else counters
        self.store = RunStore(database, run_id, self.actors)
        self.environment = self._environment()

    def _environment(self):
        providers = {}
        if "environment.public_text" in self.shared:
            providers["public_text"] = BINDINGS["environment.public_text"].target()
        if "environment.files" in self.shared:
            providers["files"] = BINDINGS["environment.files"].target(
                self.actors, **self.shared["environment.files"]["parameters"])
        if "environment.resources" in self.shared:
            identities = {actor: components["agent.identity"]["parameters"]
                          for actor, components in self.actors.items()}
            providers["resources"] = BINDINGS["environment.resources"].target(identities, providers.get("public_text"))
        return Environment(self.actors, providers)

    def actor(self, actor, *, work=(), discover=True, through=None, atomic_pages=False):
        components = self.actors[actor]
        selected_model = next(key for key in components if REGISTRY[key].group == "model")
        settings = components[selected_model]["parameters"] | {
            "backend": selected_model.removeprefix("model."),
            "token_margin": components["memory.context"]["parameters"]["token_margin"],
        }
        budget = TokenBudget(settings, self.counters.get(actor), discover=discover)
        recall = None
        cutoff = None
        pages = []
        if "action.recall" in components:
            options = components["action.recall"]["parameters"]
            recall_settings = settings | {"recall_interface": "m1.1" if "memory.recall_m11" in components else "legacy",
                                          "recall_limit": options["limit"], "recall_tokens": options["tokens"]}
            view = self.store.private_view(actor, recall_settings, budget, through=through,
                                           stage_pages=pages if atomic_pages else None)
            recall, cutoff = view.recall, view.cutoff
        permissions = {REGISTRY[key].traits["wire_name"]: REGISTRY[key].requires[0]
                       for key in components if "wire_name" in REGISTRY[key].traits
                       and REGISTRY[key].requires and key != "action.recall"}
        actions = ActionService(components, self.environment.view(actor, permissions), recall)
        working = BINDINGS["memory.working"].target(work) if "memory.working" in components else None

        def perceive():
            if "agent.perception_auto" not in components:
                return {}
            return self.environment.perceive(actor)

        def classify_batch(items):
            return BINDINGS["agent.feedback_a_plus"].target(items, actions.classify)

        return ActorServices(actions, ActorMemory(actor, components, budget), budget, working, perceive, cutoff, pages,
                             classify_batch if "agent.feedback_a_plus" in components else None,
                             BINDINGS["agent.inherit_incomplete"].target if "agent.inherit_incomplete" in components else None)

    def commit(self, state, event=None, *, link=None, pages=()):
        actor = event.get("actor") if event is not None else None
        records = archive_records(event) if "memory.long_term" in self.actors.get(actor, {}) else ()
        return self.store.commit(state, event=event if "observer.journal" in self.shared else None,
                                 records=records, link=link, pages=pages)

    def research(self):
        return self.store.research_view()
