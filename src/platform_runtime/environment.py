"""State providers and actor-scoped capabilities for the modular engine."""
from copy import deepcopy

from ..environment import FileWorld
from .. import resource_world


class FileEnvironment:
    def __init__(self, actors, workspace, versions):
        self.shared = workspace == "shared"
        self.trees = {"shared": {}} if self.shared else {actor: {} for actor in actors}
        self.versions = {key: {} for key in self.trees} if versions else None

    def _key(self, actor):
        return "shared" if self.shared else actor

    def perceive(self, actor):
        key = self._key(actor)
        return FileWorld.snapshot(self.trees[key], self.versions[key] if self.versions is not None else None)

    def apply(self, actor, request, *, turn, timestamp):
        key = self._key(actor)
        tree = self.trees[key]
        candidate = tree.copy()
        FileWorld.validate_request(request)
        result = FileWorld.act(candidate, request)
        if self.versions is not None:
            versions = self.versions[key]
            for path, value in candidate.items():
                if isinstance(value, str) and tree.get(path) != value:
                    versions[path] = versions.get(path, 0) + 1
            if request["action"] == "list":
                for item in result:
                    if item["type"] == "file":
                        item["内容版本"] = versions[item["path"]]
        self.trees[key] = candidate
        return result

    def snapshot(self):
        return deepcopy({"trees": self.trees, "versions": self.versions, "shared_workspace": self.shared})

    def restore(self, state):
        self.trees = deepcopy(state["trees"])
        self.versions = deepcopy(state["versions"])


class ResourceEnvironment:
    def __init__(self, identities, text=None):
        self.world = resource_world.initial(identities)
        self.text = text
        if text is not None:
            self.world["texts"] = text.records

    def apply(self, actor, request, *, turn, timestamp):
        if request["action"] in ("READ", "WRITE"):
            raise ValueError("公共文本由独立环境能力处理")
        group = "G1" if self.text is not None else "G0"
        feedback = resource_world.execute(self.world, actor, group, request, timestamp=timestamp, turn=turn)
        if not feedback["ok"]:
            raise ValueError(feedback["error"])
        return feedback.get("result")

    def snapshot(self):
        return deepcopy(self.world)

    def finished(self, actor):
        return actor in self.world["finished"]

    def restore(self, state):
        self.world = deepcopy(state)
        if self.text is not None:
            self.world["texts"] = self.text.records


class PublicText:
    """Public content is visible; author and time belong to the research snapshot."""
    def __init__(self):
        self.records = []

    def apply(self, actor, request, *, turn, timestamp):
        if request["action"] == "READ":
            return [item["content"] for item in self.records]
        if request["action"] != "WRITE":
            raise ValueError("未知公共文本行动")
        self.records.append({"actor": actor, "turn": turn, "time": timestamp, "content": request["content"]})

    def snapshot(self):
        return deepcopy(self.records)

    def restore(self, state):
        self.records[:] = deepcopy(state)


class Environment:
    def __init__(self, actors, providers):
        self._actors = frozenset(actors)
        self._providers = dict(providers)

    def view(self, actor, permissions):
        if actor not in self._actors:
            raise ValueError("未知环境个体")
        # Closures expose only selected actor-facing operations, not world snapshots.
        providers = {name: (key, self._providers[key]) for name, key in permissions.items()}
        resources = self._providers.get("resources")

        def apply(capability, request, *, turn, timestamp):
            selected = providers.get(request.get("action"))
            if selected is None or selected[0] != capability:
                raise ValueError("行动环境权限不足")
            if resources is not None and resources.finished(actor):
                raise ValueError("任务已结束")
            return selected[1].apply(actor, request, turn=turn, timestamp=timestamp)
        return apply

    def perceive(self, actor):
        if actor not in self._actors:
            raise ValueError("未知环境个体")
        return {key: provider.perceive(actor) for key, provider in self._providers.items()
                if hasattr(provider, "perceive")}

    def snapshot(self):
        return {key: provider.snapshot() for key, provider in self._providers.items()}

    def restore(self, state):
        if state.keys() != self._providers.keys():
            raise ValueError("环境检查点与生效组件不一致")
        for key, provider in self._providers.items():
            provider.restore(state[key])

    def finished(self, actor):
        return any(provider.finished(actor) for provider in self._providers.values() if hasattr(provider, "finished"))
