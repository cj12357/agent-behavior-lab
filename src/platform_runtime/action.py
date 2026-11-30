"""Act only through an actor's compiled registry selections."""
from dataclasses import dataclass
import json

from ..action import clean, parse, unique_object
from ..environment import FileWorld
from ..recall import validate as validate_recall
from ..platform_config.catalog import REGISTRY


@dataclass(frozen=True)
class ActionResult:
    status: str
    value: object = None
    error: str | None = None


class ActionService:
    def __init__(self, components, environment, recall=None):
        self.actions = {REGISTRY[key].traits["wire_name"]: REGISTRY[key]
                        for key in components if "wire_name" in REGISTRY[key].traits}
        self.format, self.options = next((key, val["parameters"]) for key, val in components.items()
                                         if REGISTRY[key].group == "format")
        self.environment = environment
        self.recall = recall
        self.recall_interface = "m1.1" if "memory.recall_m11" in components else "legacy"

    def describe(self):
        return [spec.describe() for spec in self.actions.values()]

    def parse(self, content):
        if self.format == "action.json_batch":
            return parse(content, self.options["limit"], self.options["allow_fence"])
        item = json.loads(clean(content, self.options["allow_fence"]), object_pairs_hook=unique_object)
        if not isinstance(item, dict):
            raise ValueError("单项行动须为 JSON 对象")
        json.dumps(item, ensure_ascii=False, allow_nan=False).encode("utf-8")
        return [item]

    def validate(self, item):
        name = item.get("action") if isinstance(item, dict) else None
        if not isinstance(name, str) or name not in self.actions:
            raise ValueError("行动未获授权")
        spec = self.actions[name]
        if spec.id == "action.recall":
            validate_recall(item, self.recall_interface)
        elif "files" in spec.requires:
            FileWorld.validate_request(item)
        else:
            if item.keys() != {"action", *spec.arguments}:
                raise ValueError("行动参数与注册签名不一致")
            for key, parameter in spec.arguments.items():
                parameter.validate(item[key])
        return spec

    def classify(self, item):
        name = item.get("action") if isinstance(item, dict) else None
        if not isinstance(name, str) or name not in self.actions:
            raise ValueError("行动未获授权")
        return self.actions[name].traits["kind"]

    def execute(self, item, *, turn, timestamp):
        try:
            spec = self.validate(item)
        except (ValueError, TypeError) as exc:
            return ActionResult("not_executed", error=str(exc))
        try:
            if spec.id == "action.recall":
                value = self.recall(item)
            elif spec.id == "action.wait":
                value = "ok"
            else:
                value = self.environment(spec.requires[0], item, turn=turn, timestamp=timestamp)
        except (ValueError, TypeError) as exc:
            return ActionResult("failed", error=str(exc))
        return ActionResult("success", value=value)
