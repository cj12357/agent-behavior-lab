"""Runtime linkage for each catalog component, independent of preset IDs."""
from dataclasses import dataclass

from .. import agent, scheduler, evaluation, s1_metrics
from ..backends import ADAPTERS
from ..platform_config.catalog import REGISTRY
from ..runtime_manager import RuntimeManager
from .action import ActionService
from .environment import FileEnvironment, ResourceEnvironment, PublicText, Environment
from .memory import ActorMemory, TokenBudget, WorkMemory, own_action_feedback
from .storage import RunStore, ResearchView
from .strategies import feedback_batch, incomplete_reasoning
from .policies import fixed, completed, opportunity, feedback_a, feedback_single, frozen_retry, legacy_retry
from .state import report as unified_report
from .prompts import file_prompt, resource_prompt


@dataclass(frozen=True)
class Binding:
    status: str
    target: object = None


BINDINGS = {}


def bind(status, target, *ids):
    for key in ids:
        REGISTRY[key]
        if key in BINDINGS:
            raise ValueError(f"重复运行绑定：{key}")
        BINDINGS[key] = Binding(status, target)


bind("independent", RunStore, "experiment.checkpoints")
bind("legacy_adapter", scheduler.schedule, "experiment.schedule_random")
bind("independent", fixed, "experiment.schedule_fixed")
bind("independent", completed, "experiment.completed_rounds")
bind("independent", opportunity, "experiment.opportunity_rounds")
bind("independent", feedback_a, "agent.feedback_a")
bind("independent", feedback_single, "agent.feedback_single")
bind("independent", frozen_retry, "agent.frozen_retry")
bind("independent", legacy_retry, "agent.legacy_retry")
bind("legacy_adapter", agent.profile, "agent.identity")
bind("legacy_adapter", file_prompt, "agent.prompt_files")
bind("legacy_adapter", resource_prompt, "agent.prompt_resources")
bind("independent", Environment.perceive, "agent.perception_auto")
bind("independent", Environment.view, "agent.perception_on_demand")
bind("independent", feedback_batch, "agent.feedback_a_plus")
bind("independent", incomplete_reasoning, "agent.inherit_incomplete")
for name, adapter in ADAPTERS.items():
    bind("legacy_adapter", type(adapter), "model." + name)
bind("legacy_adapter", RuntimeManager, "model.runtime_llama")
bind("legacy_adapter", ActorMemory, "memory.context", "memory.experience", "memory.reasoning", "memory.action_index")
bind("independent", own_action_feedback, "memory.own_action_feedback")
bind("independent", WorkMemory, "memory.working")
bind("independent", RunStore.commit, "memory.long_term")
bind("legacy_adapter", RunStore.private_view, "memory.recall_m11", "memory.recall_legacy")
bind("legacy_adapter", FileEnvironment, "environment.files")
bind("legacy_adapter", ResourceEnvironment, "environment.resources")
bind("independent", PublicText, "environment.public_text")
bind("independent", ResearchView, "observer.journal")
bind("independent", unified_report, "observer.export")
bind("legacy_adapter", evaluation.evaluate, "observer.archive_metrics")
bind("legacy_adapter", s1_metrics.summarize, "observer.resource_metrics")
for entry in REGISTRY:
    if entry.id.startswith("action."):
        bind("legacy_adapter" if entry.group == "format" or entry.id == "action.recall" else "independent",
             ActionService, entry.id)


def implementation_directory():
    if set(BINDINGS) != {component.id for component in REGISTRY}:
        raise ValueError("组件运行绑定未全部登记")
    return {key: {
        "status": binding.status,
        "entry": f"{binding.target.__module__}.{binding.target.__qualname__}" if binding.target else None,
        "unified_engine": key != "model.runtime_llama",
        "external_service": key == "model.runtime_llama",
    } for key, binding in BINDINGS.items()}


def reference():
    labels = {"independent": "独立接口", "legacy_adapter": "复用旧实现", "pending_engine": "等待统一引擎"}
    lines = ["# V2 组件与运行实现", "",
             "阶段 3 组件目录。统一引擎通过组件、策略及适配器运行；独立模型服务在运行前核验。"
             "后端 API 的 implementations 字段提供同一清单。", "",
             "| 组件 | 实现类别 | 接入状态 | Python 入口 |", "|---|---|---|---|"]
    directory = implementation_directory()
    for component in REGISTRY:
        binding = directory[component.id]
        target = "`" + binding["entry"] + "`" if binding["entry"] else "—"
        attached = "统一引擎" if binding["unified_engine"] else "外部运行与预检"
        lines.append(f"| `{component.id}` | {labels[binding['status']]} | {attached} | {target} |")
    return "\n".join([*lines, ""])
