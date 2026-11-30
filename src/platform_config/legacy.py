"""Explicit boundary for translating the frozen flat settings and run snapshots."""
from copy import deepcopy

from .. import experiment, model, s1
from ..agent import profile
from .catalog import REGISTRY, SCHEMA_VERSION
from .compiler import ConfigError, compile_config, require_object


def old_effective(draft, base, resource_spec):
    require_object(draft, "legacy")
    condition = draft.get("condition")
    if not isinstance(condition, str) or condition not in ("SMOKE", "E01-A", "E01-B", "S1"):
        raise ConfigError("legacy.condition", "未知旧实验条件")
    if "config" in draft:
        if "settings" in draft:
            raise ConfigError("legacy", "快照 config 与启动 settings 只能提供一个")
        cfg = require_object(draft["config"], "legacy.config")
        if "agents" not in cfg or "model" not in cfg:
            raise ConfigError("legacy.config", "缺少旧快照的 Agent 或模型字段")
        result = deepcopy(cfg)
        if condition == "SMOKE" and "short_target" not in result and "rounds" in draft:
            result["short_target"] = draft["rounds"]
        return condition, result, "legacy_snapshot", {}
    require_object(draft, "legacy", {"condition", "settings"})
    settings = require_object(draft.get("settings"), "legacy.settings")
    try:
        cfg = (s1.configure(base, settings, resource_spec) if condition == "S1"
               else experiment.run_config(base, condition, settings))
    except (ValueError, KeyError, TypeError) as exc:
        raise ConfigError("legacy.settings", str(exc)) from exc
    return condition, cfg, "legacy_form", settings


def legacy_spec(condition, cfg):
    resources = condition == "S1"
    compact = cfg.get("context_layout") == "compact_i" and not resources
    plus = cfg.get("feedback_mode") == "A+" and not resources
    inherit = cfg.get("inherit_incomplete", False) and not resources
    long_term = cfg.get("memory_mode") == "M1" and not resources
    shared = {
        "experiment.checkpoints": {}, "observer.journal": {}, "observer.export": {},
    }
    if cfg.get("schedule_order") == "fixed":
        shared["experiment.schedule_fixed"] = {}
    else:
        shared["experiment.schedule_random"] = {"seed": cfg.get("schedule_seed", 17)}
    if resources:
        shared.update({"experiment.opportunity_rounds": {"rounds": cfg["rounds"], "end_when_all_finished": True},
                       "environment.resources": {}, "observer.resource_metrics": {}})
        if cfg["group"] != "G0":
            shared["environment.public_text"] = {}
    else:
        shared.update({
            "experiment.completed_rounds": {"rounds": cfg.get("short_target", 2) if condition == "SMOKE" else cfg["rounds"],
                                            "failure_limit": cfg.get("fail_limit", 3)},
            "environment.files": {"workspace": "shared" if condition == "E01-B" else "isolated",
                                  "versions": "max_independent_retries" in cfg},
            "observer.archive_metrics": {"fields": cfg.get("fields", [])},
        })

    layout = ("action_feedback" if resources else "compact" if compact else
              "separate" if cfg.get("memory_layout") == "separate_thoughts_v1" else "combined")
    defaults = {
        "memory.context": {"layout": layout, **{k: cfg[k] for k in
                           ("token_margin", "template_allowance", "degradation_order") if k in cfg}},
        "memory.experience": {"rounds": 0 if resources else cfg.get("history", 5)},
        "memory.reasoning": {"rounds": 0 if resources else cfg.get("reasoning_history", 1),
                             "independent_window": cfg.get("independent_memory_windows", False)},
    }
    if resources:
        defaults.update({
            "memory.own_action_feedback": {}, "agent.perception_on_demand": {}, "agent.feedback_single": {},
            "agent.prompt_resources": {"text_wording": "communication" if cfg["group"] == "G2" else "neutral"},
            "action.json_single": {"allow_fence": True},
            **{entry.id: {} for entry in REGISTRY if entry.id.startswith("action.resource.")
               and (cfg["group"] != "G0" or "public_text" not in entry.requires)},
        })
    else:
        defaults.update({
            "action.json_batch": {"limit": cfg.get("actions", 5), "allow_fence": cfg.get("allow_json_fence", True)},
            "agent.perception_auto": {}, "agent.feedback_a_plus" if plus else "agent.feedback_a": {},
            "agent.prompt_files": {"private_format": "compact" if compact else
                                   "structured" if cfg.get("structured_private") else "plain"},
            "action.wait": {},
            **{entry.id: {} for entry in REGISTRY if entry.id.startswith("action.file.")},
        })
        if "max_independent_retries" in cfg:
            defaults["agent.frozen_retry"] = {"max_retries": cfg["max_independent_retries"]}
        else:
            defaults["agent.legacy_retry"] = {}
    if plus or inherit:
        defaults["memory.working"] = {}
        if compact:
            defaults["memory.action_index"] = {}
    if inherit:
        defaults["agent.inherit_incomplete"] = {}
    if long_term:
        defaults["memory.long_term"] = {}
        defaults["memory.recall_m11" if cfg.get("recall_interface") == "m1.1" else "memory.recall_legacy"] = {}
        defaults["action.recall"] = {"limit": cfg.get("recall_limit", 3), "tokens": cfg.get("recall_tokens", 1024)}

    agents = []
    ids = cfg["agents"][:1] if condition == "SMOKE" else cfg["agents"]
    for actor in ids:
        active_route = model.route(cfg, actor)
        model_key = "model." + active_route.get("backend", "ollama")
        values = {key: deepcopy(active_route[key]) for key in REGISTRY[model_key].parameters if key in active_route}
        if resources:
            identity = cfg["participants"][actor]
        else:
            entry = profile(cfg, actor)
            identity = {"task": entry["effective_task"], "private": entry["private"]}
        agents.append({"id": actor, "components": {"agent.identity": identity, model_key: values}})
    return {"schema_version": SCHEMA_VERSION, "preset_id": condition, "shared": shared, "defaults": defaults, "agents": agents}


SETTING_KEYS = {
    ("experiment.schedule_random", "seed"): "schedule_seed",
    ("experiment.completed_rounds", "rounds"): "rounds",
    ("experiment.opportunity_rounds", "rounds"): "rounds",
    ("memory.experience", "rounds"): "history",
    ("memory.reasoning", "rounds"): "reasoning_history",
    ("memory.context", "layout"): "context_layout",
    ("action.recall", "limit"): "recall_limit",
    ("action.recall", "tokens"): "recall_tokens",
    ("agent.prompt_files", "private_format"): "structured_private",
}


def mark_legacy_sources(compiled, cfg, kind, settings, condition, changed_by_runtime, resource_spec):
    def ordinary(component, field, current):
        if current == "component_default":
            return current
        if kind == "legacy_snapshot":
            return "legacy_snapshot.config"
        old_key = SETTING_KEYS.get((component, field), field)
        if condition == "S1" and (component, field) in {
            ("memory.experience", "rounds"), ("memory.reasoning", "rounds"), ("memory.context", "layout"),
        }:
            return "legacy_scenario_rule.S1"
        if component == "agent.prompt_resources":
            return "legacy_settings.group" if "group" in settings else "legacy_scenario.S1.group"
        if component == "agent.prompt_files" and field == "private_format" and cfg.get("context_layout") == "compact_i":
            return ("legacy_settings.context_layout" if "context_layout" in settings
                    else "legacy_lab_config.context_layout")
        if component == "memory.context" and field == "layout" and cfg.get("context_layout") != "compact_i":
            return "legacy_lab_config.memory_layout"
        if old_key in settings:
            return f"legacy_settings.{old_key}"
        if condition == "S1" and old_key in resource_spec:
            return f"legacy_scenario.S1.{old_key}"
        if condition == "SMOKE" and component == "experiment.completed_rounds" and field == "rounds":
            return "legacy_short_test_default"
        config_name = {
            ("experiment.completed_rounds", "failure_limit"): "fail_limit",
            ("memory.reasoning", "independent_window"): "independent_memory_windows",
            ("agent.frozen_retry", "max_retries"): "max_independent_retries",
            ("action.json_batch", "limit"): "actions",
            ("action.json_batch", "allow_fence"): "allow_json_fence",
            ("observer.archive_metrics", "fields"): "fields",
        }.get((component, field), old_key)
        if component == "environment.files":
            return "legacy_condition" if field == "workspace" else "legacy_protocol.max_independent_retries"
        return f"legacy_lab_config.{config_name}" if config_name in cfg else "legacy_rule_default"

    for component, entry in compiled["shared"].items():
        entry["selected_by"] = "legacy_snapshot" if kind == "legacy_snapshot" else "legacy_condition"
        entry["sources"] = {k: ordinary(component, k, v) for k, v in entry["sources"].items()}
    for actor in compiled["agents"]:
        profile_name = model.route(cfg, actor["id"]).get("route_id")
        profile_fields = cfg.get("model_profiles", {}).get(profile_name, {})
        preferences = changed_by_runtime.get(profile_name, {})
        actor["legacy_model_route"] = profile_name
        for component, entry in actor["components"].items():
            selected = f"legacy_model_profile.{profile_name}" if component.startswith("model.") and profile_name else kind
            entry["selected_by"] = selected if kind != "legacy_snapshot" else kind
            sources = entry["sources"]
            for field, current in sources.items():
                source = ordinary(component, field, current)
                if component == "agent.identity" and current != "component_default" and kind != "legacy_snapshot":
                    if condition == "S1":
                        source = f"legacy_scenario.participants.{actor['id']}"
                    elif "profiles" in settings and (field != "task" or actor["id"] in cfg.get("agent_tasks", {})):
                        source = f"legacy_settings.profiles.{actor['id']}.{field}"
                    elif field == "private":
                        source = (f"legacy_lab_config.private.{actor['id']}" if cfg["private"].get(actor["id"])
                                  else "legacy_empty_private_default")
                    elif field == "task":
                        source = ("legacy_lab_config.structured_default_task" if cfg.get("structured_private") and
                                  "structured_default_task" in cfg else "legacy_lab_config.task")
                if component.startswith("model.") and current != "component_default" and kind != "legacy_snapshot":
                    if field.startswith("sampling."):
                        field_name = field.split(".", 1)[1]
                        if field_name in preferences.get("sampling", {}):
                            source = f"legacy_runtime_preferences.{profile_name}"
                        elif field_name in profile_fields.get("sampling", {}):
                            source = f"legacy_model_profile.{profile_name}"
                        else:
                            source = "legacy_lab_config.sampling"
                    elif field in preferences:
                        source = f"legacy_runtime_preferences.{profile_name}"
                    elif field in profile_fields:
                        source = f"legacy_model_profile.{profile_name}"
                sources[field] = source


def compile_legacy(draft, *, base, resource_spec, changed_by_runtime=None):
    """Use the original rules first, then expose a common catalog projection."""
    condition, cfg, kind, settings = old_effective(draft, base, resource_spec)
    try:
        spec = legacy_spec(condition, cfg)
    except (ValueError, KeyError, TypeError) as exc:
        raise ConfigError("legacy.config", f"无法映射旧配置：{exc}") from exc
    # Existing launches retain their behavior even if a strict V2 dependency would reject them.
    compiled = compile_config(spec, legacy_projection=True)
    mark_legacy_sources(compiled, cfg, kind, settings, condition, changed_by_runtime or {}, resource_spec)
    used_s1 = {"group", "order", "schedule_seed", "rounds", "context", "generate", "temperature", "thinking",
               "default_model_profile", "agent_models"}
    return compiled | {
        "origin": kind,
        "ignored_legacy_settings": sorted(settings.keys() - used_s1) if condition == "S1" else [],
        "converted_preset": spec,
        "strictly_compilable": not compiled["compatibility_warnings"],
        "legacy_effective": cfg,
    }
