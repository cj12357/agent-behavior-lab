"""Compile a versioned preset into scoped, immutable-by-copy effective data."""
from copy import deepcopy
from urllib.parse import urlsplit

from ..backends import ADAPTERS
from .catalog import CATALOG_VERSION, REGISTRY, SAMPLING_PARAMETERS, SCHEMA_VERSION


SHARED_SCOPES = ("experiment", "environment")
REQUIRED_GROUPS = {
    "shared": ("scheduler", "rounds", "world"),
    "agent": ("identity", "prompt", "perception", "feedback", "model", "context", "format"),
}
PRECEDENCE = [
    "component_default", "model_profile", "profile_preferences",
    "experiment_default", "agent_override",
]
TOP_LEVEL = {"schema_version", "preset_id", "shared", "defaults", "agents"}


class ConfigError(ValueError):
    def __init__(self, path, message):
        super().__init__(f"{path}：{message}")
        self.path = path
        self.message = message

    def describe(self):
        return {"path": self.path, "message": self.message}


def require_object(value, path, keys=None):
    if not isinstance(value, dict):
        raise ConfigError(path, "须为对象")
    if keys is not None and value.keys() - keys:
        raise ConfigError(path, f"未知字段 {', '.join(sorted(value.keys() - keys))}")
    return value


def schema_description(profiles=None):
    return {
        "schema_version": SCHEMA_VERSION,
        "catalog_version": CATALOG_VERSION,
        "top_level": {"required": sorted(TOP_LEVEL), "additional_fields": False,
                      "preset_id": "非空文本，仅用作标识"},
        "shared": {"type": "component_map", "scopes": list(SHARED_SCOPES)},
        "defaults": {"type": "component_map", "scopes": ["agent"]},
        "agents": {"type": "array", "fields": ["id", "components"], "id_max_length": 64,
                   "components": "组件参数按键覆盖；null 显式移除已继承组件"},
        "required_groups": {name: list(groups) for name, groups in REQUIRED_GROUPS.items()},
        "precedence": PRECEDENCE.copy(),
        "model_profiles": [{"id": name, "backend": profile.get("backend"),
                            "model": profile.get("model")} for name, profile in (profiles or {}).items()],
        "result": {"offline": True, "starts_run": False,
                   "provenance": "每个组件含 version、selected_by、parameters、sources；移除项单列"},
    }


def selections(raw, scopes, path, *, allow_remove=False):
    values = require_object(raw, path)
    for key, params in values.items():
        at = f"{path}.{key}"
        try:
            component = REGISTRY[key]
        except KeyError as exc:
            raise ConfigError(at, "未知组件") from exc
        if component.scope not in scopes:
            raise ConfigError(at, f"作用域 {component.scope} 在此处不可用")
        if params is None and allow_remove:
            continue
        require_object(params, at, component.parameters.keys())
    return values


def actor_id(value, path):
    if not isinstance(value, str) or not value or value != value.strip() or len(value) > 64:
        raise ConfigError(path, "标识须为 1–64 字符，首尾无空白")
    return value


def selected_profile(key, params, profiles, preferences, path):
    profile = params.get("profile")
    if profile is None:
        return ()
    if not isinstance(profile, str) or profile not in profiles:
        raise ConfigError(path + ".profile", "未知模型路由")
    base = profiles[profile]
    if base.get("backend") != key.removeprefix("model."):
        raise ConfigError(path + ".profile", "路由后端须与所选模型组件一致")
    fields = REGISTRY[key].parameters
    return (
        (f"model_profile.{profile}", {k: v for k, v in base.items() if k in fields}),
        (f"profile_preferences.{profile}", {k: v for k, v in preferences.get(profile, {}).items() if k in fields}),
    )


def materialize(key, layers, path, profiles, preferences, warnings=None):
    component = REGISTRY[key]
    parameters = {k: deepcopy(p.default) for k, p in component.parameters.items() if not p.required}
    origins = dict.fromkeys(parameters, "component_default")
    combined = {k: v for _, values in layers for k, v in values.items()}
    lower_layers = selected_profile(key, combined, profiles, preferences, path) if component.group == "model" else ()
    for source, values in [*lower_layers, *layers]:
        if "sampling" in values and isinstance(values["sampling"], dict):
            sampler = values["sampling"]
            if source.startswith("profile_preferences."):
                values = values | {"sampling": parameters.get("sampling", {}) | sampler}
            else:
                origins = {k: v for k, v in origins.items() if not k.startswith("sampling.")}
            origins.update({f"sampling.{k}": source for k in sampler})
        parameters.update(deepcopy(values))
        origins.update(dict.fromkeys(values, source))
    for name, descriptor in component.parameters.items():
        at = path + "." + name
        if name not in parameters:
            raise ConfigError(at, "缺少必填参数")
        try:
            descriptor.validate(parameters[name])
        except ValueError as exc:
            error = ConfigError(at, str(exc))
            if warnings is None:
                raise error from exc
            warnings.append(error.describe())
    return {"version": component.version, "selected_by": layers[0][0], "parameters": parameters, "sources": origins}


def groups(components, required, path):
    chosen = {}
    for key in components:
        group = REGISTRY[key].group
        if group:
            if group in chosen:
                raise ConfigError(path, f"组件 {chosen[group]} 与 {key} 在 {group} 中互斥")
            chosen[group] = key
    for group in required:
        if group not in chosen:
            raise ConfigError(path, f"缺少 {group} 组件")
    return chosen


def validate_dependencies(components, inherited, path):
    present = {*components, *inherited}
    capabilities = {cap for key in present for cap in REGISTRY[key].provides}
    for key in components:
        entry = REGISTRY[key]
        missing = set(entry.requires) - capabilities
        conflicts = set(entry.conflicts) & present
        if missing:
            raise ConfigError(f"{path}.{key}", f"缺少依赖能力 {', '.join(sorted(missing))}")
        if conflicts:
            raise ConfigError(f"{path}.{key}", f"与 {', '.join(sorted(conflicts))} 互斥")


def validate_model(key, values, context, recall, path):
    backend = key.removeprefix("model.")
    try:
        endpoint = urlsplit(values["endpoint"])
        endpoint.port
    except ValueError as exc:
        raise ConfigError(path + ".endpoint", "API 地址格式无效") from exc
    if (endpoint.scheme not in ("http", "https") or not endpoint.hostname or
            any((endpoint.username, endpoint.password, endpoint.query, endpoint.fragment)) or
            endpoint.scheme != "https" and endpoint.hostname not in ("localhost", "127.0.0.1", "::1")):
        raise ConfigError(path + ".endpoint", "须为本机 HTTP 或 HTTPS API 地址，且不含凭据、查询或片段")
    limit = values["context"] - values["generate"] - context["token_margin"]
    if limit <= 0:
        raise ConfigError(path + ".context", "上下文不足以容纳生成额度与安全余量")
    if recall and recall["tokens"] > limit:
        raise ConfigError(path + ".context", "可用输入预算小于单次 Recall 返回额度")
    if backend in ("dashscope", "openai_compatible") and (
            values["context_limit"] is None or values["context_limit"] < values["context"]):
        raise ConfigError(path + ".context_limit", "兼容 API 须声明不小于请求上下文的容量")
    cfg = values | {"backend": backend}
    sampling_path = path + ".sampling"
    unsupported = values["sampling"].keys() - REGISTRY[key].traits["sampling_parameters"].keys()
    if unsupported:
        raise ConfigError(sampling_path, f"后端不支持 {', '.join(sorted(unsupported))}")
    for name, val in values["sampling"].items():
        try:
            SAMPLING_PARAMETERS[name].validate(val)
        except ValueError as exc:
            raise ConfigError(f"{sampling_path}.{name}", str(exc)) from exc
        if name == "stop" and any(not isinstance(item, str) for item in val):
            raise ConfigError(f"{sampling_path}.stop", "须为文本列表")
    try:
        ADAPTERS[backend].build(cfg, [])
    except (ValueError, KeyError, TypeError) as exc:
        raise ConfigError(path, f"后端请求参数不兼容：{exc}") from exc


def validate_actor(components, choice, path):
    params = {key: entry["parameters"] for key, entry in components.items()}
    context = params[choice["context"]]
    order = context["degradation_order"]
    if len(order) != 2 or any(order.count(x) != 1 for x in ("reasoning", "oldest_turn")):
        raise ConfigError(f"{path}.{choice['context']}.degradation_order", "必须各含 reasoning 与 oldest_turn 一次")
    if "memory.action_index" in params and context["layout"] != "compact":
        raise ConfigError(path + ".memory.action_index", "行动索引需要 compact 上下文布局")
    if "memory.own_action_feedback" in params and context["layout"] != "action_feedback":
        raise ConfigError(path + ".memory.own_action_feedback", "行动反馈回放需要 action_feedback 布局")
    if context["layout"] == "action_feedback":
        if "memory.working" in params or any(params.get(k, {}).get("rounds", 0) for k in ("memory.experience", "memory.reasoning")):
            raise ConfigError(path + ".memory.context", "action_feedback 当前兼容零轮 E/R 及无 W 的组合")
    if "agent.inherit_incomplete" in params and not params[choice["model"]]["thinking"]:
        raise ConfigError(path + ".agent.inherit_incomplete", "需要模型启用 Thinking")
    names = [REGISTRY[key].traits["wire_name"] for key in params if "wire_name" in REGISTRY[key].traits]
    if len(names) != len(set(names)):
        raise ConfigError(path, "所选行动在输出协议中使用重复名称")
    validate_model(choice["model"], params[choice["model"]], context,
                   params.get("action.recall"), f"{path}.{choice['model']}")


def validate_world(shared, agents):
    if "environment.resources" in shared:
        identities = [agent["components"]["agent.identity"]["parameters"] for agent in agents]
        initial = [entry["initial_resource"] for entry in identities]
        if any(r is None for r in initial) or len(initial) != len(set(initial)):
            raise ConfigError("agents", "资源环境要求每个 Agent 声明唯一的初始资源")
        for agent, identity in zip(agents, identities):
            if identity["target_resource"] not in initial:
                raise ConfigError(f"agents.{agent['id']}.agent.identity.target_resource", "目标必须是已有资源")
    elif any(agent["components"]["agent.identity"]["parameters"][key] is not None
             for agent in agents for key in ("initial_resource", "target_resource")):
        raise ConfigError("agents", "资源目标需要资源环境")
    if "model.runtime_llama" in shared:
        runtime = shared["model.runtime_llama"]["parameters"]
        if runtime["total_context"] % runtime["slots"]:
            raise ConfigError("shared.model.runtime_llama.total_context", "总上下文须能被并发槽位整除")
        if not any(agent["components"].get("model.llama_cpp", {}).get("parameters", {}).get("profile") == runtime["profile"]
                   for agent in agents):
            raise ConfigError("shared.model.runtime_llama.profile", "须对应本实验选用的 llama.cpp 路由")
    if "observer.archive_metrics" in shared and any(
            not isinstance(value, str) for value in shared["observer.archive_metrics"]["parameters"]["fields"]):
        raise ConfigError("shared.observer.archive_metrics.fields", "指标字段须为文本列表")
    if "observer.archive_metrics" in shared:
        from ..archive_observation import archive_schema
        try:
            archive_schema(shared["observer.archive_metrics"]["parameters"]["archive_schema"])
        except ValueError as error:
            raise ConfigError("shared.observer.archive_metrics.archive_schema", str(error)) from error


def compile_config(spec, *, profiles=None, preferences=None, legacy_projection=False):
    """Resolve one preset offline. Components are selected only by explicit presence."""
    profiles, preferences = profiles or {}, preferences or {}
    require_object(spec, "preset", TOP_LEVEL)
    if type(spec.get("schema_version")) is not int or spec["schema_version"] != SCHEMA_VERSION:
        raise ConfigError("schema_version", f"仅支持版本 {SCHEMA_VERSION}")
    preset_id = actor_id(spec.get("preset_id"), "preset_id")
    common = selections(spec.get("shared"), SHARED_SCOPES, "shared")
    defaults = selections(spec.get("defaults"), ("agent",), "defaults")
    warnings = []
    projection_warnings = warnings if legacy_projection else None
    shared = {key: materialize(key, [("experiment_shared", params)], f"shared.{key}", profiles,
                               preferences, projection_warnings)
              for key, params in common.items()}
    groups(shared, REQUIRED_GROUPS["shared"], "shared")
    validate_dependencies(shared, {}, "shared")
    actors = spec.get("agents")
    if not isinstance(actors, list) or not actors:
        raise ConfigError("agents", "至少需要一个 Agent")
    results = []
    used = set()
    for index, raw in enumerate(actors):
        at = f"agents.{index}"
        require_object(raw, at, {"id", "components"})
        actor = actor_id(raw.get("id"), at + ".id")
        if actor in used:
            raise ConfigError(at + ".id", "标识重复")
        used.add(actor)
        override = selections(raw.get("components", {}), ("agent",), at + ".components", allow_remove=True)
        layers = {key: [("experiment_default", params)] for key, params in defaults.items()}
        removed = {}
        for key, settings in override.items():
            if settings is None:
                if key not in layers:
                    raise ConfigError(f"{at}.components.{key}", "只能显式移除已继承的组件")
                del layers[key]
                removed[key] = f"agent_override.{actor}"
            else:
                layers.setdefault(key, []).append((f"agent_override.{actor}", settings))
        choice = groups(layers, REQUIRED_GROUPS["agent"], at)
        validate_dependencies(layers, shared, at)
        warning_count = len(warnings)
        components = {key: materialize(key, entries, f"{at}.{key}", profiles, preferences, projection_warnings)
                      for key, entries in layers.items()}
        try:
            if len(warnings) == warning_count:
                validate_actor(components, choice, at)
        except ConfigError as exc:
            if not legacy_projection:
                raise
            warnings.append(exc.describe())
        results.append({"id": actor, "components": components, "removed_components": removed})
    try:
        if not warnings:
            validate_world(shared, results)
    except ConfigError as exc:
        if not legacy_projection:
            raise
        warnings.append(exc.describe())
    return {"schema_version": SCHEMA_VERSION, "catalog_version": CATALOG_VERSION, "preset_id": preset_id,
            "shared": shared, "agents": results, "compatibility_warnings": warnings}
