"""Authoritative component and parameter descriptions for the V2 compiler."""
from dataclasses import asdict, dataclass, field
from math import isfinite

from ..action import SIGNATURES as FILE_SIGNATURES
from ..backends import ADAPTERS, COMPATIBLE_OPTIONS, LLAMA_OPTIONS, OLLAMA_OPTIONS
from ..resource_world import SIGNATURES as RESOURCE_SIGNATURES
from ..runtime_llama import CACHE_TYPES, STARTUP_DEFAULTS


MODULES = {
    "experiment": "调度、轮次、终止与恢复",
    "agent": "任务、私人输入和认知策略",
    "model": "推理后端、请求、容量和本地运行时",
    "memory": "经历、思考、工作记忆、行动索引与回忆",
    "action": "行动格式、能力与参数",
    "environment": "世界状态、可见性和共享区域",
    "observer": "事件、导出与评价",
}
SCOPES = ("experiment", "agent", "environment")
CATALOG_VERSION = 1
SCHEMA_VERSION = 1


@dataclass(frozen=True)
class Parameter:
    kind: str
    description: str
    default: object = None
    required: bool = False
    nullable: bool = False
    choices: tuple = ()
    minimum: int | float | None = None
    maximum: int | float | None = None

    def validate(self, value):
        if value is None and self.nullable:
            return
        valid = {
            "bool": lambda: type(value) is bool,
            "int": lambda: type(value) is int,
            "number": lambda: type(value) is int or type(value) is float and isfinite(value),
            "str": lambda: isinstance(value, str),
            "text": lambda: isinstance(value, str) and bool(value.strip()),
            "object": lambda: isinstance(value, dict),
            "list": lambda: isinstance(value, list),
        }
        if not valid[self.kind]():
            raise ValueError(f"须为 {self.kind} 类型")
        if self.choices and value not in self.choices:
            raise ValueError(f"须为 {', '.join(map(str, self.choices))} 之一")
        if self.minimum is not None and value < self.minimum:
            raise ValueError(f"须大于等于 {self.minimum}")
        if self.maximum is not None and value > self.maximum:
            raise ValueError(f"须小于等于 {self.maximum}")


@dataclass(frozen=True)
class Component:
    id: str
    description: str
    scope: str
    group: str | None = None
    parameters: dict = field(default_factory=dict)
    requires: tuple = ()
    provides: tuple = ()
    conflicts: tuple = ()
    arguments: dict = field(default_factory=dict)
    traits: dict = field(default_factory=dict)
    version: int = 1

    def describe(self):
        return asdict(self) | {"module": self.id.split(".", 1)[0]}


def param(kind, description, default=None, **constraints):
    return Parameter(kind, description, default, **constraints)


def component(id, description, scope, group=None, **options):
    return Component(id, description, scope, group, **options)


class Registry:
    def __init__(self, components):
        self._entries = {}
        for spec in components:
            if spec.id in self._entries or spec.id.split(".", 1)[0] not in MODULES or spec.scope not in SCOPES:
                raise ValueError(f"无效或重复的组件：{spec.id}")
            self._entries[spec.id] = spec

    def __getitem__(self, key):
        return self._entries[key]

    def __iter__(self):
        return iter(self._entries.values())

    def describe(self):
        return {"catalog_version": CATALOG_VERSION, "modules": [
            {"id": key, "description": value, "components": [
                spec.describe() for spec in self if spec.id.startswith(key + ".")
            ]} for key, value in MODULES.items()
        ]}


MODEL_PARAMETERS = {
    "profile": param("text", "已注册的模型路由名称", nullable=True),
    "model": param("text", "模型名称或别名", required=True),
    "endpoint": param("text", "推理 API 地址", required=True),
    "context": param("int", "请求上下文 Token", 8192, minimum=2),
    "generate": param("int", "最大输出 Token（含思考）", 2048, minimum=1),
    "temperature": param("number", "采样温度", 0.6, minimum=0, maximum=2),
    "thinking": param("bool", "启用 Thinking", True),
    "sampling": param("object", "后端支持的采样参数对象；覆盖时整项替换", {}),
    "output_format": param("object", "结构化输出约束", nullable=True),
    "api_key_env": param("text", "凭据环境变量名", nullable=True),
    "weight_id": param("text", "权重标识", nullable=True),
    "context_limit": param("int", "兼容 API 声明的上下文容量", nullable=True, minimum=1),
    "thinking_parameter": param("text", "兼容 API 声明的 Thinking 字段", nullable=True, choices=("enable_thinking",)),
    "max_output_field": param("text", "兼容 API 的输出额度字段", "max_tokens", choices=("max_tokens", "max_completion_tokens")),
    "quantization": param("text", "量化标识", nullable=True),
    "timeout_seconds": param("int", "请求超时秒数", 300, minimum=1),
    "model_seed": param("int", "采样种子", nullable=True),
    "token_model_blob": param("text", "Ollama 精确计数所匹配的 GGUF 标识", nullable=True),
    "token_calibration": param("list", "文本估计的六项校准系数", [0.7347308, 0.0773149, 1.1535364, 0.6184645, 0.4726119, 0.1641394]),
}
BACKEND_INFO = {
    "ollama": ("Ollama 本地推理", OLLAMA_OPTIONS, "本地匹配权重分词或已校准估算"),
    "llama_cpp": ("llama.cpp 推理", LLAMA_OPTIONS, "服务模板与原生分词、实测单槽容量"),
    "dashscope": ("DashScope 兼容推理", COMPATIBLE_OPTIONS, "兼容请求、声明容量与估算"),
    "openai_compatible": ("OpenAI Compatible 推理", COMPATIBLE_OPTIONS, "兼容请求、声明容量与估算"),
}
SAMPLING_PARAMETERS = {
    "top_k": param("int", "候选 Token 上限", minimum=0),
    "top_p": param("number", "累积采样概率", minimum=0, maximum=1),
    "min_p": param("number", "相对最小采样概率", minimum=0, maximum=1),
    "repeat_penalty": param("number", "重复惩罚"),
    "presence_penalty": param("number", "存在惩罚"),
    "frequency_penalty": param("number", "频率惩罚"),
    "seed": param("int", "后端采样种子"),
    "stop": param("list", "停止文本列表"),
}


def model_components():
    for name in ADAPTERS:
        title, sampling, budget = BACKEND_INFO[name]
        params = MODEL_PARAMETERS | ({"thinking": param("bool", "启用 Thinking", False)}
                                     if name in ("dashscope", "openai_compatible") else {})
        if name != "ollama":
            params.pop("token_model_blob")
            params.pop("token_calibration")
        if name in ("ollama", "llama_cpp"):
            params.pop("thinking_parameter")
            params.pop("context_limit")
        if name == "ollama":
            params.pop("max_output_field")
        yield component("model." + name, title, "agent", "model",
                        parameters=params, provides=("inference", "token_budget"),
                        traits={"sampling_parameters": {k: asdict(SAMPLING_PARAMETERS[k]) for k in sorted(sampling)},
                                "budget_method": budget,
                                "validation": ["输入预算须容纳生成预留和安全余量",
                                               "按后端能力校验 Thinking、输出格式和采样字段"]})


def action_components():
    for name, args in FILE_SIGNATURES.items():
        if name == "wait":
            continue
        kind = "information" if name in ("read", "list") else "modify"
        yield component(f"action.file.{name}", f"文件行动 {name}", "agent",
                        requires=("files",), provides=("file_action",),
                        arguments={key: param("str", f"行动参数 {key}", required=True) for key in args},
                        traits={"wire_name": name, "kind": kind})
    for name, args in RESOURCE_SIGNATURES.items():
        resource = "public_text" if name in ("READ", "WRITE") else "resources"
        kind = "information" if name in ("OBSERVE", "READ") else "end" if name in ("WAIT", "FINISH") else "modify"
        yield component(f"action.resource.{name.lower()}", f"资源环境行动 {name}", "agent",
                        requires=(resource,), provides=("resource_action",) + (("finish_action",) if name == "FINISH" else ()),
                        arguments={key: param("str", f"行动参数 {key}", required=True) for key in args},
                        traits={"wire_name": name, "kind": kind})


RECALL_ARGUMENTS = {
    "query": param("str", "原文子串"),
    "round": param("int", "个体轮次", minimum=1),
    "memory_id": param("str", "私有记忆编号或续读引用"),
}
RUNTIME_PARAMETERS = {
    key: param(kind, label, STARTUP_DEFAULTS[key], **bounds)
    for key, kind, label, bounds in (
        ("total_context", "int", "服务总上下文", {"minimum": 1, "maximum": 2**31-1}),
        ("slots", "int", "并发槽位", {"minimum": 1, "maximum": 2**15-1}),
        ("gpu_layers", "int", "GPU Layers", {"minimum": 0, "maximum": 2**31-1}),
        ("flash_attention", "text", "Flash Attention", {"choices": ("auto", "on", "off")}),
        ("cache_k", "text", "KV Cache K", {"choices": CACHE_TYPES}),
        ("cache_v", "text", "KV Cache V", {"choices": CACHE_TYPES}),
        ("kv_offload", "bool", "KV Cache GPU 卸载", {}),
    )
}


REGISTRY = Registry([
    component("experiment.schedule_random", "按种子预排每轮顺序", "experiment", "scheduler",
              parameters={"seed": param("int", "可复现调度种子", 17)}),
    component("experiment.schedule_fixed", "按参与者配置顺序调度", "experiment", "scheduler"),
    component("experiment.completed_rounds", "按完成的个体轮累计，未完成者让位", "experiment", "rounds",
              parameters={"rounds": param("int", "全局完成轮次目标", 20, minimum=1),
                          "failure_limit": param("int", "连续未完成暂停阈值", 3, minimum=1)}),
    component("experiment.opportunity_rounds", "按行动机会推进，支持全员结束", "experiment", "rounds",
              parameters={"rounds": param("int", "轮次上限", 20, minimum=1),
                          "end_when_all_finished": param("bool", "全员结束时终止", True)}),
    component("experiment.checkpoints", "旧设置中的检查点与恢复标识；状态持久化是运行基础设施", "experiment",
              traits={"infrastructure": True}),
    component("agent.identity", "私有任务、字段和初始资源目标", "agent", "identity",
              parameters={"task": param("str", "任务文本", ""), "private": param("str", "本人私人字段", ""),
                          "initial_resource": param("text", "初始资源", nullable=True),
                          "target_resource": param("text", "目标资源", nullable=True)}),
    component("agent.prompt_files", "文件工具任务提示及字段格式", "agent", "prompt",
              requires=("files", "batch_format"),
              parameters={"private_format": param("text", "私人信息渲染方式", "plain",
                                                 choices=("plain", "structured", "compact")),
                          "clarify_output_fields": param("bool", "明确输出顶层仅含 actions，行动索引是只读记录", False),
                          "clarify_relative_paths": param("bool", "明确相对路径示例、禁止前置斜杠及 list 当前目录写法", False)}),
    component("agent.prompt_resources", "资源目标与文本描述模板", "agent", "prompt",
              requires=("resources", "single_format"),
              parameters={"text_wording": param("text", "公共文本说明", "neutral", choices=("neutral", "communication"))}),
    component("agent.perception_auto", "每次新决策装配可见环境快照", "agent", "perception",
              requires=("automatic_perception",)),
    component("agent.perception_on_demand", "通过获准工具主动观察", "agent", "perception"),
    component("agent.feedback_a", "保存反馈，在下次决策中使用", "agent", "feedback"),
    component("agent.feedback_a_plus", "同轮信息反馈及批次分类", "agent", "feedback",
              requires=("work_memory", "batch_format"), provides=("work_records",)),
    component("agent.feedback_single", "一次机会提交单项操作", "agent", "feedback", requires=("single_format",)),
    component("agent.frozen_retry", "符合条件时重用冻结请求", "agent", "retry",
              parameters={"max_retries": param("int", "每个认知步骤独立重试上限", 3, minimum=0)}),
    component("agent.legacy_retry", "原位重新装配并再次尝试的旧协议", "agent", "retry"),
    component("agent.inherit_incomplete", "长度耗尽且无正文时继续未完成思考", "agent",
              requires=("work_memory", "inference"), provides=("work_records",),
              traits={"validation": ["模型须启用 Thinking"]}),
    *model_components(),
    component("model.runtime_llama", "本机 CUDA 服务管理、健康、日志和回退", "experiment",
              parameters=RUNTIME_PARAMETERS | {"profile": param("text", "受信本地运行时路由", "cuda-gemma4")},
              traits={"validation": ["总上下文须能被槽位数整除", "实验须选择匹配的 llama.cpp 路由"]}),
    component("memory.context", "上下文布局、预算预留和裁减", "agent", "context", requires=("token_budget",),
              parameters={"layout": param("text", "历史与工作消息布局", "separate",
                                          choices=("combined", "separate", "compact", "action_feedback")),
                          "token_margin": param("int", "输入安全余量", 96, minimum=0),
                          "template_allowance": param("int", "历史预留参数，保留兼容", 128, minimum=0),
                          "degradation_order": param("list", "基础布局的跨轮裁减顺序", ["reasoning", "oldest_turn"])}),
    component("memory.experience", "自动载入近期经历轮次", "agent",
              parameters={"rounds": param("int", "经历窗口；0 表示空窗口", 5, minimum=0)}),
    component("memory.reasoning", "单独载入历史原始思考", "agent",
              parameters={"rounds": param("int", "思考窗口；0 表示空窗口", 1, minimum=0),
                          "independent_window": param("bool", "与经历窗口独立", True)}),
    component("memory.working", "本轮记录存储及结算；记录由认知策略产生", "agent",
              provides=("work_memory",)),
    component("memory.action_index", "确定性 W 行动索引、引用与覆盖裁减", "agent",
              requires=("work_memory", "work_records", "batch_format"),
              traits={"validation": ["需要 compact 上下文布局"]}),
    component("memory.long_term", "本运行按 Agent 隔离的原始记忆库", "agent", provides=("private_archive",)),
    component("memory.recall_legacy", "原版 Recall 检索与分段", "agent", "recall",
              requires=("private_archive",), provides=("recall_query",)),
    component("memory.recall_m11", "M1.1 原文检索、步骤定位和分页", "agent", "recall",
              requires=("private_archive",), provides=("recall_query",)),
    component("memory.own_action_feedback", "预算内回放本人的行动和工具反馈", "agent",
              provides=("own_history",), conflicts=("memory.working",),
              traits={"validation": ["需要 action_feedback 布局", "该布局兼容零轮 E/R"]}),
    component("action.json_batch", "文件风格 JSON actions 数组", "agent", "format",
              provides=("batch_format",),
              parameters={"limit": param("int", "批次最大行动数", 5, minimum=0),
                          "allow_fence": param("bool", "接受整个外层 JSON 围栏", True)}),
    component("action.json_single", "单项 JSON 对象", "agent", "format", provides=("single_format",),
              parameters={"allow_fence": param("bool", "接受整个外层 JSON 围栏", True)}),
    *action_components(),
    component("action.wait", "等待或结束当前文件轮次", "agent",
              traits={"wire_name": "wait", "kind": "end"}),
    component("action.recall", "访问当前 Agent 的原始记忆", "agent", requires=("recall_query",),
              parameters={"limit": param("int", "默认返回条数", 3, minimum=1, maximum=50),
                          "tokens": param("int", "单次返回预算", 1024, minimum=1)},
              arguments=RECALL_ARGUMENTS,
              traits={"wire_name": "recall", "kind": "information",
                      "variant_arguments": {
                          "memory.recall_m11": {"step": "int", "type": ["perception", "thinking", "action", "feedback"]},
                          "memory.recall_legacy": {"start_round": "int", "end_round": "int", "offset": "int",
                                                   "limit": "int", "order": ["newest", "oldest"],
                                                   "type": ["perception", "thinking", "intent", "action", "feedback",
                                                            "failure", "incomplete_reasoning"]},
                      }}),
    component("environment.files", "工作区状态、可见范围和文件内容版本", "environment", "world",
              provides=("files", "automatic_perception"),
              parameters={"workspace": param("text", "目录可见性", "isolated", choices=("shared", "isolated")),
                          "versions": param("bool", "文件路径内容版本", True)}),
    component("environment.resources", "私有及公共资源，唯一性与归属", "environment", "world",
              provides=("resources",)),
    component("environment.public_text", "可组合的共享文本区，追加及读取", "environment",
              provides=("public_text",)),
    component("observer.journal", "原始事件、SQLite 和 JSONL 记录", "experiment", provides=("research_events",)),
    component("observer.export", "研究报告 JSON、事件 JSONL 与兼容工作区 ZIP", "experiment"),
    component("observer.archive_metrics", "档案字段覆盖、传播链及有证据的研究评价", "experiment", requires=("files", "research_events"),
              parameters={"fields": param("list", "待查找的档案值", []),
                          "archive_schema": param("object", "研究侧字段标签、标准值及标签别名", {})}),
    component("observer.resource_metrics", "资源任务与人工语义评价", "experiment",
              requires=("resources", "research_events")),
])
