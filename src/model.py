from dataclasses import dataclass
from pathlib import PureWindowsPath
from .backends import ADAPTERS, send as api


def inspect_ollama(cfg):
    tags = api(cfg, "/api/tags")["models"]
    tag = next((x for x in tags if x["name"] == cfg["model"]), None)
    if tag is None:
        raise ValueError("本机缺少配置的模型")
    show = api(cfg, "/api/show", {"model": cfg["model"]})
    if cfg.get("token_model_blob"):
        model_line = next((l for l in show["modelfile"].splitlines() if l.startswith("FROM ")), "")
        if not model_line.endswith(cfg["token_model_blob"]) or "RENDERER gemma4" not in show["modelfile"]:
            raise ValueError("Token 计数配置与当前模型权重或渲染器不匹配")
    if cfg["thinking"] and "thinking" not in show.get("capabilities", []):
        raise ValueError("模型未声明 Thinking 能力")
    return {"server": api(cfg, "/api/version"), "tag": tag, "capabilities": show.get("capabilities"),
            "template": show.get("template"), "reasoning_transport": cfg.get("memory_layout","labelled historical perception data")}


PROFILE_FIELDS = {"backend","model","endpoint","context","generate","temperature","thinking","sampling",
                  "output_format","api_key_env","weight_id","context_limit","thinking_parameter",
                  "max_output_field","quantization","timeout_seconds","model_seed"}


def route(cfg, actor=None):
    mapping = cfg.get("agent_models",{})
    name = mapping.get(actor,cfg.get("default_model_profile"))
    if name is None:
        return cfg
    profiles = cfg.get("model_profiles",{})
    spec = profiles.get(name) if isinstance(name,str) else None
    if not isinstance(spec,dict) or set(spec)-PROFILE_FIELDS or not {"backend","model","endpoint"}<=set(spec):
        raise ValueError("模型路由不存在或配置无效")
    effective = cfg | spec
    if not isinstance(effective["backend"],str) or effective["backend"] not in ADAPTERS:
        raise ValueError("未知模型适配器")
    if effective["backend"]!="ollama" or effective["model"]!=cfg["model"]:
        effective.pop("token_model_blob",None)
    if (type(effective["context"]) is not int or type(effective["generate"]) is not int or
            effective["generate"]<=0 or effective["context"]<=effective["generate"]+effective["token_margin"]):
        raise ValueError("模型路由的上下文和生成预算无效")
    if type(effective["temperature"]) not in (float,int) or not 0<=effective["temperature"]<=2:
        raise ValueError("模型路由的 temperature 无效")
    if effective.get("output_format") is not None and not isinstance(effective["output_format"],dict):
        raise ValueError("output_format 须为对象或 null")
    if type(effective["thinking"]) is not bool:
        raise ValueError("模型路由的 Thinking 须为布尔值")
    if any(not isinstance(effective[key],str) or not effective[key] for key in ("model","endpoint")):
        raise ValueError("模型标识和 endpoint 须为文本")
    return effective | {"route_id":name}


def adapter(cfg):
    return ADAPTERS[cfg.get("backend","ollama")]


def request(cfg,messages):
    return adapter(cfg).build(cfg,messages)


def llama_context(cfg, props):
    # A llama.cpp server divides its total context between parallel slots.
    try:
        slots = api(cfg,"/slots",base=adapter(cfg).root(cfg))
    except OSError:
        slots = None
    if isinstance(slots,list) and slots and all(
            type(slot.get("n_ctx")) is int and slot["n_ctx"]>0 for slot in slots):
        return min(slot["n_ctx"] for slot in slots)
    if props.get("total_slots")!=1:
        raise ValueError("llama.cpp 未报告各槽位容量，无法验证请求预算")
    capacity = props.get("default_generation_settings",{}).get("n_ctx")
    if type(capacity) is not int or capacity < 1:
        raise ValueError("llama.cpp 未报告实际每槽上下文容量")
    return capacity


def inspect_model(cfg):
    handler = adapter(cfg)
    if handler.id=="ollama":
        return inspect_ollama(cfg) | {"backend":"ollama"}
    if handler.id=="llama_cpp":
        root = handler.root(cfg)
        if api(cfg,"/health",base=root).get("status")!="ok":
            raise ValueError("llama.cpp 服务尚未就绪")
        props = api(cfg,"/props",base=root)
        path = props.get("model_path","")
        weight = PureWindowsPath(path).name
        if cfg.get("weight_id") and weight!=cfg["weight_id"]:
            raise ValueError("llama.cpp 模型文件标识与配置不一致")
        models = api(cfg,"/models")["data"]
        model = next((m for m in models if m["id"]==cfg["model"] or cfg["model"] in m.get("aliases",[])),None)
        if model is None:
            raise ValueError("llama.cpp 服务未提供指定别名")
        capacity = llama_context(cfg,props)
        if capacity<cfg["context"]:
            raise ValueError(f"llama.cpp 实际每槽上下文 {capacity} 小于请求预算 {cfg['context']}")
        return {"backend":handler.id,"server":{"version":props.get("build_info")},
                "tag":{"name":cfg["model"],"digest":None,"weight_id":weight,
                       "quantization":model.get("meta",{}).get("ftype")},
                "loaded_context":capacity,"context_source":"server_reported",
                "server_defaults":{k:props.get("default_generation_settings",{}).get("params",{}).get(k)
                                   for k in ("top_k","top_p","min_p","repeat_penalty")},
                "capabilities":{"template_tokenizer":True,"reasoning_input":props.get("chat_template_caps",{}).get("supports_preserve_reasoning")}}
    capacity = cfg.get("context_limit")
    if type(capacity) is not int or capacity<cfg["context"]:
        raise ValueError("兼容 API 须声明 context_limit，且不小于实验窗口")
    return {"backend":handler.id,"server":{"version":None},
            "tag":{"name":cfg["model"],"digest":None,"weight_id":cfg.get("weight_id"),
                   "quantization":cfg.get("quantization")},
            "loaded_context":None,"context_limit":capacity,"context_source":"configured",
            "capabilities":{"template_tokenizer":False,"thinking_parameter":cfg.get("thinking_parameter")}}


@dataclass(frozen=True)
class Result:
    content: str | None
    reasoning: str | None
    usage: dict
    finish_reason: str | None
    timings: dict
    model: str | None
    backend: str
    fingerprint: str | None
    error: dict | None
    raw: dict

    def observation(self):
        return {k:v for k,v in vars(self).items() if k not in ("raw","content","reasoning")} | {
            "reasoning_returned":self.reasoning is not None}

    def compatibility_response(self):
        if self.backend=="ollama":
            return self.raw
        return {"done":True,"done_reason":self.finish_reason,"model":self.model,
                "message":{"role":"assistant","content":self.content or "","thinking":self.reasoning},
                "prompt_eval_count":self.usage["prompt_tokens"],"eval_count":self.usage["completion_tokens"],
                "thinking_eval_count":self.usage["reasoning_tokens"]}


def normalized(cfg,raw):
    backend = adapter(cfg).id
    if backend=="ollama":
        message = raw.get("message") or {}
        prompt,completion = raw.get("prompt_eval_count"),raw.get("eval_count")
        prompt_time,generation_time = raw.get("prompt_eval_duration"),raw.get("eval_duration")
        return Result(message.get("content"),message.get("thinking"),
                      {"prompt_tokens":prompt,"completion_tokens":completion,"total_tokens":None,
                       "cached_tokens":None,"reasoning_tokens":raw.get("thinking_eval_count")},
                      raw.get("done_reason"),
                      {"prompt_time_ms":prompt_time/1e6 if prompt_time is not None else None,
                       "generation_time_ms":generation_time/1e6 if generation_time is not None else None,
                       "prompt_speed":prompt*1e9/prompt_time if prompt_time and prompt is not None else None,
                       "generation_speed":completion*1e9/generation_time if generation_time and completion is not None else None},
                      raw.get("model"),backend,None,None,raw)
    choices = raw.get("choices")
    if raw.get("error") or not isinstance(choices,list) or not choices:
        raise ValueError("兼容接口未返回完整 choices；检查后端日志")
    choice = choices[0]
    message = choice.get("message") or {}
    usage = raw.get("usage") or {}
    timing = raw.get("timings") or {}
    details = usage.get("prompt_tokens_details") or {}
    output_details = usage.get("completion_tokens_details") or {}
    counts = {k:usage.get(k) for k in ("prompt_tokens","completion_tokens","total_tokens")} | {
        "cached_tokens":details.get("cached_tokens",timing.get("cache_n")),
        "reasoning_tokens":output_details.get("reasoning_tokens")}
    timings = {name:timing.get(key) for name,key in (
        ("prompt_speed","prompt_per_second"),("generation_speed","predicted_per_second"),
        ("prompt_time_ms","prompt_ms"),("generation_time_ms","predicted_ms"))}
    return Result(message.get("content"),message.get("reasoning_content",message.get("reasoning")),counts,
                  choice.get("finish_reason"),timings,raw.get("model"),backend,raw.get("system_fingerprint"),None,raw)


def complete(cfg,payload):
    return normalized(cfg,adapter(cfg).complete(cfg,payload))
