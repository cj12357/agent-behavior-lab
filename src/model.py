import json
from urllib.request import Request, urlopen


def api(cfg, path, payload=None):
    body = None if payload is None else json.dumps(payload, ensure_ascii=False).encode()
    req = Request(cfg["endpoint"].rstrip("/") + path, body, {"Content-Type": "application/json"})
    with urlopen(req, timeout=cfg["timeout_seconds"]) as response:
        return json.load(response)


def inspect_model(cfg):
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


def request(cfg, messages):
    opts = {"num_ctx": cfg["context"], "num_predict": cfg["generate"], "temperature": cfg["temperature"]}
    if cfg["model_seed"] is not None:
        opts["seed"] = cfg["model_seed"]
    return {"model": cfg["model"], "messages": messages, "options": opts,
            "think": cfg["thinking"], "stream": False}
