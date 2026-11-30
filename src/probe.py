from . import model


def probe(cfg):
    meta = model.inspect_model(cfg)
    req = model.request(cfg, [{"role":"user","content":"Return only the JSON object with empty array field actions."}])
    result = model.complete(cfg,req)
    raw = result.compatibility_response()
    message = raw.get("message", {})
    if not raw.get("done") or not message.get("content") or (cfg["thinking"] and not message.get("thinking")):
        raise RuntimeError("探针缺少完整响应、正文或独立 Thinking 字段")
    if meta["backend"]=="ollama":
        resident = model.api(cfg, "/api/ps").get("models", [])
        loaded = next((m for m in resident if m.get("name") == cfg["model"]), {})
        if loaded.get("context_length") != cfg["context"]:
            raise RuntimeError(f"实际加载上下文长度未通过核对：{loaded.get('context_length')}")
        meta["loaded_context"] = loaded["context_length"]
        meta["context_source"] = "server_reported"
    if meta["backend"]=="llama_cpp":
        from .budget import Counter
        count,_ = Counter(cfg).count(req["messages"])
        if count!=result.usage.get("prompt_tokens"):
            raise RuntimeError(f"llama.cpp 模板计数 {count} 与实际输入不一致")
    if cfg["thinking"] is False and result.reasoning:
        raise RuntimeError("关闭 Thinking 后，后端仍返回独立思考")
    meta["probe"] = {"request":req,"response":raw,"loaded_context":meta.get("loaded_context"),
                     "reasoning_tokens":raw.get("thinking_eval_count"),"inference":result.observation()}
    return meta


def probe_run(cfg):
    by_route = {}
    for actor in cfg["agents"]:
        route = model.route(cfg,actor)
        name = route.get("route_id","default")
        if name not in by_route:
            by_route[name] = probe(route)
    return next(iter(by_route.values())) | {"routes":by_route}


def verify_resume(snapshot):
    cfg,metadata = snapshot["config"],snapshot["metadata"]
    seen = set()
    for actor in snapshot["agents"]:
        route = model.route(cfg,actor)
        name = route.get("route_id","default")
        if name in seen:
            continue
        seen.add(name)
        expected = metadata.get("routes",{}).get(name,metadata).get("tag",{})
        actual = model.inspect_model(route)["tag"]
        for field in ("name","digest","weight_id"):
            if expected.get(field) is not None and actual.get(field)!=expected[field]:
                raise ValueError(f"模型路由 {name} 的 {field} 与运行快照不同")
