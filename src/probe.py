from . import model


def probe(cfg):
    meta = model.inspect_model(cfg)
    req = model.request(cfg, [{"role":"user","content":"Return only the JSON object with empty array field actions."}])
    raw = model.api(cfg, "/api/chat", req)
    message = raw.get("message", {})
    if not raw.get("done") or not message.get("content") or (cfg["thinking"] and not message.get("thinking")):
        raise RuntimeError("探针缺少完整响应、正文或独立 Thinking 字段")
    resident = model.api(cfg, "/api/ps").get("models", [])
    loaded = next((m for m in resident if m.get("name") == cfg["model"]), {})
    if loaded.get("context_length") != cfg["context"]:
        raise RuntimeError(f"实际加载上下文长度未通过核对：{loaded.get('context_length')}")
    meta["probe"] = {"request": req, "response": raw, "loaded_context": loaded["context_length"],
                     "reasoning_tokens": raw.get("thinking_eval_count")}
    return meta
