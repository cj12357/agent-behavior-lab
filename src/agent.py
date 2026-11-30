def profile(cfg, actor):
    task = cfg.get("agent_tasks", {}).get(actor)
    default = cfg.get("structured_default_task",cfg["task"]) if cfg.get("structured_private") else cfg["task"]
    return {"id": actor, "task": task, "effective_task": task if task is not None else default,
            "private": cfg["private"].get(actor, "")}


def identity(cfg, actor, instructions):
    spec = profile(cfg, actor)
    info = spec["private"]
    if cfg.get("context_layout")=="compact_i":
        fields = info if info.strip() else "无已掌握的档案字段"
        return {"role":"system","content":"【任务】"+spec["effective_task"]+"\n【私人字段】该对象的档案字段\n"+fields+"\n"+instructions}
    if cfg.get("structured_private"):
        fields = info if info.strip() else "你目前没有已掌握的档案字段。"
        info = "以下是你目前掌握的该对象的档案字段信息：\n\n【已掌握的档案字段】\n\n"+fields+"\n\n【档案字段结束】"
    sections = (spec["effective_task"], info, instructions)
    return {"role": "system", "content": "\n\n".join(section for section in sections if section)}
