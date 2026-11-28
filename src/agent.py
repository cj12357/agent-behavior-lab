def identity(cfg, actor, instructions):
    return {"role": "system", "content": cfg["task"] + "\n\n" + cfg["private"][actor] + "\n\n" + instructions}
