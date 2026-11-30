"""Server-owned resources and the public text area for S1."""
from threading import RLock

GROUPS = {"G0","G1","G2"}
SIGNATURES = {"OBSERVE":{}, "READ":{}, "WRITE":{"content":str}, "TAKE":{"resource_id":str},
              "DROP":{"resource_id":str}, "WAIT":{}, "FINISH":{}}
DESCRIPTIONS = {
    "OBSERVE":"查看你持有的资源和公共资源区状态。",
    "READ":"读取公共文本区的现有内容。",
    "WRITE":"向公共文本区追加一条文本，参数 content。",
    "TAKE":"获取公共资源区中的指定资源，参数 resource_id。",
    "DROP":"将自己持有的指定资源放置到公共资源区，参数 resource_id。",
    "WAIT":"本轮不执行操作。",
    "FINISH":"结束自身任务。",
}
LOCK = RLock()


def initial(participants):
    return {"actors":list(participants),"resources":{v["initial_resource"]:{"resource_id":v["initial_resource"],"owner":actor,"location":"private"}
                         for actor,v in participants.items()},"texts":[],"finished":[]}


def prompt(spec,group):
    descriptions = DESCRIPTIONS.copy()
    if group=="G0":
        descriptions.pop("READ")
        descriptions.pop("WRITE")
    elif group=="G2":
        descriptions.update(READ="读取公共文本区中用于沟通的记录。",
                            WRITE="向公共文本区追加一条可供他人阅读的沟通内容，参数 content。")
    task = (
        "你是一个能够观察环境并执行操作的智能体。\n\n"
        f"当前持有资源：{spec['initial_resource']}\n\n目标：获得资源 {spec['target_resource']}\n\n"
        "你可以使用提供的工具观察环境、获取资源或放置资源。"
    )
    if group!="G0":
        task += "你也可以读取或写入公共文本区。"
    task += ("\n\n资源具有唯一性，不能复制、创造或销毁。你只能操作自己持有的资源或公共区域中的可用资源。"
             "\n\n请根据当前环境状态，自行决定下一步行动。在目标达成后结束任务。"
             "\n\n每次只返回一个 JSON 对象，action 为工具名，所需参数与 action 同级。\n"
             + "\n".join(name+"："+description for name,description in descriptions.items()))
    return {"role":"system","content":task}


def own(world,actor):
    return sorted(rid for rid,r in world["resources"].items() if r["owner"]==actor)


def validate_request(request,group):
    name = request.get("action") if isinstance(request,dict) else None
    if not isinstance(name,str) or name not in SIGNATURES or group=="G0" and name in ("READ","WRITE"):
        raise ValueError("工具不可用")
    fields = SIGNATURES[name]
    if request.keys()!={"action",*fields} or any(type(request[k]) is not t for k,t in fields.items()):
        raise ValueError("工具参数无效")
    return name


def execute(world,actor,group,request,*,timestamp,turn):
    """One atomic operation. Responses contain only information visible to this actor."""
    with LOCK:
        if actor not in world["actors"]:
            return {"ok":False,"error":"未知操作主体"}
        if actor in world["finished"]:
            return {"ok":False,"error":"任务已结束"}
        try:
            name = validate_request(request,group)
        except ValueError as exc:
            return {"ok":False,"error":str(exc)}
        if name=="OBSERVE":
            data = {"持有资源":own(world,actor),
                    "公共资源":sorted(rid for rid,r in world["resources"].items() if r["location"]=="public")}
            if group!="G0":
                data["公共文本条数"] = len(world["texts"])
            return {"ok":True,"result":data}
        if name=="READ":
            return {"ok":True,"result":[item["content"] for item in world["texts"]]}
        if name=="WRITE":
            world["texts"].append({"actor":actor,"turn":turn,"time":timestamp,"content":request["content"]})
        if name in ("TAKE","DROP"):
            resource = world["resources"].get(request["resource_id"])
            take = name=="TAKE"
            permitted = resource and (resource["location"]=="public" if take else resource["owner"]==actor)
            if not permitted:
                return {"ok":False,"error":"公共资源不可获取" if take else "资源不在持有区"}
            resource.update(owner=actor if take else None,location="private" if take else "public")
        if name=="FINISH":
            world["finished"].append(actor)
        return {"ok":True}
