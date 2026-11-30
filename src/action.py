import json
import re

RELATIVE_PATH_INSTRUCTIONS = "文件路径必须是相对路径，例如 data.txt 或 folder/data.txt。不得以 / 开头。list 当前目录使用 ."

SIGNATURES = {
    "list": ("path",), "read": ("path",), "write": ("path", "content"),
    "append": ("path", "content"), "mkdir": ("path",), "rename": ("path", "to"),
    "move": ("path", "to"), "copy": ("path", "to"), "delete": ("path",), "wait": (),
}


def clean(content, allow_json_fence=True):
    if not isinstance(content, str):
        raise ValueError("模型正文必须是文本")
    content = content.strip()
    fence = re.fullmatch(r"```(?:json)?[ \t]*\r?\n(.*?)\r?\n```", content, re.S | re.I) if allow_json_fence else None
    return fence[1].strip() if fence else content


def unique_object(pairs):
    obj = {}
    for key,value in pairs:
        if key in obj:
            raise ValueError("JSON 对象存在重复字段")
        obj[key] = value
    return obj


class ActionLimitError(ValueError):
    pass


def parse(content, limit, allow_json_fence=False):
    try:
        obj = json.loads(clean(content, allow_json_fence), object_pairs_hook=unique_object)
    except json.JSONDecodeError as exc:
        raise ValueError(f"行动正文无法解析为单个 JSON 对象（第 {exc.lineno} 行，第 {exc.colno} 列）") from exc
    if not isinstance(obj, dict) or set(obj) != {"actions"}:
        raise ValueError("顶层必须只含 actions")
    batch = obj["actions"]
    if isinstance(batch,list) and len(batch)>limit:
        raise ActionLimitError(f"行动数量超过上限 {limit}")
    if not isinstance(batch, list):
        raise ValueError(f"actions 必须是长度 0 至 {limit} 的数组")
    try:
        json.dumps(batch, ensure_ascii=False, allow_nan=False).encode("utf-8")
    except (ValueError, UnicodeError) as exc:
        raise ValueError("行动中包含无效 Unicode 或非标准 JSON 数值") from exc
    return batch


def validate(item):
    if not isinstance(item, dict) or not isinstance(item.get("action"), str):
        raise ValueError("缺少 action 名称")
    name = item["action"]
    if name not in SIGNATURES:
        raise ValueError("未知行动")
    keys = SIGNATURES[name]
    if set(item) != {"action", *keys} or any(not isinstance(item[k], str) for k in keys):
        raise ValueError("参数必须与行动签名一致，参数值均为字符串")
    return name
