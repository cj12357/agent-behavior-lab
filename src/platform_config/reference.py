"""Render the researcher's reference directly from the registered catalog."""
import json

from .catalog import CATALOG_VERSION, MODULES, REGISTRY, SAMPLING_PARAMETERS
from .compiler import REQUIRED_GROUPS, PRECEDENCE


SCOPE_LABELS = {"experiment": "实验全局", "agent": "Agent 个体", "environment": "环境共享"}
TYPE_LABELS = {"bool": "布尔", "int": "整数", "number": "数值", "str": "文本",
               "text": "非空文本", "object": "对象", "list": "列表"}


def literal(value):
    return "`" + json.dumps(value, ensure_ascii=False, separators=(",", ":")) + "`"


def names(values):
    return "、".join(f"`{v}`" for v in values) or "—"


def constraints(p):
    result = []
    if p.choices:
        result.append("可选 " + "、".join(literal(v) for v in p.choices))
    if p.minimum is not None:
        result.append(f"≥ {p.minimum}")
    if p.maximum is not None:
        result.append(f"≤ {p.maximum}")
    if p.nullable:
        result.append("可为 null")
    return "；".join(result) or "—"


def reference():
    lines = [
        "# V2 模块、组件与参数清单", "",
        f"组件目录版本 {CATALOG_VERSION}，共 {len(list(REGISTRY))} 个组件。供实验设计、配置审查和网页配置器使用。",
        "本页由组件注册表生成。使用 `py -3 -m src.platform_config.reference` 可重新生成。", "",
        "组件 ID 按模块分类。实验全局与环境共享组件写在 `shared`，个体组件默认放在 `defaults`，"
        "逐 Agent 的显式改动放在 `agents[].components`。同组最多选一个；逐 Agent 用 `null` 移除已继承组件。", "",
        "* 实验必选组 " + names(REQUIRED_GROUPS["shared"]),
        "* 个体必选组 " + names(REQUIRED_GROUPS["agent"]),
        "* 覆盖顺序 " + " → ".join(PRECEDENCE), "",
        "依赖列列出能力标识，可由同一 Agent 的已选组件或环境/实验共享组件提供。"
        "版本随有效配置输出。表中的行动入参用于模型提交动作，配置参数用于建立实验。", "",
    ]
    for module, title in MODULES.items():
        items = [entry for entry in REGISTRY if entry.id.startswith(module + ".")]
        lines.extend([f"## {module} · {title}", "",
                      "| 组件 | 版本 | 作用域 | 说明 | 同组互斥 | 依赖能力 | 提供能力 | 指定互斥 |",
                      "|---|---|---|---|---|---|---|---|"])
        for c in items:
            row = [f"`{c.id}`", str(c.version), SCOPE_LABELS[c.scope], c.description, c.group or "—",
                   names(c.requires), names(c.provides), names(c.conflicts)]
            lines.append("| " + " | ".join(row) + " |")
        lines.append("")
        if any(c.parameters for c in items):
            lines.extend(["### 配置参数", "",
                          "| 组件 | 参数 | 类型 | 默认或必填 | 说明 | 条件 |", "|---|---|---|---|---|---|"])
            for c in items:
                for key, p in c.parameters.items():
                    lines.append(f"| `{c.id}` | `{key}` | {TYPE_LABELS[p.kind]} | "
                                 f"{'必填（可由路由提供）' if p.required else literal(p.default)} | "
                                 f"{p.description} | {constraints(p)} |")
            lines.append("")
        if any("wire_name" in c.traits for c in items):
            lines.extend(["### 行动入参", "",
                          "| 组件 | 输出名称 | 分类 | 入参 |", "|---|---|---|---|"])
            for c in items:
                if "wire_name" not in c.traits:
                    continue
                args = "、".join(f"`{key}` {TYPE_LABELS[p.kind]}{'（必填）' if p.required else ''}"
                                for key, p in c.arguments.items()) or "—"
                lines.append(f"| `{c.id}` | `{c.traits['wire_name']}` | {c.traits['kind']} | {args} |")
            lines.append("")
        for c in items:
            traits = c.traits
            if "budget_method" in traits:
                lines.append(f"- `{c.id}` 的计数方式为{traits['budget_method']}。可用采样项 "
                             f"{names(traits['sampling_parameters'])}。")
            for rule in traits.get("validation", ()):
                lines.append(f"- `{c.id}`：{rule}。")
            for variant, args in traits.get("variant_arguments", {}).items():
                lines.append(f"- `{c.id}` 搭配 `{variant}` 时还支持 {names(args)}。"
                             f"允许值与类型 {literal(args)}。")
        lines.append("")
        if module == "model":
            lines.extend(["### 采样对象字段", "", "| 字段 | 类型 | 描述 | 条件 |", "|---|---|---|---|"])
            for name, p in SAMPLING_PARAMETERS.items():
                lines.append(f"| `{name}` | {TYPE_LABELS[p.kind]} | {p.description} | {constraints(p)} |")
            lines.append("")
    lines.extend(["使用方式与新旧转换示例见 [阶段 1 配置编译](V2-配置编译.md)。", ""])
    return "\n".join(lines)


if __name__ == "__main__":
    print(reference(), end="")
