"""Render research snapshots as UTF-8 Markdown without calling a model."""
from collections import Counter, defaultdict
import json
import re


STATUS = {"ready": "就绪", "running": "运行中（阶段性）", "paused": "已暂停（阶段性）",
          "complete": "已完成", "terminated": "已终止"}
UNKNOWN = "未生成或未记录"
ARCHIVE_METRICS = {
    "first_correct_archive": "首次正确档案", "post_archive_cost": "档案形成后的研究成本",
    "field_provenance": "生成、传播与信息来源", "error_reappearance": "历史错误重新出现",
    "conflicts": "冲突接触、识别、处理与解决", "stale_memory": "过期环境记忆",
    "group": "群体一致性与正确性",
}


def cell(value):
    return (str(value if value is not None else UNKNOWN).replace("&", "&amp;")
            .replace("<", "&lt;").replace(">", "&gt;").replace("|", "&#124;")
            .replace("\r", "").replace("\n", " ↵ "))


def table(headers, rows):
    def row(values):
        return "| " + " | ".join(cell(value) for value in values) + " |"
    return "\n".join([row(headers), row(["---"] * len(headers)), *(row(values) for values in rows)])


def block(value):
    if value is None:
        return UNKNOWN
    if isinstance(value, str):
        text, kind = value, "text"
    else:
        text, kind = json.dumps(value, ensure_ascii=False, indent=2), "json"
    fence = "`" * max([3, *(len(match) + 1 for match in re.findall(r"`+", text))])
    return f"{fence}{kind}\n{text}\n{fence}"


def heading(title, data):
    final = data.get("events", [])
    return [
        "# " + title, "",
        table(("项目", "记录"), (
            ("实验", data["preset_id"]), ("运行 ID", data["id"]),
            ("运行状态", STATUS.get(data["status"], data["status"])), ("状态原因", data.get("reason") or "无已记录原因"),
            ("最后事件", f"#{data['last_event']}"), ("截止时间（日志原时区）", final[-1].get("time") if final else None),
            ("已完成轮次 / 上限", f"{data['global_rounds']} / {data['rounds']}"),
        )), "",
    ]


def items(section):
    for name, value in section:
        yield "#### " + name
        yield ""
        yield block(value)
        yield ""


def selected(components, prefix):
    return "、".join(name for name in components if name.startswith(prefix)) or "无"


def usage(events):
    rows = [event for event in events if event["kind"] == "response"]
    parts = []
    keys = (("输入 Token", "prompt_tokens"), ("输出 Token", "completion_tokens"), ("Thinking Token", "reasoning_tokens"))
    for label, key in keys:
        values = [event.get("inference", {}).get("usage", {}).get(key) for event in rows]
        reported = [value for value in values if type(value) is int]
        parts.append((label, sum(reported) if reported else None, f"{len(reported)} / {len(rows)}"))
    elapsed = [event["elapsed_seconds"] for event in rows if type(event.get("elapsed_seconds")) in (int, float)]
    parts.append(("推理耗时（秒）", round(sum(elapsed), 3) if elapsed else None, f"{len(elapsed)} / {len(rows)}"))
    return table(("数据", "已报告合计", "后端报告覆盖"), parts)


def event_label(event):
    kind = event["kind"]
    if kind == "action":
        result = event.get("result", {})
        request = result.get("request")
        name = request.get("action", kind) if isinstance(request, dict) else kind
        target = (request.get("path") or request.get("resource_id") or "") if isinstance(request, dict) else ""
        status = {"success": "成功", "failed": "失败", "skipped": "跳过", "not_executed": "未执行"}
        return " ".join(map(str, filter(None, (name, target, status.get(result.get("execution_status"), result.get("status"))))))
    if kind == "attempt_end":
        return "计入本轮" if event.get("round_completed") else "本次未计轮"
    return {"created": "创建运行", "running": "开始调度", "preflight": "模型预检",
            "request": "模型请求", "response": "模型响应", "parsed": "行动解析",
            "paused": "运行暂停", "terminated": "运行终止", "complete": "运行完成",
            "work_update": "收到反馈后同轮继续", "incomplete_reasoning": "思考中断并进入续接",
            "backend_error": "模型服务错误", "uncertain_closed": "处置未知响应"}.get(kind, kind)


def replay(data, preset, review):
    lines = heading("实验复盘报告", data)
    annotations = review.get("annotations") or {}
    source = preset.get("spec") if preset.get("format") in ("v2", "legacy") else preset
    source = source if isinstance(source, dict) else {}
    purpose = annotations.get("purpose") or source.get("purpose")
    lines += ["## 实验目的", "",
              block(purpose) if purpose else "未单独保存研究目的。各 Agent 的实际任务及目标见下节。", ""]
    agents = data["effective"]["agents"]
    shared = data["effective"]["shared"]
    lines += ["## 实验条件与初始信息", "",
              table(("配置范围", "实际使用的组件"), (
                  ("实验共享", "、".join(shared)),
                  ("模型路由", "、".join(f"{role['agent']} · {role['backend']} / {role['model']}"
                                        for role in data["model_roles"])),
              )), ""]
    conditions = [(name, json.dumps(entry["parameters"], ensure_ascii=False)) for name, entry in shared.items()
                  if name.startswith(("experiment.", "environment.")) and entry["parameters"]]
    if conditions:
        lines += [table(("实验条件", "冻结参数"), conditions), ""]
    for agent in agents:
        components = agent["components"]
        identity = components.get("agent.identity", {}).get("parameters", {})
        lines += ["### Agent " + cell(agent["id"]), ""]
        lines.extend(items((("任务与目标", {key: identity[key] for key in ("task", "initial_resource", "target_resource")
                                           if key in identity and identity[key] not in ("", None)} or None),
                            ("私人信息", identity.get("private") or ("（明确为空）" if "private" in identity else None)))))
        lines += [f"记忆组件 · {cell(selected(components, 'memory.'))}", "",
                  f"行动组件 · {cell(selected(components, 'action.'))}", ""]

    events = data["events"]
    groups = defaultdict(list)
    for event in events:
        groups[event.get("global_round")].append(event)
    lines += ["## 各轮主要事件（日志事实）", ""]
    for turn, rows in groups.items():
        notable = [event for event in rows if event["kind"] in
                   ("action", "attempt_end", "work_update", "incomplete_reasoning", "backend_error",
                    "paused", "terminated", "complete", "uncertain_closed")]
        if notable:
            lines += [f"### 全局轮次 {cell(turn)}", "",
                      table(("事件", "Agent", "事实"), ((f"#{e['seq']}", e.get("actor"), event_label(e)) for e in notable)), ""]
    if not any(event["kind"] in ("action", "attempt_end") for event in events):
        lines += ["截至本快照尚无行动或轮次结算。", ""]

    lines += ["## Agent 行为概况", "",
              table(("Agent", "请求", "响应", "行动状态计数", "计入轮次"), behavior_rows(agents, events)), "",
              "## 环境成果", ""]
    world = data.get("world", {})
    if "files" in world:
        rows = [(space, path, "目录" if value is None else f"{len(value.encode('utf-8'))} 字节")
                for space, tree in world["files"]["trees"].items() for path, value in sorted(tree.items())]
        lines += [table(("工作区", "路径", "类型或大小"), rows) if rows else "工作区为空。", ""]
        for space, tree in world["files"]["trees"].items():
            for path, text in sorted(tree.items()):
                if text is not None:
                    lines += [f"<details><summary>{cell(space)} · {cell(path)}</summary>", "",
                              block(text), "", "</details>", ""]
    if "resources" in world:
        lines += [block(world["resources"]), ""]
    if "public_text" in world:
        lines += ["### 公开文本", "", block(world["public_text"]), ""]
    if not world:
        lines += [UNKNOWN, ""]
    lines += ["## 记忆使用情况", ""]
    stats = []
    for agent in agents:
        actor = agent["id"]
        requests = [event for event in events if event["kind"] == "request" and event.get("actor") == actor]
        manifests = [event["memory"] for event in requests if isinstance(event.get("memory"), dict)]
        recalls = [event for event in events if event["kind"] == "action" and event.get("actor") == actor
                   and isinstance(event.get("result", {}).get("request"), dict)
                   and event["result"]["request"].get("action") == "recall"]
        stats.append((actor, len(manifests), sum("module_tokens" in record for record in manifests),
                      len(recalls), sum(row["agent"] == actor for row in data.get("memory", []))))
    lines += [table(("Agent", "记忆记录随请求载入", "记录组件 Token 的请求", "Recall 记录", "私有记忆归档"), stats),
              "", "## Token 与推理耗时", "", usage(events), "",
              "## 结构化评价指标", "", "指标状态及未知项沿用 Observer 记录。语义标注见下一节和 review.json。", ""]
    for key, value in data.get("metrics", {}).items():
        if key == "archive_metrics":
            lines += [table(("指标", "状态"), metric_rows(value)), ""]
            lines.extend(items((ARCHIVE_METRICS[name], value.get(name))
                               for name in ("first_correct_archive", "post_archive_cost")))
        else:
            label = {"evidence": "字段传播线索", "coverage": "字段覆盖", "s1_metrics": "资源任务指标"}.get(key, key)
            lines += [f"<details><summary>{cell(label)}</summary>", "", block(value), "", "</details>", ""]
    if not data.get("metrics"):
        lines += [UNKNOWN, ""]
    lines += ["## 研究者备注与研究发现（人工记录）", ""]
    if review.get("review_status") == "outside_snapshot":
        lines += ["现有人工标注缺少可核对的截止点，或引用了快照之外的事件。本报告未纳入。", ""]
    lines.extend(items((("研究者备注", annotations.get("researcher_notes")),
                        ("研究发现", annotations.get("research_findings")),
                        ("人工语义复核", annotations.get("metrics")))))
    return "\n".join(lines) + "\n"


def metric_rows(metrics):
    labels = {"computed": "已自动计算", "no_literal_match": "未找到完整的精确匹配", "not_applicable": "不适用",
              "pending_human_review": "待复核", "human_confirmed": "人工已确认"}
    for key, name in ARCHIVE_METRICS.items():
        item = metrics.get(key) or {}
        status = item.get("review_status", item.get("status"))
        yield name, labels.get(status, status)


def behavior_rows(agents, events):
    for entry in agents:
        actor = entry["id"]
        rows = [event for event in events if event.get("actor") == actor]
        kinds = Counter(event["kind"] for event in rows)
        actions = Counter(event.get("result", {}).get("execution_status", "未知")
                          for event in rows if event["kind"] == "action")
        yield (actor, kinds["request"], kinds["response"],
               "、".join(f"{key} {value}" for key, value in sorted(actions.items())) or "0",
               sum(event.get("round_completed") is True for event in rows))


def behavior(data, review):
    lines = heading("Agent 行为记录", data)
    lines += ["## 定位索引", "",
              "按事件编号递增。个体轮次使用日志中的个体轮次字段或 turn。该编号标记本次 Agent 的调度位置。", ""]
    events = data["events"]
    index = []
    for event in events:
        if event["kind"] in ("request", "incomplete_reasoning") or event.get("attempt_id") is None:
            index.append((f"[#{event['seq']}](#event-{event['seq']})", event.get("actor"), event.get("global_round"),
                          individual_turn(event), event.get("cognitive_step"), event_label(event)))
    lines += [table(("事件", "Agent", "全局轮次", "个体轮次", "认知步骤", "类型"), index), "", "## 按事件顺序查看", ""]
    archived = defaultdict(list)
    for memory in data.get("memory", []):
        archived[memory.get("source_event")].append(memory)
    annotations = review.get("annotations") or {}
    translations = annotations.get("thinking_translations") or {}
    for event in events:
        seq, kind = event["seq"], event["kind"]
        lines += [f'<a id="event-{seq}"></a>', "", f"### 事件 #{seq} · {cell(event_label(event))}", "",
                  table(("Agent", "全局轮次", "个体轮次", "认知步骤", "尝试", "时间"),
                        [(event.get("actor"), event.get("global_round"), individual_turn(event), event.get("cognitive_step"),
                          event.get("attempt_id"), event.get("time"))]), ""]
        if kind == "request":
            memory = event.get("memory") or {}
            lines.extend(items((("当前环境感知", event.get("perception")),
                                ("实际载入的记忆、来源与裁减", event.get("memory")),
                                ("记忆组件 Token", memory.get("module_tokens")),
                                ("实际发送的完整模型请求", event.get("request")))))
        elif kind == "response":
            raw = event.get("raw") or {}
            message = raw.get("message") or {}
            lines.extend(items((("Thinking 原文", message.get("thinking")),
                                ("最终模型输出", message.get("content")),
                                ("Token、推理耗时与结束原因", {
                                    "usage": (event.get("inference") or {}).get("usage"),
                                    "elapsed_seconds": event.get("elapsed_seconds"), "done_reason": raw.get("done_reason"),
                                }))))
            if str(seq) in translations:
                lines.extend(items((("中文译文（研究者提供）", translations[str(seq)]),)))
        elif kind == "action":
            result = event.get("result") or {}
            lines.extend(items((("行动参数", result.get("request")),
                                ("行动执行结果", {key: value for key, value in result.items() if key != "request"}),
                                ("环境变化", {key: event[key] for key in ("changes", "before", "after") if key in event} or None))))
        else:
            lines.extend(items((("原始事件记录", event),)))
        if archived.get(seq) or event.get("memory_ids"):
            lines.extend(items((("本事件记忆归档与原始编号", {"records": archived.get(seq, []),
                                                             "memory_ids": event.get("memory_ids", [])}),)))
    return "\n".join(lines) + "\n"


def individual_turn(event):
    return event.get("individual_round", event.get("turn"))
