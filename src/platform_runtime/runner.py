"""Explicit headless entry point for new runs; legacy page and databases keep their protocol."""
import argparse
from contextlib import closing
from hashlib import sha256
import json
from pathlib import Path
import sqlite3
from threading import Event
from uuid import uuid4

import lab
from ..probe import probe
from ..runtime_manager import runtime_lease
from .engine import ExperimentEngine
from .run_archive import launch_record
from .web_control import atomic_json


def persisted(database):
    with closing(sqlite3.connect(database.resolve().as_uri() + "?mode=ro", uri=True)) as db:
        row = db.execute("SELECT run_id FROM run_meta WHERE id=1").fetchone()
        state = db.execute("SELECT data FROM checkpoints WHERE id=1").fetchone()
    if not row or not state:
        raise ValueError("找不到运行检查点")
    return row[0], json.loads(state[0])


def preflight(engine):
    routes = {}
    if "model.runtime_llama" in engine.runtime.shared:
        required = engine.runtime.shared["model.runtime_llama"]["parameters"]
        manager = lab.runtime_manager()
        if required["profile"] != manager.profile_name:
            raise ValueError("本机 Runtime Manager 无法核验所选路由")
        actual = manager.status(inspect=True)["actual"]
        if not actual["healthy"]:
            raise ValueError("已选择的 llama.cpp 运行服务尚未就绪")
        values = actual.get("launch_args", {}) | {key: actual.get(key) for key in ("slots", "total_context")}
        differences = sorted(key for key, value in required.items() if key != "profile" and values.get(key) != value)
        if differences:
            raise ValueError("llama.cpp 服务配置待核对：" + "、".join(differences))
    for actor in engine.names:
        settings = engine.runtime.actor(actor, discover=False).budget.settings
        key = sha256(json.dumps(settings, sort_keys=True).encode()).hexdigest()
        if key not in routes:
            result = probe(settings)
            routes[key] = {k: result.get(k) for k in ("backend", "tag", "server", "loaded_context", "context_limit")}
    return routes


def main():
    parser = argparse.ArgumentParser(description="运行 V2 统一实验引擎")
    commands = parser.add_subparsers(dest="command", required=True)
    start = commands.add_parser("start")
    start.add_argument("preset", type=Path)
    resume = commands.add_parser("resume")
    resume.add_argument("database", type=Path)
    resume.add_argument("--abandon-uncertain", action="store_true")
    for verb in ("terminate", "report"):
        commands.add_parser(verb).add_argument("database", type=Path)
    args = parser.parse_args()
    if args.command == "report":
        run_id, state = persisted(args.database)
        engine = ExperimentEngine(state["effective"], database=args.database, run_id=run_id)
        print(json.dumps(engine.report(), ensure_ascii=False, indent=2))
        return
    with runtime_lease(lab.RUNTIME_DIR, exclusive=False):
        if args.command == "start":
            draft = json.loads(args.preset.read_text(encoding="utf-8"))
            effective = lab.configuration_preview(draft if "format" in draft else {"format": "v2", "spec": draft})
            run_id = uuid4().hex
            database = lab.ROOT / "runs" / "v2" / run_id / "state.sqlite"
            database.parent.mkdir(parents=True)
            atomic_json(database.with_name("launch.json"), launch_record(draft, entrypoint="cli"))
            previous = None
            print(f"运行数据库 {database}", flush=True)
        else:
            database = args.database
            run_id, previous = persisted(database)
            effective = previous["effective"]
        engine = ExperimentEngine(effective, database=database, run_id=run_id)
        stop, terminate = Event(), Event()
        if args.command == "terminate":
            terminate.set()
        elif previous is None or previous["status"] not in ("terminated", "complete") and (
                not previous["active"] or previous["active"]["phase"] != "sent" or args.abandon_uncertain):
            actual = preflight(engine)
            if previous is not None:
                expected = previous.get("model_metadata", {})
                for key, result in actual.items():
                    if key in expected:
                        tag = expected[key].get("tag") or {}
                        found = result.get("tag") or {}
                        for field in ("name", "digest", "weight_id"):
                            if tag.get(field) is not None and tag[field] != found.get(field):
                                raise ValueError("后端模型身份与运行快照不一致")
            engine.model_metadata = actual if previous is None else None
        try:
            state = engine.run(stop, terminate=terminate, abandon=getattr(args, "abandon_uncertain", False))
        except KeyboardInterrupt:
            stop.set()
            state = engine.run(stop)
        print(json.dumps({k: state.get(k) for k in ("status", "reason", "global_rounds", "count")}, ensure_ascii=False))


if __name__ == "__main__":
    main()
