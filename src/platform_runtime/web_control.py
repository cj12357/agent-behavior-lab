"""Local web control ports for V2 presets, jobs and research views."""
from contextlib import closing
from hashlib import sha256
from pathlib import Path
from threading import Event, Lock, Thread
from types import SimpleNamespace
from uuid import uuid4
import json
import re
import sqlite3

from ..platform_config.catalog import REGISTRY
from ..runtime_manager import runtime_lease
from .engine import ExperimentEngine, now
from .run_archive import launch_record, review_snapshot
from .state import report


def atomic_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(f".{path.name}.{uuid4().hex}.tmp")
    try:
        temp.write_text(json.dumps(value, ensure_ascii=False, allow_nan=False, indent=2), encoding="utf-8")
        temp.replace(path)
    finally:
        temp.unlink(missing_ok=True)


def load_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def fingerprint(effective):
    return sha256(json.dumps(effective, ensure_ascii=False, sort_keys=True, allow_nan=False).encode()).hexdigest()


def key_id(key):
    if not isinstance(key, str) or not re.fullmatch(r"[a-f0-9]{32}", key):
        raise ValueError("无效的本地记录编号")
    return key


def verify_preflight(previous, actual):
    expected = previous.get("model_metadata") or {}
    for key, result in actual.items():
        tag = (expected.get(key) or {}).get("tag") or {}
        found = result.get("tag") or {}
        if any(tag.get(field) is not None and tag[field] != found.get(field)
               for field in ("name", "digest", "weight_id")):
            raise ValueError("后端模型身份与运行快照不一致")


class WebControl:
    def __init__(self, root, runtime, examples, compile_preview, *, preflight=None, infer=None, counters=None):
        self.root, self.runtime, self.examples = root, runtime, examples
        self.compile_preview = compile_preview
        self.preflight, self.infer, self.counters = preflight, infer, counters
        self.lock = Lock()
        self.worker = None
        self.job = {}

    def shutdown(self):
        with self.lock:
            if self.worker is not None:
                self.stop.set()

    def active_cuda_request(self):
        with self.lock:
            key = self.job.get("id") if self.job.get("active") and self.job.get("kind") != "probe" else None
        if key is None:
            return None
        try:
            state = self.read_state(key)
        except (ValueError, sqlite3.Error):
            return None
        active = (state.get("active") or {}).get("actor")
        actors = sorted(state["effective"]["agents"], key=lambda a: a["id"] != active)
        for actor in actors:
            model = actor["components"].get("model.llama_cpp", {}).get("parameters", {})
            if model.get("profile") == "cuda-gemma4":
                return {k: model[k] for k in ("context", "generate", "temperature", "thinking")} | {
                    k: model["sampling"].get(k) for k in ("top_k", "top_p")}
        return None

    def presets(self):
        saved = [load_json(file) for file in sorted((self.root / "presets").glob("*.json"))]
        examples = [load_json(file) for file in sorted(self.examples.glob("v2-*.json"))]
        return {"saved": saved, "examples": examples}

    def save_preset(self, body):
        if not isinstance(body, dict) or set(body) - {"id", "revision", "spec"}:
            raise ValueError("预设保存字段无效")
        spec = body.get("spec")
        self.compile_preview({"format": "v2", "spec": spec})
        with self.lock, runtime_lease(self.root / ".presets", exclusive=True):
            key = key_id(body["id"]) if body.get("id") else uuid4().hex
            path = self.root / "presets" / (key + ".json")
            if body.get("id") and not path.is_file():
                raise ValueError("找不到待更新的预设")
            old = load_json(path) if path.exists() else None
            if old and old["revision"] != body.get("revision"):
                raise ValueError("预设已更新，请加载最新修订后再保存")
            entry = {"id": key, "revision": 1 if old is None else old["revision"] + 1,
                     "updated": now(), "spec": spec}
            atomic_json(path, entry)
        return entry

    def database(self, key):
        folder = self.root / key_id(key)
        db = folder / "state.sqlite"
        if not db.is_file() or folder.resolve().parent != self.root.resolve() or db.is_symlink():
            raise ValueError("找不到运行")
        return db

    @staticmethod
    def connection(database):
        return sqlite3.connect(database.resolve().as_uri() + "?mode=ro", uri=True, timeout=8)

    @staticmethod
    def checkpoint(db):
        row = db.execute("SELECT data FROM checkpoints WHERE id=1").fetchone()
        if not row:
            raise ValueError("运行检查点暂不可用")
        return json.loads(row[0])

    def read_state(self, key):
        with closing(self.connection(self.database(key))) as db:
            return self.checkpoint(db)

    def summarize(self, key, state):
        effective = state["effective"]
        model_roles = []
        for actor in effective["agents"]:
            component, details = next((name, entry) for name, entry in actor["components"].items()
                                      if REGISTRY[name].group == "model")
            params = details["parameters"]
            model_roles.append({"agent": actor["id"], "backend": component.removeprefix("model."),
                                "profile": params.get("profile"), "model": params["model"]})
        rounds = next(entry["parameters"]["rounds"] for name, entry in effective["shared"].items()
                      if REGISTRY[name].group == "rounds")
        active = state["active"] or {}
        queue = state.get("queue", [])
        round_number = state.get("round")
        current_round = round_number if queue and state["status"] not in ("complete", "terminated") else None
        return {k: state.get(k) for k in ("status", "reason", "created", "global_rounds", "slot", "count")} | {
            "id": key, "preset_id": effective["preset_id"], "rounds": rounds,
            "schema_version": effective["schema_version"], "catalog_version": effective["catalog_version"],
            "preset_revision": effective.get("preset_revision"), "model_roles": model_roles,
            "current_round": current_round,
            "current_agent": (active.get("actor") or queue[0]) if current_round is not None else None,
            "round_order": state["order"][current_round - 1] if current_round is not None else [],
            "uncertain": active.get("phase") == "sent"}

    def runs(self):
        rows = []
        for file in self.root.glob("*/state.sqlite"):
            try:
                id = key_id(file.parent.name)
                rows.append(self.summarize(id, self.read_state(id)))
            except (ValueError, sqlite3.Error):
                continue
        with self.lock:
            job = dict(self.job)
        return {"runs": sorted(rows, key=lambda row: row["created"], reverse=True), "job": job}

    def attempt_events(self, key, attempt, *, through=None):
        if type(attempt) is not int or attempt < 1:
            raise ValueError("尝试编号须为正整数")
        with closing(self.connection(self.database(key))) as db:
            match = "json_extract(data,'$.attempt_id')=?"
            args = (attempt,)
            if through is not None:
                match += " AND id<=?"
                args += (through,)
            rows = db.execute("SELECT id,data FROM events WHERE " + match + " ORDER BY id", args)
            return [json.loads(raw) | {"seq": seq} for seq, raw in rows]

    def launch_metadata(self, key):
        file = self.database(key).with_name("launch.json")
        return load_json(file) if file.is_file() else {}

    def detail(self, key, *, after=0, limit=150, export=False, if_event=None, archive=False, database=None):
        with closing(self.connection(database if database is not None else self.database(key))) as db:
            db.execute("BEGIN")
            last = db.execute("SELECT coalesce(max(id), 0) FROM events").fetchone()[0]
            if not export and last == if_event:
                return {"unchanged": True, "last_event": last}
            state = self.checkpoint(db)
            shared = state["effective"]["shared"]
            if export and "observer.export" not in shared:
                raise ValueError("此运行未启用研究导出组件")
            n = min(max(limit, 1), 500)
            rows = db.execute("SELECT id,data FROM events WHERE id>? ORDER BY id" + ("" if export else " LIMIT ?"),
                              (0,) if export else (max(after, 0), n)).fetchall()
            events = [json.loads(raw) | {"seq": seq} for seq, raw in rows]
            total_usage = {"responses": 0, "input_tokens": 0, "output_tokens": 0, "reasoning_tokens": None, "seconds": 0.0}
            for raw, in db.execute("SELECT data FROM events WHERE json_extract(data,'$.kind')='response'"):
                event = json.loads(raw)
                usage = event["inference"]["usage"]
                total_usage["responses"] += 1
                total_usage["input_tokens"] += usage.get("prompt_tokens") or 0
                total_usage["output_tokens"] += usage.get("completion_tokens") or 0
                if usage.get("reasoning_tokens") is not None:
                    total_usage["reasoning_tokens"] = (total_usage["reasoning_tokens"] or 0) + usage["reasoning_tokens"]
                total_usage["seconds"] += event.get("elapsed_seconds", 0)
            memories = [dict(zip(("agent", "memory_id", "round", "step", "type", "source_event", "content"),
                                 (*row[:-1], json.loads(row[-1]))))
                        for row in db.execute("SELECT actor,memory_id,turn,step,type,source_event,content FROM memories ORDER BY seq")]
            review_file = self.examples.parent / "observer-reviews" / (key_id(key) + ".json")
            review = load_json(review_file) if review_file.is_file() else None
            archived_review = review_snapshot(review, last) if archive else None
            if archived_review is not None:
                review = archived_review["annotations"]
            if any(name in shared for name in ("observer.archive_metrics", "observer.resource_metrics")):
                all_events = events if export and not after else [
                    json.loads(raw) | {"seq": seq} for seq, raw in db.execute("SELECT id,data FROM events ORDER BY id")
                ]
                actors = {a["id"]: a["components"] for a in state["effective"]["agents"]}
                runtime = SimpleNamespace(shared=shared, actors=actors,
                    research=lambda: SimpleNamespace(events=lambda: all_events))
                summary = report(runtime, state, require_export=False, archive_review=review)
                metrics = {k: summary[k] for k in ("evidence", "coverage", "s1_metrics", "archive_metrics") if k in summary}
            else:
                metrics = {}
            total_usage["seconds"] = round(total_usage["seconds"], 3)
            archive_data = {}
            if archive:
                archive_data = {
                    "checkpoint": state,
                    "launch": self.launch_metadata(key) or None,
                    "recall_pages": [{"agent": actor, "page_id": page, "plan": json.loads(plan)}
                                     for actor, page, plan in db.execute(
                                         "SELECT actor,page_id,plan FROM recall_pages ORDER BY actor,page_id")],
                    "archive_review": archived_review,
                }
        return self.summarize(key, state) | {
            "effective": state["effective"], "world": state["world"], "events": events,
            "last_event": last, "memory": memories, "usage": total_usage, "metrics": metrics,
            "export_enabled": "observer.export" in shared, "model_metadata": state.get("model_metadata"),
        } | archive_data

    def command(self, action, body):
        if not isinstance(body, dict):
            raise ValueError("运行操作请求须为对象")
        if action not in {"start", "probe", "pause", "resume", "terminate", "resolve"}:
            raise ValueError("未知运行操作")
        with self.lock:
            if self.worker is not None:
                if body.get("id") == self.job.get("id") and self.job.get("kind") != "probe" and action in ("pause", "terminate"):
                    if action == "terminate":
                        self.terminate.set()
                    self.stop.set()
                    return {"id": self.job["id"]}
                raise ValueError("已有新版实验或连接测试正在执行")
            if action == "pause":
                raise ValueError("此运行当前未在网页后台执行")
            if action in ("start", "probe"):
                effective = self.compile_preview({"format": "v2", "spec": body.get("spec")})
                if action == "start" and body.get("expected_fingerprint") != fingerprint(effective):
                    raise ValueError("有效配置尚未确认或已改变，请重新编译后再启动")
                if body.get("preset_ref"):
                    ref = body["preset_ref"]
                    filename = self.root / "presets" / (key_id(ref.get("id")) + ".json")
                    saved = load_json(filename)
                    if saved["revision"] != ref.get("revision") or saved["spec"] != body["spec"]:
                        raise ValueError("运行引用的预设修订与草稿不一致")
                    effective["preset_revision"] = {"id": saved["id"], "revision": saved["revision"]}
                key = uuid4().hex
                database = self.root / key / "state.sqlite"
                if action == "start":
                    atomic_json(database.with_name("launch.json"), launch_record(
                        body["spec"], entrypoint="web", revision=effective.get("preset_revision")))
            else:
                key = key_id(body.get("id"))
                database = self.database(key)
                state = self.read_state(key)
                effective = state["effective"]
                if state["status"] in ("complete", "terminated"):
                    raise ValueError("运行已结算")
            self.stop, self.terminate = Event(), Event()
            self.job = {"kind": action, "id": key, "active": True, "message": "准备中"}
            self.worker = Thread(target=self._work, args=(action, key, database, effective), daemon=False)
            try:
                self.worker.start()
            except BaseException:
                self.worker = None
                self.job = {}
                raise
        return {"id": key}

    def _work(self, action, key, database, effective):
        state = None
        try:
            from .runner import preflight
            with runtime_lease(self.runtime, exclusive=False):
                from tempfile import TemporaryDirectory
                if action == "probe":
                    with TemporaryDirectory() as tmp:
                        engine = ExperimentEngine(effective, database=Path(tmp) / "probe.sqlite", run_id=key)
                        self.job["result"] = (self.preflight or preflight)(engine)
                else:
                    database.parent.mkdir(parents=True, exist_ok=True)
                    engine = ExperimentEngine(effective, database=database, run_id=key,
                                              infer=self.infer, counters=self.counters)
                    with runtime_lease(engine.lock, exclusive=True):
                        engine.load()
                        previous = engine.state
                        if action == "terminate":
                            self.terminate.set()
                        elif previous.get("status") in ("ready", "paused", "running") and (
                            (previous["active"] or {}).get("phase") != "sent" or action == "resolve"):
                            try:
                                actual = (self.preflight or preflight)(engine)
                                verify_preflight(previous, actual)
                            except Exception as error:
                                engine.halt("paused", str(error), error_type="preflight")
                                raise
                            if "model_metadata" not in previous:
                                previous["model_metadata"] = actual
                                engine.save("preflight", model_metadata=actual)
                        engine._run(self.stop, action == "resolve", self.terminate)
                        state = engine.state
            message = state["status"] if state else "连接检查完成"
        except Exception as error:
            message = str(error)
        finally:
            with self.lock:
                self.job.update(active=False, message=message)
                self.worker = None
