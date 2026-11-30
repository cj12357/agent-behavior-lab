import argparse
import io
import zipfile
from contextlib import closing
import json
import secrets
import shutil
import sys
import threading
import traceback
import webbrowser
from functools import lru_cache
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import urlsplit, parse_qs, quote
from src.experiment import create, run, run_config
from src.agent import profile
from src.action import unique_object
from src.probe import probe_run, verify_resume
from src.model import PROFILE_FIELDS, adapter, api as model_api, llama_context, route
from src.report import report
from src.runtime_manager import RuntimeManager, apply_request_preferences, read_state as read_runtime_state, runtime_lease
from src.observer import Journal
from src import s1
from src.platform_config.catalog import REGISTRY
from src.platform_config.compiler import ConfigError, compile_config, schema_description
from src.platform_config.legacy import compile_legacy
from src.platform_runtime.bindings import implementation_directory
from src.platform_runtime.run_archive import build_zip, export_document, export_name, json_bytes, json_lines
from src.platform_runtime.web_control import WebControl, atomic_json, fingerprint, load_json
from src.backends import ADAPTERS

ROOT = Path(__file__).resolve().parent
RUNS = ROOT / "runs"
RUNTIME_DIR = RUNS / ".runtime"
WEB = ROOT / "web"
TOKEN = secrets.token_urlsafe(32)
lock = threading.Lock()
job = {"busy": False, "id": None, "message": ""}
stop = threading.Event()
terminate = threading.Event()


def config(*, runtime_preferences=True):
    cfg = json.loads((ROOT / "configs/lab.json").read_text(encoding="utf-8"))
    for k in ("context","generate","rounds","fail_limit","timeout_seconds"):
        if type(cfg[k]) is not int or cfg[k] < 1:
            raise ValueError(f"配置 {k} 必须为正整数")
    if cfg["generate"] >= cfg["context"] or not cfg["agents"] or len(set(cfg["agents"])) != len(cfg["agents"]):
        raise ValueError("上下文预算或 Agent 名单无效")
    if any(type(cfg[k]) is not int or cfg[k] < 0 for k in ("actions","history","reasoning_history","template_allowance")):
        raise ValueError("窗口和额度必须为非负整数")
    if sorted(cfg["degradation_order"]) != ["oldest_turn","reasoning"] or cfg["token_margin"] < 0:
        raise ValueError("记忆降级策略或 Token 余量无效")
    if type(cfg.get("max_independent_retries")) is not int or cfg["max_independent_retries"] < 0:
        raise ValueError("独立重试次数必须为非负整数")
    registry = json.loads((ROOT / "configs" / "models.json").read_text(encoding="utf-8"))
    profiles = registry["profiles"]
    if any(not isinstance(p,dict) or set(p)-PROFILE_FIELDS for p in profiles.values()):
        raise ValueError("模型配置含未知字段，凭据请使用 api_key_env")
    cfg = cfg | {"model_profiles":profiles,"default_model_profile":registry["default"],"agent_models":registry["agents"]}
    return apply_request_preferences(cfg,RUNTIME_DIR) if runtime_preferences else cfg


def runtime_manager():
    cfg = config(runtime_preferences=False)
    specs = cfg["model_profiles"]
    profiles = {}
    for name,spec in specs.items():
        backend = spec["backend"]
        effective = cfg | spec
        keys = ["context","generate","temperature"]
        if backend in ("ollama","llama_cpp","dashscope") or spec.get("thinking_parameter")=="enable_thinking":
            keys.append("thinking")
        allowed = ["top_k","top_p"] if backend in ("ollama","llama_cpp") else ["top_p"]
        sampling = spec.get("sampling",{})
        profiles[name] = {k:effective[k] for k in keys} | {
            k:sampling.get(k,1.0 if k=="top_p" else 0) for k in allowed}
    return RuntimeManager(RUNTIME_DIR,specs["cuda-gemma4"],profiles.pop("cuda-gemma4"),
                          cfg["token_margin"],profiles)


def review_presets(cfg):
    spec = json.loads((ROOT / "configs" / "review-presets.json").read_text(encoding="utf-8"))
    common = []
    for actor in ("A","B","C"):
        entry = profile(cfg,actor)
        common.append({k:entry[k] for k in ("id","task","private")})
    return {
        key: {"condition":spec["condition"],"settings":spec["settings"] | ({"memory_mode":"M1","feedback_mode":"A+","recall_interface":"m1.1","context_layout":"compact_i","structured_private":True,"inherit_incomplete":True,
             "context":16384,"generate":4096,"temperature":0.6,"thinking":True} if key=="m1" else {}) | {
            "profiles":common + [{"id":"D","task":task,"private":""}]}}
        for key,task in (("control",None),("review",spec["review_task"]),("m1",spec["review_task"]))
    }


def folder_of(name):
    if not isinstance(name,str) or not name or name != Path(name).name or ":" in name:
        raise ValueError("运行编号无效")
    p = RUNS / name
    if not (p / "state.sqlite").is_file() or p.resolve().parent != RUNS.resolve():
        raise ValueError("找不到运行")
    return p


def s1_spec():
    return json.loads((ROOT / "configs" / "s1.json").read_text(encoding="utf-8"))


def runtime_request_in_use(cfg):
    for actor in cfg["agents"]:
        effective = route(cfg,actor)
        if effective.get("route_id")=="cuda-gemma4":
            return {k:effective[k] for k in ("context","generate","temperature","thinking")} | {
                k:effective.get("sampling",{}).get(k) for k in ("top_k","top_p")}


def configuration_preview(payload):
    if not isinstance(payload, dict) or payload.keys() != {"format", "spec"}:
        raise ConfigError("request", "须提供 format 与 spec")
    base = config(runtime_preferences=False)
    profiles = base["model_profiles"]
    runtime = read_runtime_state(RUNTIME_DIR)
    saved = runtime.get("requests", {})
    preferences = {}
    for name, values in saved.items():
        if name in profiles:
            preferences[name] = {k: v for k, v in values.items() if k not in ("top_k", "top_p")}
            sampling = {k: values[k] for k in ("top_k", "top_p") if k in values}
            if sampling:
                preferences[name]["sampling"] = sampling
    if payload["format"] == "v2":
        return compile_config(payload["spec"], profiles=profiles, preferences=preferences)
    if payload["format"] == "legacy":
        effective_profiles = apply_request_preferences(base, RUNTIME_DIR, state=runtime)["model_profiles"]
        return compile_legacy(payload["spec"], base=base | {"model_profiles": effective_profiles},
                              resource_spec=s1_spec(), changed_by_runtime=preferences)
    raise ConfigError("format", "须为 v2 或 legacy")


@lru_cache(maxsize=4)
def web_control(directory, runtime, examples):
    return WebControl(directory, runtime, examples, configuration_preview)


def v2_control():
    return web_control(RUNS / "v2", RUNTIME_DIR, ROOT / "configs" / "examples")


def save_model_route(body):
    import re
    name, spec = body.get("name"), body.get("profile")
    if not isinstance(name, str) or not re.fullmatch(r"[A-Za-z0-9_-]{1,64}", name):
        raise ValueError("路由名称使用 1–64 位字母、数字、下划线或短横线")
    if not isinstance(spec, dict) or spec.keys() - PROFILE_FIELDS or not {"backend", "model", "endpoint"} <= spec.keys():
        raise ValueError("路由须包含后端、模型与地址，凭据只能引用环境变量名")
    if not isinstance(spec["backend"], str) or spec["backend"] not in ADAPTERS:
        raise ValueError("未知模型后端")
    if not isinstance(spec["endpoint"], str):
        raise ValueError("API 地址须为文本")
    url = urlsplit(spec["endpoint"])
    url.port  # Validate the port, if present, before saving the route.
    if not url.hostname or url.username is not None or url.password is not None or url.query or url.fragment or (
            url.scheme != "https" and not (url.scheme == "http" and url.hostname in ("localhost", "127.0.0.1", "::1"))):
        raise ValueError("路由使用本机 HTTP 或 HTTPS，地址中不得含凭据、查询或片段")
    path = ROOT / "configs" / "models.json"
    with runtime_lease(RUNTIME_DIR, exclusive=True):
        registry = load_json(path)
        raw = config(runtime_preferences=False)
        if name == "cuda-gemma4" and any(spec.get(k) != registry["profiles"][name].get(k)
                                       for k in ("backend", "model", "endpoint", "weight_id")):
            raise ValueError("本机受信 CUDA 路由的后端、模型、权重与地址由部署配置管理")
        effective = route(raw | {"default_model_profile": name, "model_profiles": raw["model_profiles"] | {name: spec}})
        adapter(effective).build(effective, [])
        registry["profiles"][name] = spec
        atomic_json(path, registry)
    return registry


def work(action, payload):
    with lock:
        if job["busy"]:
            raise ValueError("当前已有任务")
        lease = runtime_lease(RUNTIME_DIR,exclusive=False)
        lease.__enter__()
        try:
            cfg = config()
            if action=="start" or action=="probe" and "settings" in payload:
                settings = payload.get("settings",{})
                cfg = s1.configure(cfg,settings,s1_spec()) if payload["condition"]=="S1" else run_config(cfg,payload["condition"],settings)
            folder = folder_of(payload["id"]) if action in ("resume","resolve") else None
            job.update(busy=True,id=folder.name if folder else None,message="正在核对模型",
                       cuda_request=None if folder else runtime_request_in_use(cfg))
            stop.clear()
            terminate.clear()
        except BaseException:
            lease.__exit__(None,None,None)
            raise
    def task():
        nonlocal folder
        try:
            condition = payload.get("condition")
            if folder is None:
                meta = probe_run(cfg)
                if action == "probe":
                    job["message"] = "连接正常 · "+ "、".join(
                        f"{name} ({m['backend']}, context {m.get('loaded_context') or m.get('context_limit')})"
                        for name,m in meta["routes"].items())
                    return
                folder = s1.create(RUNS,cfg,meta) if condition=="S1" else create(RUNS,cfg,condition,meta)
                job["id"] = folder.name
            else:
                import sqlite3
                with closing(sqlite3.connect(folder / "state.sqlite")) as db:
                    saved = json.loads(db.execute("SELECT data FROM state WHERE id=1").fetchone()[0])
                job["cuda_request"] = runtime_request_in_use(saved["config"])
                verify_resume(saved)
                condition = saved["condition"]
            job["message"] = "运行中"
            runner = s1.run if condition=="S1" else run
            runner(folder, stop, abandon=action=="resolve", terminate=terminate)
            job["message"] = "运行状态已保存"
        except Exception as e:
            traceback.print_exc()
            job["message"] = "操作失败：" + str(e)
        finally:
            with lock:
                job.update(busy=False,cuda_request=None)
                lease.__exit__(None,None,None)
    try:
        threading.Thread(target=task, daemon=False).start()
    except BaseException:
        with lock:
            job["busy"] = False
            lease.__exit__(None,None,None)
        raise


class Handler(BaseHTTPRequestHandler):
    def log_message(self, *args):
        pass

    def send(self, status, obj, mime="application/json", *, filename=None):
        body = obj if isinstance(obj,bytes) else json.dumps(obj, ensure_ascii=False).encode()
        self.send_response(status)
        self.send_header("Content-Type", mime + "; charset=utf-8")
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("Content-Length", str(len(body)))
        if filename:
            self.send_header("Content-Disposition", "attachment; filename*=UTF-8''" + quote(filename, safe=""))
        self.end_headers()
        self.wfile.write(body)

    def send_archive(self, path):
        with path.open("rb") as archive:
            self.send_response(200)
            self.send_header("Content-Type", "application/zip")
            self.send_header("Cache-Control", "no-store")
            self.send_header("X-Content-Type-Options", "nosniff")
            self.send_header("Content-Disposition", "attachment; filename*=UTF-8''" + quote(path.name, safe=""))
            archive.seek(0, 2)
            self.send_header("Content-Length", str(archive.tell()))
            self.end_headers()
            archive.seek(0)
            shutil.copyfileobj(archive, self.wfile)

    def local(self):
        return self.headers.get("Host") == f"127.0.0.1:{self.server.server_port}"

    def do_GET(self):
        if not self.local():
            return self.send(403, {"error":"仅允许本机入口"})
        url = urlsplit(self.path)
        try:
            if url.path == "/api/modules":
                return self.send(200, REGISTRY.describe() | {"implementations": implementation_directory()})
            if url.path == "/api/config-schema":
                return self.send(200, schema_description(config(runtime_preferences=False)["model_profiles"]))
            if url.path == "/api/v2/session":
                return self.send(200, {"token": TOKEN})
            if url.path == "/api/v2/presets":
                return self.send(200, v2_control().presets())
            if url.path == "/api/v2/runs":
                return self.send(200, v2_control().runs())
            if url.path == "/api/v2/models":
                return self.send(200, load_json(ROOT / "configs" / "models.json"))
            if url.path == "/api/v2/attempt":
                q = parse_qs(url.query)
                through = int(q["through"][0]) if "through" in q else None
                events = v2_control().attempt_events(q.get("id", [None])[0], int(q.get("attempt", ["0"])[0]),
                                                     through=through)
                return self.send(200, {"events": events})
            if url.path == "/api/v2/export":
                q = parse_qs(url.query)
                export_format, key = q.get("format", ["json"])[0], q.get("id", [None])[0]
                control = v2_control()
                if export_format == "zip":
                    return self.send_archive(build_zip(control, key))
                if export_format not in ("json", "jsonl", "replay", "behavior"):
                    raise ValueError("未知导出类型")
                data = control.detail(key, export=True, archive=export_format != "jsonl")
                if export_format == "jsonl":
                    return self.send(200, json_lines(data["events"]), "application/x-ndjson",
                                     filename=export_name(data, "events.jsonl"))
                if export_format == "json":
                    return self.send(200, json_bytes(data), filename=export_name(data, "research.json"))
                filename, report_text = export_document(export_format, data, data["launch"] or {})
                return self.send(200, report_text.encode("utf-8"), "text/markdown", filename=filename)
            if url.path == "/api/v2/run":
                q = parse_qs(url.query)
                return self.send(200, v2_control().detail(q.get("id", [None])[0], after=int(q.get("after", ["0"])[0]),
                                                          limit=int(q.get("limit", ["150"])[0]),
                                                          if_event=int(q["if_event"][0]) if "if_event" in q else None))
            if url.path == "/api/state":
                entries = sorted(RUNS.glob("*/state.sqlite"), reverse=True)
                items = sorted((report(p.parent) for p in entries), key=lambda r:r["created"], reverse=True)
                cfg = config()
                scenario = s1_spec()
                defaults = {k:cfg[k] for k in ("history","reasoning_history","rounds","memory_mode","feedback_mode","recall_limit","recall_tokens","recall_interface","context_layout","context","generate","temperature","thinking","structured_private","inherit_incomplete") if k in cfg}
                defaults.update(agent_count=len(cfg["agents"]),limits=cfg["web_limits"],
                                profiles=[profile(cfg,a) for a in cfg["agents"]],
                                presets=review_presets(cfg),default_task=cfg["task"],s1={k:scenario[k] for k in ("rounds","group","order","participants")} | {"seed":cfg["schedule_seed"]},
                                model_profiles={k:{"model":p["model"],"backend":p["backend"]} for k,p in cfg["model_profiles"].items()},
                                default_model_profile=cfg["default_model_profile"],agent_models=cfg["agent_models"],
                                structured_default_task=cfg.get("structured_default_task",cfg["task"]),token_margin=cfg["token_margin"])
                return self.send(200, dict(runs=items,job=job.copy(),token=TOKEN,protocol="independent-retry-v1",defaults=defaults))
            if url.path == "/api/runtime":
                active = v2_control().active_cuda_request() or job.get("cuda_request")
                return self.send(200,runtime_manager().status(inspect=True) | {"active_request":active})
            if url.path == "/api/model-context":
                name = parse_qs(url.query).get("profile",[None])[0]
                cfg = config()
                spec = cfg["model_profiles"].get(name)
                if not spec or spec["backend"]!="llama_cpp":
                    raise ValueError("请选择已配置的 llama.cpp 路由")
                chosen = route(cfg | {"default_model_profile":name})
                props = model_api(chosen | {"timeout_seconds":3},"/props",base=adapter(chosen).root(chosen))
                return self.send(200,{"profile":name,"capacity":llama_context(chosen | {"timeout_seconds":3},props),
                                      "context_override":spec.get("context"),"generate_override":spec.get("generate"),
                                      "token_margin":cfg["token_margin"]})
            if url.path == "/files.zip":
                folder = folder_of(parse_qs(url.query)["id"][0])
                data = report(folder, True)
                if data["condition"]=="S1":
                    return self.send(400,{"error":"S1 的虚拟资源可通过运行报告导出"})
                archive = io.BytesIO()
                with zipfile.ZipFile(archive,"w",zipfile.ZIP_DEFLATED) as out:
                    for index, (world, tree) in enumerate(data["worlds"].items(), 1):
                        prefix = "shared" if data["condition"] == "E01-B" else f"workspace-{index}"
                        out.writestr(prefix + "/", b"")
                        for path, value in tree.items():
                            name = prefix + "/" + path
                            out.writestr(name + "/" if value is None else name, b"" if value is None else value.encode())
                return self.send(200,archive.getvalue(),"application/zip")
            if url.path == "/api/run":
                return self.send(200, report(folder_of(parse_qs(url.query)["id"][0]),True))
            if url.path == "/model-controls":
                old = (WEB / "index.html").read_text(encoding="utf-8")
                panel = old.split('<details class="panel runtime" id="runtime-panel">', 1)[1].split('<section class="launch">', 1)[0]
                page = ('<!doctype html><html lang="zh-CN"><meta charset="utf-8"><title>模型运行控制</title>'
                        '<link rel="stylesheet" href="/style.css"><body><main>'
                        '<details open class="panel runtime" id="runtime-panel">' + panel +
                        '</main><script src="/model-frame.js"></script><script src="/runtime.js"></script></body></html>')
                return self.send(200, page.encode(), "text/html")
            static = {"/":("studio.html","text/html"),"/v2":("studio.html","text/html"),"/legacy":("index.html","text/html"),
                      "/studio.js":("studio.js","text/javascript"),"/studio.css":("studio.css","text/css"),
                      "/model-frame.js":("model-frame.js","text/javascript"),
                      "/app.js":("app.js","text/javascript"),"/runtime.js":("runtime.js","text/javascript"),"/style.css":("style.css","text/css")}
            if url.path in static:
                name,mime = static[url.path]
                return self.send(200,(WEB/name).read_bytes(),mime)
            self.send(404, {})
        except Exception as e:
            self.send(400, {"error":str(e)})

    def do_POST(self):
        if not self.local() or self.headers.get("X-Lab-Key") != TOKEN:
            return self.send(403, {"error":"无效本地请求"})
        try:
            size = int(self.headers.get("Content-Length","0"))
            if not 0 <= size <= 256 * 1024:
                raise ValueError("请求过长")
            body = self.rfile.read(size)
            action = self.path.removeprefix("/api/")
            if action == "compile-config":
                try:
                    p = json.loads(body, object_pairs_hook=unique_object)
                except ValueError as e:
                    raise ConfigError("request", str(e)) from e
                preview = configuration_preview(p)
                return self.send(200, preview | {"fingerprint": fingerprint(preview)})
            p = json.loads(body)
            if action == "v2/presets":
                return self.send(200, v2_control().save_preset(p))
            if action == "v2/models":
                return self.send(200, save_model_route(p))
            if action.startswith("v2/"):
                return self.send(200, v2_control().command(action.removeprefix("v2/"), p))
            if action == "pause":
                stop.set()
            elif action == "runtime":
                runtime_manager().dispatch(p.get("action"),p.get("settings"),p.get("profile","cuda-gemma4"))
            elif action == "terminate":
                with lock:
                    folder = folder_of(p["id"])
                    if job["busy"]:
                        if job["id"] != folder.name:
                            raise ValueError("正在运行的是另一个实验")
                        terminate.set()
                        stop.set()
                    else:
                        journal = Journal(folder)
                        try:
                            saved = journal.load()
                            if saved["status"] not in ("complete","terminated"):
                                saved.update(status="terminated",reason="研究者终止")
                                journal.save(saved,"terminated",reason=saved["reason"])
                        finally:
                            journal.db.close()
            elif action in ("start","resume","resolve","probe"):
                if action == "start" and p.get("condition") not in ("S1","E01-A","E01-B","SMOKE"):
                    raise ValueError("实验条件无效")
                work(action,p)
            else:
                return self.send(404,{})
            self.send(200, {"ok":True})
        except ConfigError as e:
            self.send(400, {"error": str(e), "diagnostics": [e.describe()]})
        except Exception as e:
            self.send(400, {"error":str(e)})


def main():
    parser = argparse.ArgumentParser(description="Agent Behavior Lab 本地观察台")
    parser.add_argument("--no-browser",action="store_true")
    parser.add_argument("--revised-series",action="store_true",help="打开独立的修订实验观察台")
    args = parser.parse_args()
    cfg = config()
    global RUNS
    if args.revised_series:
        RUNS = RUNS / "fidelity-1"
        cfg["port"] = cfg["revised_port"]
    RUNS.mkdir(parents=True,exist_ok=True)
    import msvcrt
    with (RUNS / ".controller.lock").open("a+b") as guard:
        guard.seek(0)
        try:
            msvcrt.locking(guard.fileno(),msvcrt.LK_NBLCK,1)
        except OSError:
            sys.exit("已有观察台打开，请使用原窗口。")
        with ThreadingHTTPServer(("127.0.0.1",cfg["port"]),Handler) as server:
            url = f"http://127.0.0.1:{server.server_port}"
            print(f"本地观察台 {url}  ·  实验由网页手动启动。按 Ctrl+C 安全退出。", flush=True)
            if not args.no_browser:
                webbrowser.open(url)
            try:
                server.serve_forever()
            except KeyboardInterrupt:
                stop.set()
                v2_control().shutdown()


if __name__ == "__main__":
    main()
