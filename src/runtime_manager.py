"""Persisted runtime and request preferences, plus a shared experiment/runtime lease."""
from contextlib import contextmanager
from datetime import datetime
import json
import os
from pathlib import Path
import threading

from .runtime_llama import RUNTIME_ADAPTERS


@contextmanager
def runtime_lease(directory, *, exclusive):
    directory.mkdir(parents=True,exist_ok=True)
    path = directory / "activity.lock"
    with path.open("a+b") as stream:
        if os.name=="nt":
            import msvcrt
            # Any number of active controllers can use separate lanes. A runtime operation locks all lanes.
            if exclusive:
                offsets,count = [0],64
            else:
                offsets,count = range(64),1
            acquired = False
            for offset in offsets:
                stream.seek(offset)
                try:
                    msvcrt.locking(stream.fileno(),msvcrt.LK_NBLCK,count)
                except OSError:
                    continue
                acquired = True
                break
            if not acquired:
                raise ValueError("已有实验、模型预检或运行时操作，当前操作不可用")
            try:
                yield
            finally:
                stream.seek(offset)
                msvcrt.locking(stream.fileno(),msvcrt.LK_UNLCK,count)
        else:
            import fcntl
            try:
                fcntl.flock(stream.fileno(),(fcntl.LOCK_EX if exclusive else fcntl.LOCK_SH)|fcntl.LOCK_NB)
            except OSError as exc:
                raise ValueError("已有实验、模型预检或运行时操作，当前操作不可用") from exc
            try:
                yield
            finally:
                fcntl.flock(stream.fileno(),fcntl.LOCK_UN)


def read_state(directory):
    try:
        return json.loads((directory/"cuda-gemma4.json").read_text(encoding="utf-8"))
    except FileNotFoundError:
        return {}


def apply_request_preferences(cfg,directory,*,state=None):
    if state is None:
        state = read_state(directory)
    profiles = cfg["model_profiles"].copy()
    for name,prefs in state.get("requests",{}).items():
        if name not in profiles:
            continue
        base = profiles[name]
        sampling = base.get("sampling",{}) | {k:prefs[k] for k in ("top_k","top_p") if k in prefs}
        profiles[name] = base | {k:v for k,v in prefs.items() if k not in ("top_k","top_p")} | {"sampling":sampling}
    return cfg | {"model_profiles":profiles}


class RuntimeManager:
    profile_name = "cuda-gemma4"

    def __init__(self,directory,profile,request_defaults,token_margin=0,other_routes=None):
        self.directory = Path(directory)
        self.adapter = RUNTIME_ADAPTERS[profile["backend"]](profile)
        self.request_defaults = {"cuda-gemma4":request_defaults} | (other_routes or {})
        self.token_margin = token_margin

    def load(self):
        state = read_state(self.directory)
        return {"current":dict(self.adapter.startup_defaults),"pending":None,"requests":{},
                "operation":None,"error":None,"rollback":None,"process":None} | state

    def save(self,state):
        self.directory.mkdir(parents=True,exist_ok=True)
        tmp = self.directory/"cuda-gemma4.tmp"
        tmp.write_text(json.dumps(state,ensure_ascii=False,indent=2),encoding="utf-8")
        os.replace(tmp,self.directory/"cuda-gemma4.json")

    def log(self,text):
        self.directory.mkdir(parents=True,exist_ok=True)
        with (self.directory/"runtime.log").open("a",encoding="utf-8") as out:
            out.write(f"{datetime.now().isoformat(timespec='seconds')} {text}\n")

    def tail(self,name,size=22000):
        if not name:
            return ""
        try:
            with (self.directory/Path(name).name).open("rb") as data:
                data.seek(max(0,os.fstat(data.fileno()).st_size-size))
                return data.read().decode("utf-8",errors="replace")
        except FileNotFoundError:
            return ""

    def status(self,inspect=False):
        state = self.load()
        actual = self.adapter.health()
        process = state.get("process")
        if inspect and actual["healthy"]:
            listener = self.adapter.listener()
            if listener:
                try:
                    checked = self.adapter.adopt(listener)
                    actual.update(pid=listener["ProcessId"],launch_args=self.adapter.describe(checked),
                                  managed=bool(process and process["pid"]==listener["ProcessId"] and
                                               process.get("ticks")==listener["Ticks"]))
                except ValueError:
                    actual.update(managed=False,ownership="unverified")
        try:
            with runtime_lease(self.directory,exclusive=True):
                state = self.load()
                locked = False
                if state["operation"]:
                    state.update(operation=None,error="上次运行时操作未正常完成，请检查实际服务状态")
        except ValueError:
            locked = True
        return state | {"actual":actual,"cache_types":self.adapter.cache_types,
                        "routes":{name:{"settings":state["requests"].get(name,defaults),
                                        "saved":name in state["requests"]}
                                  for name,defaults in self.request_defaults.items()},
                        "locked":locked,
                        "token_margin":self.token_margin,
                        "runtime_log":self.tail("runtime.log"),
                        "failed_service_log":self.tail(state.get("failed_log_file")),
                        "service_log":self.tail(state.get("log_file"))}

    def validate_request(self,settings,route_name):
        if not isinstance(settings,dict) or settings.keys()!=self.request_defaults[route_name].keys():
            raise ValueError("请求参数字段不完整")
        for name,minimum in (("context",1),("generate",1),("top_k",0)):
            if name not in settings:
                continue
            value = settings[name]
            if type(value) is not int or not minimum<=value<2**31:
                raise ValueError(f"{name} 须为指定范围内的整数")
        if settings["context"]<=settings["generate"]+self.token_margin:
            raise ValueError("请求上下文须大于生成上限与安全余量之和")
        for name,low,high in (("temperature",0,2),("top_p",0,1)):
            value = settings[name]
            if type(value) not in (float,int) or not low<=value<=high:
                raise ValueError(f"{name} 超出范围")
        if "thinking" in settings and type(settings["thinking"]) is not bool:
            raise ValueError("Thinking 须为布尔值")
        return settings

    def dispatch(self,action,settings=None,route_name="cuda-gemma4"):
        if action not in ("save_request","reset_request","save_startup","start","stop","restart"):
            raise ValueError("未知运行时操作")
        if action in ("save_request","reset_request") and route_name not in self.request_defaults:
            raise ValueError("此路由没有可编辑的请求参数")
        if action=="save_request":
            settings = self.validate_request(settings,route_name)
        if action=="save_startup":
            settings = self.adapter.validate(settings)
        guard = runtime_lease(self.directory,exclusive=True)
        guard.__enter__()
        if action in ("save_request","reset_request","save_startup"):
            try:
                state = self.load()
                state["operation"] = None
                if action=="save_startup":
                    state["pending"] = settings
                elif action=="save_request":
                    state["requests"][route_name] = settings
                else:
                    state["requests"].pop(route_name,None)
                self.save(state)
                self.log(action + (" " + route_name if action!="save_startup" else ""))
            finally:
                guard.__exit__(None,None,None)
            return
        try:
            threading.Thread(target=self._operate,args=(action,guard),daemon=False).start()
        except BaseException:
            guard.__exit__(None,None,None)
            raise

    def _launch(self,args,settings,state):
        filename = "llama-"+datetime.now().strftime("%Y%m%d-%H%M%S-%f")+".log"
        state["log_file"] = filename
        self.save(state)
        process = self.adapter.start(args,self.directory/filename)
        try:
            self.adapter.wait_ready(process,settings)
            identity = self.adapter.listener()
            if not identity or identity["ProcessId"]!=process.pid:
                raise RuntimeError("服务就绪后进程身份发生变化")
        except BaseException:
            if process.poll() is None:
                process.terminate()
                process.wait(timeout=10)
            raise
        return {"pid":process.pid,"ticks":identity["Ticks"],"log_file":filename,
                "launch_args":self.adapter.describe(args)}

    def _operate(self,action,guard):
        try:
            self._operate_locked(action)
        finally:
            guard.__exit__(None,None,None)

    def _operate_locked(self,action):
        state = self.load()
        old_args = None
        old_stopped = False
        previous = state["current"]
        previous_log = state.get("log_file")
        try:
            state.update(operation=action,error=None,rollback=None,failed_log_file=None)
            self.save(state)
            self.log(action+" 开始")
            listener = self.adapter.listener()
            candidate = None
            if action!="stop":
                desired = state["pending"] or previous
                candidate = self.adapter.args(desired)
                self.adapter.check_files()
            if listener:
                old_args = self.adapter.adopt(listener)
                health = self.adapter.health()
                if health.get("in_flight")!=0:
                    raise ValueError("服务正在推理，或无法证实槽位已空闲")
                if action=="start":
                    raise ValueError("服务已在运行，请使用重启")
                self.adapter.stop(listener)
                old_stopped = True
                state["process"] = None
                self.save(state)
            if action!="stop":
                state["process"] = self._launch(candidate,desired,state)
                state.update(current=desired,pending=None)
            else:
                state["process"] = None
            self.log(action+" 完成")
        except Exception as exc:
            state["error"] = str(exc)
            state["current"] = previous
            self.log(action+" 失败："+str(exc))
            if state.get("log_file")!=previous_log:
                state["failed_log_file"] = state["log_file"]
            if old_stopped and old_args and action=="restart":
                try:
                    state["process"] = self._launch(old_args,None,state)
                    state["rollback"] = "原服务已恢复"
                except Exception as restore:
                    state["process"] = None
                    state["rollback"] = "恢复原服务失败："+str(restore)
                self.log(state["rollback"])
        finally:
            state["operation"] = None
            self.save(state)
