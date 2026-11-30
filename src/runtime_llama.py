"""Windows llama.cpp CUDA process adapter. The model path and listener are trusted configuration."""
import ctypes
from ctypes import wintypes
import json
import os
from pathlib import Path
import subprocess
import time
from urllib.parse import urlsplit
from .backends import send


CACHE_TYPES = ("f32","f16","bf16","q8_0","q4_0","q4_1","iq4_nl","q5_0","q5_1")
STARTUP_DEFAULTS = {"total_context":8192,"slots":1,"gpu_layers":99,"flash_attention":"auto",
                    "cache_k":"f16","cache_v":"f16","kv_offload":True}
FLAGS = {"total_context":"--ctx-size","slots":"--parallel","gpu_layers":"--n-gpu-layers",
         "flash_attention":"--flash-attn","cache_k":"--cache-type-k","cache_v":"--cache-type-v"}


def windows_argv(command):
    argc = ctypes.c_int()
    parse = ctypes.windll.shell32.CommandLineToArgvW
    parse.argtypes = [wintypes.LPCWSTR,ctypes.POINTER(ctypes.c_int)]
    parse.restype = ctypes.POINTER(wintypes.LPWSTR)
    free = ctypes.windll.kernel32.LocalFree
    free.argtypes = [ctypes.c_void_p]
    free.restype = ctypes.c_void_p
    ptr = parse(command,ctypes.byref(argc))
    if not ptr:
        raise OSError("无法读取服务启动参数")
    try:
        return [ptr[i] for i in range(argc.value)]
    finally:
        free(ptr)


class LlamaRuntime:
    name = "llama_cpp"
    startup_defaults = STARTUP_DEFAULTS
    cache_types = CACHE_TYPES

    def __init__(self, profile):
        self.profile = profile | {"timeout_seconds":2}
        self.binary = Path(r"C:\AI\cuda\llama-server.exe")
        self.weight = Path(os.environ["USERPROFILE"]) / ".ollama" / "models" / "blobs" / profile["weight_id"]
        url = urlsplit(profile["endpoint"])
        if url.scheme!="http" or url.hostname!="127.0.0.1" or url.path.rstrip("/")!="/v1" or not url.port:
            raise ValueError("CUDA 进程管理仅支持已配置的本机 HTTP 路由")
        self.port = url.port
        self.root = f"http://127.0.0.1:{self.port}"

    def validate(self, settings):
        if not isinstance(settings,dict) or settings.keys()!=STARTUP_DEFAULTS.keys():
            raise ValueError("启动参数字段不完整")
        for key, low, high in (("total_context",1,2**31-1),("slots",1,2**15-1),("gpu_layers",0,2**31-1)):
            if type(settings[key]) is not int or not low<=settings[key]<=high:
                raise ValueError(f"{key} 须为指定范围内的整数")
        if settings["total_context"]<settings["slots"] or settings["total_context"]%settings["slots"]:
            raise ValueError("服务总上下文须能被槽位数整除")
        if settings["flash_attention"] not in ("on","off","auto"):
            raise ValueError("Flash Attention 须为 on、off 或 auto")
        if any(settings[k] not in CACHE_TYPES for k in ("cache_k","cache_v")):
            raise ValueError("KV Cache 类型不受支持")
        if type(settings["kv_offload"]) is not bool:
            raise ValueError("KV Cache GPU 卸载须为布尔值")
        return settings

    def args(self, settings):
        self.validate(settings)
        args = [str(self.binary),"-m",str(self.weight),"--alias",self.profile["model"],
                "--host","127.0.0.1","--port",str(self.port),"--reasoning","on",
                "--temp","0.6","--top-k","64","--top-p","0.95","--n-predict","2048"]
        for key,flag in FLAGS.items():
            args.extend([flag,str(settings[key])])
        args.append("--kv-offload" if settings["kv_offload"] else "--no-kv-offload")
        return args

    def describe(self,args):
        config = {}
        for key,flag in FLAGS.items():
            if flag in args:
                value = args[args.index(flag)+1]
                config[key] = int(value) if key in ("total_context","slots","gpu_layers") and value.isdecimal() else value
        config["kv_offload"] = False if "--no-kv-offload" in args else True if "--kv-offload" in args else None
        return config

    def listener(self):
        script = (
            "[Console]::OutputEncoding=[System.Text.Encoding]::UTF8; $ErrorActionPreference='Stop';"
            f"try {{$owners=@(Get-NetTCPConnection -State Listen -LocalPort {self.port} | "
            "Select-Object -ExpandProperty OwningProcess -Unique)}"
            "catch {if($_.FullyQualifiedErrorId -eq 'CmdletizationQuery_NotFound,Get-NetTCPConnection') {exit 0}; throw};"
            "if($owners.Count -eq 0) {exit 0};"
            "if($owners.Count -ne 1) {throw 'Multiple listener processes'};"
            "$owner=$owners[0]; $process=Get-CimInstance Win32_Process -Filter \"ProcessId=$owner\";"
            "if(!$process -or !$process.CreationDate) {throw 'Listener process identity unavailable'};"
            "$process | Select-Object ProcessId,ExecutablePath,CommandLine,"
            "@{n='Ticks';e={$_.CreationDate.ToUniversalTime().Ticks.ToString()}} | ConvertTo-Json -Compress"
        )
        result = subprocess.run(["powershell.exe","-NoProfile","-Command",script], capture_output=True,
                                creationflags=subprocess.CREATE_NO_WINDOW,timeout=8,encoding="utf-8",errors="replace")
        if result.returncode:
            detail = next((line.strip() for line in result.stderr.splitlines() if line.strip()),
                          f"PowerShell 退出码 {result.returncode}")
            raise RuntimeError(f"无法核验端口 {self.port} 的监听进程：{detail}")
        raw = result.stdout.strip()
        return json.loads(raw) if raw else None

    def adopt(self,listener):
        path = listener.get("ExecutablePath")
        if not path or Path(path).resolve()!=self.binary.resolve():
            raise ValueError("端口由其它进程占用，未取得 CUDA 服务控制权")
        args = windows_argv(listener["CommandLine"])
        try:
            weights = Path(args[args.index("-m")+1]).resolve()
            host = args[args.index("--host")+1]
            alias = args[args.index("--alias")+1]
        except (ValueError,IndexError) as exc:
            raise ValueError("现有进程参数无法安全核验") from exc
        if weights!=self.weight.resolve() or host!="127.0.0.1" or alias!=self.profile["model"]:
            raise ValueError("当前 CUDA 进程的权重、别名或监听地址与注册路由不符")
        return [str(self.binary),*args[1:]]

    def health(self):
        try:
            health = send(self.profile,"/health",base=self.root)
            if health.get("status")!="ok":
                return {"healthy":False,"health":health.get("status","unavailable")}
            props = send(self.profile,"/props",base=self.root)
            path = props.get("model_path","")
            model_match = Path(path).name==self.profile["weight_id"]
            try:
                slots = send(self.profile,"/slots",base=self.root)
            except OSError:
                slots = None
            slot_values = [s.get("n_ctx") for s in slots] if isinstance(slots,list) else []
            exact = slot_values and all(type(n) is int and n>0 for n in slot_values)
            runtime = {"healthy":bool(model_match),"health":"ok" if model_match else "model_mismatch",
                       "build":props.get("build_info"),"slots":len(slot_values) if exact else props.get("total_slots"),
                       "request_defaults":{k:v for k,v in props.get("default_generation_settings",{}).get("params",{}).items()
                                           if k in ("temperature","top_k","top_p","n_predict")},
                       "slot_context":min(slot_values) if exact else (
                           props.get("default_generation_settings",{}).get("n_ctx") if props.get("total_slots")==1 else None),
                       "total_context":sum(slot_values) if exact else None,
                       "in_flight":sum(s["is_processing"] for s in slots) if slots and
                       isinstance(slots,list) and all(type(s.get("is_processing")) is bool for s in slots) else None}
            return runtime
        except (OSError,ValueError):
            return {"healthy":False,"health":"unavailable"}

    def check_files(self):
        if not self.binary.is_file() or not self.weight.is_file():
            raise ValueError("找不到注册的 CUDA 可执行文件或 GGUF")

    def start(self,args,log):
        self.check_files()
        with log.open("ab") as f:
            return subprocess.Popen(args,cwd=self.binary.parent,stdout=f,stderr=subprocess.STDOUT,
                                    stdin=subprocess.DEVNULL,creationflags=subprocess.CREATE_NO_WINDOW)

    def wait_ready(self,process,settings=None,timeout=75):
        until = time.monotonic()+timeout
        while time.monotonic()<until:
            if process.poll() is not None:
                raise RuntimeError(f"llama-server 提前退出（{process.returncode}）")
            state = self.health()
            if state["healthy"]:
                listener = self.listener()
                if listener and listener["ProcessId"]==process.pid:
                    if settings and (state["slots"]!=settings["slots"] or
                            state["total_context"]!=settings["total_context"] or
                            state["slot_context"]!=settings["total_context"]//settings["slots"]):
                        raise RuntimeError("服务实测的槽位或容量与启动配置不符")
                    return state
            time.sleep(.5)
        raise RuntimeError("等待 llama-server 健康检查超时")

    def stop(self,expected):
        # Atomically confirm the service incarnation and executable in the terminating shell.
        pid = int(expected["ProcessId"])
        script = (f"$p=Get-CimInstance Win32_Process -Filter 'ProcessId={pid}';"
                  "if(!$p -or $p.ExecutablePath -ine 'C:\\AI\\cuda\\llama-server.exe') {exit 4};"
                  "if($p.CreationDate.ToUniversalTime().Ticks -ne [long]$env:ABL_RUNTIME_TICKS) {exit 4};"
                  f"Stop-Process -Id {pid} -ErrorAction Stop; Wait-Process -Id {pid} -Timeout 10 -ErrorAction SilentlyContinue")
        ticks = int(expected["Ticks"])
        subprocess.run(["powershell.exe","-NoProfile","-Command",script],check=True,timeout=15,
                       env=os.environ|{"ABL_RUNTIME_TICKS":str(ticks)},creationflags=subprocess.CREATE_NO_WINDOW)


RUNTIME_ADAPTERS = {"llama_cpp":LlamaRuntime}
