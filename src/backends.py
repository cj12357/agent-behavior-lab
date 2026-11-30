"""HTTP transports and wire contracts. Credentials are resolved only at send time."""
import json
import os
from urllib.error import HTTPError
from urllib.parse import urlsplit
from urllib.request import HTTPRedirectHandler, Request, build_opener


class NoRedirect(HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        return None


def send(cfg, path, payload=None, *, base=None):
    endpoint = base or cfg["endpoint"]
    url = urlsplit(endpoint)
    if url.scheme not in ("http","https") or not url.hostname or url.username or url.password or url.query or url.fragment:
        raise ValueError("后端地址须为不含凭据或查询参数的 HTTP(S) URL")
    local = url.hostname in ("localhost","127.0.0.1","::1")
    if not local and url.scheme != "https":
        raise ValueError("远端模型服务必须使用 HTTPS")
    key_name = cfg.get("api_key_env")
    key = os.environ.get(key_name) if key_name else None
    if key_name and not key:
        raise ValueError(f"缺少模型凭据环境变量 {key_name}")
    body = None if payload is None else json.dumps(payload,ensure_ascii=False).encode("utf-8")
    headers = {"Content-Type":"application/json"}
    if key:
        headers["Authorization"] = "Bearer "+key
    req = Request(endpoint.rstrip("/")+path,body,headers)
    with build_opener(NoRedirect()).open(req,timeout=cfg["timeout_seconds"]) as response:
        raw = response.read()
    if key:
        raw = raw.replace(key.encode("utf-8"),b"[REDACTED]")
    return json.loads(raw)


def redact_error(cfg, exc):
    raw = exc.read(16384).decode(errors="replace")
    name = cfg.get("api_key_env")
    secret = os.environ.get(name) if name else None
    return raw.replace(secret,"[REDACTED]") if secret else raw


OLLAMA_OPTIONS = {"top_k","top_p","min_p","repeat_penalty","seed","stop"}
LLAMA_OPTIONS = OLLAMA_OPTIONS | {"presence_penalty","frequency_penalty"}
COMPATIBLE_OPTIONS = {"top_p","seed","stop","presence_penalty","frequency_penalty"}


def check_sampling(cfg, allowed):
    sampling = cfg.get("sampling",{})
    if not isinstance(sampling,dict) or set(sampling)-allowed:
        raise ValueError(f"{cfg.get('backend','ollama')} 路由配置含未支持的采样参数")


class Ollama:
    id = "ollama"

    def build(self,cfg,messages):
        check_sampling(cfg,OLLAMA_OPTIONS)
        opts = {"num_ctx":cfg["context"],"num_predict":cfg["generate"],"temperature":cfg["temperature"]}
        if cfg.get("model_seed") is not None:
            opts["seed"] = cfg["model_seed"]
        payload = {"model":cfg["model"],"messages":messages,"options":opts | cfg.get("sampling",{}),
                   "think":cfg["thinking"],"stream":False}
        output = cfg.get("output_format")
        if output:
            if output.get("type")=="json_object":
                payload["format"] = "json"
            elif output.get("type")=="json_schema":
                payload["format"] = output["json_schema"]["schema"]
            else:
                raise ValueError("Ollama 输出格式须声明 json_object 或 json_schema")
        return payload

    def complete(self,cfg,payload):
        return send(cfg,"/api/chat",payload)


class OpenAICompatible:
    id = "openai_compatible"

    def build(self,cfg,messages):
        check_sampling(cfg,LLAMA_OPTIONS if self.id=="llama_cpp" else COMPATIBLE_OPTIONS)
        limit_field = cfg.get("max_output_field","max_tokens")
        if limit_field not in ("max_tokens","max_completion_tokens"):
            raise ValueError("输出上限字段无效")
        payload = {"model":cfg["model"],"messages":messages,"temperature":cfg["temperature"],
                   limit_field:cfg["generate"],"stream":False} | cfg.get("sampling",{})
        if cfg.get("model_seed") is not None:
            if self.id=="dashscope":
                raise ValueError("DashScope 路由未验证全局 seed；请按路由声明采样参数")
            payload.setdefault("seed",cfg["model_seed"])
        switch = cfg.get("thinking_parameter")
        if self.id=="llama_cpp":
            payload["chat_template_kwargs"] = {"enable_thinking":cfg["thinking"]}
        elif switch=="enable_thinking" or self.id=="dashscope":
            payload["enable_thinking"] = cfg["thinking"]
        elif cfg["thinking"]:
            raise ValueError("此 OpenAI 兼容路由没有声明可用的 Thinking 开关")
        if cfg.get("output_format"):
            payload["response_format"] = cfg["output_format"]
        return payload

    def complete(self,cfg,payload):
        return send(cfg,"/chat/completions",payload)


class LlamaCpp(OpenAICompatible):
    id = "llama_cpp"

    def root(self,cfg):
        return cfg["endpoint"].rstrip("/").removesuffix("/v1")

    def count(self,cfg,messages):
        payload = {"model":cfg["model"],"messages":messages,
                   "chat_template_kwargs":{"enable_thinking":cfg["thinking"]}}
        root = self.root(cfg)
        rendered = send(cfg,"/apply-template",payload,base=root)["prompt"]
        data = send(cfg,"/tokenize",{"content":rendered,"add_special":True,"parse_special":True},base=root)
        return len(data["tokens"]),"llama_cpp_chat_template"


class DashScope(OpenAICompatible):
    id = "dashscope"


ADAPTERS = {a.id:a for a in (Ollama(),LlamaCpp(),DashScope(),OpenAICompatible())}
