"""Count the text-only Gemma 4 chat input. No inference requests are issued."""
import json
import math
import re
import subprocess
from urllib.request import Request, urlopen


def render(messages, thinking):
    parts = ["<bos>"]
    for m in messages:
        role = {"assistant": "model"}.get(m["role"], m["role"])
        content = m["content"].strip()
        if role == "model":
            content = re.sub(r"<\|channel>.*?(?:<channel\|>|$)", "", content, flags=re.S).strip()
        if role == "system" and thinking:
            content = "<|think|>\n" + content
        parts.extend(("<|turn>", role, "\n", content, "<turn|>\n"))
    return "".join(parts) + "<|turn>model\n"


def features(text):
    return [len(re.findall(r"[A-Za-z]+", text)), len(re.findall(r"[A-Za-z]", text)),
            len(re.findall(r"[0-9]", text)), len(re.findall(r"[^\x00-\x7f]", text)),
            len(re.findall(r"[^\w\s]|_", text)), len(re.findall(r"\s", text))]


class Counter:
    def __init__(self, cfg, discover=True):
        self.cfg = cfg
        self.endpoint = None
        self.backend = cfg.get("backend","ollama")
        if discover and self.backend=="ollama" and cfg.get("token_model_blob"):
            self.endpoint = self.find_runner()

    def find_runner(self):
        # Only the tokenizer of the verified local GGUF may see the prompt.
        cmd = "Get-CimInstance Win32_Process -Filter \"Name='llama-server.exe'\" | Select-Object -ExpandProperty CommandLine"
        try:
            lines = subprocess.check_output(["powershell","-NoProfile","-Command",cmd],timeout=8,
                                            creationflags=subprocess.CREATE_NO_WINDOW).decode(errors="replace")
            for line in lines.splitlines():
                port = re.search(r"--port (\d+)",line)
                if port and self.cfg["token_model_blob"] in line:
                    base = "http://127.0.0.1:" + port[1]
                    with urlopen(base + "/props",timeout=2) as res:
                        if json.load(res).get("model_path","").endswith(self.cfg["token_model_blob"]):
                            return base
        except (OSError, subprocess.SubprocessError, AttributeError, ValueError):
            pass
        return None

    def count(self, messages):
        if self.backend=="llama_cpp":
            from .backends import ADAPTERS
            return ADAPTERS[self.backend].count(self.cfg,messages)
        if self.backend!="ollama" or not self.cfg.get("token_model_blob"):
            return 128+sum(32+len(m["content"].encode("utf-8")) for m in messages),"utf8_estimate"
        text = render(messages, self.cfg["thinking"])
        if self.endpoint:
            data = json.dumps({"content":text,"add_special":False,"parse_special":True}).encode()
            try:
                with urlopen(Request(self.endpoint+"/tokenize",data,{"Content-Type":"application/json"}),timeout=10) as res:
                    return len(json.load(res)["tokens"]), "gemma4_gguf_rendered"
            except (OSError, KeyError, ValueError):
                self.endpoint = None
        weights = self.cfg["token_calibration"]
        size = sum(a*b for a,b in zip(features(text),weights))
        return math.ceil(size), "calibrated_text_features"
