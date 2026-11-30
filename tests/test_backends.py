import json
import tempfile
import threading
import unittest
from pathlib import Path
from unittest.mock import patch

import lab
from src import model
from src.backends import LlamaCpp
from src.experiment import create, run, run_config
from src.report import report


def compatible_output():
    return {"model":"actual","choices":[{"message":{"content":'{"actions":[]}',
              "reasoning_content":'{"actions":[{"action":"write","path":"private"}]}'},
              "finish_reason":"stop"}],"usage":{"prompt_tokens":20,"completion_tokens":7,
              "total_tokens":27,"prompt_tokens_details":{"cached_tokens":2}},
              "timings":{"prompt_per_second":17,"predicted_per_second":12},"system_fingerprint":"build"}


class BackendTests(unittest.TestCase):
    def test_request_mapping_and_absent_fields_remain_unknown(self):
        cfg = lab.config() | {"default_model_profile":"cuda-gemma4"}
        route = model.route(cfg)
        req = model.request(route,[{"role":"user","content":"hello"}])
        self.assertEqual((req["model"],req["max_tokens"],req["temperature"]),("gemma4:12b",2048,.6))
        self.assertEqual(req["chat_template_kwargs"],{"enable_thinking":True})
        self.assertNotIn("response_format",req)
        self.assertEqual(model.request(route | {"output_format":{"type":"json_object"}},[])["response_format"],
                         {"type":"json_object"})
        output = model.normalized(route,compatible_output())
        self.assertEqual(output.content,'{"actions":[]}')
        self.assertIn("private",output.reasoning)
        self.assertEqual(output.usage["cached_tokens"],2)
        self.assertEqual(output.timings["generation_speed"],12)
        self.assertIsNone(output.usage["reasoning_tokens"])
        self.assertEqual(output.fingerprint,"build")

    def test_llama_count_uses_server_template_and_bos(self):
        cfg = model.route(lab.config() | {"default_model_profile":"cuda-gemma4"})
        with patch("src.backends.send",side_effect=[{"prompt":"rendered"},{"tokens":[1,2]}]) as send:
            self.assertEqual(LlamaCpp().count(cfg,[{"role":"user","content":"text"}]),(2,"llama_cpp_chat_template"))
        self.assertEqual(send.call_args_list[0].args[1],"/apply-template")
        self.assertEqual(send.call_args_list[1].args[2],{"content":"rendered","add_special":True,"parse_special":True})

    def test_mixed_backend_round_and_no_reasoning_leak_into_actions(self):
        cfg = run_config(lab.config(),"E01-B",{"agent_count":2,"rounds":1,
            "default_model_profile":"cuda-gemma4","agent_models":{"A":"dashscope-qwen"}})
        def infer(_cfg,path,req):
            self.assertEqual(path,"/chat/completions")
            if _cfg["backend"]=="dashscope":
                self.assertIs(req["enable_thinking"],False)
            return compatible_output()
        with tempfile.TemporaryDirectory() as tmp, patch("src.backends.LlamaCpp.count",return_value=(20,"fixture")):
            folder = create(Path(tmp),cfg,"E01-B",{})
            run(folder,threading.Event(),infer)
            data = report(folder,True)
        self.assertEqual((data["status"],data["slot"],data["executed"]),("complete",2,0))
        self.assertEqual({e["actor"]:e["backend"] for e in data["events"] if e["kind"]=="request"},
                         {"A":"dashscope","B":"llama_cpp"})
        response = next(e for e in data["events"] if e["kind"]=="response")
        self.assertEqual(response["inference"]["usage"]["cached_tokens"],2)
        self.assertEqual(response["provider_raw"],compatible_output())
        self.assertNotIn("Authorization",json.dumps(data))

    def test_unknown_routes_and_unsupported_thinking(self):
        base = lab.config()
        with self.assertRaises(ValueError):
            run_config(base,"E01-B",{"default_model_profile":"nonexistent"})
        route = model.route(base | {"default_model_profile":"compatible-example"})
        with self.assertRaises(ValueError):
            model.request(route | {"thinking":True},[])
