"""HTTP workflow tests for the V2 workspace, with simulated inference."""
from contextlib import ExitStack
from http.server import ThreadingHTTPServer
from pathlib import Path
from shutil import copytree
from tempfile import TemporaryDirectory
from threading import Event, Thread
from time import monotonic, sleep
from unittest import TestCase
from unittest.mock import patch
from urllib.error import HTTPError
from urllib.request import Request, urlopen
import json

import lab
from src.platform_runtime.web_control import WebControl
from test_platform_config import example
from test_platform_runtime import FixtureCounter


class WebV2Tests(TestCase):
    def setUp(self):
        resources = ExitStack()
        self.addCleanup(resources.close)
        self.root = Path(resources.enter_context(TemporaryDirectory()))
        copytree(lab.ROOT / "configs", self.root / "configs")
        self.arrived, self.release = Event(), Event()
        self.addCleanup(self.release.set)

        def infer(cfg, payload):
            self.arrived.set()
            if not self.release.wait(timeout=5):
                raise TimeoutError("mock inference was not released")
            if cfg["backend"] == "llama_cpp":
                return {"choices": [{"message": {"content": '{"actions":[]}'}, "finish_reason": "stop"}],
                        "usage": {"prompt_tokens": 25, "completion_tokens": 3}}
            return {"done": True, "done_reason": "stop", "message": {"content": '{"actions":[]}', "thinking": "fixture"},
                    "prompt_eval_count": 31, "eval_count": 4}
        self.control = WebControl(self.root / "runs" / "v2", self.root / "runtime", self.root / "configs" / "examples",
                                  lab.configuration_preview, preflight=lambda engine: {"test": {"tag": {"name": "test"}}},
                                  infer=infer, counters={"A": FixtureCounter(), "B": FixtureCounter()})
        resources.enter_context(patch("lab.ROOT", self.root))
        resources.enter_context(patch("lab.RUNS", self.root / "runs"))
        resources.enter_context(patch("lab.RUNTIME_DIR", self.root / "runtime"))
        resources.enter_context(patch("lab.v2_control", return_value=self.control))
        server = resources.enter_context(ThreadingHTTPServer(("127.0.0.1", 0), lab.Handler))
        worker = Thread(target=server.serve_forever, daemon=True)
        worker.start()
        resources.callback(worker.join)
        resources.callback(server.shutdown)
        self.base = f"http://127.0.0.1:{server.server_port}"
        self.token = self.get("/api/v2/session")["token"]

    def request(self, path, obj=None, *, authorized=True):
        body = json.dumps(obj).encode() if obj is not None else None
        headers = {"X-Lab-Key": self.token} if body is not None and authorized else {}
        with urlopen(Request(self.base + path, body, headers), timeout=5) as response:
            data = response.read()
            return json.loads(data) if response.headers.get_content_type() == "application/json" else data.decode()

    def get(self, path):
        return self.request(path)

    def post(self, path, obj, **opts):
        return self.request(path, obj, **opts)

    def error(self, path, obj, code, *, authorized=True):
        with self.assertRaises(HTTPError) as error:
            self.post(path, obj, authorized=authorized)
        with error.exception as response:
            self.assertEqual(response.code, code)
            return json.load(response)

    def wait_for(self, fn):
        until = monotonic() + 4
        while monotonic() < until:
            value = fn()
            if value:
                return value
            sleep(.02)
        self.fail("web worker did not reach expected state")

    def compile(self, spec):
        return self.post("/api/compile-config", {"format": "v2", "spec": spec})

    def test_workspace_static_and_legacy_entry_are_distinct(self):
        self.assertIn("Experiment Builder", self.get("/"))
        self.assertIn('id="timeline"', self.get("/legacy"))
        self.assertIn('id="runtime-request-form"', self.get("/model-controls"))
        self.assertIn("model.ollama", self.get("/api/modules")["implementations"])

    def test_presets_conflict_and_fingerprint_are_checked(self):
        spec = example("v2-file")
        self.error("/api/v2/presets", {"spec": spec}, 403, authorized=False)
        saved = self.post("/api/v2/presets", {"spec": spec})
        spec["preset_id"] = "changed"
        edited = {"id": saved["id"], "revision": saved["revision"], "spec": spec}
        self.assertEqual(self.post("/api/v2/presets", edited)["revision"], 2)
        self.assertIn("预设已更新", self.error("/api/v2/presets", edited, 400)["error"])
        self.assertIn("重新编译", self.error("/api/v2/start", {"spec": spec, "expected_fingerprint": "old"}, 400)["error"])
        clone = self.post("/api/v2/presets", {"spec": spec})
        self.assertNotEqual(clone["id"], saved["id"])

    def test_ready_to_pause_resume_complete_and_export_frozen_heterogeneous_run(self):
        spec = example("v2-heterogeneous")
        spec["shared"]["experiment.completed_rounds"]["rounds"] = 1
        saved = self.post("/api/v2/presets", {"spec": spec})
        compiled = self.compile(spec)
        started = self.post("/api/v2/start", {"spec": spec, "expected_fingerprint": compiled["fingerprint"],
                                              "preset_ref": {"id": saved["id"], "revision": 1}})
        key = started["id"]
        self.assertTrue(self.arrived.wait(3))
        self.post("/api/v2/pause", {"id": key})
        self.release.set()
        self.wait_for(lambda: not self.get("/api/v2/runs")["job"]["active"])
        self.assertEqual(self.get("/api/v2/run?id=" + key)["status"], "paused")
        spec["agents"][0]["components"]["memory.experience"]["rounds"] = 4
        self.post("/api/v2/presets", {"id": saved["id"], "revision": 1, "spec": spec})
        self.post("/api/v2/resume", {"id": key})
        self.wait_for(lambda: not self.get("/api/v2/runs")["job"]["active"])
        data = self.get("/api/v2/run?id=" + key)
        self.assertEqual((data["status"], data["count"], data["preset_revision"]["revision"]), ("complete", 2, 1))
        a, b = data["effective"]["agents"]
        self.assertEqual(a["components"]["memory.experience"]["parameters"]["rounds"], 10)
        self.assertEqual(a["components"]["memory.experience"]["sources"]["rounds"], "agent_override.A")
        self.assertNotIn("action.file.write", b["components"])
        self.assertTrue(data["memory"])
        self.assertEqual(data["usage"]["input_tokens"], 56)
        self.assertEqual([row["backend"] for row in data["model_roles"]], ["ollama", "llama_cpp"])
        self.assertEqual(len(self.get("/api/v2/run?id=" + key + "&limit=2")["events"]), 2)
        self.assertTrue(self.get("/api/v2/export?id=" + key)["memory"])
        self.assertEqual(len(self.get("/api/v2/export?id=" + key + "&format=jsonl").splitlines()), data["last_event"])

    def test_terminate_while_a_model_response_is_pending(self):
        spec = example("v2-file")
        key = self.post("/api/v2/start", {"spec": spec, "expected_fingerprint": self.compile(spec)["fingerprint"]})["id"]
        self.assertTrue(self.arrived.wait(3))
        self.post("/api/v2/terminate", {"id": key})
        self.release.set()
        self.wait_for(lambda: not self.get("/api/v2/runs")["job"]["active"])
        self.assertEqual(self.get("/api/v2/run?id=" + key)["status"], "terminated")
        self.error("/api/v2/resume", {"id": key}, 400)

    def test_route_edit_keeps_startup_path_and_blocks_unsafe_url(self):
        spec = {"backend": "ollama", "model": "simulated", "endpoint": "http://127.0.0.1:11500"}
        self.post("/api/v2/models", {"name": "fixture", "profile": spec})
        self.assertEqual(self.get("/api/v2/models")["profiles"]["fixture"], spec)
        self.error("/api/v2/models", {"name": "cuda-gemma4", "profile": spec}, 400)
        self.error("/api/v2/models", {"name": "fixture", "profile": spec | {"endpoint": "http://outside.invalid"}}, 400)
