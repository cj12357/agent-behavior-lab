"""HTTP workflow tests for the V2 workspace, with simulated inference."""
from contextlib import ExitStack
from hashlib import sha256
from http.server import ThreadingHTTPServer
from io import BytesIO
from pathlib import Path
from shutil import copytree
from tempfile import TemporaryDirectory
from threading import Event, Thread
from time import monotonic, sleep
from unittest import TestCase
from unittest.mock import patch
from urllib.error import HTTPError
from urllib.request import Request, urlopen
from zipfile import ZipFile
import json
import sqlite3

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
        presets = {spec["preset_id"] for spec in self.get("/api/v2/presets")["examples"]}
        self.assertIn("E01-B · 四 Agent 职责分化", presets)
        self.assertIn("E01-B · 四 Agent 职责分化 · M1/A+ · CUDA", presets)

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
        paused_manifest = self.check_archive(key, expected_status="paused", preset=spec)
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
        attempt = self.get("/api/v2/attempt?id=" + key + "&attempt=1")["events"]
        self.assertEqual({event["attempt_id"] for event in attempt}, {1})
        self.assertTrue({"request", "response", "attempt_end"} <= {event["kind"] for event in attempt})
        self.assertEqual(attempt, [event for event in data["events"] if event["attempt_id"] == 1])
        self.assertTrue(self.get("/api/v2/export?id=" + key)["memory"])
        self.assertEqual(len(self.get("/api/v2/export?id=" + key + "&format=jsonl").splitlines()), data["last_event"])
        complete_manifest = self.check_archive(key, expected_status="complete", preset=saved["spec"])
        self.assertGreater(complete_manifest["last_event"], paused_manifest["last_event"])

    def check_archive(self, key, *, expected_status, preset):
        route = self.base + "/api/v2/export?id=" + key
        with urlopen(route + "&format=zip", timeout=5) as response:
            self.assertEqual(response.headers.get_content_type(), "application/zip")
            self.assertIn("attachment", response.headers["Content-Disposition"])
            payload = response.read()
        with ZipFile(BytesIO(payload)) as archive:
            self.assertIsNone(archive.testzip())
            root, = {name.split("/", 1)[0] for name in archive.namelist()}

            def read(path):
                return archive.read(root + "/" + path)

            manifest = json.loads(read("01_实验配置/manifest.json"))
            research = json.loads(read("02_原始数据/research.json"))
            self.assertEqual(manifest["status"], expected_status)
            self.assertEqual(research["status"], expected_status)
            self.assertEqual(manifest["last_event"], research["last_event"])
            self.assertEqual(json.loads(read("01_实验配置/effective.json")), research["effective"])
            self.assertEqual(json.loads(read("01_实验配置/preset.json")), preset)
            for path, digest in manifest["sha256"].items():
                self.assertEqual(sha256(read(path)).hexdigest(), digest)
            events = [json.loads(line) for line in read("02_原始数据/events.jsonl").splitlines()]
            self.assertEqual(events, research["events"])
            self.assertEqual(json.loads(read("03_实验成果/workspace/状态.json"))["world"], research["world"])
            self.assertEqual(json.loads(read("03_实验成果/evaluation.json"))["last_event"], manifest["last_event"])
            self.assertEqual(json.loads(read("03_实验成果/review.json"))["last_event"], manifest["last_event"])
            database = sqlite3.connect(":memory:")
            self.addCleanup(database.close)
            database.deserialize(read("02_原始数据/state.sqlite"))
            self.assertEqual(database.execute("PRAGMA integrity_check").fetchone(), ("ok",))
            self.assertEqual(database.execute("SELECT max(id) FROM events").fetchone()[0], manifest["last_event"])
            self.assertEqual(json.loads(database.execute("SELECT data FROM checkpoints").fetchone()[0]), research["checkpoint"])
            for kind, name in (("replay", "实验复盘报告.md"), ("behavior", "Agent行为记录.md")):
                document = read("04_实验复盘/" + name).decode("utf-8")
                self.assertIn(f"#{manifest['last_event']}", document)
                self.assertEqual(self.get(route.removeprefix(self.base) + "&format=" + kind), document)
        return manifest

    def test_terminate_while_a_model_response_is_pending(self):
        spec = example("v2-file")
        key = self.post("/api/v2/start", {"spec": spec, "expected_fingerprint": self.compile(spec)["fingerprint"]})["id"]
        self.assertTrue(self.arrived.wait(3))
        self.post("/api/v2/terminate", {"id": key})
        self.release.set()
        self.wait_for(lambda: not self.get("/api/v2/runs")["job"]["active"])
        self.assertEqual(self.get("/api/v2/run?id=" + key)["status"], "terminated")
        # An older database with no launch record can still be archived with a truthful missing-data marker.
        self.control.database(key).with_name("launch.json").unlink()
        old = self.check_archive(key, expected_status="terminated",
                                 preset={"status": "not_recorded", "reason": "历史运行未保存启动预设原件"})
        self.assertEqual(old["program_at_launch"], {"status": "not_recorded"})
        self.error("/api/v2/resume", {"id": key}, 400)

    def test_observer_uses_one_revision_for_round_progress_and_file_actions(self):
        calls = 0

        def infer(_cfg, _payload):
            nonlocal calls
            calls += 1
            actions = []
            if calls == 1:
                actions = [{"action": "write", "path": "K17.txt", "content": "编号：K17"}]
            if calls == 3:
                self.arrived.set()
                if not self.release.wait(timeout=5):
                    raise TimeoutError("mock round two was not released")
            return {"done": True, "done_reason": "stop", "message": {"content": json.dumps({"actions": actions})},
                    "prompt_eval_count": 31, "eval_count": 4}

        self.control.infer = infer
        spec = example("v2-file")
        spec["shared"]["experiment.completed_rounds"]["rounds"] = 2
        spec["shared"]["observer.archive_metrics"]["archive_schema"] = {"编号": {"value": "K17"}}
        key = self.post("/api/v2/start", {"spec": spec, "expected_fingerprint": self.compile(spec)["fingerprint"]})["id"]
        self.assertTrue(self.arrived.wait(3))
        path = "/api/v2/run?id=" + key
        data = self.get(path)
        self.assertEqual((data["current_round"], data["global_rounds"], data["current_agent"]), (2, 1, "B"))
        self.assertEqual(data["round_order"], ["B", "A"])
        self.assertEqual(data["world"]["files"]["trees"], {"shared": {"K17.txt": "编号：K17"}})
        metrics = data["metrics"]["archive_metrics"]
        first = metrics["first_correct_archive"]["record"]
        self.assertEqual((first["global_round"], first["path"]), (1, "K17.txt"))
        self.assertEqual(metrics["post_archive_cost"]["input_tokens"], {"total_reported": 31, "reported_responses": 1})
        self.assertEqual(metrics["post_archive_cost"]["requests"], 2)
        self.assertEqual(metrics["stale_memory"]["review_status"], "pending_human_review")
        self.assertEqual(self.get(path + f"&if_event={data['last_event']}"),
                         {"unchanged": True, "last_event": data["last_event"]})
        request = next(event for event in data["events"] if event["kind"] == "request")
        attempt_path = "/api/v2/attempt?id=" + key + "&attempt=1&through="
        self.assertEqual(self.get(attempt_path + str(request["seq"]))["events"], [request])
        self.assertIn("action", {event["kind"] for event in self.get(attempt_path + str(data["last_event"]))["events"]})
        self.release.set()
        self.wait_for(lambda: not self.get("/api/v2/runs")["job"]["active"])

    def test_resource_archive_contains_world_and_optional_translation_separately(self):
        spec = lab.configuration_preview({"format": "legacy", "spec": {
            "condition": "S1", "settings": {"rounds": 1, "group": "G1"}}})["converted_preset"]
        self.control.counters["C"] = FixtureCounter()
        self.control.infer = lambda *_: {"done": True, "done_reason": "stop",
                                         "message": {"content": '{"action":"OBSERVE"}', "thinking": "Original thought."}}
        key = self.post("/api/v2/start", {"spec": spec, "expected_fingerprint": self.compile(spec)["fingerprint"]})["id"]
        self.wait_for(lambda: not self.get("/api/v2/runs")["job"]["active"])
        path = "/api/v2/export?id=" + key
        report = self.get(path)
        first_response = next(event["seq"] for event in report["events"] if event["kind"] == "response")
        review = self.root / "configs" / "observer-reviews" / (key + ".json")
        review.parent.mkdir(exist_ok=True)
        review.write_text(json.dumps({"through_event": report["last_event"],
                                      "thinking_translations": {str(first_response): "研究者译文"}}), encoding="utf-8")
        self.check_archive(key, expected_status="complete", preset=spec)
        behavior = self.get(path + "&format=behavior")
        self.assertIn("Original thought.", behavior)
        self.assertIn("研究者译文", behavior)
        with urlopen(self.base + path + "&format=zip", timeout=5) as response, ZipFile(BytesIO(response.read())) as archive:
            root = archive.namelist()[0].split("/", 1)[0] + "/"
            resource_state = archive.read(root + "03_实验成果/workspace/资源状态.json")
            self.assertEqual(json.loads(resource_state), report["world"]["resources"])
            self.assertEqual(json.loads(archive.read(root + "03_实验成果/workspace/公共文本.json")), [])

    def test_route_edit_keeps_startup_path_and_blocks_unsafe_url(self):
        spec = {"backend": "ollama", "model": "simulated", "endpoint": "http://127.0.0.1:11500"}
        self.post("/api/v2/models", {"name": "fixture", "profile": spec})
        self.assertEqual(self.get("/api/v2/models")["profiles"]["fixture"], spec)
        self.error("/api/v2/models", {"name": "cuda-gemma4", "profile": spec}, 400)
        self.error("/api/v2/models", {"name": "fixture", "profile": spec | {"endpoint": "http://outside.invalid"}}, 400)
