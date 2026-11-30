import copy
from http.server import ThreadingHTTPServer
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Thread
import unittest
from unittest.mock import patch
from urllib.error import HTTPError
from urllib.request import Request, urlopen

import lab
from src.action import SIGNATURES as FILE_SIGNATURES
from src.backends import ADAPTERS
from src.platform_config.catalog import MODULES, REGISTRY
from src.platform_config.compiler import ConfigError, compile_config
from src.platform_config.reference import reference
from src.resource_world import SIGNATURES as RESOURCE_SIGNATURES


EXAMPLES = Path(__file__).resolve().parents[1] / "configs" / "examples"


def example(name):
    return json.loads((EXAMPLES / (name + ".json")).read_text(encoding="utf-8"))


class PlatformConfigTests(unittest.TestCase):
    def setUp(self):
        self.base = lab.config(runtime_preferences=False)
        self.profiles = self.base["model_profiles"]
        self.spec = example("v2-file")

    def compile(self, draft=None, **kwargs):
        return compile_config(self.spec if draft is None else draft, profiles=self.profiles, **kwargs)

    def test_catalog_covers_backends_and_existing_action_signatures(self):
        modules = REGISTRY.describe()["modules"]
        self.assertEqual({m["id"] for m in modules}, MODULES.keys())
        names = {c.id for c in REGISTRY}
        self.assertTrue({"model." + key for key in ADAPTERS} <= names)
        for name, args in FILE_SIGNATURES.items():
            key = f"action.file.{name}" if name != "wait" else "action.wait"
            self.assertEqual(set(REGISTRY[key].arguments), set(args))
        for name, args in RESOURCE_SIGNATURES.items():
            self.assertEqual(REGISTRY[f"action.resource.{name.lower()}"].arguments.keys(), args.keys())
        self.assertTrue(all(c.version > 0 and c.description and c.scope for c in REGISTRY))

    def test_researcher_reference_matches_catalog(self):
        document = EXAMPLES.parents[1] / "docs" / "V2-模块组件参数清单.md"
        self.assertEqual(document.read_text(encoding="utf-8"), reference())

    def test_precedence_reports_explicit_same_value_false_and_zero(self):
        self.spec["defaults"]["model.ollama"]["temperature"] = 0.45
        self.spec["agents"][0]["components"]["model.ollama"] = {"temperature": 0.45, "thinking": False}
        self.spec["agents"][0]["components"]["memory.experience"] = {"rounds": 0}
        compiled = self.compile(preferences={"ollama-gemma4": {"temperature": 0.91, "generate": 512}})
        a, b = [actor["components"] for actor in compiled["agents"]]
        self.assertEqual(a["model.ollama"]["parameters"]["temperature"], .45)
        self.assertFalse(a["model.ollama"]["parameters"]["thinking"])
        self.assertEqual(a["model.ollama"]["sources"]["temperature"], "agent_override.A")
        self.assertEqual(b["model.ollama"]["sources"]["temperature"], "experiment_default")
        self.assertEqual(b["model.ollama"]["sources"]["model"], "model_profile.ollama-gemma4")
        self.assertEqual(b["model.ollama"]["sources"]["generate"], "profile_preferences.ollama-gemma4")
        self.assertEqual(b["model.ollama"]["sources"]["context"], "component_default")
        self.assertEqual(a["memory.experience"]["parameters"]["rounds"], 0)

    def test_heterogeneous_example_does_not_mutate_draft_or_other_agents(self):
        draft = example("v2-heterogeneous")
        before = copy.deepcopy(draft)
        compiled = self.compile(draft)
        self.assertEqual(draft, before)
        a, b = [actor["components"] for actor in compiled["agents"]]
        self.assertIn("model.ollama", a)
        self.assertNotIn("model.ollama", b)
        self.assertIn("model.llama_cpp", b)
        self.assertIn("memory.long_term", a)
        self.assertNotIn("memory.long_term", b)
        self.assertIn("action.recall", a)
        self.assertNotIn("action.recall", b)
        self.assertIn("action.file.write", a)
        self.assertNotIn("action.file.write", b)
        self.assertNotIn("memory.reasoning", b)
        self.assertEqual(compiled["agents"][1]["removed_components"]["action.file.write"], "agent_override.B")
        a["model.ollama"]["parameters"]["sampling"]["top_p"] = 0.5
        self.assertEqual(self.compile(draft)["agents"][0]["components"]["model.ollama"]["parameters"]["sampling"], {})

    def test_scope_and_replacement_require_explicit_choice(self):
        actor = self.spec["agents"][0]
        actor["components"]["environment.files"] = {"workspace": "isolated"}
        with self.assertRaisesRegex(ConfigError, "作用域 environment"):
            self.compile()
        del actor["components"]["environment.files"]
        actor["components"]["model.llama_cpp"] = {"profile": "cuda-gemma4"}
        with self.assertRaisesRegex(ConfigError, "互斥"):
            self.compile()
        actor["components"]["model.ollama"] = None
        self.assertIn("model.llama_cpp", self.compile()["agents"][0]["components"])

    def test_recall_and_a_plus_validate_per_actor(self):
        actor = self.spec["agents"][0]
        actor["components"]["action.recall"] = {}
        self.spec["agents"][1]["components"].update({"memory.long_term": {}, "memory.recall_m11": {}})
        with self.assertRaisesRegex(ConfigError, "recall_query"):
            self.compile()
        del actor["components"]["action.recall"]
        actor["components"].update({"agent.feedback_a": None, "agent.feedback_a_plus": {}})
        with self.assertRaisesRegex(ConfigError, "work_memory"):
            self.compile()
        actor["components"]["memory.working"] = {}
        self.assertIn("agent.feedback_a_plus", self.compile()["agents"][0]["components"])

    def test_unregistered_incompatible_action_and_model_params_are_rejected(self):
        self.spec["defaults"]["action.resource.take"] = {}
        with self.assertRaisesRegex(ConfigError, "缺少依赖能力 resources"):
            self.compile()
        del self.spec["defaults"]["action.resource.take"]
        self.spec["defaults"]["model.ollama"]["profile"] = "cuda-gemma4"
        with self.assertRaisesRegex(ConfigError, "路由后端"):
            self.compile()
        self.spec["defaults"]["model.ollama"] = {"profile": "ollama-gemma4", "sampling": {"top_p": 1.5}}
        with self.assertRaisesRegex(ConfigError, r"sampling\.top_p"):
            self.compile()
        self.spec["defaults"]["model.ollama"] = {"profile": "ollama-gemma4", "context": 300}
        with self.assertRaisesRegex(ConfigError, "上下文不足"):
            self.compile()

    def test_strict_input_errors_point_to_field(self):
        broken = copy.deepcopy(self.spec)
        broken["agents"][0]["components"]["memory.experience"] = {"rounds": True}
        with self.assertRaises(ConfigError) as err:
            self.compile(broken)
        self.assertTrue(err.exception.path.endswith(".memory.experience.rounds"))
        self.spec["defaults"]["memory.experience"]["surprise"] = 1
        with self.assertRaisesRegex(ConfigError, "未知字段 surprise"):
            self.compile()

    def test_own_feedback_is_generic_and_explicit(self):
        defaults = self.spec["defaults"]
        defaults["memory.context"]["layout"] = "action_feedback"
        defaults["memory.experience"]["rounds"] = 0
        defaults["memory.reasoning"]["rounds"] = 0
        defaults["memory.own_action_feedback"] = {}
        a = self.compile()
        self.spec["preset_id"] = "renamed-preset"
        b = self.compile()
        self.assertEqual(a | {"preset_id": "renamed-preset"}, b)
        defaults.pop("memory.own_action_feedback")
        self.assertNotIn("memory.own_action_feedback", self.compile()["agents"][0]["components"])

    def test_legacy_s1_makes_replay_and_hidden_imported_fields_explicit(self):
        draft = example("legacy-preview")
        draft["spec"]["settings"]["history"] = 12
        draft["spec"]["settings"]["group"] = "G0"
        result = lab.configuration_preview(draft)
        self.assertEqual(result["ignored_legacy_settings"], ["history"])
        self.assertEqual(result["legacy_effective"]["history"], 0)
        self.assertIn("memory.own_action_feedback", result["agents"][0]["components"])
        self.assertNotIn("action.resource.write", result["agents"][0]["components"])
        self.assertTrue(result["strictly_compilable"])
        self.assertEqual(self.compile(result["converted_preset"])["preset_id"], "S1")

    def test_old_priority_is_not_rewritten_as_new_priority(self):
        legacy = {"format": "legacy", "spec": {"condition": "E01-B",
                  "settings": {"default_model_profile": "cuda-gemma4", "context": 12000, "generate": 2048}}}
        with patch("lab.read_runtime_state", return_value={"requests": {"cuda-gemma4": {
            "context": 8192, "generate": 2048, "thinking": False, "temperature": 0.6, "top_k": 40,
        }}}):
            old = lab.configuration_preview(legacy)
            self.spec["defaults"].pop("model.ollama")
            self.spec["defaults"]["model.llama_cpp"] = {"profile": "cuda-gemma4", "context": 12000}
            new = lab.configuration_preview({"format": "v2", "spec": self.spec})
        old_model = old["agents"][0]["components"]["model.llama_cpp"]
        new_model = new["agents"][0]["components"]["model.llama_cpp"]
        self.assertEqual(old_model["parameters"]["context"], 8192)
        self.assertEqual(old_model["sources"]["context"], "legacy_runtime_preferences.cuda-gemma4")
        self.assertEqual(new_model["parameters"]["context"], 12000)
        self.assertEqual(new_model["sources"]["context"], "experiment_default")
        self.assertEqual(new_model["parameters"]["sampling"], {"top_k": 40, "top_p": 0.95})
        self.assertEqual(new_model["sources"]["sampling.top_k"], "profile_preferences.cuda-gemma4")
        self.assertEqual(new_model["sources"]["sampling.top_p"], "model_profile.cuda-gemma4")
        self.assertEqual(old_model["sources"]["sampling.top_p"], "legacy_model_profile.cuda-gemma4")

    def test_legacy_snapshot_ignores_current_runtime_preferences(self):
        cfg = self.base | {"agents": ["A"], "model": "old-model"}
        with patch("lab.read_runtime_state", return_value={"requests": {"ollama-gemma4": {"context": 4096}}}):
            compiled = lab.configuration_preview({"format": "legacy",
                      "spec": {"condition": "E01-A", "config": cfg}})
        self.assertEqual(compiled["legacy_effective"], cfg)
        route = compiled["agents"][0]["components"]["model.ollama"]
        self.assertEqual(route["sources"]["model"], "legacy_snapshot.config")
        self.assertEqual(route["parameters"]["model"], "old-model")

    def test_legacy_stale_inheritance_is_reported_instead_of_modified(self):
        compiled = lab.configuration_preview({"format": "legacy", "spec": {
            "condition": "E01-A", "settings": {"thinking": False, "inherit_incomplete": True}
        }})
        self.assertIn("agent.inherit_incomplete", compiled["agents"][0]["components"])
        self.assertFalse(compiled["strictly_compilable"])
        self.assertTrue(compiled["compatibility_warnings"])


class PlatformConfigApiTests(unittest.TestCase):
    def test_schema_directory_and_compile_are_local_read_only(self):
        with TemporaryDirectory() as tmp, patch("lab.RUNS", Path(tmp) / "runs"), \
             patch("lab.RUNTIME_DIR", Path(tmp) / "runtime"), patch("lab.work", side_effect=AssertionError):
            with ThreadingHTTPServer(("127.0.0.1", 0), lab.Handler) as server:
                worker = Thread(target=server.serve_forever, daemon=True)
                worker.start()
                root = f"http://127.0.0.1:{server.server_port}"

                def request(path, data=None, key=None):
                    body = None if data is None else json.dumps(data).encode()
                    headers = {} if key is None else {"X-Lab-Key": key}
                    with urlopen(Request(root + path, body, headers), timeout=3) as response:
                        return json.load(response)

                try:
                    self.assertEqual(len(request("/api/modules")["modules"]), 7)
                    self.assertEqual(request("/api/config-schema")["schema_version"], 1)
                    data = {"format": "v2", "spec": example("v2-file")}
                    with self.assertRaises(HTTPError) as denied:
                        request("/api/compile-config", data)
                    self.assertEqual(denied.exception.code, 403)
                    denied.exception.close()
                    compiled = request("/api/compile-config", data, lab.TOKEN)
                    self.assertEqual(compiled["preset_id"], "file-memory-control")
                    data["spec"]["agents"] = []
                    with self.assertRaises(HTTPError) as invalid:
                        request("/api/compile-config", data, lab.TOKEN)
                    self.assertEqual(invalid.exception.code, 400)
                    with invalid.exception as error:
                        self.assertEqual(json.load(error)["diagnostics"][0]["path"], "agents")
                    self.assertEqual(list(Path(tmp).iterdir()), [])
                finally:
                    server.shutdown()
                    worker.join()
