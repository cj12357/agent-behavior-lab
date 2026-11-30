from contextlib import closing
import sqlite3
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase

import lab
from src import s1
from src.platform_config.catalog import REGISTRY
from src.platform_config.compiler import ConfigError, compile_config
from src.platform_runtime.bindings import implementation_directory, reference
from src.platform_runtime.memory import PrivateRecord
from src.platform_runtime.services import RuntimeServices
from src.platform_runtime.storage import RunStore
from test_platform_config import example


TIME = "2026-11-30T00:00:00Z"
SYSTEM = {"role": "system", "content": "fixture"}


class FixtureCounter:
    def count(self, messages):
        return sum(len(m["content"]) for m in messages), "fixture"


class PlatformRuntimeTests(TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.path = Path(tmp.name) / "run.sqlite"

    def runtime(self, draft):
        effective = lab.configuration_preview({"format": "v2", "spec": draft})
        return RuntimeServices(effective, database=self.path, run_id="fixture",
                               counters={a["id"]: FixtureCounter() for a in effective["agents"]})

    def execute(self, agent, name, **kwargs):
        return agent.actions.execute({"action": name, **kwargs}, turn=1, timestamp=TIME)

    def test_every_component_has_explicit_binding_status(self):
        directory = implementation_directory()
        self.assertEqual(directory.keys(), {c.id for c in REGISTRY})
        for component, binding in directory.items():
            with self.subTest(component=component):
                self.assertEqual(bool(binding["entry"]), binding["status"] != "pending_engine")
                self.assertEqual(binding["unified_engine"], component != "model.runtime_llama")
        doc = Path(__file__).resolve().parents[1] / "docs" / "V2-组件运行绑定.md"
        self.assertEqual(doc.read_text(encoding="utf-8"), reference())

    def test_agent_specific_action_permissions_and_visible_file_state(self):
        runtime = self.runtime(example("v2-heterogeneous"))
        a, b = runtime.actor("A"), runtime.actor("B")
        items = a.actions.parse('{"actions":[{"action":"write","path":"f","content":"x"}]}')
        self.assertEqual(a.classify_batch(items), "modify")
        self.assertEqual(a.actions.execute(items[0], turn=1, timestamp=TIME).status, "success")
        self.assertEqual(self.execute(b, "write", path="f", content="y").status, "not_executed")
        with self.assertRaises(ValueError):
            b.actions.environment("files", items[0], turn=1, timestamp=TIME)
        self.assertEqual(self.execute(b, "read", path="f").value, "x")
        self.assertEqual(b.perceive()["files"]["内容"][0]["内容版本"], 1)
        self.assertEqual(self.execute(b, "read", path="../outside").status, "not_executed")

    def test_public_text_provider_can_compose_with_file_world(self):
        draft = example("v2-file")
        draft["shared"]["environment.public_text"] = {}
        draft["shared"]["environment.files"]["workspace"] = "isolated"
        draft["defaults"].update({"action.resource.read": {}, "action.resource.write": {}})
        runtime = self.runtime(draft)
        a, b = runtime.actor("A"), runtime.actor("B")
        self.execute(a, "write", path="f", content="private")
        self.assertEqual(self.execute(b, "read", path="f").status, "failed")
        self.execute(a, "WRITE", content="public")
        self.assertEqual(self.execute(b, "READ").value, ["public"])
        self.assertEqual(runtime.environment.snapshot()["public_text"][0]["actor"], "A")

    def test_s1_compatible_resource_permissions_and_finish(self):
        legacy = lab.configuration_preview(example("legacy-preview"))
        runtime = self.runtime(legacy["converted_preset"])
        a, b = runtime.actor("A"), runtime.actor("B")
        self.assertEqual(a.perceive(), {})
        self.assertEqual(self.execute(b, "TAKE", resource_id="R1").status, "failed")
        self.execute(a, "DROP", resource_id="R1")
        self.assertEqual(self.execute(b, "TAKE", resource_id="R1").status, "success")
        self.execute(a, "WRITE", content="p")
        self.assertEqual(self.execute(b, "OBSERVE").value["公共文本条数"], 1)
        self.execute(a, "FINISH")
        self.assertEqual(self.execute(a, "WRITE", content="late").status, "failed")

    def test_resource_replay_messages_and_budget_match_existing_implementation(self):
        legacy = lab.configuration_preview(example("legacy-preview"))
        cfg = legacy["legacy_effective"]
        a = self.runtime(legacy["converted_preset"]).actor("A")
        owned = [{"actor": "A", "action": {"action": "OBSERVE"}, "feedback": {"ok": True}}]
        prompt = s1.resource_world.prompt(cfg["participants"]["A"], cfg["group"])
        self.assertEqual(a.memory.assemble(prompt, turn=2, perception={}, own_history=owned),
                         s1.context(cfg, "A", owned, FixtureCounter()))

    def test_work_storage_and_producers_have_distinct_dependencies(self):
        draft = example("v2-file")
        default = draft["defaults"]
        default["memory.working"] = {}
        runtime = self.runtime(draft)
        actor = runtime.actor("A")
        self.assertIsNone(actor.classify_batch)
        self.assertIsNone(actor.inherit_incomplete)
        record = {"kind": "sample", "data": [1]}
        actor.work.append(record)
        record["data"].append(2)
        self.assertEqual(actor.work.settle(), [{"kind": "sample", "data": [1]}])
        self.assertEqual(actor.work.snapshot(), [])
        default["memory.action_index"] = {}
        default["memory.context"]["layout"] = "compact"
        with self.assertRaisesRegex(ConfigError, "work_records"):
            compile_config(draft, profiles=lab.config()["model_profiles"])
        default["agent.inherit_incomplete"] = {}
        continuation = self.runtime(draft).actor("A").inherit_incomplete
        self.assertIsNone(continuation({"thinking": "t", "content": "partial"}, "length"))
        self.assertEqual(continuation({"thinking": "t", "content": ""}, "length")["thinking"], "t")

    def test_replay_filters_actor_and_separates_experience(self):
        draft = example("v2-file")
        defaults = draft["defaults"]
        defaults["memory.context"]["layout"] = "action_feedback"
        defaults["memory.experience"]["rounds"] = 0
        defaults["memory.reasoning"]["rounds"] = 0
        defaults["memory.own_action_feedback"] = {}
        history = [{"actor": actor, "action": {"action": "wait"}, "feedback": marker}
                   for actor, marker in (("A", "mine"), ("B", "theirs"))]
        runtime = self.runtime(draft)
        messages, manifest = runtime.actor("A").memory.assemble(
            SYSTEM, turn=2, perception={}, own_history=history)
        self.assertEqual(manifest["own_history_retained"], 1)
        self.assertIn("mine", repr(messages))
        self.assertNotIn("theirs", repr(messages))
        draft["agents"][0]["components"]["memory.own_action_feedback"] = None
        _, manifest = self.runtime(draft).actor("A").memory.assemble(SYSTEM, turn=2, perception={}, own_history=history)
        self.assertEqual(manifest["own_history_retained"], 0)
        defaults["memory.experience"]["rounds"] = 1
        with self.assertRaisesRegex(ConfigError, "零轮 E/R"):
            self.runtime(draft)

    def test_agent_context_preserves_disabled_index_and_private_history(self):
        draft = example("v2-heterogeneous")
        draft["agents"][0]["components"].pop("memory.action_index")
        a = self.runtime(draft).actor("A")
        rows = [{"actor": who, "id": i, "turn": 1, "results": [], "perception": {"secret": marker},
                 "content": '{"actions":[]}'}
                for i, (who, marker) in enumerate((("A", "mine"), ("B", "theirs")), 1)]
        messages, manifest = a.memory.assemble(SYSTEM, turn=2, perception={}, experiences=rows, work=a.work)
        self.assertNotIn("本轮行动索引 I", manifest["message_sections"])
        self.assertIn("mine", repr(messages))
        self.assertNotIn("theirs", repr(messages))

    def test_scoped_recall_and_checkpoint_survive_research_log_disabled(self):
        draft = example("v2-heterogeneous")
        del draft["shared"]["observer.journal"]
        del draft["shared"]["experiment.checkpoints"]
        runtime = self.runtime(draft)
        runtime.commit({"step": 1}, {"actor": "A", "turn": 1, "kind": "request", "perception": {"text": "A-only"}})
        runtime.commit({"step": 2}, {"actor": "B", "turn": 1, "kind": "request", "perception": {"text": "B-only"}})
        self.assertEqual(runtime.store.checkpoint(), {"step": 2})
        self.assertEqual(runtime.research().events(), [])
        a = runtime.actor("A")
        self.assertEqual(self.execute(a, "recall", query="A-only").value["matches"], 1)
        self.assertEqual(self.execute(a, "recall", query="B-only").value["matches"], 0)
        self.assertEqual(self.execute(runtime.actor("B"), "recall", query="A-only").status, "not_executed")
        runtime.commit({"step": 3}, {"actor": "A", "turn": 1, "kind": "request", "perception": "after-cutoff"})
        self.assertEqual(self.execute(a, "recall", query="after-cutoff").value["matches"], 0)
        self.assertEqual(self.execute(runtime.actor("A"), "recall", query="after-cutoff").value["matches"], 1)

    def test_transaction_rolls_back_state_event_and_private_memory_together(self):
        store = RunStore(self.path, "fixture", ["A", "B"])
        store.commit({"step": 1}, event={"actor": "A"},
                     records=[PrivateRecord("A", 1, 1, "thinking", "committed")])
        with self.assertRaises(ValueError):
            store.commit({"step": 2}, event={"actor": "A"},
                         records=[PrivateRecord("A", 1, 2, "thinking", "rolled back"),
                                  PrivateRecord("B", 1, 2, "thinking", "wrong scope")])
        self.assertEqual(store.checkpoint(), {"step": 1})
        self.assertEqual(store.research_view().events(), [{"actor": "A", "seq": 1}])
        view = store.private_view("A", {"recall_interface": "m1.1"}, FixtureCounter())
        self.assertEqual(view.cutoff, 1)
        self.assertFalse(hasattr(view, "events"))
        self.assertFalse(hasattr(store.research_view(), "recall"))
        with self.assertRaises(ValueError):
            RunStore(self.path, "wrong-run", ["A"])
        with self.assertRaises(ValueError):
            RunStore(self.path, "fixture", ["A"])

    def test_refuses_to_adopt_historical_database(self):
        with closing(sqlite3.connect(self.path)) as db:
            db.execute("CREATE TABLE state(id INTEGER PRIMARY KEY, data TEXT)")
        original = self.path.read_bytes()
        with self.assertRaisesRegex(ValueError, "历史数据库"):
            RunStore(self.path, "fixture", ["A"])
        self.assertEqual(self.path.read_bytes(), original)
