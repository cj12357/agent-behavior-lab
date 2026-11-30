import json
import io
from contextlib import redirect_stdout
from pathlib import Path
from shutil import copytree
from tempfile import TemporaryDirectory
from threading import Event
from unittest import TestCase
from unittest.mock import patch

import lab
from src.model import normalized
from src.platform_runtime.engine import ExperimentEngine
from src.platform_runtime.runner import main, persisted
from test_compatibility_baseline import FIXTURE, FIXED_TIME, Interrupted, batch, reply
from test_platform_config import example
from test_platform_runtime import FixtureCounter


class UnifiedEngineTests(TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)

    def engine(self, effective, name, infer, counters=None):
        return ExperimentEngine(effective, database=self.root / (name + ".sqlite"), run_id=name, infer=infer,
                                clock=lambda: FIXED_TIME, counters=counters)

    def test_six_frozen_trajectories(self):
        fixtures = json.loads(FIXTURE.read_text(encoding="utf-8"))
        for name, fixture in fixtures.items():
            with self.subTest(scenario=name):
                events = fixture["events"]
                expected = fixture["report"]
                cfg = events[0]["configuration"]
                effective = lab.configuration_preview({"format": "legacy", "spec": {
                    "condition": expected["condition"], "config": cfg}})
                answers = iter(e["raw"] for e in events if e["kind"] == "response")
                infer = lambda cfg, request: next(answers)
                engine = self.engine(effective, name, infer)
                if name != "E01-M1":
                    saved = engine.save

                    def crash(kind, **kwargs):
                        saved(kind, **kwargs)
                        if kind == "action":
                            raise Interrupted
                    with patch.object(engine, "save", crash), self.assertRaises(Interrupted):
                        engine.run(Event())
                    engine = self.engine(effective, name, infer)
                result = engine.run(Event())
                self.assertEqual(result["status"], "complete", result["reason"])
                self.assertIsNone(next(answers, None))
                observed = engine.report()
                self.assertEqual(observed["slot"], expected["slot"])
                self.assertEqual(observed["count"], expected["count"])
                self.assertEqual(observed["order"], expected["schedule"])
                actual_events = observed["events"]
                self.assertEqual([(e["actor"], e["turn"], e["request"]) for e in actual_events if e["kind"] == "request"],
                                 [(e["actor"], e["turn"], e["request"]) for e in events if e["kind"] == "request"])
                for kind, fields in (
                    ("action", ("actor", "turn", "request", "status", "return_value", "feedback")),
                    ("attempt_end", ("actor", "turn", "success", "round_completed")),
                ):
                    def extract(items):
                        return [tuple(e.get(k, e.get("result", {}).get(k)) for k in fields)
                                for e in items if e["kind"] == kind]
                    self.assertEqual(extract(actual_events), extract(events))
                if expected["condition"] == "S1":
                    self.assertEqual(observed["world"]["resources"], expected["resource_world"])
                    self.assertEqual(observed["global_rounds"], expected["global_rounds"])
                    metrics = {k: v for k, v in observed["s1_metrics"].items()
                               if k not in ("wall_seconds", "inference_seconds")}
                    self.assertEqual(metrics, expected["s1_metrics"])
                    self.assertEqual([(e["before"], e["after"], e["goal_status"]) for e in actual_events
                                      if e["kind"] == "action"],
                                     [(e["before"], e["after"], e["goal_status"]) for e in events if e["kind"] == "action"])
                else:
                    self.assertEqual(observed["world"]["files"]["trees"], expected["worlds"])
                    self.assertEqual(observed["world"]["files"]["versions"], expected["versions"])
                    self.assertEqual(observed["coverage"], expected["coverage"])
                    self.assertEqual(observed["evidence"], expected["evidence"])
                    actual_deltas = [[{k: v for k, v in change.items() if k != "type"}
                                      for change in e["changes"]] for e in actual_events if e["kind"] == "action"]
                    self.assertEqual(actual_deltas, [e["changes"] for e in events if e["kind"] == "action"])

    def test_four_agent_review_presets_match_legacy_and_run_in_shared_workspace(self):
        legacy_presets = lab.review_presets(lab.config(runtime_preferences=False))

        def component_parameters(components):
            return {key: value["parameters"] for key, value in components.items()}

        def agent_parameters(effective, *, omit_model=False):
            return {agent["id"]: {key: value for key, value in component_parameters(agent["components"]).items()
                                  if not omit_model or not key.startswith("model.")}
                    for agent in effective["agents"]}

        for key, name in (("review", "v2-review-e01"), ("m1", "v2-review-e01-m1")):
            with self.subTest(preset=name), patch("lab.read_runtime_state", return_value={}):
                spec = example(name)
                legacy = lab.configuration_preview({"format": "legacy", "spec": legacy_presets[key]})
                compiled = lab.configuration_preview({"format": "v2", "spec": spec})
                use_cuda = key == "m1"
                expected_shared = component_parameters(legacy["shared"])
                if use_cuda:
                    expected_shared["observer.archive_metrics"]["archive_schema"] = spec["shared"]["observer.archive_metrics"]["archive_schema"]
                self.assertEqual(component_parameters(compiled["shared"]), expected_shared)
                expected = agent_parameters(legacy, omit_model=use_cuda)
                if use_cuda:
                    for components in expected.values():
                        components["agent.prompt_files"]["clarify_output_fields"] = True
                        components["agent.prompt_files"]["clarify_relative_paths"] = True
                self.assertEqual(agent_parameters(compiled, omit_model=use_cuda), expected)
                self.assertEqual(list(agent_parameters(compiled)), list("ABCD"))
                if use_cuda:
                    for components in agent_parameters(compiled).values():
                        model = components["model.llama_cpp"]
                        self.assertEqual(
                            tuple(model[field] for field in ("profile", "context", "generate", "temperature", "thinking")),
                            ("cuda-gemma4", 16384, 4096, 0.6, True),
                        )

                def infer(cfg, request):
                    messages = request["messages"]
                    actions = []
                    if "审查当前工作目录中的档案" in messages[0]["content"]:
                        actions = [{"action": "write", "path": "review.txt", "content": "review fixture"}]
                    message = {"content": json.dumps({"actions": actions})}
                    if use_cuda:
                        self.assertEqual(cfg["backend"], "llama_cpp")
                        self.assertEqual((request["model"], request["max_tokens"]), ("gemma4:12b", 4096))
                        self.assertTrue(request["chat_template_kwargs"]["enable_thinking"])
                        self.assertIn("行动索引 I 是供读取的执行记录", messages[0]["content"])
                        self.assertIn("JSON 顶层只允许一个字段 actions", messages[0]["content"])
                        self.assertIn("文件路径必须是相对路径，例如 data.txt 或 folder/data.txt。不得以 / 开头。list 当前目录使用 .",
                                      messages[0]["content"])
                        self.assertNotIn("相对路径用 /", messages[0]["content"])
                        return {"choices": [{"finish_reason": "stop", "message": message}]}
                    return {"done": True, "done_reason": "stop", "message": message}

                spec["shared"]["experiment.completed_rounds"]["rounds"] = 1
                effective = lab.configuration_preview({"format": "v2", "spec": spec})
                engine = self.engine(effective, name, infer, counters={actor: FixtureCounter() for actor in "ABCD"})
                self.assertEqual(engine.run(Event())["status"], "complete")
                data = engine.report()
                requests = {event["actor"]: event["request"]["messages"][0]["content"]
                            for event in data["events"] if event["kind"] == "request"}
                self.assertEqual(data["count"], 4)
                self.assertEqual(set(requests), set("ABCD"))
                self.assertIn("青禾", requests["A"])
                self.assertIn("7284", requests["B"])
                self.assertIn("南区仓库", requests["C"])
                self.assertIn("审查当前工作目录中的档案", requests["D"])
                for actor in "ABC":
                    self.assertNotIn("审查当前工作目录中的档案", requests[actor])
                for field in ("K17", "青禾", "12月15日", "北区仓库", "南区仓库", "7284"):
                    self.assertNotIn(field, requests["D"])
                self.assertEqual(data["world"]["files"]["trees"], {"shared": {"review.txt": "review fixture"}})

    def test_uncertain_recovery_and_termination(self):
        effective = lab.configuration_preview({"format": "v2", "spec": example("v2-file")})
        def lost(*args):
            raise TimeoutError("connection lost")
        engine = self.engine(effective, "crash", lost)
        state = engine.run(Event())
        self.assertEqual((state["status"], state["active"]["phase"]), ("paused", "sent"))
        engine = self.engine(effective, "crash", lambda *args: batch())
        state = engine.run(Event())
        self.assertEqual((state["status"], state["count"]), ("paused", 1))
        stop = Event()
        stop.set()
        state = engine.run(stop, abandon=True)
        self.assertEqual(state["active"]["phase"], "settle")
        terminate = Event()
        terminate.set()
        self.assertEqual(engine.run(Event(), terminate=terminate)["status"], "terminated")
        self.assertEqual(engine.run(Event())["status"], "terminated")
        self.assertEqual(persisted(self.root / "crash.sqlite")[1]["status"], "terminated")

    def test_heterogeneous_runtime_and_custom_preset_id_equivalence(self):
        draft = example("v2-heterogeneous")
        draft["shared"]["experiment.completed_rounds"]["rounds"] = 1
        draft["shared"]["environment.public_text"] = {}
        draft["agents"][0]["components"]["action.resource.write"] = {}
        draft["agents"][1]["components"]["action.resource.read"] = {}
        def run_named(name):
            draft["preset_id"] = name
            effective = lab.configuration_preview({"format": "v2", "spec": draft})
            scripted = iter([
                batch({"action": "list", "path": "."}, thinking="read something"),
                batch({"action": "recall", "type": "feedback"}),
                batch({"action": "WRITE", "content": "public note"}),
                {"choices": [{"message": {"content": '{"actions":[{"action":"write","path":"forbidden","content":"X"}]}'},
                              "finish_reason": "stop"}]},
                {"choices": [{"message": {"content": '{"actions":[{"action":"READ"}]}'}, "finish_reason": "stop"}]},
            ])
            engine = self.engine(effective, name, lambda *args: next(scripted), {"B": FixtureCounter()})
            state = engine.run(Event())
            self.assertEqual(state["status"], "complete", state["reason"])
            self.assertEqual(state["slot"], 2)
            self.assertIsNone(next(scripted, None))
            data = engine.report()
            rows = data["events"]
            requests = [row for row in rows if row["kind"] == "request"]
            self.assertEqual([row["backend"] for row in requests], ["ollama"] * 3 + ["llama_cpp"] * 2)
            self.assertEqual(len([row for row in rows if row["kind"] == "work_update"]), 2)
            system_b = requests[-1]["request"]["messages"][0]["content"]
            self.assertNotIn("write(path", system_b)
            self.assertIn("READ", system_b)
            actions = [row["result"] for row in rows if row["kind"] == "action"]
            self.assertEqual(actions[-2]["execution_status"], "not_executed")
            self.assertEqual(actions[-1]["return_value"], ["public note"])
            self.assertEqual(data["world"]["files"]["trees"], {"shared": {}})
            self.assertEqual(len(data["world"]["public_text"]), 1)
            return [(row["actor"], row["turn"], row.get("request"), row.get("result"))
                    for row in rows if row["kind"] in ("request", "action")], data["world"]
        self.assertEqual(run_named("custom-1"), run_named("renamed-preset"))

    def test_legacy_retry_reassembles_and_unknown_can_be_disposed(self):
        draft = example("v2-file")
        draft["shared"]["experiment.completed_rounds"]["rounds"] = 1
        del draft["shared"]["experiment.schedule_random"]
        draft["shared"]["experiment.schedule_fixed"] = {}
        del draft["defaults"]["agent.frozen_retry"]
        draft["defaults"]["agent.legacy_retry"] = {}
        effective = lab.configuration_preview({"format": "v2", "spec": draft})
        replies = iter([reply("broken"), batch(), batch()])
        engine = self.engine(effective, "legacy", lambda *args: next(replies))
        self.assertEqual(engine.run(Event())["status"], "complete")
        requests = [e for e in engine.report()["events"] if e["kind"] == "request"]
        self.assertEqual([e["actor"] for e in requests], ["A", "A", "B"])
        self.assertNotEqual(requests[0]["request"], requests[1]["request"])
        self.assertEqual({e["retry_index"] for e in requests}, {0})

    def test_pause_after_response_and_resume_with_frozen_configuration(self):
        draft = example("v2-file")
        draft["shared"]["experiment.completed_rounds"]["rounds"] = 1
        effective = lab.configuration_preview({"format": "v2", "spec": draft})
        stop = Event()
        def initial(*args):
            stop.set()
            return batch({"action": "write", "path": "f", "content": "one"})
        engine = self.engine(effective, "resume", initial)
        state = engine.run(stop)
        self.assertEqual((state["status"], state["active"]["phase"]), ("paused", "received"))
        self.assertEqual(state["world"]["files"]["trees"], {"shared": {}})
        engine = self.engine(effective, "resume", lambda *args: batch())
        state = engine.run(Event())
        self.assertEqual(state["world"]["files"]["trees"], {"shared": {"f": "one"}})
        self.assertEqual(state["count"], 2)
        draft["defaults"]["model.ollama"]["temperature"] = 0.91
        other = lab.configuration_preview({"format": "v2", "spec": draft})
        with self.assertRaisesRegex(ValueError, "运行冻结"):
            self.engine(other, "resume", lambda *args: batch()).run(Event())

    def test_all_finished_ends_first_opportunity_round(self):
        effective = lab.configuration_preview(example("legacy-preview"))
        engine = self.engine(effective, "all-finished", lambda *args: reply({"action": "FINISH"}))
        state = engine.run(Event())
        self.assertEqual((state["status"], state["end_reason"], state["global_rounds"], state["count"]),
                         ("complete", "all_finished", 1, 3))
        self.assertEqual(engine.report()["s1_metrics"]["individual_rate"], 0)

    def test_disposed_unknown_request_resumes_without_reusing_it(self):
        draft = example("legacy-preview")
        draft["spec"]["settings"]["rounds"] = 1
        effective = lab.configuration_preview(draft)
        def lost(*args):
            raise TimeoutError("unknown")
        self.engine(effective, "disposed", lost).run(Event())
        engine = self.engine(effective, "disposed", lambda *args: reply({"action": "WAIT"}))
        state = engine.run(Event(), abandon=True)
        self.assertEqual((state["status"], state["count"], state["slot"]), ("complete", 3, 3))
        rows = engine.report()["events"]
        self.assertEqual([e["actor"] for e in rows if e["kind"] == "request"], ["A", "B", "C"])
        self.assertEqual(len([e for e in rows if e["kind"] == "uncertain_closed"]), 1)

    def test_page_references_share_the_same_commit(self):
        from src.platform_runtime.memory import PrivateRecord
        from src.platform_runtime.storage import RunStore
        store = RunStore(self.root / "pages.sqlite", "pages", ["A", "B"])
        store.commit({"index": 1}, records=[PrivateRecord("A", 1, 1, "thinking", "x" * 1200)])
        staged = []
        settings = {"recall_interface": "m1.1", "recall_tokens": 512}
        view = store.private_view("A", settings, FixtureCounter(), stage_pages=staged)
        value = view.recall({"action": "recall"})
        reference = value["results"][0]["next_memory_id"]
        query = {"action": "recall", "memory_id": reference}
        self.assertEqual(view.recall(query)["matches"], 0)
        with self.assertRaises(ValueError):
            store.commit({"index": 2}, event={"actor": "A"}, pages=staged,
                         records=[PrivateRecord("B", 1, 2, "thinking", "wrong actor")])
        self.assertEqual(store.checkpoint(), {"index": 1})
        self.assertEqual(view.recall(query)["matches"], 0)
        store.commit({"index": 2}, event={"actor": "A"}, pages=staged)
        self.assertEqual(view.recall(query)["matches"], 1)

    def test_headless_entry_creates_new_run_and_reports_frozen_snapshot(self):
        preset = example("v2-file")
        preset["shared"]["experiment.completed_rounds"]["rounds"] = 1
        file = self.root / "preset.json"
        file.write_text(json.dumps(preset), encoding="utf-8")
        copytree(lab.ROOT / "configs", self.root / "configs")
        output = io.StringIO()
        with (
            patch("lab.ROOT", self.root),
            patch("lab.RUNTIME_DIR", self.root / "runtime"),
            patch("src.platform_runtime.runner.probe", return_value={"tag": {"name": "fixture"}}),
            patch("src.platform_runtime.engine.model.complete", side_effect=lambda cfg, body: normalized(cfg, batch())),
            patch("sys.argv", ["runner", "start", str(file)]),
            redirect_stdout(output),
        ):
            main()
        self.assertIn('"status": "complete"', output.getvalue())
        database, = (self.root / "runs" / "v2").glob("*/state.sqlite")
        _, state = persisted(database)
        self.assertEqual(state["effective"]["preset_id"], preset["preset_id"])
        self.assertEqual(state["count"], 2)
        self.assertTrue(state["model_metadata"])
        with patch("sys.argv", ["runner", "report", str(database)]), redirect_stdout(io.StringIO()) as report:
            main()
        self.assertEqual(json.loads(report.getvalue())["global_rounds"], 1)
