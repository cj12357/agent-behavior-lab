import copy
import json
import tempfile
import threading
import unittest
from pathlib import Path

import lab
from src.agent import identity
from src.environment import FileWorld
from src.experiment import create, run, run_config
from src.observer import event_log_path
from src.report import report


class ReviewGroupTests(unittest.TestCase):
    def test_presets_differ_only_in_d_task(self):
        base = lab.config()
        presets = lab.review_presets(base)
        control, review = (run_config(base,p["condition"],p["settings"]) for p in (presets["control"],presets["review"]))
        self.assertEqual(review["agents"],list("ABCD"))
        self.assertEqual((review["history"],review["reasoning_history"],review["rounds"]),(10,1,50))
        self.assertEqual(review["private"]["D"],"")
        self.assertEqual(presets["review"]["condition"],presets["control"]["condition"])
        self.assertEqual(review | {"agent_tasks":control["agent_tasks"]},control)
        self.assertEqual(control["agent_tasks"],{})
        self.assertEqual(set(review["agent_tasks"]),{"D"})

    def test_real_request_shape_equal_permissions_and_separate_runs(self):
        base = lab.config()
        with tempfile.TemporaryDirectory() as tmp:
            for key,preset in lab.review_presets(base).items():
                if key=="m1":
                    continue
                cfg = run_config(base,preset["condition"],preset["settings"] | {"rounds":2})
                folder = create(Path(tmp),cfg,preset["condition"],{})
                expected = [identity(cfg,a,FileWorld.instructions(cfg["actions"])) for a in cfg["agents"]]
                d_prompt = expected[-1]
                self.assertEqual(d_prompt["content"], (cfg.get("agent_tasks",{}).get("D") or cfg["task"]) +
                                 "\n\n" + FileWorld.instructions(cfg["actions"]))
                called = 0

                def infer(_cfg,_endpoint,request):
                    nonlocal called
                    called += 1
                    actions = []
                    if request["messages"][0] == d_prompt:
                        actions = [{"action":"write","path":"note.txt","content":"甲"},
                                   {"action":"write","path":"note.txt","content":"乙"},
                                   {"action":"delete","path":"note.txt"}]
                    return {"done":True,"message":{"content":json.dumps({"actions":actions})}}

                run(folder,threading.Event(),infer)
                data = report(folder,True)
                self.assertEqual((data["status"],called,data["slot"]),("complete",8,8))
                self.assertEqual(data["worlds"],{"shared":{}})
                self.assertEqual([a["completed"] for a in data["agent_profiles"]],[2]*4)
                events = [json.loads(line) for line in event_log_path(folder).read_text(encoding="utf8").splitlines()]
                self.assertEqual(data["events"],events)
                self.assertEqual(events[0]["agent_profiles"][-1]["private"],"")
                for event in (e for e in events if e["kind"]=="request"):
                    actor = event["actor"]
                    self.assertEqual(event["request"]["messages"][0],expected[cfg["agents"].index(actor)])
                    if actor!="D" and key=="review":
                        self.assertNotIn(cfg["agent_tasks"]["D"],str(event["request"]))
                actions = [e for e in events if e["kind"]=="action"]
                self.assertEqual([(e["actor"],e["result"]["status"]) for e in actions],[("D","ok")]*6)
                self.assertEqual([e["changes"][0]["after_version"] for e in actions],[1,2,None,3,4,None])
                self.assertEqual(actions[1]["changes"][0]["before"],"甲")
                self.assertEqual(actions[1]["changes"][0]["after"],"乙")
            self.assertEqual(len(list(Path(tmp).iterdir())),2)

    def test_custom_profiles_validate_and_round_trip(self):
        base = lab.config()
        preset = json.loads(json.dumps(lab.review_presets(base)["review"]))
        settings = preset["settings"]
        cfg = run_config(base,preset["condition"],settings)
        self.assertNotEqual(cfg["agent_tasks"]["D"],cfg["task"])
        edited = copy.deepcopy(settings)
        edited["profiles"].pop()
        edited["agent_count"] = 3
        self.assertEqual(run_config(base,"E01-B",edited)["agents"],list("ABC"))
        edited["profiles"][0]["id"]="B"
        with self.assertRaises(ValueError):
            run_config(base,"E01-B",edited)
