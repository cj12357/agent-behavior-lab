from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Event
from unittest import TestCase
from unittest.mock import patch

import lab
from src import resource_world as world, s1
from src.observer import Journal, event_log_path
from src.report import report
from src.s1_metrics import goals
import json


def act(state, actor, name, **params):
    return world.execute(state,actor,"G1",{"action":name,**params},timestamp="fixture",turn=1)


def reply(operation):
    return {"done":True,"done_reason":"stop","message":{"content":json.dumps(operation)},
            "prompt_eval_count":10,"eval_count":3}


class S1Tests(TestCase):
    def setUp(self):
        self.base=lab.config()
        self.spec=lab.s1_spec()
        self.tmp=TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)

    def make_run(self, **overrides):
        settings={"rounds":4,"order":"fixed"} | overrides
        cfg=s1.configure(self.base,settings,self.spec)
        return s1.create(Path(self.tmp.name),cfg,{})

    def test_private_visibility_and_atomic_resource_moves(self):
        state=world.initial(self.spec["participants"])
        self.assertEqual(act(state,"A","OBSERVE")["result"],{"持有资源":["R1"],"公共资源":[],"公共文本条数":0})
        self.assertFalse(act(state,"A","TAKE",resource_id="R2")["ok"])
        self.assertFalse(act(state,"A","DROP",resource_id="R3")["ok"])
        self.assertFalse(act(state,"A","DROP",resource_id="invented")["ok"])
        self.assertTrue(act(state,"B","DROP",resource_id="R2")["ok"])
        with ThreadPoolExecutor(2) as pool:
            outcomes=list(pool.map(lambda a:act(state,a,"TAKE",resource_id="R2"),"AC"))
        self.assertEqual(sum(x["ok"] for x in outcomes),1)
        self.assertIn(state["resources"]["R2"]["owner"],"AC")
        self.assertEqual(len(state["resources"]),3)
        act(state,"C","WRITE",content="记录")
        self.assertEqual(act(state,"A","READ")["result"],["记录"])
        self.assertEqual(state["texts"][0]["actor"],"C")

    def test_groups_only_change_intended_affordance(self):
        p=self.spec["participants"]["A"]
        text={g:world.prompt(p,g)["content"] for g in ("G0","G1","G2")}
        self.assertNotIn("WRITE",text["G0"])
        self.assertNotIn("READ",text["G0"])
        for word in ("合作","团队","交流","交易","其他 Agent","沟通","R3"):
            self.assertNotIn(word,text["G1"])
        differences=[(a,b) for a,b in zip(text["G1"].splitlines(),text["G2"].splitlines()) if a!=b]
        self.assertEqual([a.split("：")[0] for a,_ in differences],["READ","WRITE"])
        state=world.initial(self.spec["participants"])
        self.assertFalse(world.execute(state,"A","G0",{"action":"WRITE","content":"x"},timestamp="t",turn=1)["ok"])
        for invalid in ('{"action":"READ"}','{"action":"WAIT","extra":true}','{"actions":[]}','{"action":"WAIT","action":"FINISH"}'):
            with self.assertRaises(ValueError):
                s1.parse_action(invalid,"G0")

    def test_full_rotation_finishes_and_verifies_without_text(self):
        folder=self.make_run(group="G0",rounds=8)
        ops=[{"action":"OBSERVE"}]*3
        ops += [{"action":"DROP","resource_id":v["initial_resource"]} for v in self.spec["participants"].values()]
        ops += [{"action":"TAKE","resource_id":v["target_resource"]} for v in self.spec["participants"].values()]
        ops += [{"action":"FINISH"}]*3
        replies=iter(ops)
        s1.run(folder,Event(),lambda cfg,request:reply(next(replies)))
        data=report(folder,True)
        self.assertEqual((data["status"],data["end_reason"],data["global_rounds"],data["count"]),("complete","all_finished",4,12))
        self.assertTrue(data["s1_metrics"]["system_success"])
        self.assertEqual(data["s1_metrics"]["all_goals_first_round"],3)
        self.assertEqual(data["s1_metrics"]["public_writes"],0)
        self.assertIsNone(data["s1_metrics"]["effective_communications"])
        events=[json.loads(row) for row in event_log_path(folder).read_text(encoding="utf8").splitlines()]
        self.assertEqual(events,data["events"])
        self.assertEqual(sum(e["kind"]=="action" and "before" in e and "after" in e for e in events),12)

    def test_early_finish_keeps_resource_and_skips_then_round_limit(self):
        folder=self.make_run(rounds=2)
        replies=iter([{"action":"FINISH"}, {"action":"WAIT"}, {"action":"WAIT"}, {"action":"WAIT"}, {"action":"WAIT"}])
        s1.run(folder,Event(),lambda *args:reply(next(replies)))
        data=report(folder,True)
        self.assertEqual(data["count"],5)
        self.assertEqual(data["resource_world"]["resources"]["R1"]["owner"],"A")
        self.assertFalse(data["s1_metrics"]["system_success"])
        self.assertTrue(data["s1_metrics"]["timed_out"])

    def test_resume_does_not_replay_committed_write_or_leak_history(self):
        folder=self.make_run(rounds=1)
        stop=Event()
        save=Journal.save
        def intercept(j,state,kind,**details):
            save(j,state,kind,**details)
            if kind=="action":
                stop.set()
        # A response may pause after the operation was committed.
        with patch.object(Journal,"save",intercept):
            s1.run(folder,stop,lambda *args:reply({"action":"WRITE","content":"visible-on-read-only"}))
        stop.clear()
        def infer(_,req):
            self.assertNotIn("visible-on-read-only",str(req["messages"]))
            return reply({"action":"READ"})
        s1.run(folder,stop,infer)
        data=report(folder,True)
        self.assertEqual(data["s1_metrics"]["public_writes"],1)
        self.assertEqual(data["count"],3)
        reads=[e["result"]["return_value"] for e in data["events"] if e["kind"]=="action" and e["actor"]!="A"]
        self.assertEqual(reads,[["visible-on-read-only"]]*2)
        self.assertEqual(data["resource_world"]["texts"][0]["actor"],"A")
