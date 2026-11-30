import json
import tempfile
import threading
import unittest
from pathlib import Path
from unittest.mock import patch

import lab
from src import memory, recall
from src.experiment import create, run, run_config
from src.observer import Journal
from src.report import report
from test_lab import answer


class AutonomousRecallTests(unittest.TestCase):
    def make_run(self, mode="M1", feedback="A+", agents=1, rounds=1):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        cfg = run_config(lab.config(),"E01-B",{"memory_mode":mode,"feedback_mode":feedback,
                                              "agent_count":agents,"rounds":rounds,"history":10})
        folder = create(Path(tmp.name),cfg,"E01-B",{})
        return folder,cfg

    def test_old_exact_recall_is_private_and_no_match_continues(self):
        folder,cfg = self.make_run(agents=2,rounds=12)
        n = {"A":0,"B":0}
        def infer(_,path,req):
            actor = "A" if "名称：青禾" in req["messages"][0]["content"] else "B"
            n[actor] += 1
            if n[actor]==1:
                return {"done":True,"message":{"content":'{"actions":[]}',"thinking":"old-"+actor}}
            if n[actor]==12:
                self.assertNotIn("old-A",str(req["messages"]))
                query = {"action":"recall","query":"old-A","type":"thinking","round":1}
                return answer([query])
            if n[actor]==13:
                self.assertIn("本轮信息获取反馈",str(req["messages"]))
                self.assertIn("old-A" if actor=="A" else "no_match",str(req["messages"]))
                if actor=="B":
                    self.assertNotIn('"content":"old-A"',str(req["messages"]))
            return answer([])
        run(folder,threading.Event(),infer)
        d = report(folder,True)
        self.assertEqual((d["status"],d["slot"],d["count"]),("complete",24,26))
        hits = {e["actor"]:e["result"]["return_value"] for e in d["events"] if e["kind"]=="action"}
        self.assertEqual(hits["A"]["results"][0]["content"],"old-A")
        self.assertEqual(hits["B"]["recall_status"],"no_match")
        journal=Journal(folder)
        try:
            for actor,value in hits.items():
                records=journal.db.execute("SELECT content FROM memories WHERE actor=? AND type='feedback'",(actor,))
                for (raw,) in records:
                    self.assertNotIn("results",json.loads(raw)["result"])
        finally:
            journal.db.close()

    def test_seven_info_steps_and_retry_use_same_round_and_frozen_context(self):
        folder,_ = self.make_run(agents=2)
        bad = {"done":True,"message":{"content":"!","thinking":"not-loaded"}}
        info = answer([{"action":"list","path":"."},{"action":"read","path":"missing"},{"action":"recall","query":"unmatched"}])
        edit = answer([{"action":"write","path":"f","content":"x"},{"action":"delete","path":"missing"}])
        responses = iter([info, bad, *([info]*6),edit,answer([])])
        run(folder,threading.Event(),lambda *args:next(responses))
        d=report(folder,True)
        requests=[e for e in d["events"] if e["kind"]=="request"]
        self.assertEqual(len({e["actor"] for e in requests[:9]}),1)
        self.assertEqual([e["cognitive_step"] for e in requests[:9]],[1,2,2,3,4,5,6,7,8])
        self.assertEqual(requests[1]["request"],requests[2]["request"])
        self.assertNotIn("not-loaded",str(requests[2]["request"]))
        self.assertIn("源路径不存在",str(requests[1]["request"]))
        self.assertEqual(d["status"],"complete")
        self.assertEqual((d["slot"],d["worlds"]["shared"]), (2,{"f":"x"}))
        ends=[e for e in d["events"] if e.get("round_completed")]
        self.assertEqual(ends[0]["end_reason"],"environment_modification_failed")
        self.assertEqual(ends[1]["end_reason"],"empty_actions")

    def test_pause_retains_work_and_long_memory(self):
        folder,_ = self.make_run()
        stop=threading.Event()
        save=Journal.save
        def intercept(journal,state,kind,**data):
            save(journal,state,kind,**data)
            if kind=="work_update":
                stop.set()
        with patch.object(Journal,"save",intercept):
            run(folder,stop,lambda *args:answer([{"action":"list","path":"."}]))
        self.assertEqual(report(folder)["status"],"paused")
        stop.clear()
        def infer(_,path,req):
            self.assertIn("本轮信息获取反馈",str(req["messages"]))
            return answer([])
        run(folder,stop,infer)
        d=report(folder,True)
        self.assertEqual((d["slot"],d["count"]),(1,2))
        self.assertGreater(d["cognition"]["long_counts"]["A"],0)
        self.assertEqual(d["cognition"]["info"],1)

    def test_switches_and_mixed_batch(self):
        folder,_ = self.make_run(mode="M1",feedback="A",rounds=2)
        responses=iter([answer([{"action":"recall","query":"x"}]),answer([])])
        run(folder,threading.Event(),lambda *args:next(responses))
        d=report(folder,True)
        second=[e for e in d["events"] if e["kind"]=="request"][1]
        self.assertIn("no_match",str(second["request"]))
        self.assertEqual(d["slot"],2)
        folder,_ = self.make_run(mode="M0")
        invalid=answer([{"action":"list","path":"."},{"action":"write","path":"should-not-exist","content":"x"}])
        responses=iter([invalid,answer([{"action":"list","path":"."}]),answer([])])
        run(folder,threading.Event(),lambda *args:next(responses))
        d=report(folder,True)
        self.assertEqual(d["worlds"]["shared"],{})
        self.assertEqual(d["cognition"]["long_counts"]["A"],0)
        self.assertEqual((d["slot"],d["count"],d["executed"]),(1,3,1))

    def test_context_crops_history_then_earliest_work_and_keeps_latest(self):
        _,cfg=self.make_run()
        class CharacterCounter:
            def count(self,messages):
                return sum(len(m["content"]) for m in messages),"fixture"
        past={"id":1,"turn":1,"thinking":"a"*90,"content":"b"*150,"perception":{},"results":[]}
        work=[{"id":n,"turn":2,"work_step":n-1,"thinking":"c"*80,"content":"d"*80,"references":[f"m{n}"],"results":[]}
              for n in (2,3)]
        _,manifest=memory.assemble(cfg|{"context":2440}, {"role":"system","content":"task"},[past],2,{},CharacterCounter(),work)
        self.assertEqual(manifest["reasoning_ids"],[])
        self.assertEqual(manifest["attempt_ids"],[])
        self.assertEqual(manifest["work_attempts"],[3])
        self.assertEqual(manifest["removed_work"][0]["memory_ids"],["m2"])

    def test_recall_budget_yields_original_reference_and_segment(self):
        folder,cfg=self.make_run()
        journal=Journal(folder)
        class Counter:
            def count(self,messages):
                return sum(len(m["content"]) for m in messages),"fixture"
        try:
            journal.db.execute("INSERT INTO memories(actor,local_id,memory_id,turn,type,content) VALUES(?,?,?,?,?,?)",
                               ("A",1,"m1",1,"thinking",json.dumps("abcdef"*200)))
            small=cfg|{"recall_tokens":300}
            result=recall.query(journal.db,"A",{"action":"recall"},small,Counter())
            self.assertTrue(result["incomplete"])
            self.assertEqual(result["next_memory_id"],"m1")
            chunk=recall.query(journal.db,"A",{"action":"recall","memory_id":"m1"},small,Counter())
            self.assertEqual(chunk["results"][0]["content_json_segment"],json.dumps("abcdef"*200)[:chunk["results"][0]["next_offset"]])
            self.assertLessEqual(len(memory.pack(chunk)),300)
        finally:
            journal.db.close()
