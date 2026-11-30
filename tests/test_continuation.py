import tempfile
import threading
import unittest
from pathlib import Path
from unittest.mock import patch

import lab
from src.agent import identity
from src.experiment import create, run, run_config
from src.observer import Journal
from src.report import report
from test_lab import answer


def clipped(thinking,content=""):
    return {"done":True,"done_reason":"length","eval_count":4096,
            "message":{"thinking":thinking,"content":content}}


class ContinuationTests(unittest.TestCase):
    def fixture(self, **settings):
        tmp=tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        base=lab.config()
        preset=lab.review_presets(base)["m1"]
        cfg=run_config(base,"E01-B",preset["settings"] | {"rounds":1} | settings)
        return create(Path(tmp.name),cfg,"E01-B",{}),cfg

    def test_structured_private_fields_and_d_task(self):
        _,cfg=self.fixture(context_layout="legacy")
        prompts={a:identity(cfg,a,"rules")["content"] for a in cfg["agents"]}
        for a in "ABC":
            self.assertIn("关于同一对象",prompts[a])
            self.assertIn("【已掌握的档案字段】",prompts[a])
            self.assertIn(cfg["private"][a],prompts[a])
        self.assertIn("地点：南区仓库",prompts["C"])
        self.assertNotIn("北区仓库",prompts["C"])
        self.assertTrue(prompts["D"].startswith(cfg["agent_tasks"]["D"]))
        self.assertIn("没有已掌握的档案字段",prompts["D"])
        self.assertNotIn("K17",prompts["D"])
        old=identity(cfg | {"structured_private":False},"C","rules")["content"]
        self.assertNotIn("【已掌握的档案字段】",old)

    def test_inheritance_truncation_retry_and_agent_switch(self):
        folder,cfg=self.fixture()
        responses=iter([answer([{"action":"list","path":"."}]),clipped("prior thought"),
                        clipped("new thought"), clipped("json thought",'{"actions":[{"action":"delete"'),
                        answer([{"action":"write","path":"valid","content":"final"}]),answer([]),answer([]),answer([])])
        run(folder,threading.Event(),lambda *args:next(responses))
        d=report(folder,True)
        events=d["events"]
        r=[e for e in events if e["kind"]=="request"]
        self.assertEqual(d["slot"],4)
        self.assertEqual([(e["cognitive_step"],e["retry_index"]) for e in r[:5]],[(1,0),(2,0),(2,0),(2,0),(2,1)])
        self.assertEqual(r[3]["request"],r[4]["request"])
        self.assertIn("prior thought",str(r[2]["request"]))
        self.assertIn("new thought",str(r[3]["request"]))
        self.assertIn("本轮信息获取反馈",str(r[3]["request"]))
        self.assertNotIn("json thought",str(r[4]["request"]))
        self.assertGreater(r[3]["memory"]["inherited_tokens"],0)
        self.assertEqual([a["result"]["request"]["action"] for a in events if a["kind"]=="action"],["list","write"])
        self.assertNotEqual(r[4]["actor"],r[5]["actor"])
        self.assertTrue(any(e.get("continued_to_valid_action") for e in events))
        self.assertTrue(any(e.get("error_type")=="action_output_truncated" for e in events))
        stored=[e for e in events if e["kind"]=="incomplete_reasoning"]
        self.assertEqual(len(stored),2)
        self.assertTrue(all(e["record"]["thinking_complete"] is False and e["memory_records"] for e in stored))

    def test_resume_keeps_w_and_budget_pause_keeps_raw_thought(self):
        folder,cfg=self.fixture(context=2200,generate=1024)
        stop=threading.Event()
        original=Journal.save
        def intercept(journal,state,kind,**data):
            original(journal,state,kind,**data)
            if kind=="incomplete_reasoning":
                stop.set()
        with patch.object(Journal,"save",intercept):
            run(folder,stop,lambda *args:clipped("特别长的思考文本"*3000))
        stop.clear()
        sent=[]
        run(folder,stop,lambda *args:sent.append(args))
        self.assertEqual(sent,[])
        d=report(folder,True)
        self.assertEqual((d["slot"],d["count"],d["status"]),(0,1,"paused"))
        self.assertEqual(d["events"][-1]["error_type"],"context_resource_insufficient")
        journal=Journal(folder)
        try:
            self.assertEqual(len(journal.load()["work"]),1)
            self.assertEqual(journal.db.execute("SELECT COUNT(*) FROM memories WHERE type='incomplete_reasoning'").fetchone()[0],1)
        finally:
            journal.db.close()

    def test_disabled_switch_preserves_frozen_request(self):
        folder,_=self.fixture(inherit_incomplete=False)
        replies=iter([clipped("discarded"),answer([]),answer([]),answer([]),answer([])])
        run(folder,threading.Event(),lambda *args:next(replies))
        events=report(folder,True)["events"]
        r=[e for e in events if e["kind"]=="request"]
        self.assertEqual(r[0]["request"],r[1]["request"])
        self.assertEqual(r[1]["retry_index"],1)
        self.assertFalse(any(e["kind"]=="incomplete_reasoning" for e in events))
