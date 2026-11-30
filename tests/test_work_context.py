import json
import tempfile
import threading
import unittest
from pathlib import Path

import lab
from src import memory,work_context
from src.experiment import create,run,run_config
from src.report import report
from test_lab import answer


class TextCounter:
    def count(self,messages):
        return sum(len(m["content"]) for m in messages),"fixture"


def sample(n, query, value, thought=""):
    return {"id":n,"turn":1,"work_step":n,"cognitive_step":n,"thinking":thought,
            "content":"raw content","action_refs":{"1":[f"m{n*2}",f"m{n*2+1}"]},
            "results":[{"index":1,"request":{"action":"recall","query":query},
                        "return_value":value,"execution_status":"success","changes":[]}]}


class WorkContextTests(unittest.TestCase):
    def config(self, **extra):
        return lab.config() | {"feedback_mode":"A+","memory_mode":"M1","context_layout":"compact_i"} | extra

    def test_index_groups_match_and_no_match_without_merging_occurrences(self):
        miss={"matches":0,"results":[]}
        found={"matches":1,"results":[{"content":"不同结果"}]}
        work=[sample(1,"地点",miss),sample(2,"地点",miss),sample(3,"地点",found)]
        groups=work_context.action_index(work)
        self.assertEqual([g["count"] for g in groups],[2,1])
        self.assertEqual([g["status"] for g in groups],["no_match","match"])
        self.assertEqual(groups[0]["memory_ids"],["m2","m3","m4","m5"])
        messages,_=work_context.messages(work,set(),set(),set())
        feedback=[json.loads(m["content"]) for m in messages if m["role"]=="user"]
        self.assertEqual([r["step"] for r in feedback],[1,2,3])
        self.assertEqual(feedback[1]["本轮信息获取反馈"][0]["same_payload_as"],"m3")
        self.assertEqual(feedback[1]["本轮信息获取反馈"][0]["ids"],["m4","m5"])
        self.assertNotIn("same_payload_as",feedback[2]["本轮信息获取反馈"][0])
        messages,_=work_context.messages(work,set(),{1},{(1,1)})
        first=json.loads(next(m["content"] for m in messages if m["role"]=="user"))
        self.assertEqual(first["step"],2)
        self.assertIn("result",first["本轮信息获取反馈"][0])

    def test_cropped_early_feedback_survives_in_index_with_latest_thought(self):
        large={"matches":1,"results":[{"content":"早期正文"*180}]}
        newest={"matches":0,"results":[]}
        unfinished={"id":3,"turn":1,"work_step":3,"cognitive_step":3,"kind":"incomplete_reasoning",
                    "thinking":"最后一次未完成原文"}
        cfg=self.config(context=3250)
        messages,metrics=memory.assemble(cfg,{"role":"system","content":"P"},[],1,{},TextCounter(),
                                         [sample(1,"first",large,"旧主观记录"),sample(2,"last",newest),unfinished])
        index=json.loads(next(m["content"] for m in messages if m["content"].startswith('{"I":')))
        self.assertEqual(index["I"][0]["params"],{"query":"first"})
        self.assertEqual(index["I"][0]["memory_ids"],["m2","m3"])
        self.assertEqual(metrics["removed_work_feedback"],[(1,1)])
        self.assertIn(1,metrics["removed_work_thoughts"])
        self.assertNotIn("早期正文",str(messages))
        self.assertIn("最后一次未完成原文",str(messages))
        self.assertIn("no_match",str(messages))
        self.assertGreater(metrics["module_tokens"]["I"],0)

    def test_index_overflow_explicitly_marks_omitted_groups(self):
        work=[sample(1,"x"*3000,{"matches":0,"results":[]}),sample(2,"recent",{"matches":0,"results":[]})]
        _,m=memory.assemble(self.config(context=2900),{"role":"system","content":"P"},[],1,{},TextCounter(),work)
        self.assertFalse(m["index_coverage"]["complete"])
        self.assertEqual((m["index_coverage"]["groups"],m["index_coverage"]["total_groups"]),(1,2))

    def test_checkpoint_preserves_full_index_and_raw_recall_feedback(self):
        cfg=run_config(self.config(),"E01-B",{"agent_count":1,"rounds":1,"recall_interface":"m1.1"})
        with tempfile.TemporaryDirectory() as tmp:
            f=create(Path(tmp),cfg,"E01-B",{})
            op=answer([{"action":"recall","query":"not present","type":"perception"}])
            replies=iter([op,op,answer([])])
            run(f,threading.Event(),lambda *args:next(replies))
            d=report(f,True)
        events=d["events"]
        last=next(e for e in events if e["kind"]=="attempt_end")
        index=last["action_index"][0]
        self.assertEqual((index["count"],index["first_step"],index["last_step"]),(2,1,2))
        self.assertEqual(len(index["memory_ids"]),4)
        self.assertEqual([e["result"]["return_value"] for e in events if e["kind"]=="action"],
                         [{"matches":0,"results":[]}]*2)
        self.assertEqual(len([e for e in events if e["kind"]=="work_update" and e["index_delta"]]),2)
