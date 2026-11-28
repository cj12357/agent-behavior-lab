import json
import unittest
from unittest.mock import patch
from src import memory
from src.action import parse
from src.environment import FileWorld
import test_lab
from test_lab import answer


class RepairTests(unittest.TestCase):
    setUp = test_lab.LabTests.setUp
    run_with = test_lab.LabTests.run_with

    def test_format_and_mimic(self):
        from src.action import clean
        raw = '\n ```JSON\r\n{"actions":[{"action":"write","path":"space here","content":" a\\r\\nb "}]}\r\n```  '
        self.assertEqual(parse(clean(raw), 5)[0]["content"]," a\r\nb ")
        for v in ('{"历史行动输出":"{}"}','{"actions":[],"actions":[]}', '{"actions":{}}'):
            with self.assertRaises(ValueError):parse(v,5)

    def test_snapshot(self):
        tree={"d":None,"d/alpha":"秘密","d/empty":""}
        p=FileWorld.snapshot(tree)
        self.assertTrue(p["快照完整"])
        self.assertEqual((p["文件数量"],p["目录数量"]),(2,1))
        self.assertEqual(p["内容"][1],{"路径":"d/alpha","类型":"文件","大小":6})
        self.assertNotIn("秘密",str(p))
        self.assertEqual(FileWorld.snapshot({})["内容"],[])

    def test_feedback_and_length(self):
        one=answer([{"action":"write","path":"f","content":"value"},{"action":"read","path":"f"},
                    {"action":"read","path":"../bad"},{"action":"delete","path":"f"}])
        length={"done":True,"done_reason":"length","message":{"content":"","thinking":'{"actions":[{"action":"delete","path":"f"}]}'}}
        # Scheduled first actor fails twice, then succeeds in a new attempt.
        d=self.run_with([one,length,answer([]),answer([])])
        self.assertEqual((d["count"],d["slot"],d["executed"],d["rejected"],d["skipped"]),(4,2,2,1,1))
        acts=[e["result"] for e in d["events"] if e["kind"]=="action"]
        self.assertEqual([r["execution_status"] for r in acts],["success","success","not_executed","skipped"])
        self.assertEqual(acts[0]["changes"],[{"type":"created","path":"f"}])
        self.assertEqual(acts[1]["return_value"],"value")
        req=[e for e in d["events"] if e["kind"]=="request"]
        self.assertEqual([e["turn"] for e in req],[1]*4)
        msgs=req[1]["request"]["messages"]
        self.assertEqual(next(m["content"] for m in msgs if m["role"]=="assistant"),one["message"]["content"])
        self.assertNotIn("历史行动输出",str(msgs))
        self.assertIn("not_executed",str(msgs))
        self.assertIn("达到生成长度上限",str(req[2]["request"]))
        self.assertEqual(d["worlds"]["shared"]["f"],"value")
        self.assertEqual(len([e for e in d["events"] if e["kind"]=="response"]),4)

    def test_execution_error(self):
        d=self.run_with([answer([{"action":"read","path":"missing"}]),answer([]),answer([])])
        ev=next(e for e in d["events"] if e["kind"]=="action")["result"]
        self.assertEqual((ev["validation_status"],ev["execution_status"],ev["changes"]),("passed","failed",[]))

    def test_drop_reasoning_first(self):
        rows=[dict(id=i,turn=i,perception=[],content='{"actions":[]}',thinking="长思考"*5000 if i==6 else "旧",
                   results=[{"execution_status":"success"}]) for i in range(1,7)]
        msgs,m=memory.assemble(self.cfg,{"role":"system","content":"任务"},rows,7,FileWorld.snapshot({}))
        self.assertEqual(m["experience_turns"],[2,3,4,5,6])
        self.assertEqual(m["reasoning_ids"],[])
        self.assertIn({"id":6,"reason":"budget"},m["excluded_reasoning"])
        self.assertNotIn("长思考",str(msgs))
