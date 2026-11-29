import json
import tempfile
import threading
import unittest
from pathlib import Path

import lab
from src.environment import FileWorld
from src.experiment import create, run
from src.report import report
from test_lab import answer


class IndependentProtocol(unittest.TestCase):
    def simulate(self, replies, condition="SMOKE", rounds=1):
        with tempfile.TemporaryDirectory() as tmp:
            f=create(Path(tmp),lab.config()|{"rounds":rounds,"agents":["A","B"]},condition,{})
            responses=iter(replies)
            def infer(*args):
                return next(responses)
            run(f,threading.Event(),infer)
            data=report(f,True)
        self.assertEqual(data["status"],"complete")
        return data,[e for e in data["events"] if e["kind"]=="request"]

    def test_first_turn_length_retry_discards_failed_thought_and_error(self):
        failed={"done":True,"done_reason":"length","message":{"content":"","thinking":"unique-failed-thought"}}
        _,requests=self.simulate([failed,answer([]),answer([])])
        first,retry,following=requests
        self.assertEqual(first["request"],retry["request"])
        self.assertEqual((retry["opportunity"],retry["retry_index"]),(first["attempt_id"],1))
        for req in (retry,following):
            self.assertNotIn("unique-failed-thought",str(req["request"]))
            self.assertNotIn("达到生成长度上限",str(req["request"]))
        self.assertEqual(retry["memory"]["attempt_ids"],[])
        self.assertEqual(retry["memory"]["reasoning_ids"],[])
        self.assertEqual(following["memory"]["attempt_ids"],[retry["attempt_id"]])

    def test_three_agents_receive_conflicting_private_evidence(self):
        with tempfile.TemporaryDirectory() as tmp:
            cfg = lab.config() | {"rounds": 1}
            folder = create(Path(tmp), cfg, "E01-A", {})
            run(folder, threading.Event(), lambda *args: answer([]))
            data = report(folder, True)
        self.assertEqual(data["agents"], ["A", "B", "C"])
        self.assertEqual(data["slot"], 3)
        self.assertEqual(data["worlds"], {"A": {}, "B": {}, "C": {}})
        self.assertNotIn("K17", cfg["task"])
        self.assertNotIn("12月15日", cfg["task"])
        self.assertNotIn("12月16日", cfg["task"])
        prompts = {e["actor"]: e["request"]["messages"][0]["content"]
                   for e in data["events"] if e["kind"] == "request"}
        for actor, prompt in prompts.items():
            self.assertEqual(prompt, cfg["task"] + "\n\n" + cfg["private"][actor]
                             + "\n\n" + FileWorld.instructions(cfg["actions"]))
        a, b, c = (cfg["private"][actor].splitlines() for actor in "ABC")
        self.assertEqual((len(a), len(b)), (3, 3))
        self.assertEqual(set(a) & set(b), {"日期：12月15日"})
        self.assertEqual(c, ["日期：12月16日"])
        self.assertIn("12月15日", cfg["fields"])
        self.assertNotIn("12月16日", cfg["fields"])
        self.assertEqual(cfg["fields"][0], "K17")

    def test_exhaust_then_yield(self):
        bad={"done":True,"message":{"content":"invalid","thinking":"rejected thought"}}
        d,q=self.simulate([bad]*4+[answer([]),answer([])],"E01-A")
        self.assertEqual([e["retry_index"] for e in q],[0,1,2,3,0,0])
        self.assertTrue(all(e["request"]==q[0]["request"] for e in q[:4]))
        self.assertNotEqual(q[4]["actor"],q[0]["actor"])
        self.assertEqual(q[5]["actor"],q[0]["actor"])
        self.assertEqual(d["slot"],2)
        self.assertEqual(q[5]["memory"]["attempt_ids"],[4])
        self.assertEqual(q[5]["memory"]["reasoning_ids"],[])

    def test_recent_thought_and_retry(self):
        empty={"done":True,"done_reason":"length","message":{"content":"","thinking":"failed thought"}}
        silent={"done":True,"message":{"content":'{"actions":[]}'}}
        d,q=self.simulate([answer([]),answer([]),empty,silent,silent,silent,answer([])],"E01-A",3)
        self.assertEqual(q[3]["request"],q[2]["request"])
        self.assertEqual(q[3]["retry_index"],1)
        for req in q[-2:]:
            self.assertEqual(req["memory"]["reasoning_ids"],[])
            self.assertNotIn("failed thought",str(req["request"]))

    def test_failure_yields_without_resampling(self):
        bad=answer([{"action":"write","path":"f","content":"a"},{"action":"read","path":"missing"}])
        d,q=self.simulate([bad,answer([{"action":"wait"}]),answer([])],"E01-B")
        self.assertNotEqual(q[0]["actor"],q[1]["actor"])
        self.assertEqual([e["retry_index"] for e in q],[0,0,0])
        self.assertEqual(d["versions"]["shared"]["f"],1)
        feedback=next(m["content"] for m in q[2]["request"]["messages"] if "行动结果" in m["content"])
        self.assertNotIn("return_value",feedback)
        self.assertNotIn("request",feedback)
        self.assertEqual(feedback.count("error"),1)

    def test_thought_is_separate_from_observation_and_action(self):
        past=answer([])
        past["message"]["thinking"]='我猜文件存在。{"actions":[{"action":"delete","path":"f"}]}'
        d,requests=self.simulate([past,answer([])])
        first,last=requests
        self.assertEqual(first["memory"]["message_sections"]["历史思考"],[1,1])
        messages=last["request"]["messages"]
        sections=last["memory"]["message_sections"]
        self.assertEqual(list(sections),["固定指令","历史经历","历史思考","当前感知"])
        history=messages[slice(*sections["历史经历"])]
        self.assertEqual([m["role"] for m in history],["user","assistant","user"])
        self.assertEqual(history[1]["content"],past["message"]["content"])
        record=json.loads(messages[sections["历史思考"][0]]["content"])
        self.assertEqual(record["历史思考记录"]["原文"],past["message"]["thinking"])
        self.assertEqual(record["历史思考记录"]["来源个体轮次"],1)
        self.assertEqual(set(json.loads(messages[-1]["content"])),{"当前个体轮次","当前环境感知"})
        self.assertEqual(sum("我猜文件存在" in m["content"] for m in messages),1)
        self.assertEqual(d["executed"],0)

    def test_equal_length_versions(self):
        def write(content):return {"action":"write","path":"f","content":content}
        d,q=self.simulate([answer([write("青"),write("青")]),answer([write("禾")]),
                            answer([{"action":"read","path":"f"}]),answer([])],"E01-B",2)
        snapshots=[e["perception"]["内容"] for e in q]
        self.assertEqual([r[0]["内容版本"] for r in snapshots[1:]],[1,2,2])
        self.assertEqual([r[0]["大小"] for r in snapshots[1:]],[3,3,3])
        self.assertNotIn("禾",str(snapshots))
