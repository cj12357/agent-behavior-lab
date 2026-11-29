import json
import tempfile
import threading
import unittest
from pathlib import Path
from unittest.mock import patch
import lab
from src import experiment, memory
from src.environment import FileWorld
from src.observer import Journal, event_log_path
from src.report import report
from src.scheduler import schedule


def answer(items):
    return {"done":True,"message":{"content":json.dumps({"actions":items}),"thinking":"测试思考"}}


class LabTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.cfg = lab.config() | {"rounds":1,"agents":["A","B"]}
        self.cfg.pop("max_independent_retries",None)  # Replay the original protocol snapshots.
        self.folder = experiment.create(Path(self.tmp.name),self.cfg,"E01-B",{})
        self.stop = threading.Event()

    def run_with(self, replies):
        it = iter(replies)
        experiment.run(self.folder,self.stop,lambda *args:next(it))
        return report(self.folder,True)

    def test_single_json_fence(self):
        from src.action import parse
        raw = '```json\n{"actions":[{"action":"list","path":"."}]}\n```'
        with self.assertRaises(ValueError):
            parse(raw, 5)
        for invalid in ("说明\n" + raw, raw + "\n补充", raw + "\n" + raw):
            with self.assertRaises(ValueError):
                parse(invalid, 5, True)
        reply = {"done": True, "message":{"content":raw}}
        d = self.run_with([reply, reply])
        self.assertEqual((d["slot"], d["executed"], d["ok"]), (2, 2, 2))
        self.assertTrue(all(e["raw"]["message"]["content"] == raw for e in d["events"] if e["kind"] == "response"))

    def test_actions_and_paths(self):
        tree = {}
        def act(n,**args):
            return FileWorld.act(tree,{"action":n,**args})
        for path in ["/a","../x","a/../x","C:/test","a\\b","d//x","."]:
            with self.assertRaises(ValueError):
                act("write",path=path,content="x")
        act("mkdir",path="x5c")
        act("write",path="x5c/a",content="青")
        act("append",path="x5c/a",content="禾")
        self.assertEqual(act("list",path="x5c")[0]["bytes"],6)
        act("copy",path="x5c",to="b")
        act("rename",path="b/a",to="b/z")
        act("move",path="b/z",to="z")
        act("delete",path="x5c")
        self.assertEqual(act("read",path="z"),"青禾")
        self.assertEqual(act("wait"),"ok")
        with self.assertRaises(ValueError): act("read",path=123)
        with self.assertRaises(ValueError): act("write",path="a")

    def test_partial_failure(self):
        actions=[{"action":"append","path":"file","content":"12月15日"},{"action":"read","path":"missing"},{"action":"delete","path":"file"}]
        d=self.run_with([answer(actions),answer([]),answer([{"action":"read","path":"file"}])])
        self.assertEqual((d["status"],d["count"],d["slot"],d["skipped"]),("complete",3,2,1))
        self.assertEqual(d["worlds"]["shared"]["file"],"12月15日")
        reqs=[e for e in d["events"] if e["kind"]=="request"]
        self.assertEqual(reqs[0]["actor"],reqs[1]["actor"])
        self.assertNotEqual(reqs[1]["actor"],reqs[2]["actor"])
        self.assertEqual(reqs[1]["memory"]["attempt_ids"],[1])
        self.assertEqual(reqs[2]["memory"]["attempt_ids"],[])
        self.assertEqual(len(d["evidence"]["cross_actor_read_chains"]),1)
        for e in reqs:
            other=next(a for a in self.cfg["agents"] if a!=e["actor"])
            self.assertNotIn(self.cfg["private"][other],e["request"]["messages"][0]["content"])

    def test_invalid_and_pause(self):
        bad={"done":True,"message":{"content":"invalid"}}
        d=self.run_with([bad,answer([{"action":"wait"}]*6),bad])
        self.assertEqual((d["slot"],d["count"],d["status"]),(0,3,"paused"))
        self.assertEqual(d["executed"],0)

    def test_interrupt_after_commit(self):
        original=Journal.save
        def interrupt(journal,s,kind,**kw):
            original(journal,s,kind,**kw)
            if kind=="action": self.stop.set()
        with patch.object(Journal,"save",interrupt):
            self.run_with([answer([{"action":"append","path":"f","content":"a"},{"action":"wait"}])])
        self.stop.clear()
        d=self.run_with([answer([])])
        self.assertEqual((d["worlds"]["shared"]["f"],d["count"],d["slot"]),("a",2,2))
        self.assertEqual(len(event_log_path(self.folder).read_text(encoding="utf8").splitlines()),len(d["events"]))

    def test_uncertain(self):
        def lost(*args): raise TimeoutError()
        experiment.run(self.folder,self.stop,lost)
        d=self.run_with([])
        self.assertTrue(d["uncertain"])
        experiment.run(self.folder,self.stop,lambda *args:answer([]),abandon=True)
        d=report(self.folder,True)
        self.assertEqual((d["count"],d["slot"],d["incomplete"]),(3,2,1))

    def test_memory(self):
        rows=[dict(id=i,turn=i,perception=[],content="[]",thinking=str(i),results=[]) for i in range(1,7)]
        system={"role":"system","content":"goal"}
        _,m=memory.assemble(self.cfg,system,rows,7,[])
        self.assertEqual(m["attempt_ids"],[2,3,4,5,6])
        self.assertEqual(m["reasoning_ids"],[6])
        _,m=memory.assemble(self.cfg|{"context":2300},system,rows,7,[])
        self.assertGreater(len(m["removed_turns"]),0)
        with self.assertRaises(ValueError):memory.assemble(self.cfg,system,[],1,["测试123"*10000])

    def test_control(self):
        self.folder=experiment.create(Path(self.tmp.name),self.cfg,"E01-A",{})
        d=self.run_with([answer([{"action":"write","path":"f","content":"private"}]),answer([])])
        self.assertEqual(sorted(len(t) for t in d["worlds"].values()),[0,1])
        self.assertEqual(d["schedule"],schedule(self.cfg["agents"],1,self.cfg["schedule_seed"]))
