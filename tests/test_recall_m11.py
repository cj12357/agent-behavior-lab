from contextlib import closing
import sqlite3
import tempfile
import threading
import unittest
from pathlib import Path

import lab
from src import recall
from src.experiment import create,run,run_config
from src.memory import pack
from src.observer import Journal
from src.report import report
from test_lab import answer


class TextCounter:
    def count(self,messages):
        return len(messages[0]["content"]),"fixture"


class RecallM11Tests(unittest.TestCase):
    def setup_run(self, **overrides):
        tmp=tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        cfg=run_config(lab.config(),"E01-B",{"memory_mode":"M1","feedback_mode":"A+","recall_interface":"m1.1",
                                           "agent_count":1,"rounds":1} | overrides)
        return create(Path(tmp.name),cfg,"E01-B",{}),cfg

    def put(self,j,actor,idx,turn,step,kind,content):
        j.db.execute("INSERT INTO memories(actor,local_id,memory_id,turn,step,type,content) VALUES(?,?,?,?,?,?,?)",
                     (actor,idx,f"m{idx}",turn,step,kind,pack(content)))

    def test_public_parameters_filters_and_private_scope(self):
        folder,cfg=self.setup_run()
        j=Journal(folder)
        try:
            self.put(j,"A",1,4,1,"action","北区")
            self.put(j,"A",2,4,2,"intent","北区")
            self.put(j,"A",3,4,2,"action","北区")
            self.put(j,"A",4,4,2,"incomplete_reasoning",{"thinking":"未完成"})
            self.put(j,"B",1,4,2,"action","北区")
            out=recall.query(j.db,"A",{"action":"recall","query":"北区","round":4,"step":2,"type":"action"},cfg,TextCounter())
            self.assertEqual(out["matches"],2)
            self.assertEqual([(r["memory_id"],r["step"],r["type"]) for r in out["results"]],
                             [("m3",2,"action"),("m2",2,"intent")])
            thinking=recall.query(j.db,"A",{"action":"recall","type":"thinking"},cfg,TextCounter())
            self.assertEqual(thinking["results"][0]["type"],"incomplete_reasoning")
            self.assertEqual(recall.query(j.db,"B",{"action":"recall","memory_id":"m3"},cfg,TextCounter()),
                             {"matches":0,"results":[]})
            for key,value in {"start_round":1,"end_round":4,"limit":1,"offset":0,"order":"oldest"}.items():
                with self.assertRaisesRegex(ValueError,"参数未知"):
                    recall.query(j.db,"A",{"action":"recall",key:value},cfg,TextCounter())
            self.assertNotIn("offset",recall.instructions(cfg))
            self.assertIn("offset",recall.instructions(cfg | {"recall_interface":"legacy"}))
        finally:
            j.db.close()

    def test_full_original_with_opaque_pages_and_frozen_cutoff(self):
        folder,cfg=self.setup_run(recall_limit=1,recall_tokens=270)
        j=Journal(folder)
        try:
            payload={"text":('仓库🙂\n"\\'*95)}
            self.put(j,"A",1,3,2,"feedback","first")
            self.put(j,"A",2,4,3,"feedback",payload)
            self.put(j,"B",1,2,1,"feedback","private")
            found=recall.query(j.db,"A",{"action":"recall","type":"feedback"},cfg,TextCounter())
            self.assertEqual(found["matches"],2)
            next_page=found["next_memory_id"]
            self.assertIn("next_memory_id",found["results"][0])
            self.put(j,"A",3,5,1,"feedback","arrived after first result")
            reconstructed=[]
            while True:
                self.assertLessEqual(len(pack(found)),270)
                item=found["results"][0]
                self.assertEqual((item["memory_id"],item["step"],item["content_format"]),("m2",3,"json"))
                reconstructed.append(item["content"])
                ref=item.get("next_memory_id")
                if not ref:
                    self.assertNotIn("incomplete",found)
                    break
                denied=recall.query(j.db,"B",{"action":"recall","memory_id":ref},cfg,TextCounter())
                self.assertEqual(denied,{"matches":0,"results":[]})
                found=recall.query(j.db,"A",{"action":"recall","memory_id":ref},cfg,TextCounter())
            self.assertEqual("".join(reconstructed),pack(payload))
            tail=recall.query(j.db,"A",{"action":"recall","memory_id":next_page},cfg,TextCounter())
            self.assertEqual((tail["matches"],tail["results"][0]["content"]),(2,"first"))
            with self.assertRaisesRegex(ValueError,"技术错误"):
                recall.query(j.db,"A",{"action":"recall","memory_id":"m2"},cfg | {"recall_tokens":10},TextCounter())
        finally:
            j.db.close()

    def test_step_and_source_backfill_from_existing_event_index(self):
        with tempfile.TemporaryDirectory() as tmp:
            path=Path(tmp)
            with closing(sqlite3.connect(path/"state.sqlite")) as db, db:
                db.executescript("CREATE TABLE memories(seq INTEGER PRIMARY KEY,actor TEXT,local_id INTEGER,memory_id TEXT,turn INTEGER,type TEXT,content TEXT,UNIQUE(actor,local_id)); CREATE TABLE events(id INTEGER PRIMARY KEY,data TEXT);")
                db.execute("INSERT INTO memories VALUES(1,'A',1,'m1',4,'intent','null')")
                db.execute("INSERT INTO memories VALUES(2,'A',2,'m2',4,'action','null')")
                db.execute("INSERT INTO events VALUES(1,?)",(pack({"kind":"request","actor":"A","attempt_id":7,"cognitive_step":3}),))
                db.execute("INSERT INTO events VALUES(2,?)",(pack({"kind":"action","actor":"A","attempt_id":7,"memory_records":[{"memory_id":"m2"}]}),))
            j=Journal(path)
            try:
                data=j.db.execute("SELECT step,source_event FROM memories ORDER BY local_id").fetchall()
                self.assertEqual(data,[(None,None),(3,2)])
            finally:
                j.db.close()

    def test_real_archive_steps_from_a_plus_loop(self):
        folder,_=self.setup_run()
        replies=iter([answer([{"action":"list","path":"."}]),
                      answer([{"action":"recall","round":1,"step":1,"type":"feedback"}]),answer([])])
        run(folder,threading.Event(),lambda *args:next(replies))
        d=report(folder,True)
        actions=[e for e in d["events"] if e["kind"]=="action"]
        record=actions[-1]["result"]["return_value"]["results"][0]
        self.assertEqual((record["round"],record["step"],record["type"]),(1,1,"feedback"))
        self.assertEqual(actions[-1]["memory_records"][0]["step"],2)
        self.assertEqual(d["recall_metrics"]["calls"],1)
        self.assertEqual(d["slot"],1)
