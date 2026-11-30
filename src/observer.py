import json
import sqlite3
import os
from datetime import datetime, timezone
from .recall import archive


def now():
    return datetime.now(timezone.utc).isoformat()


def dump(obj):
    return json.dumps(obj, ensure_ascii=False, separators=(",", ":"))


CONDITION_NAMES = {"S1":"S1_资源环境实验", "E01-A":"E01-A_独立目录对照组", "E01-B":"E01-B_共享目录组", "SMOKE":"单智能体短测试"}


def create_run_folder(root, condition, started):
    stem = started.strftime("%Y-%m-%d_%H时%M分%S秒_") + CONDITION_NAMES[condition]
    root.mkdir(parents=True, exist_ok=True)
    number = 1
    while True:
        folder = root / (stem if number == 1 else f"{stem}_第{number}次")
        try:
            folder.mkdir()
            return folder
        except FileExistsError:
            number += 1


def event_log_path(folder):
    legacy = folder / "events.jsonl"
    return legacy if legacy.exists() else folder / (folder.name + "_事件日志.jsonl")


class Journal:
    def __init__(self, folder):
        self.folder = folder
        self.log_path = event_log_path(folder)
        self.db = sqlite3.connect(folder / "state.sqlite", timeout=10)
        self.db.execute("PRAGMA journal_mode=WAL")
        self.db.execute("PRAGMA synchronous=FULL")
        self.db.executescript("CREATE TABLE IF NOT EXISTS state(id INTEGER PRIMARY KEY, data TEXT);"
                              "CREATE TABLE IF NOT EXISTS events(id INTEGER PRIMARY KEY, data TEXT);"
                              "CREATE TABLE IF NOT EXISTS memories(seq INTEGER PRIMARY KEY, actor TEXT, local_id INTEGER,"
                              " memory_id TEXT, turn INTEGER, type TEXT, content TEXT, step INTEGER, source_event INTEGER,"
                              " UNIQUE(actor,local_id));"
                              "CREATE TABLE IF NOT EXISTS recall_pages(actor TEXT,page_id TEXT,plan TEXT,PRIMARY KEY(actor,page_id));")
        self.upgrade_memory_index()

    def upgrade_memory_index(self):
        columns = {row[1] for row in self.db.execute("PRAGMA table_info(memories)")}
        if {"step","source_event"}<=columns:
            return
        with self.db:
            self.db.execute("BEGIN IMMEDIATE")
            columns = {row[1] for row in self.db.execute("PRAGMA table_info(memories)")}
            if {"step","source_event"}<=columns:
                return
            for column in ("step","source_event"):
                if column not in columns:
                    self.db.execute(f"ALTER TABLE memories ADD COLUMN {column} INTEGER")
            attempts = {}
            for seq,raw in self.db.execute("SELECT id,data FROM events ORDER BY id"):
                event = json.loads(raw)
                attempt,actor = event.get("attempt_id"),event.get("actor")
                if event["kind"]=="request" and attempt is not None:
                    attempts[attempt] = event.get("cognitive_step")
                step = attempts.get(attempt)
                if event["kind"]=="incomplete_reasoning":
                    step = event.get("record",{}).get("cognitive_step",step)
                for record in event.get("memory_records",[]):
                    self.db.execute("UPDATE memories SET step=?,source_event=? WHERE actor=? AND memory_id=?",
                                    (step,seq,actor,record["memory_id"]))

    def load(self):
        return json.loads(self.db.execute("SELECT data FROM state WHERE id=1").fetchone()[0])

    def save(self, s, kind, **details):
        a = s.get("active") or {}
        event = {"time": now(), "kind": kind, "global_round": s["slot"] // len(s["agents"]) + 1,
                 "attempt_id": a.get("id"), "actor": a.get("actor"), "turn": a.get("turn"), **details}
        entries = []
        with self.db:
            if event["actor"] is not None and s["config"].get("memory_mode")=="M1":
                records = archive(event)
                if records:
                    who = event["actor"]
                    number = self.db.execute("SELECT COALESCE(MAX(local_id),0) FROM memories WHERE actor=?",(who,)).fetchone()[0]
                    step = event.get("cognitive_step",a.get("cognitive_step"))
                    for index,(memory_type,data) in enumerate(records,number+1):
                        entries.append((who,index,f"m{index}",event["turn"],memory_type,dump(data),step))
                    self.db.executemany("INSERT INTO memories(actor,local_id,memory_id,turn,type,content,step) VALUES(?,?,?,?,?,?,?)",entries)
                    event["memory_records"] = [{"memory_id":r[2],"type":r[4],"step":r[6]} for r in entries]
                    if a:
                        a.setdefault("references",[]).extend(r[2] for r in entries)
                        if kind=="action" and s["config"].get("context_layout")=="compact_i":
                            a.setdefault("action_refs",{})[str(event["result"]["index"])] = [r[2] for r in entries]
                    if kind=="incomplete_reasoning":
                        event["record"]["references"].extend(r[2] for r in entries)
            self.db.execute("INSERT OR REPLACE INTO state VALUES(1,?)", (dump(s),))
            cursor = self.db.execute("INSERT INTO events(data) VALUES(?)", (dump(event),))
            if entries:
                self.db.executemany("UPDATE memories SET source_event=? WHERE actor=? AND local_id=?",
                                    [(cursor.lastrowid,r[0],r[1]) for r in entries])
        with self.log_path.open("a", encoding="utf-8") as f:
            f.write(dump({"seq": cursor.lastrowid, **event}) + "\n")
        brief = ""
        if kind == "action":
            result = details["result"]
            item = result["request"]
            signature = item.get("action") if isinstance(item, dict) else "?"
            brief = f" {signature} · {result['status']}"
        elif kind == "attempt_end":
            brief = " · 已计轮" if details["success"] else " · 未完成"
        elif kind == "paused":
            brief = " · " + details["reason"]
        print(f"[{self.folder.name}] {event['actor'] or '·'}  轮 {event['turn'] or '–'}  尝试 {event['attempt_id'] or '–'}  {kind}{brief}", flush=True)

    def rebuild(self):
        tmp = self.folder / "events.rebuild"
        with tmp.open("w", encoding="utf-8") as f:
            for i, raw in self.db.execute("SELECT id,data FROM events ORDER BY id"):
                f.write(dump({"seq": i, **json.loads(raw)}) + "\n")
        os.replace(tmp, self.log_path)
