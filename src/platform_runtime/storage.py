"""One run-scoped transaction, with independent research and actor-facing ports."""
from contextlib import closing
import json
from pathlib import Path
import sqlite3

from .. import recall
from .memory import PrivateMemoryView


def pack(value):
    return json.dumps(value, ensure_ascii=False, separators=(",", ":"), allow_nan=False)


SCHEMA = """
CREATE TABLE IF NOT EXISTS run_meta(id INTEGER PRIMARY KEY CHECK(id=1), run_id TEXT NOT NULL, actors TEXT NOT NULL);
CREATE TABLE IF NOT EXISTS checkpoints(id INTEGER PRIMARY KEY CHECK(id=1), data TEXT NOT NULL);
CREATE TABLE IF NOT EXISTS events(id INTEGER PRIMARY KEY, data TEXT NOT NULL);
CREATE TABLE IF NOT EXISTS memories(
    seq INTEGER PRIMARY KEY, actor TEXT NOT NULL, local_id INTEGER NOT NULL,
    memory_id TEXT NOT NULL, turn INTEGER NOT NULL, type TEXT NOT NULL, content TEXT NOT NULL,
    step INTEGER, source_event INTEGER REFERENCES events(id), UNIQUE(actor,local_id)
);
CREATE TABLE IF NOT EXISTS recall_pages(
    actor TEXT NOT NULL, page_id TEXT NOT NULL, plan TEXT NOT NULL, PRIMARY KEY(actor,page_id)
);
"""


class RunStore:
    """Trusted runtime port. Never pass this object to an actor or model adapter."""
    def __init__(self, path, run_id, actors):
        self._path = Path(path)
        self._actors = frozenset(actors)
        identity = (run_id, pack(sorted(self._actors)))
        with closing(self._connect()) as db, db:
            tables = {row[0] for row in db.execute("SELECT name FROM sqlite_master WHERE type='table'")}
            if tables and "run_meta" not in tables:
                raise ValueError("只接受新运行的检查点文件，历史数据库使用原协议")
            if "run_meta" in tables:
                existing = db.execute("SELECT run_id,actors FROM run_meta WHERE id=1").fetchone()
                if existing != identity:
                    raise ValueError("检查点运行标识不匹配")
            db.executescript(SCHEMA)
            db.execute("INSERT OR IGNORE INTO run_meta VALUES(1,?,?)", identity)
            if db.execute("SELECT run_id,actors FROM run_meta WHERE id=1").fetchone() != identity:
                raise ValueError("检查点运行标识不匹配")

    def _connect(self):
        db = sqlite3.connect(self._path)
        db.execute("PRAGMA foreign_keys=ON")
        return db

    def checkpoint(self):
        with closing(self._connect()) as db:
            row = db.execute("SELECT data FROM checkpoints WHERE id=1").fetchone()
        return json.loads(row[0]) if row else None

    def commit(self, state, *, event=None, records=(), link=None, pages=()):
        with closing(self._connect()) as db, db:
            db.execute("BEGIN IMMEDIATE")
            for actor, page_id, plan in pages:
                if actor not in self._actors or event is not None and event.get("actor") != actor:
                    raise ValueError("无效的私有分页归属")
                db.execute("INSERT OR IGNORE INTO recall_pages(actor,page_id,plan) VALUES(?,?,?)",
                           (actor, page_id, plan))
            seq = db.execute("INSERT INTO events(data) VALUES(?)", (pack(event),)).lastrowid if event is not None else None
            refs = []
            for row in records:
                if row.actor not in self._actors or row.kind not in recall.TYPES:
                    raise ValueError("无效的私有记忆记录")
                if event is not None and event.get("actor") != row.actor:
                    raise ValueError("研究事件与私有记忆归属不一致")
                next_id = db.execute("SELECT COALESCE(MAX(local_id),0)+1 FROM memories WHERE actor=?",
                                     (row.actor,)).fetchone()[0]
                memory_id = f"m{next_id}"
                db.execute(
                    "INSERT INTO memories(actor,local_id,memory_id,turn,type,content,step,source_event) VALUES(?,?,?,?,?,?,?,?)",
                    (row.actor, next_id, memory_id, row.turn, row.kind, pack(row.content), row.step, seq))
                refs.append(memory_id)
            if link is not None:
                link(refs)
                if seq is not None:
                    db.execute("UPDATE events SET data=? WHERE id=?", (pack(event), seq))
            db.execute("INSERT OR REPLACE INTO checkpoints VALUES(1,?)", (pack(state),))
        return seq, refs

    def private_view(self, actor, settings, budget, *, through=None, stage_pages=None):
        if actor not in self._actors:
            raise ValueError("未知记忆个体")
        with closing(self._connect()) as db:
            cutoff = db.execute("SELECT COALESCE(MAX(local_id),0) FROM memories WHERE actor=?", (actor,)).fetchone()[0]
        if through is not None:
            cutoff = min(cutoff, through)
        config = dict(settings)

        def query(item):
            with closing(self._connect()) as db, db:
                return recall.query(db, actor, item, config, budget, through=cutoff, stage_pages=stage_pages)

        return PrivateMemoryView(query, cutoff)

    def research_view(self):
        return ResearchView(self._path)


class ResearchView:
    """Read-only research projection. It has no private lookup or write method."""
    def __init__(self, path):
        self._uri = path.resolve().as_uri() + "?mode=ro"

    def events(self):
        with closing(sqlite3.connect(self._uri, uri=True)) as db:
            return [json.loads(raw) | {"seq": seq} for seq, raw in db.execute("SELECT id,data FROM events ORDER BY id")]

    def export_jsonl(self):
        return "".join(pack(event) + "\n" for event in self.events())
