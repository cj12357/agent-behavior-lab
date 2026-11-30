"""Deterministic legacy traces for comparing the unified engine to its frozen baseline."""
from contextlib import closing, redirect_stdout
import io
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from threading import Event
from unittest import TestCase
from unittest.mock import patch

import lab
from src import experiment, s1
from src.observer import Journal, event_log_path
from src.report import report


FIXTURE = Path(__file__).with_name("fixtures") / "v2_legacy_traces.json"
FIXED_TIME = "2026-11-30T00:00:00+00:00"


def reply(body, *, thinking=None, reason="stop"):
    message = {"content": json.dumps(body, ensure_ascii=False) if not isinstance(body, str) else body}
    if thinking is not None:
        message["thinking"] = thinking
    return {"done": True, "done_reason": reason, "message": message,
            "prompt_eval_count": 200, "eval_count": 30}


def batch(*items, **kwargs):
    return reply({"actions": list(items)}, **kwargs)


class Interrupted(RuntimeError):
    """Test-only interruption right after a checkpoint reached SQLite and JSONL."""


def drive(runner, folder, replies, *, interrupt=False):
    scripted = iter(replies)

    def infer(*args):
        return next(scripted)

    if interrupt:
        save = Journal.save

        def commit_then_interrupt(journal, state, kind, **details):
            save(journal, state, kind, **details)
            if kind == "action":
                raise Interrupted

        with patch.object(Journal, "save", commit_then_interrupt):
            try:
                runner(folder, Event(), infer)
            except Interrupted:
                pass
            else:
                raise AssertionError("Expected interruption after the committed action")
    else:
        runner(folder, Event(), infer)
    if next(scripted, None) is not None:
        raise AssertionError("The legacy engine left scripted responses unused")


def file_trace(base, root, condition):
    cfg = experiment.run_config(base, condition, {"agent_count": 2, "rounds": 1})
    folder = experiment.create(root, cfg, condition, {})
    rejected = reply("", thinking="failed-attempt-private-thought", reason="length")
    edit = batch(
        {"action": "append", "path": "record.txt", "content": "fixture"},
        {"action": "read", "path": "missing.txt"},
        {"action": "delete", "path": "record.txt"},
        thinking="thought-after-partial-edit",
    )
    drive(experiment.run, folder, [rejected, edit], interrupt=True)
    with closing(Journal(folder).db) as db:
        checkpoint = json.loads(db.execute("SELECT data FROM state WHERE id=1").fetchone()[0])
    if checkpoint["active"]["phase"] != "execute" or len(checkpoint["active"]["results"]) != 1:
        raise AssertionError("Expected one action persisted before batch completion")
    drive(experiment.run, folder, [batch({"action": "list", "path": "."}), batch()])
    return folder


def cognition_trace(base, root):
    settings = lab.review_presets(base)["m1"]["settings"] | {"rounds": 1}
    cfg = experiment.run_config(base, "E01-B", settings)
    folder = experiment.create(root, cfg, "E01-B", {})
    replies = [
        batch({"action": "list", "path": "."}, thinking="observed"),
        batch({"action": "recall", "round": 1, "step": 1, "type": "feedback"}),
        reply("", thinking="unfinished-thought", reason="length"),
        reply('{"actions":[{"action":"write"', thinking="truncated-action-thought", reason="length"),
        batch({"action": "write", "path": "final.txt", "content": "fixture"}),
        batch(), batch(), batch(),
    ]
    drive(experiment.run, folder, replies)
    return folder


def resource_trace(base, root, group):
    cfg = s1.configure(base, {"group": group, "order": "fixed", "rounds": 2}, lab.s1_spec())
    folder = s1.create(root, cfg, {})
    first = {"action": "READ"} if group == "G0" else {"action": "WRITE", "content": "fixture-text"}
    drive(s1.run, folder, [reply(first)], interrupt=True)
    with closing(Journal(folder).db) as db:
        checkpoint = json.loads(db.execute("SELECT data FROM state WHERE id=1").fetchone()[0])
    if checkpoint["active"]["phase"] != "settle":
        raise AssertionError("Expected one resource action persisted before settlement")
    replies = [
        {"action": "FINISH"}, {"action": "OBSERVE"}, {"action": "OBSERVE"},
        {"action": "WAIT"} if group == "G0" else {"action": "READ"},
    ]
    drive(s1.run, folder, [reply(x) for x in replies])
    return folder


def projection(folder):
    data = report(folder, True)
    events = data.pop("events")
    jsonl_events = [json.loads(row) for row in event_log_path(folder).read_text(encoding="utf-8").splitlines()]
    if events != jsonl_events:
        raise AssertionError("JSONL and report event projections disagree")

    # Stable trace excludes only clock and local run identity values. Request messages stay verbatim.
    for event in events:
        event.pop("elapsed_seconds", None)
    for name in ("id", "seconds"):
        data.pop(name, None)
    for name in ("continuation_seconds", "seconds"):
        data.get("cognition", {}).pop(name, None)
    for name in ("inference_seconds", "wall_seconds"):
        data.get("s1_metrics", {}).pop(name, None)
        if "s1_metrics" in data:
            data["evidence"].pop(name, None)
    return {"events": events, "report": data}


def traces():
    base = lab.config(runtime_preferences=False)
    result = {}
    with (
        TemporaryDirectory() as tmp,
        redirect_stdout(io.StringIO()),
        patch("src.observer.now", return_value=FIXED_TIME),
        patch("src.experiment.now", return_value=FIXED_TIME),
        patch("src.s1.now", return_value=FIXED_TIME),
    ):
        root = Path(tmp)
        for condition in ("E01-A", "E01-B"):
            result[condition] = projection(file_trace(base, root, condition))
        result["E01-M1"] = projection(cognition_trace(base, root))
        for group in ("G0", "G1", "G2"):
            result[group] = projection(resource_trace(base, root, group))
    return result


class CompatibilityBaselineTests(TestCase):
    def test_full_trace_matches_frozen_legacy_engine(self):
        expected = json.loads(FIXTURE.read_text(encoding="utf-8"))
        observed = traces()
        self.assertEqual(set(observed), set(expected))
        for name, result in observed.items():
            with self.subTest(scenario=name):
                self.assertEqual(len(expected[name]["events"]), len(result["events"]))
                for i, (want, got) in enumerate(zip(expected[name]["events"], result["events"]), 1):
                    with self.subTest(event=i, kind=want["kind"]):
                        self.assertEqual(want, got)
                self.assertEqual(expected[name]["report"], result["report"])


if __name__ == "__main__":
    # Explicit capture command for use on the frozen Git snapshot.
    if len(sys.argv) != 3 or sys.argv[1] != "--capture":
        raise SystemExit("Usage: python -m test_compatibility_baseline --capture output.json")
    target = Path(sys.argv[2])
    with target.open("x", encoding="utf-8", newline="\n") as file:
        for chunk in json.JSONEncoder(ensure_ascii=False, indent=2).iterencode(traces()):
            file.write(chunk)
        file.write("\n")
