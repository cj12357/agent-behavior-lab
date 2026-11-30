"""Read-only run exports and the launch evidence needed to reproduce them."""
from contextlib import closing
from datetime import datetime, timezone
from hashlib import sha256
from pathlib import Path
from tempfile import NamedTemporaryFile, TemporaryDirectory
from zipfile import ZIP_DEFLATED, ZipFile
import json
import platform
import re
import sqlite3
import subprocess
import unicodedata

from . import run_reports


ARCHIVE_VERSION = 1
DEVICE_NAME = re.compile(r"(?i)^(CON|PRN|AUX|NUL|COM[1-9¹²³]|LPT[1-9¹²³])(?:\.|$)")
WINDOWS_UNSAFE = '<>:"/\\|?*'


def json_bytes(data):
    return (json.dumps(data, ensure_ascii=False, indent=2) + "\n").encode("utf-8")


def json_lines(events):
    return "".join(json.dumps(event, ensure_ascii=False) + "\n" for event in events).encode("utf-8")


def program_version():
    root = Path(__file__).resolve().parents[2]
    files = [root / "lab.py", *root.glob("src/**/*.py"), *root.glob("web/*")]
    digests = {file.relative_to(root).as_posix(): sha256(file.read_bytes()).hexdigest()
               for file in sorted(files) if file.is_file()}
    try:
        revision = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=root, text=True, timeout=3,
                                           stderr=subprocess.DEVNULL).strip()
    except (OSError, subprocess.SubprocessError):
        revision = None
    return {"status": "recorded", "evidence_source": "source_files_on_disk_at_launch",
            "git_head": revision, "python": platform.python_version(),
            "source_sha256": sha256(json_bytes(digests)).hexdigest(), "source_files": digests}


def launch_record(preset, *, entrypoint, revision=None):
    return {"preset": preset, "preset_revision": revision, "entrypoint": entrypoint, "program": program_version()}


def stamp(data):
    return {"run_id": data["id"], "status": data["status"], "last_event": data["last_event"]}


def review_snapshot(review, last_event):
    if review is None:
        return {"review_status": "not_generated", "annotations": None}
    cutoff = review.get("through_event")
    if type(cutoff) is not int or not 0 <= cutoff <= last_event:
        return {"review_status": "outside_snapshot", "annotations": None}
    references = [seq for metric in review.get("metrics", {}).values() for row in metric.get("records", [])
                  for seq in row.get("events", [])]
    references.extend(int(seq) for seq in review.get("thinking_translations", {}) if seq.isdecimal())
    if any(type(seq) is not int or not 1 <= seq <= cutoff for seq in references):
        return {"review_status": "outside_snapshot", "annotations": None}
    return {"review_status": "recorded", "annotations": review}


def safe_name(name):
    # Safe for extraction on Windows as well as in a POSIX ZIP reader.
    name = str(name)
    escaped = "".join(f"%{ord(char):02X}" if char in WINDOWS_UNSAFE or char == "%" or ord(char) < 32 else char
                      for char in name)
    clean = escaped.rstrip(". ")
    clean += "".join(f"%{ord(char):02X}" for char in escaped[len(clean):])
    if DEVICE_NAME.match(escaped):
        clean = "_" + clean
    if len(clean.encode("utf-8")) > 120:
        clean = clean[:30] + "_" + sha256(name.encode("utf-8")).hexdigest()[:12]
    return clean or "_"


def workspace_entries(world):
    names, used = {}, {}

    def component(parent, original):
        key = (parent, original)
        if key not in names:
            base = safe_name(original)
            taken = used.setdefault(parent, set())
            candidate, suffix = base, 1
            while unicodedata.normalize("NFC", candidate).casefold() in taken:
                suffix += 1
                candidate = base + "~" + str(suffix)
            taken.add(unicodedata.normalize("NFC", candidate).casefold())
            names[key] = candidate
        return names[key]

    if "files" in world:
        for space, tree in sorted(world["files"]["trees"].items()):
            area = ("files", component(("files",), space))
            yield "/".join(area) + "/", b"", None
            for path, body in sorted(tree.items()):
                parts = area
                for original in path.split("/"):
                    parts = (*parts, component(parts, original))
                name = "/".join(parts) + ("/" if body is None else "")
                mapping = {"workspace": space, "path": path, "archive_path": name}
                yield name, b"" if body is None else body.encode("utf-8"), mapping
    if "resources" in world:
        yield "资源状态.json", json_bytes(world["resources"]), None
    if "public_text" in world:
        yield "公共文本.json", json_bytes(world["public_text"]), None


def manifest(data, launch, paths, hashes):
    configuration = data["effective"]
    components = {}
    models = {}
    for scope, choices in [("shared", configuration["shared"]),
                           *((f"agent:{agent['id']}", agent["components"]) for agent in configuration["agents"])]:
        components[scope] = {name: entry["version"] for name, entry in choices.items()}
    roles = {route["agent"]: route for route in data["model_roles"]}
    for agent in configuration["agents"]:
        role = roles[agent["id"]]
        model = agent["components"]["model." + role["backend"]]["parameters"]
        models[agent["id"]] = {key: model[key] for key in ("model", "profile", "weight_id", "token_model_blob")
                               if key in model}
    return stamp(data) | {
        "archive_version": ARCHIVE_VERSION,
        "exported_at": datetime.now(timezone.utc).isoformat(),
        "config_schema_version": configuration.get("schema_version"),
        "catalog_version": configuration.get("catalog_version"),
        "components": components,
        "modules": sorted({name.partition(".")[0] for choices in components.values() for name in choices}),
        "preset_status": "recorded" if "preset" in launch else "not_recorded",
        "preset_revision": launch.get("preset_revision"),
        "entrypoint": launch.get("entrypoint"),
        "program_at_launch": launch.get("program") or {"status": "not_recorded"},
        "model_routes": data["model_roles"], "configured_model_identity": models,
        "verified_model_metadata": data.get("model_metadata") or None,
        "model_verification_status": "recorded" if data.get("model_metadata") else "not_generated",
        "workspace_paths": paths, "sha256": hashes,
    }


def export_name(data, suffix):
    base = safe_name(data["preset_id"]) + "_" + data["id"]
    return f"{base}_事件{data['last_event']}_{suffix}"


def export_document(format, data, launch):
    if format == "replay":
        return export_name(data, "实验复盘报告.md"), run_reports.replay(data, launch.get("preset", {}), data["archive_review"])
    if format == "behavior":
        return export_name(data, "Agent行为记录.md"), run_reports.behavior(data, data["archive_review"])
    raise ValueError("未知报告类型")


def build_zip(control, key):
    live = control.database(key)
    with TemporaryDirectory(prefix="abl-run-snapshot-") as folder:
        snapshot = Path(folder) / "state.sqlite"
        with closing(control.connection(live)) as source, closing(sqlite3.connect(snapshot)) as backup:
            source.backup(backup)
            if backup.execute("PRAGMA quick_check").fetchone() != ("ok",):
                raise ValueError("运行数据库快照完整性校验失败")
        data = control.detail(key, export=True, archive=True, database=snapshot)
        launch = data["launch"] or {}
        root = safe_name(data["preset_id"]) + "_" + key + "/"
        preset = launch.get("preset", {"status": "not_recorded", "reason": "历史运行未保存启动预设原件"})
        entries = {
            "01_实验配置/preset.json": json_bytes(preset),
            "01_实验配置/effective.json": json_bytes(data["effective"]),
            "02_原始数据/events.jsonl": json_lines(data["events"]),
            "02_原始数据/research.json": json_bytes(data),
            "03_实验成果/evaluation.json": json_bytes(stamp(data) | {
                "evaluation_status": "recorded" if data["metrics"] else "not_generated", "metrics": data["metrics"]}),
            "03_实验成果/review.json": json_bytes(stamp(data) | data["archive_review"]),
            "04_实验复盘/实验复盘报告.md": run_reports.replay(data, preset, data["archive_review"]).encode("utf-8"),
            "04_实验复盘/Agent行为记录.md": run_reports.behavior(data, data["archive_review"]).encode("utf-8"),
            "03_实验成果/workspace/": b"",
        }
        entries["03_实验成果/workspace/状态.json"] = json_bytes(stamp(data) | {
            "workspace_status": "recorded" if data["world"] else "not_generated", "world": data["world"]})
        paths = []
        for name, content, mapping in workspace_entries(data["world"]):
            entries["03_实验成果/workspace/" + name] = content
            if mapping:
                paths.append(mapping)
        hashes = {name: sha256(content).hexdigest() for name, content in entries.items() if not name.endswith("/")}
        with snapshot.open("rb") as database:
            hashes["02_原始数据/state.sqlite"] = sha256_file(database)
        entries["01_实验配置/manifest.json"] = json_bytes(manifest(data, launch, paths, hashes))
        saved = live.parent / "archives"
        saved.mkdir(exist_ok=True)
        identifier = sha256(json_bytes(hashes)).hexdigest()[:12]
        target = saved / export_name(data, f"完整实验归档_{identifier}.zip")
        with NamedTemporaryFile(dir=saved, suffix=".tmp", delete=False) as staging:
            temp = Path(staging.name)
        try:
            with ZipFile(temp, "w", ZIP_DEFLATED) as archive:
                for directory in ("", "01_实验配置/", "02_原始数据/", "03_实验成果/", "04_实验复盘/"):
                    archive.writestr(root + directory, b"")
                for name, content in entries.items():
                    archive.writestr(root + name, content)
                archive.write(snapshot, root + "02_原始数据/state.sqlite")
            try:
                temp.replace(target)
            except PermissionError:
                if not target.is_file():
                    raise
        finally:
            temp.unlink(missing_ok=True)
    return target


def sha256_file(file):
    digest = sha256()
    while block := file.read(1024 * 1024):
        digest.update(block)
    return digest.hexdigest()
