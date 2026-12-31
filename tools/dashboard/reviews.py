"""Review a published batch of task definitions and the matching MP4 archive."""
from __future__ import annotations

from contextlib import contextmanager
from datetime import datetime, timezone
import fcntl
import hashlib
import json
import os
from pathlib import Path, PurePosixPath
import re
import secrets
import threading
from zipfile import ZipFile

REVIEW_FIELDS = ("task_id", "version", "reviewer_id", "verdict", "comment", "updated_at")


def now() -> str:
    return datetime.now(timezone.utc).isoformat()


def encode(value: object) -> bytes:
    return json.dumps(value, ensure_ascii=False, sort_keys=True, allow_nan=False, indent=2).encode()


def revision(value: object) -> str:
    return hashlib.blake2s(encode(value), digest_size=16).hexdigest()


def atomic_write(path: Path, data: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{secrets.token_hex(6)}")
    with temporary.open("xb") as stream:
        stream.write(data)
        stream.flush()
        os.fsync(stream.fileno())
    temporary.replace(path)


class Conflict(Exception):
    """An editor or another publisher has already changed the target."""


class ReviewStore:
    def __init__(self, root: Path):
        self.root = root
        self.catalog = root / "tasks.json"
        self.archive = root / "videos.zip"
        self.opinions = root / "reviews.json"
        self.lock = threading.RLock()
        self.signature = None
        self.tasks = {}
        self.media = {}
        self.original_versions = {}
        self.archive_name = ""

    def refresh(self):
        if not self.catalog.exists():
            if self.signature:
                raise FileNotFoundError(self.catalog)
            return
        signature = (self.catalog.stat().st_mtime_ns, self.archive.stat().st_mtime_ns)
        if signature == self.signature:
            return
        tasks, media, original_versions = {}, {}, {}
        with self.archive.open("rb") as stream:
            key = hashlib.file_digest(stream, "blake2s").hexdigest()[:20]
        with ZipFile(self.archive) as videos:
            for item in json.loads(self.catalog.read_text(encoding="utf-8")):
                uid = item["id"]
                if not re.fullmatch(r"L[123]-\d+[a-z]?-S\d+", uid) or uid in tasks:
                    raise ValueError("题目编号无效或重复")
                clip = videos.getinfo(item["video_file"])
                name = PurePosixPath(clip.filename)
                if (name.is_absolute() or ".." in name.parts or "\\" in clip.filename
                        or not clip.file_size or name.suffix != ".mp4"):
                    raise ValueError("演示视频无效")
                version = revision([item, clip.CRC, clip.file_size])
                # Link an earlier review only to this exact presentation-only export.
                if "presentation" in item:
                    source = item.copy()
                    layout = source.pop("presentation")
                    if layout["render_version"] == revision([source, clip.CRC, clip.file_size]):
                        original_versions[uid] = layout["source_version"]
                filename = f"{uid}-{version}.mp4"
                target = self.root / "media" / filename
                if not target.is_file() or target.stat().st_size != clip.file_size:
                    atomic_write(target, videos.read(clip))
                media[filename] = target
                tasks[uid] = dict(item, version=version, video_url="/media/review/" + filename)
            if not tasks or sorted(videos.namelist()) != sorted(t["video_file"] for t in tasks.values()):
                raise ValueError("题目和视频必须一一对应")
        self.tasks, self.media = tasks, media
        self.original_versions = original_versions
        self.archive_name = f"cofly-s/videos-{key}.zip"
        self.signature = signature

    def records(self):
        if not self.opinions.exists():
            return []
        return json.loads(self.opinions.read_text(encoding="utf-8"))

    @contextmanager
    def write_lock(self):
        with self.lock:
            self.root.mkdir(parents=True, exist_ok=True)
            with (self.root / ".reviews.lock").open("a") as lockfile:
                fcntl.flock(lockfile, fcntl.LOCK_EX)
                yield

    @staticmethod
    def restore_reviewers(publication, records):
        names = {row["reviewer_id"]: row["reviewer"] for row in records}
        rows = []
        for review in publication["reviews"]:
            row = {key: review[key] for key in REVIEW_FIELDS}
            # Imported reviews from the first two rounds have no timestamp.
            if not row["reviewer_id"] or any(
                not isinstance(value, str) and not (key == "updated_at" and value is None)
                for key, value in row.items()
            ):
                raise ValueError("远端评审记录格式无效")
            reviewer_id = row["reviewer_id"]
            rows.append(dict(row, reviewer=names.get(reviewer_id, "评审员-" + reviewer_id[:8])))
        return rows

    def view(self):
        with self.lock:
            self.refresh()
            tasks = []
            for task in self.tasks.values():
                row = task.copy()
                if row["id"] in self.original_versions:
                    row["original_version"] = self.original_versions[row["id"]]
                tasks.append(row)
            return {"tasks": tasks, "reviews": self.records()}

    def publication(self, kind):
        with self.lock:
            if kind == "reviews":
                records = self.records()
                return {"reviews": [{k: row[k] for k in REVIEW_FIELDS} for row in records]}
            self.refresh()
            if not self.tasks:
                raise ValueError("没有可同步的题目")
            return {"video_archive": self.archive_name, "video_bytes": self.archive.stat().st_size,
                    "tasks": [{k: v for k, v in row.items() if k != "video_url"}
                              for row in self.tasks.values()]}

    def save(self, data):
        fields = ("task_id", "version", "reviewer", "verdict", "comment", "expected_updated_at")
        if any(not isinstance(data.get(k), str) for k in fields):
            raise ValueError("请完整填写评审信息")
        uid, version, name, verdict, comment, expected = (data[k].strip() for k in fields)
        if not name or len(name) > 64 or len(comment) > 4000:
            raise ValueError("请填写姓名（不超过 64 字）和意见（不超过 4000 字）")
        if verdict not in ("通过", "需修改", "待讨论"):
            raise ValueError("评审结论无效")
        if re.search(r"ms-[a-f0-9]{8}-|(?:Bearer|password|token)\s*[=: ]\s*\S+", comment, re.I):
            raise ValueError("请先从意见中移除凭据")
        with self.write_lock():
            self.refresh()
            if self.tasks.get(uid, {}).get("version") != version:
                raise Conflict("题目已更新，请刷新后重新评审")
            records = self.records()
            author = next((r["reviewer_id"] for r in records if r["reviewer"] == name
                           and r["updated_at"]), None)
            latest = next((r for r in reversed(records) if r["reviewer"] == name
                           and r["task_id"] == uid and r["version"] == version), None)
            if expected != (latest["updated_at"] if latest else ""):
                raise Conflict("这条意见已在其他页面更新，请刷新后核对")
            records.append(dict(task_id=uid, version=version, reviewer=name, verdict=verdict,
                                reviewer_id=author or secrets.token_hex(8), comment=comment, updated_at=now()))
            atomic_write(self.opinions, encode(records))
            return {"reviews": records}
