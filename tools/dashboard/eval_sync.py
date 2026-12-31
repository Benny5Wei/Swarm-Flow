"""Version completed zero-privilege summaries and their matching replay videos."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
import re
from shutil import copyfileobj
from tempfile import TemporaryDirectory
from zipfile import ZIP_STORED, ZipFile, ZipInfo

from tools.dashboard.reviews import Conflict, atomic_write, encode

FIELDS = """
task_id task_slug level scene_id prompt_zh model privilege_mode status steps_taken duration_s
process_score_pct milestone_score_pct milestones_passed milestones_total check_score_pct
checks_passed checks_total safety_score_pct collisions_count min_separation_m binary_success
updated_at score_valid finding_correct
""".split()


def file_signature(path):
    try:
        stat = path.stat()
    except FileNotFoundError:
        return None
    return stat.st_dev, stat.st_ino, stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns


def archive_name(path):
    with path.open("rb") as stream:
        digest = hashlib.file_digest(stream, "blake2s").hexdigest()[:20]
    return f"cofly-s/eval-videos-{digest}.zip"


def public_summary(key, data):
    if not isinstance(key, str) or not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,159}", key):
        raise Conflict("评测目录名称无效")
    if (not data.get("task_id") or not data.get("model") or data.get("status") != "completed"
            or data.get("privilege_mode") != "zero_privilege_fpv" or data.get("score_valid") is False
            or type(data.get("process_score_pct")) not in (float, int)):
        raise Conflict("评测记录缺少有效的零特权结果")
    row = {name: data[name] for name in FIELDS if name in data}
    row["milestone_details"] = [
        {name: item[name] for name in ("index", "title_zh", "passed", "reason") if name in item}
        for item in data.get("milestone_details", [])
    ]
    return dict(row, run_key=key, video_relpath=f"{key}/eval_video.mp4")


class EvalStore:
    def __init__(self, root: Path):
        self.root = root
        self.results = root.parents[1] / "tools/cofly_eval/results"
        self.archive = root / "eval-videos.zip"
        self.signature = None
        self.cached = None

    def snapshot(self):
        paths = {}
        for folder in sorted(self.results.glob("*")):
            if not folder.is_dir() or folder.is_symlink():
                continue
            for name in ("summary.json", "eval_video.mp4"):
                path = folder / name
                if path.is_symlink():
                    raise Conflict("评测同步不接受符号链接")
                paths[path] = file_signature(path)
        return paths

    def current(self):
        return self.cached is not None and self.signature == (self.snapshot(), file_signature(self.archive))

    def publication(self):
        if self.current():
            return self.cached
        snapshot = self.snapshot()
        entries = []
        for path, signature in snapshot.items():
            if path.name != "summary.json" or signature is None:
                continue
            data = json.loads(path.read_text())
            if (data.get("status") != "completed" or data.get("privilege_mode") != "zero_privilege_fpv"
                    or data.get("score_valid") is False):
                continue
            row = public_summary(path.parent.name, data)
            if not (self.results / row["video_relpath"]).stat().st_size:
                raise Conflict("评测视频为空")
            entries.append(row)
        if not entries:
            raise Conflict("本地暂无已完成的零特权评测，可下载远端结果")
        self.root.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(dir=self.root) as folder:
            staged = Path(folder) / self.archive.name
            with ZipFile(staged, "w") as archive:
                for row in entries:
                    name = row["video_relpath"]
                    with (self.results / name).open("rb") as src, archive.open(ZipInfo(name), "w") as dst:
                        copyfileobj(src, dst, 1024 * 1024)
            if snapshot != self.snapshot():
                raise Conflict("打包期间评测已更新，请重新同步")
            remote = archive_name(staged)
            staged.replace(self.archive)
        self.cached = dict(schema="cofly-zero-privilege-v1", entries=entries,
                           video_archive=remote, video_bytes=self.archive.stat().st_size)
        self.signature = snapshot, file_signature(self.archive)
        return self.cached

    def stage(self, folder, publication, expected):
        archive = folder / self.archive.name
        entries = publication["entries"]
        if (publication.get("schema") != "cofly-zero-privilege-v1" or not entries
                or publication["video_archive"] != archive_name(archive)):
            raise Conflict("远端评测清单与视频包不匹配")
        targets = {}
        with ZipFile(archive) as videos:
            names = [row["video_relpath"] for row in entries]
            if videos.namelist() != names or len(set(names)) != len(names):
                raise Conflict("评测视频清单不一致")
            for row in entries:
                key = row["run_key"]
                if public_summary(key, row) != row or (self.results / key).is_symlink():
                    raise Conflict("远端评测记录或目录无效")
                info = videos.getinfo(row["video_relpath"])
                if info.compress_type != ZIP_STORED or not info.file_size:
                    raise Conflict("评测视频格式无效")
                summary = Path(key) / "summary.json"
                video = Path(row["video_relpath"])
                atomic_write(folder / summary, encode(row))
                with videos.open(info) as src, (folder / video).open("xb") as dst:
                    copyfileobj(src, dst, 1024 * 1024)
                for name in (summary, video):
                    path = self.results / name
                    targets[path] = expected.get(path)
        return targets
