"""Synchronize the task batch and its anonymized review history independently."""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
import json
import os
from pathlib import Path
import re
from shutil import copy2
from tempfile import mkdtemp, TemporaryDirectory
import threading
from zipfile import BadZipFile

from tools.dashboard.eval_sync import EvalStore, file_signature
from tools.dashboard.reviews import Conflict, ReviewStore, atomic_write, encode, now, revision

REPO = "bennywei/swarm-flow_temp"
URL = f"https://www.modelscope.cn/datasets/{REPO}/files"
PATHS = {kind: f"cofly-s/{kind}.json" for kind in ("tasks", "reviews", "evals")}
PART_BYTES = 4 * 1024 * 1024
ACTIVE_MESSAGES = {
    "check": ("checking", "正在核对 ModelScope 文件"),
    "upload": ("uploading", "正在上传并回读校验，远端文件将被覆盖"),
    "download": ("downloading", "正在下载并校验，完成后备份并覆盖本地文件"),
}


@dataclass(frozen=True)
class RemoteFile:
    size: int
    revision: str | None


class ModelScope:
    def __init__(self, token=None):
        self.token = token
        self.api = None

    def connect(self):
        from modelscope_hub import HubApi

        if self.api is None:
            self.api = HubApi(token=self.token, download_total_timeout=75)

    def files(self):
        self.connect()
        rows = self.api.legacy.list_repo_files(REPO, "dataset", root="cofly-s")
        return {row["Path"]: RemoteFile(row["Size"], row.get("Revision")) for row in rows}

    def read(self, path, entry):
        with self.api.legacy.download_stream(REPO, "dataset", path, revision=entry.revision or "master") as response:
            if len(response.content) != entry.size:
                raise IOError("远端文件长度与目录不一致")
            return json.loads(response.content)

    def download(self, path, entry, target):
        with target.open("xb", buffering=0) as stream:
            if entry.revision and entry.size > PART_BYTES:
                # Only combine ranges pinned to the same immutable file version.
                def fetch(start):
                    end = min(start + PART_BYTES, entry.size)
                    headers = {"Range": f"bytes={start}-{end - 1}"}
                    with self.api.legacy.download_stream(
                        REPO, "dataset", path, revision=entry.revision, headers=headers
                    ) as response:
                        if response.status_code == 200 and start == 0:
                            self.write_range(response, stream, 0, entry.size)
                            return False
                        expected = f"bytes {start}-{end - 1}/{entry.size}"
                        if response.status_code != 206 or response.headers.get("Content-Range") != expected:
                            raise IOError("远端视频分段范围不符")
                        self.write_range(response, stream, start, end)
                        return True

                if fetch(0):
                    with ThreadPoolExecutor(max_workers=4) as pool:
                        list(pool.map(fetch, range(PART_BYTES, entry.size, PART_BYTES)))
            else:
                with self.api.legacy.download_stream(
                    REPO, "dataset", path, revision=entry.revision or "master"
                ) as response:
                    self.write_range(response, stream, 0, entry.size)

    @staticmethod
    def write_range(response, stream, start, end):
        offset = start
        for chunk in response.iter_content(chunk_size=1024 * 1024):
            if offset + len(chunk) > end or os.pwrite(stream.fileno(), chunk, offset) != len(chunk):
                raise IOError("视频分段写入长度异常")
            offset += len(chunk)
        if offset != end:
            raise IOError("远端文件长度与目录不一致")

    def upload(self, path, source):
        if self.api.whoami().username != REPO.split("/")[0]:
            raise PermissionError("ModelScope 登录身份与目标仓库不符")
        self.api.upload_file(REPO, "dataset", source, path_in_repo=path,
                             commit_message=f"Update {path}", disable_tqdm=True)


class ReviewSync:
    def __init__(self, store: ReviewStore, remote: ModelScope):
        self.store = store
        self.evals = EvalStore(store.root)
        self.remote = remote
        self.lock = threading.RLock()
        self.receipt = store.root / "sync-state.json"
        self.saved = json.loads(self.receipt.read_text()) if self.receipt.is_file() else {}
        self.channels = {kind: dict(state="unknown", message="点击检查以核对远端文件", path=path,
                                    checked_at=None, synced_at=self.saved.get(kind, {}).get("time"))
                         for kind, path in PATHS.items()}
        self.busy = False

    def status(self):
        with self.lock:
            for kind, info in self.channels.items():
                if info["state"] != "synced":
                    continue
                try:
                    if kind == "evals" and not self.evals.current():
                        info.update(state="pending", message="评测已有更新，请重新检查")
                        continue
                    local_version = revision(self.publication(kind))
                except (OSError, ValueError, KeyError, BadZipFile):
                    info.update(state="error", message="无法读取本地文件，可下载覆盖本地")
                    continue
                if local_version != self.saved[kind]["version"]:
                    info.update(state="pending", message="本地已有更新，请重新同步")
            return {"repo_url": URL, "busy": self.busy, **{k: dict(v) for k, v in self.channels.items()}}

    def start(self, kind, action):
        if not isinstance(kind, str) or not isinstance(action, str) or action not in ACTIVE_MESSAGES or (
            kind not in PATHS and (kind, action) != ("all", "check")
        ):
            raise ValueError("请选择题目、评审意见或零特权评测单独同步")
        with self.lock:
            if self.busy:
                raise Conflict("正在检查或同步，请稍后重试")
            kinds = list(PATHS) if kind == "all" else [kind]
            expected = {}
            if action == "download":
                targets = [self.store.catalog, self.store.archive] if kind == "tasks" else [self.store.opinions]
                with self.store.lock:
                    expected = (self.evals.snapshot() if kind == "evals" else
                                {path: file_signature(path) for path in targets})
            self.busy = True
            state, message = ACTIVE_MESSAGES[action]
            for key in kinds:
                self.channels[key].update(state=state, message=message)
            threading.Thread(target=self.run, args=(kinds, action, expected), daemon=True).start()
            return self.status()

    def run(self, kinds, action, expected=None):
        try:
            try:
                files = self.remote.files()
            except Exception as exc:
                for kind in kinds:
                    self.finish(kind, "error", type(exc).__name__)
                return

            def process(kind):
                try:
                    result = (self.download(kind, files, expected) if action == "download"
                              else self.sync_one(kind, action, files))
                    self.finish(kind, *result)
                except Conflict as exc:
                    self.finish(kind, "conflict", str(exc))
                except Exception as exc:
                    self.finish(kind, "error", type(exc).__name__)

            if len(kinds) == 1:
                process(kinds[0])
            else:
                with ThreadPoolExecutor(max_workers=len(kinds)) as pool:
                    list(pool.map(process, kinds))
        finally:
            with self.lock:
                self.busy = False

    def finish(self, kind, state, message):
        if state == "error":
            # Provider exceptions can contain signed URLs and request details.
            message = f"同步失败（{message}），请检查网络、授权和文件后重试"
        with self.lock:
            self.channels[kind].update(state=state, message=message, checked_at=now(),
                                       synced_at=self.saved.get(kind, {}).get("time"))

    def sync_one(self, kind, action, files=None):
        local = self.publication(kind)
        version = revision(local)
        path = PATHS[kind]
        if files is None:
            files = self.remote.files()
        entry = files.get(path)
        previous = self.saved.get(kind, {})
        if entry is None:
            remote_version = None
        elif entry.revision and entry.revision == previous.get("remote_revision"):
            remote_version = previous["version"]
        elif action == "upload":
            remote_version = None
        else:
            remote_version = revision(self.remote.read(path, entry))
        changed = remote_version != version
        archive = local.get("video_archive")
        video_changed = archive and (archive not in files or files[archive].size != local["video_bytes"])
        if action == "check":
            if remote_version and changed and remote_version != previous.get("version"):
                raise Conflict("本地与远端版本不同，可上传覆盖远端或下载覆盖本地")
            if video_changed or changed:
                return "pending", "远端缺少匹配文件或本地有更新"
        if video_changed:
            self.remote.upload(archive, self.evals.archive if kind == "evals" else self.store.archive)
            files = self.remote.files()
            if archive not in files or files[archive].size != local["video_bytes"]:
                raise IOError("视频包上传后核对失败")
            current = files.get(path)
            if current != entry:
                raise Conflict("上传视频时远端清单已被他人更新")
        if changed:
            self.remote.upload(path, encode(local))
            entry = self.remote.files()[path]
            if self.remote.read(path, entry) != local:
                raise IOError("远端文件与本次上传内容不一致")
        synced = now() if action == "upload" else previous.get("time")
        self.remember(kind, version, entry, synced)
        label = (f"{len(local['tasks'])} 道题及配套视频" if kind == "tasks"
                 else f"{len(local['entries'])} 条零特权评测及配套视频" if kind == "evals"
                 else f"{len(local['reviews'])} 条意见（含历史版本）")
        if action == "upload" and (video_changed or changed):
            return "synced", f"{label}已上传，旧版可在远端历史恢复"
        return "synced", f"{label}与远端一致"

    def publication(self, kind):
        return self.evals.publication() if kind == "evals" else self.store.publication(kind)

    def download(self, kind, files, expected):
        path = PATHS[kind]
        entry = files.get(path)
        if entry is None:
            raise Conflict("远端尚无文件可下载")
        publication = self.remote.read(path, entry)
        self.store.root.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(prefix=".download-", dir=self.store.root) as folder:
            staged = ReviewStore(Path(folder))
            if kind in ("tasks", "evals"):
                archive = publication["video_archive"]
                prefix = "eval-videos" if kind == "evals" else "videos"
                if not re.fullmatch(r"cofly-s/" + prefix + r"-[a-f0-9]{20}\.zip", archive):
                    raise Conflict("远端清单中的视频包路径无效")
                video = files.get(archive)
                if video is None or video.size != publication["video_bytes"] or video.size <= 0:
                    raise Conflict("远端视频包缺失或大小与清单不符")
                target = staged.root / self.evals.archive.name if kind == "evals" else staged.archive
                self.remote.download(archive, video, target)
            if kind == "evals":
                expected = self.evals.stage(staged.root, publication, expected)
            if kind == "tasks":
                atomic_write(staged.catalog, encode([{k: v for k, v in row.items() if k != "version"}
                                                      for row in publication["tasks"]]))
                if staged.publication("tasks") != publication:
                    raise Conflict("远端题目版本或视频内容与清单不符")
            backup = self.install_download(kind, expected, staged, publication, entry)
            if kind == "evals":
                snapshot = self.evals.snapshot()
                if set(snapshot) != set(expected):
                    return "pending", "下载完成，本机另有其他评测，请核对后上传"
                target.replace(self.evals.archive)
                self.evals.cached = publication
                self.evals.signature = snapshot, file_signature(self.evals.archive)
        return "synced", f"已下载并覆盖本地，原文件备份于 {backup}" if backup else "已下载到本地"

    def install_download(self, kind, expected, staged, publication, entry):
        with self.lock, self.store.write_lock():
            if kind == "reviews":
                if not isinstance(publication["reviews"], list):
                    raise Conflict("远端评审记录格式无效")
                atomic_write(staged.opinions, encode(self.store.restore_reviewers(publication, self.store.records())))
                if staged.publication("reviews") != publication:
                    raise Conflict("远端评审记录格式无效")

            base = self.evals.results if kind == "evals" else self.store.root
            backup = None
            def changed():
                return any(file_signature(path) != signature or path.parent.is_symlink() or path.is_symlink()
                           for path, signature in expected.items())

            if changed():
                raise Conflict("下载期间本地文件已有更新，请刷新后重新下载")
            if any(signature is not None for signature in expected.values()):
                backups = self.store.root / "backups"
                backups.mkdir(exist_ok=True)
                backup = Path(mkdtemp(prefix=f"{kind}-{now()[:10]}-", dir=backups))
                for path, signature in expected.items():
                    if signature is not None:
                        target = backup / path.relative_to(base)
                        target.parent.mkdir(parents=True, exist_ok=True)
                        copy2(path, target)
                if changed():
                    raise Conflict("备份期间本地文件已有更新，请刷新后重新下载")

            installed = []
            try:
                for path in expected:
                    path.parent.mkdir(parents=True, exist_ok=True)
                    (staged.root / path.relative_to(base)).replace(path)
                    installed.append(path)
                self.remember(kind, revision(publication), entry, now())
            except OSError:
                for path in reversed(installed):
                    if expected[path] is None:
                        path.unlink()
                    else:
                        restore = staged.root / path.relative_to(base)
                        os.link(backup / path.relative_to(base), restore)
                        restore.replace(path)
                raise
            return backup.relative_to(self.store.root) if backup else None

    def remember(self, kind, version, entry, synced):
        with self.lock:
            receipt = {"version": version, "remote_revision": entry.revision, "time": synced}
            if receipt != self.saved.get(kind):
                updated = {**self.saved, kind: receipt}
                atomic_write(self.receipt, encode(updated))
                self.saved = updated
