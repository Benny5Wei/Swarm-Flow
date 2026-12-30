"""Independent, explicit publication of the task batch and its anonymized review history."""
from __future__ import annotations

import json
from pathlib import Path
import tempfile
import threading

from tools.dashboard.reviews import Conflict, ReviewStore, atomic_write, encode, now, revision

REPO = "bennywei/swarm-flow_temp"
URL = f"https://www.modelscope.cn/datasets/{REPO}/files"
PATHS = {"tasks": "cofly-s/tasks.json", "reviews": "cofly-s/reviews.json"}


class ModelScope:
    def __init__(self, token=None):
        self.token = token

    def connect(self):
        from modelscope_hub import HubApi

        self.api = HubApi(token=self.token, download_total_timeout=75)

    def files(self):
        return {f.path: f.size for f in self.api.list_repo_files(REPO, "dataset")}

    def read(self, path):
        with tempfile.TemporaryDirectory() as cache:
            local = self.api.download_file(REPO, "dataset", path, local_dir=cache, force=True)
            return json.loads(Path(local).read_text(encoding="utf-8"))

    def upload(self, path, source):
        if self.api.whoami().username != REPO.split("/")[0]:
            raise PermissionError("ModelScope 登录身份与目标仓库不符")
        self.api.upload_file(REPO, "dataset", source, path_in_repo=path,
                             commit_message=f"Update {path}", disable_tqdm=True)


class ReviewSync:
    def __init__(self, store: ReviewStore, remote: ModelScope):
        self.store = store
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
                if info["state"] == "synced" and revision(self.store.publication(kind)) != self.saved[kind]["version"]:
                    info.update(state="pending", message="本地已有更新，请重新同步")
            return {"repo_url": URL, **{k: dict(v) for k, v in self.channels.items()}}

    def start(self, kind, action):
        if not isinstance(kind, str) or action not in ("check", "upload") or (
            kind not in PATHS and (kind, action) != ("all", "check")
        ):
            raise ValueError("请选择题目或评审意见单独同步")
        with self.lock:
            if self.busy:
                raise Conflict("正在检查或同步，请稍后重试")
            self.busy = True
            kinds = list(PATHS) if kind == "all" else [kind]
            for key in kinds:
                if action == "upload":
                    self.channels[key].update(state="uploading", message="正在核对并上传，完成后将回读校验")
                else:
                    self.channels[key].update(state="checking", message="正在核对 ModelScope 文件")
            threading.Thread(target=self.run, args=(kinds, action), daemon=True).start()
            return self.status()

    def run(self, kinds, action):
        try:
            for kind in kinds:
                try:
                    self.remote.connect()
                    state, message = self.sync_one(kind, action == "upload")
                except Conflict as exc:
                    state, message = "conflict", str(exc)
                except Exception as exc:
                    # Provider exceptions can contain signed URLs and request details.
                    state, message = "error", f"同步失败（{type(exc).__name__}），请检查网络、授权和文件后重试"
                with self.lock:
                    self.channels[kind].update(state=state, message=message, checked_at=now(),
                                               synced_at=self.saved.get(kind, {}).get("time"))
        finally:
            with self.lock:
                self.busy = False

    def sync_one(self, kind, upload):
        local = self.store.publication(kind)
        path = PATHS[kind]
        files = self.remote.files()
        remote = self.remote.read(path) if path in files else None
        previous = self.saved.get(kind, {})
        if kind == "reviews" and remote and remote.get("reviews") and not local["reviews"]:
            raise Conflict("本地意见为空，已停止覆盖远端记录")
        if remote is not None and remote != local and revision(remote) != previous.get("version"):
            raise Conflict("远端已有其他版本，已停止覆盖。请先核对并合并远端内容。")
        archive = local.get("video_archive")
        if archive and archive in files and files[archive] != local["video_bytes"]:
            raise Conflict("远端视频包大小不符，已停止覆盖")
        missing = archive and archive not in files
        if not upload and (missing or remote != local):
            return "pending", "远端缺少文件或本地有更新"
        if missing:
            self.remote.upload(archive, self.store.archive)
            files = self.remote.files()
            if files.get(archive) != local["video_bytes"]:
                raise IOError("视频包上传后核对失败")
            if path in files and self.remote.read(path) != remote:
                raise Conflict("上传视频时题目已被他人更新")
        if remote != local:
            self.remote.upload(path, encode(local))
            if self.remote.read(path) != local:
                raise IOError("远端文件与本次上传内容不一致")
        version = revision(local)
        synced = now() if upload and (missing or remote != local) else previous.get("time")
        with self.lock:
            self.saved[kind] = {"version": version, "time": synced}
            atomic_write(self.receipt, encode(self.saved))
        if kind == "tasks":
            return "synced", f"{len(local['tasks'])} 道题及配套视频已核对"
        return "synced", f"{len(local['reviews'])} 条意见与远端一致，含历史版本"
