"""ModelScope-backed handoff queue for the local dashboard and the headless worker.

The queue is deliberately file based. A request is immutable after it is created,
and status files are replaceable progress records. ModelScope credentials are read
by the official SDK from its normal environment/configuration and never persisted
in the repository.
"""
from __future__ import annotations

import copy
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import tempfile
import threading
import time
import uuid

REPO_ID = os.environ.get("SWARMFLOW_MODELSCOPE_REPO", "bennywei/swarm-flow_temp")
REPO_TYPE = "dataset"
SCHEMA = "swarmflow-remote-job-v1"
JOB_RE = re.compile(r"JOB_[0-9a-f]{16}\Z")
TERMINAL = {"completed", "failed", "cancelled"}
REMOTE_ROOT = "requests"
STATUS_ROOT = "status"
RESULT_ROOT = "results"


def utc() -> str:
    return datetime.now(timezone.utc).isoformat()


def digest(value: object) -> str:
    return hashlib.sha256(json.dumps(value, ensure_ascii=False, sort_keys=True,
                                     separators=(",", ":"), allow_nan=False).encode()).hexdigest()


def atomic_json(path: Path, value: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
                         encoding="utf-8")
    temporary.replace(path)


def _safe_job(value: object) -> str:
    if not isinstance(value, str) or not JOB_RE.fullmatch(value):
        raise ValueError("服务器任务 ID 无效")
    return value


def _sdk():
    try:
        from modelscope_hub import HubApi
    except ImportError as exc:
        raise RuntimeError("未安装 modelscope-hub，请安装 service/requirements.txt") from exc
    return HubApi(download_total_timeout=45)


def _file_list(api):
    return api.list_repo_files(REPO_ID, REPO_TYPE)


def _remote_exists(api, path: str) -> bool:
    return any(getattr(item, "path", None) == path for item in _file_list(api))


def upload_json(value: object, path: str, *, message: str) -> dict:
    with tempfile.TemporaryDirectory(prefix="swarmflow-ms-") as temporary:
        source = Path(temporary) / Path(path).name
        source.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
                          encoding="utf-8")
        return _sdk().upload_file(REPO_ID, REPO_TYPE, source, path_in_repo=path,
                                  commit_message=message, disable_tqdm=True)


def download_json(path: str) -> dict | None:
    api = _sdk()
    with tempfile.TemporaryDirectory(prefix="swarmflow-ms-") as temporary:
        try:
            local = api.download_file(REPO_ID, REPO_TYPE, path, local_dir=temporary, force=True)
        except Exception as exc:
            text = str(exc)
            if "404" in text or "NotExist" in text or "not found" in text.lower():
                return None
            raise
        return json.loads(Path(local).read_text(encoding="utf-8"))


def upload_tree(source: Path, path_in_repo: str, *, message: str) -> list[dict]:
    if not source.is_dir() or source.is_symlink():
        raise ValueError("结果目录无效")
    # A single SDK upload keeps a result with many episode files in one
    # commit and avoids opening one network transaction per video/config file.
    result = _sdk().upload_folder(REPO_ID, REPO_TYPE, source,
                                   path_in_repo=path_in_repo.rstrip('/'),
                                   commit_message=message, disable_tqdm=True,
                                   max_workers=4)
    return result if isinstance(result, list) else [result] if result else []


class RemoteSync:
    """Persistent local queue plus non-blocking ModelScope synchronization."""

    def __init__(self, root: Path):
        self.root = Path(root)
        self.jobs_root = self.root / "system/console/remote/jobs"
        self.jobs_root.mkdir(parents=True, exist_ok=True)
        self.lock = threading.RLock()
        self.pending: set[str] = set()
        self.refreshing: set[str] = set()
        self.next_status: dict[str, float] = {}
        self.next_try: dict[str, float] = {}
        self.last_error = ""
        self._restore_pending()

    def _restore_pending(self) -> None:
        """Requeue locally persisted requests that never reached ModelScope."""
        for path in sorted(self.jobs_root.glob("JOB_*.json")):
            job_id = path.stem
            if not JOB_RE.fullmatch(job_id) or path.is_symlink():
                continue
            try:
                record = self._read(job_id)
                if (record.get("status", {}).get("state") == "queued"
                        and not record.get("synced_at")):
                    self.pending.add(job_id)
                    self.next_try[job_id] = 0
                    self.next_status[job_id] = 0
            except (OSError, ValueError, KeyError, TypeError):
                continue

    def _path(self, job_id: str) -> Path:
        return self.jobs_root / f"{_safe_job(job_id)}.json"

    @staticmethod
    def credentials_available() -> bool:
        try:
            return _sdk().get_cookies() is not None
        except Exception:
            return False

    def _read(self, job_id: str) -> dict:
        path = self._path(job_id)
        if not path.is_file():
            raise KeyError("服务器任务不存在")
        value = json.loads(path.read_text(encoding="utf-8"))
        if value.get("job_id") != job_id or value.get("schema") != SCHEMA:
            raise ValueError("服务器任务记录损坏")
        return value

    def _write(self, record: dict) -> None:
        atomic_json(self._path(record["job_id"]), record)

    def enqueue(self, site: dict, plan: dict, actor: str, *, scene_lock: dict | None = None) -> dict:
        if not isinstance(site, dict) or not isinstance(plan, dict):
            raise ValueError("点位组或任务清单无效")
        job_id = "JOB_" + uuid.uuid4().hex[:16]
        request = {
            "schema": SCHEMA,
            "job_id": job_id,
            "created_at": utc(),
            "requested_by": str(actor or "local"),
            "site": copy.deepcopy(site),
            "site_ref": {k: site[k] for k in ("id", "revision", "sha256")},
            "plan": copy.deepcopy(plan),
            "scene_lock": copy.deepcopy(scene_lock or {}),
        }
        request["request_sha256"] = digest({k: v for k, v in request.items() if k != "request_sha256"})
        record = {"schema": SCHEMA, "job_id": job_id, "request": request,
                  "status": {"state": "queued", "updated_at": utc(), "message": "等待同步到 ModelScope"},
                  "created_at": request["created_at"]}
        with self.lock:
            self._write(record)
            self.pending.add(job_id)
            self.next_try[job_id] = 0
            self.next_status[job_id] = 0
        return self.view_one(job_id)

    def _upload(self, job_id: str) -> None:
        with self.lock:
            record = self._read(job_id)
        request = record["request"]
        remote_request = download_json(f"{REMOTE_ROOT}/{job_id}.json")
        if remote_request is None:
            upload_json(request, f"{REMOTE_ROOT}/{job_id}.json", message=f"queue {job_id}")
        elif (not isinstance(remote_request, dict)
              or remote_request.get("job_id") != job_id
              or remote_request.get("request_sha256") != request.get("request_sha256")):
            raise ValueError("ModelScope 已存在内容不匹配的同 ID 请求，拒绝覆盖")

        remote_status = download_json(f"{STATUS_ROOT}/{job_id}.json")
        if remote_status is None:
            remote_status = {"schema": SCHEMA, "job_id": job_id, "state": "queued", "updated_at": utc(),
                             "message": "任务已进入服务器队列", "request_sha256": request["request_sha256"]}
            upload_json(remote_status, f"{STATUS_ROOT}/{job_id}.json", message=f"status {job_id} queued")
        elif (not isinstance(remote_status, dict)
              or remote_status.get("job_id") != job_id
              or remote_status.get("schema") != SCHEMA
              or not isinstance(remote_status.get("state"), str)):
            raise ValueError("ModelScope 任务状态格式无效，拒绝覆盖")
        with self.lock:
            record = self._read(job_id)
            record["status"] = remote_status
            record["synced_at"] = utc()
            self._write(record)
            self.pending.discard(job_id)
            self.last_error = ""

    def _refresh_remote(self, record: dict) -> None:
        job_id = record["job_id"]
        try:
            remote = download_json(f"{STATUS_ROOT}/{job_id}.json")
            if not isinstance(remote, dict) or remote.get("job_id") != job_id:
                return
            with self.lock:
                current = self._read(job_id)
                current["status"] = remote
                self._write(current)
        finally:
            with self.lock:
                self.refreshing.discard(job_id)

    def tick(self) -> None:
        with self.lock:
            records = []
            for path in sorted(self.jobs_root.glob("JOB_*.json")):
                try:
                    records.append(json.loads(path.read_text(encoding="utf-8")))
                except (OSError, ValueError):
                    continue
            now = time.monotonic()
            due_upload = [r["job_id"] for r in records if r.get("job_id") in self.pending
                          and now >= self.next_try.get(r["job_id"], 0)]
            for job_id in due_upload:
                self.next_try[job_id] = now + 30
        for job_id in due_upload:
            def run(identifier=job_id):
                try:
                    self._upload(identifier)
                except Exception as exc:
                    with self.lock:
                        self.last_error = f"ModelScope 同步失败：{type(exc).__name__}: {exc}"
                        self.next_try[identifier] = time.monotonic() + 30
            threading.Thread(target=run, name=f"modelscope-upload-{job_id}", daemon=True).start()
        for record in records:
            job_id = record.get("job_id")
            with self.lock:
                if (job_id in self.pending or job_id in self.refreshing or
                        now < self.next_status.get(job_id, 0)):
                    continue
                self.refreshing.add(job_id)
                self.next_status[job_id] = now + 10
            if job_id not in self.pending:
                def refresh(value=record):
                    try:
                        self._refresh_remote(value)
                    except Exception as exc:
                        with self.lock:
                            self.last_error = f"ModelScope 状态读取失败：{type(exc).__name__}: {exc}"
                threading.Thread(target=refresh, name="modelscope-status", daemon=True).start()

    def view_one(self, job_id: str) -> dict:
        with self.lock:
            record = self._read(job_id)
            status = copy.deepcopy(record.get("status") or {})
            return {"job_id": job_id, "state": status.get("state", "unknown"),
                    "status": status, "site_ref": record["request"]["site_ref"],
                    "request_sha256": record["request"]["request_sha256"],
                    "created_at": record.get("created_at"), "synced_at": record.get("synced_at"),
                    "sync_error": self.last_error or None}

    def list_for_site(self, site_id: str) -> list[dict]:
        rows = []
        with self.lock:
            for path in sorted(self.jobs_root.glob("JOB_*.json")):
                try:
                    record = json.loads(path.read_text(encoding="utf-8"))
                    if record.get("request", {}).get("site_ref", {}).get("id") == site_id:
                        rows.append(self.view_one(record["job_id"]))
                except (OSError, ValueError, KeyError):
                    continue
        return rows

    def view(self) -> dict:
        with self.lock:
            ids = [p.stem for p in sorted(self.jobs_root.glob("JOB_*.json"))]
        return {"repo_id": REPO_ID, "repo_type": REPO_TYPE, "authenticated": self.credentials_available(),
                "jobs": [self.view_one(i) for i in ids],
                "last_error": self.last_error or None}

    @staticmethod
    def validate_request(request: dict) -> None:
        if not isinstance(request, dict) or request.get("schema") != SCHEMA:
            raise ValueError("服务器任务协议版本不支持")
        job_id = _safe_job(request.get("job_id"))
        expected = digest({k: v for k, v in request.items() if k != "request_sha256"})
        if request.get("request_sha256") != expected:
            raise ValueError("服务器任务摘要不匹配")
        site = request.get("site")
        ref = request.get("site_ref")
        if not isinstance(site, dict) or not isinstance(ref, dict) or {k: site.get(k) for k in ("id", "revision", "sha256")} != ref:
            raise ValueError(f"{job_id} 点位快照引用不一致")
        plan = request.get("plan")
        if not isinstance(plan, dict) or plan.get("site_ref") != ref or not isinstance(plan.get("specs"), list) or not plan["specs"]:
            raise ValueError(f"{job_id} 任务清单无效")
