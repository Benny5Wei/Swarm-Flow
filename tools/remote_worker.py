#!/usr/bin/env python3
"""Headless ModelScope worker for the Swarm-Flow secondary dashboard.

Run this on the enterprise GPU host. It owns one dataset root and one UE
collector at a time. It never accepts shell commands from ModelScope.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import shutil
import socket
import sys
import time
import uuid

ROOT = Path(__file__).resolve().parents[1]
SERVICE = ROOT / "datasets/multidrone_language/service"
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
if str(SERVICE) not in sys.path:
    sys.path.insert(0, str(SERVICE))

from modelscope_sync import (JOB_RE, REPO_ID, REPO_TYPE, RESULT_ROOT, REMOTE_ROOT, SCHEMA, STATUS_ROOT,
                             RemoteSync, atomic_json, download_json, digest, upload_json, upload_tree)
from server import App, dataset_lock
from site_collection import SiteStore, verify_imported_site, site_ref

WORKER_ID = f"{socket.gethostname()}-{uuid.uuid4().hex[:8]}"
ACTOR = {"username": "modelscope-worker", "role": "admin", "authenticated": True}
LOCAL_REMOTE_ROOT: Path | None = None


def now() -> str:
    return datetime.now(timezone.utc).isoformat()


def status(job_id: str, state: str, message: str, **extra) -> dict:
    value = {"schema": SCHEMA, "job_id": job_id, "state": state, "updated_at": now(),
             "worker_id": WORKER_ID, "message": message, **extra}
    if LOCAL_REMOTE_ROOT is not None:
        path = LOCAL_REMOTE_ROOT / f"{job_id}.json"
        try:
            record = json.loads(path.read_text(encoding="utf-8")) if path.is_file() else {"schema": SCHEMA, "job_id": job_id}
            previous_status = record.get("status") or {}
            if "batch_id" not in value and previous_status.get("batch_id"):
                value["batch_id"] = previous_status["batch_id"]
            record["status"] = value
            atomic_json(path, record)
        except (OSError, ValueError):
            pass
    upload_json(value, f"{STATUS_ROOT}/{job_id}.json", message=f"status {job_id} {state}")
    return value


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def safe_episode_path(root: Path, value: str | None) -> Path:
    if not isinstance(value, str) or not value:
        raise ValueError("采集结果缺少 episode_directory")
    path = Path(value).resolve()
    runs = (root / "runs").resolve()
    if not path.is_dir() or not path.is_relative_to(runs):
        raise ValueError("episode_directory 不在 runs 目录")
    return path


def collect_result(root: Path, job_id: str, summary: dict) -> dict:
    result_dir = root / "system/console/remote/results" / job_id
    if result_dir.exists():
        shutil.rmtree(result_dir)
    result_dir.mkdir(parents=True)
    summary_path = result_dir / "summary.json"
    atomic_json(summary_path, summary)
    files = [{"path": "summary.json", "size": summary_path.stat().st_size, "sha256": sha256(summary_path)}]
    episode_rows = summary.get("items") or []
    for row in episode_rows:
        source = safe_episode_path(root, row.get("episode_directory"))
        case_id = str(row.get("case_id") or source.name)
        # The case ID is created by the frozen plan and is safe to use as one path component.
        if any(x in case_id for x in ("/", "\\", "..")):
            raise ValueError("case_id 含非法路径")
        target = result_dir / "episodes" / case_id
        shutil.copytree(source, target, symlinks=False)
        for path in sorted(target.rglob("*")):
            if path.is_file() and not path.is_symlink():
                files.append({"path": path.relative_to(result_dir).as_posix(),
                              "size": path.stat().st_size, "sha256": sha256(path)})
    manifest = {"schema": "swarmflow-result-v1", "job_id": job_id, "created_at": now(),
                "summary_sha256": digest(summary), "files": files}
    manifest_path = result_dir / "manifest.json"
    atomic_json(manifest_path, manifest)
    return manifest


def copy_site(root: Path, site: dict) -> None:
    ref = site_ref(site)
    target = SiteStore(root).root / f"{ref['id']}.json"
    target.parent.mkdir(parents=True, exist_ok=True)
    if target.exists():
        existing = json.loads(target.read_text(encoding="utf-8"))
        if existing != site:
            raise ValueError("服务器已有同 ID 不同摘要的点位快照")
    else:
        atomic_json(target, site)


def batch_id_for_job(job_id: str) -> str:
    if not JOB_RE.fullmatch(job_id):
        raise ValueError("服务器任务 ID 无效")
    return "BATCH_" + job_id.removeprefix("JOB_")


def process_request(root: Path, request: dict, current_status: dict | None = None) -> None:
    RemoteSync.validate_request(request)
    job_id = request["job_id"]
    site = request["site"]
    plan = request["plan"]
    lock_path = root.parents[1] / "scenes.lock.json"
    if lock_path.is_file():
        local_lock = json.loads(lock_path.read_text(encoding="utf-8"))
        if request.get("scene_lock") != local_lock:
            raise ValueError("场景版本锁与服务器工作区不一致")
    verify_imported_site(site)
    copy_site(root, site)
    app = App(root)
    try:
        # The request contains a frozen plan. Reuse it exactly, while the normal
        # BatchManager still performs the regular preflight and QA gates. The
        # stable ID makes preparation idempotent if the worker stops between
        # writing the batch and publishing its ID to ModelScope.
        batch_id = (current_status or {}).get("batch_id") or batch_id_for_job(job_id)
        created = app.portal.batches.create({"name": f"服务器渲染 {job_id}", "pilot_specs": plan["specs"]},
                                            ACTOR, site_plan=plan, ident=batch_id)
        batch_id = created["id"]
        detail = app.portal.batches.detail(batch_id)
        summary = detail.get("summary") or {}
        summary_state = summary.get("status")
        if summary_state != "completed_pending_review" and not detail.get("running"):
            if detail.get("resumable"):
                resume = True
            elif summary_state == "prepared":
                resume = False
            else:
                raise RuntimeError(summary.get("stop_reason") or detail.get("runtime_error")
                                   or f"GPU 批次不可续跑，当前状态为 {summary_state}")
            status(job_id, "running", "GPU 服务器正在执行冻结任务清单", batch_id=batch_id,
                   total=len(plan["specs"]), done=summary.get("completed_items", 0),
                   site_ref=request["site_ref"])
            app.portal.batches.start(batch_id, {"resume": resume, "qa_failure_policy": "continue",
                                                "episode_timeout_s": 1200, "batch_timeout_s": 14400},
                                     ACTOR, site_consent=True)
        last_update = 0.0
        while True:
            detail = app.portal.batches.detail(batch_id)
            summary = detail.get("summary") or {}
            if summary.get("status") == "completed_pending_review":
                break
            if not detail.get("running"):
                raise RuntimeError(summary.get("stop_reason") or detail.get("runtime_error")
                                   or f"GPU 批次停止，当前状态为 {summary.get('status')}")
            if time.monotonic() - last_update >= 20:
                counts = summary.get("status_counts", {})
                status(job_id, "running", "GPU 服务器正在无头渲染", batch_id=batch_id,
                       total=summary.get("total", len(plan["specs"])), done=summary.get("completed_items", 0),
                       submitted=summary.get("submitted", 0), status_counts=counts,
                       site_ref=request["site_ref"])
                last_update = time.monotonic()
            time.sleep(3)
        manifest = collect_result(root, job_id, summary)
        result_dir = root / "system/console/remote/results" / job_id
        upload_tree(result_dir, f"{RESULT_ROOT}/{job_id}", message=f"results {job_id}")
        status(job_id, "completed", "GPU 渲染完成，结果已回传 ModelScope", batch_id=batch_id,
               total=summary.get("total"), done=summary.get("completed_items", 0),
               status_counts=summary.get("status_counts", {}), result_manifest=f"{RESULT_ROOT}/{job_id}/manifest.json",
               result_manifest_sha256=digest(manifest), site_ref=request["site_ref"])
    finally:
        app.cancel.set()
        app.portal.batches.cancel.set()
        app.scenes.stop()


def poll_once(root: Path, seen: set[str]) -> bool:
    api_files = []
    try:
        from modelscope_hub import HubApi
        api_files = HubApi(download_total_timeout=45).list_repo_files(REPO_ID, REPO_TYPE)
    except Exception as exc:
        print(f"ModelScope 读取失败：{type(exc).__name__}: {exc}", flush=True)
        return False
    candidates = []
    for item in api_files:
        path = getattr(item, "path", "")
        if path.startswith(REMOTE_ROOT + "/") and path.endswith(".json"):
            candidates.append(path)
    for path in sorted(candidates):
        job_id = Path(path).stem
        if not job_id.startswith("JOB_") or job_id in seen:
            continue
        try:
            request = download_json(path)
            if not isinstance(request, dict):
                continue
            current = download_json(f"{STATUS_ROOT}/{job_id}.json")
            if not isinstance(current, dict):
                current = {}
            if current.get("state") in {"completed", "failed", "cancelled"}:
                seen.add(job_id)
                continue
            seen.add(job_id)
            local_path = root / "system/console/remote/jobs" / f"{job_id}.json"
            local_record = {}
            try:
                if local_path.is_file():
                    local_record = json.loads(local_path.read_text(encoding="utf-8"))
            except (OSError, ValueError):
                local_record = {}
            local_status = local_record.get("status") or {}
            if not current.get("batch_id") and local_status.get("batch_id"):
                current = {**current, "batch_id": local_status["batch_id"]}
            atomic_json(local_path, {"schema": SCHEMA, "job_id": job_id, "request": request,
                                     "status": current or {"state": "claimed", "updated_at": now()}})
            status(job_id, "claimed", "GPU worker 已领取任务", worker_id=WORKER_ID,
                   **({"batch_id": current["batch_id"]} if current.get("batch_id") else {}))
            process_request(root, request, current)
        except Exception as exc:
            print(f"任务 {job_id} 失败：{type(exc).__name__}: {exc}", flush=True)
            try:
                status(job_id, "failed", f"服务器执行失败：{type(exc).__name__}: {exc}", worker_id=WORKER_ID)
            except Exception as report_exc:
                print(f"任务 {job_id} 状态回传失败：{type(report_exc).__name__}: {report_exc}", flush=True)
    return bool(candidates)


def main() -> None:
    parser = argparse.ArgumentParser(description="Swarm-Flow ModelScope headless GPU worker")
    parser.add_argument("--root", type=Path, default=ROOT / "datasets/multidrone_language")
    parser.add_argument("--interval", type=float, default=15)
    parser.add_argument("--once", action="store_true")
    args = parser.parse_args()
    root = args.root.resolve()
    global LOCAL_REMOTE_ROOT
    LOCAL_REMOTE_ROOT = root / "system/console/remote/jobs"
    LOCAL_REMOTE_ROOT.mkdir(parents=True, exist_ok=True)
    seen: set[str] = set()
    print(f"Swarm-Flow worker {WORKER_ID} repo={REPO_ID} root={root}", flush=True)
    with dataset_lock(root):
        while True:
            poll_once(root, seen)
            if args.once:
                return
            time.sleep(max(3.0, args.interval))


if __name__ == "__main__":
    main()
