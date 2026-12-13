"""Read generation metadata on a Linux worker. Also runs over SSH using only Python 3."""
import csv
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import re
import subprocess
import sys


def timestamp(seconds=None):
    value = datetime.now(timezone.utc) if seconds is None else datetime.fromtimestamp(seconds, timezone.utc)
    return value.isoformat(timespec="seconds")


def object_at(path):
    with path.open(encoding="utf-8") as stream:
        value = json.load(stream)
    if not isinstance(value, dict):
        raise ValueError("JSON 记录应为对象")
    return value


def process_token(pid):
    # The start tick and boot ID distinguish a reused PID after a crash or reboot.
    if type(pid) is not int or pid <= 0:
        return None
    try:
        fields = Path("/proc/{}/stat".format(pid)).read_text().rsplit(")", 1)[1].split()
        if fields[0] == "Z":
            return None
        return Path("/proc/sys/kernel/random/boot_id").read_text().strip() + ":" + fields[19]
    except (FileNotFoundError, ProcessLookupError):
        return None


def gpu_inventory():
    try:
        probe = subprocess.run(
            ["nvidia-smi", "--query-gpu=index,name,utilization.gpu", "--format=csv,noheader,nounits"],
            capture_output=True, text=True, timeout=2, check=True,
        )
        return [{"index": index.strip(), "name": name.strip(),
                 "utilization": int(load) if load.strip().isdigit() else None}
                for index, name, load in csv.reader(probe.stdout.splitlines())]
    except (OSError, subprocess.SubprocessError, ValueError):
        return []


def job_record(path):
    row = object_at(path)
    if row.get("schema") != "bench-job-v1" or path.stem != row.get("id"):
        raise ValueError("生成记录版本或 ID 无效")
    state = row["status"]
    stage = row["stage"]
    if state == "running":
        try:
            current = process_token(row.get("pid"))
            if not current or current != row.get("process_token"):
                state, stage = "interrupted", "进程已退出 · " + stage
        except PermissionError:
            state, stage = "unknown", "无法核实进程 · " + stage
    return dict(id=row["id"], kind="bench", task=row["task"], title=row["title"],
                instance=Path(row["output"]).name, output=row["output"], status=state, stage=stage,
                updated_at=row["updated_at"], started_at=row["started_at"], gpu=row.get("gpu"),
                note=row.get("error", ""))


def published_run(path, root):
    task = object_at(path)
    directory = path.parent
    score_path = directory / "success.json"
    score = object_at(score_path) if score_path.is_file() else {}
    task_id = task.get("id") or task.get("task_id")
    if not isinstance(task_id, str) or not task_id:
        raise ValueError("任务缺少 ID")
    state, stage = "incomplete", "等待完整产物"
    if score.get("success") is False:
        state, stage = "failed", "任务判定未通过"
    elif (score.get("success") is True and (directory / "trajectory.jsonl").is_file()
          and (directory / "trajectory.jsonl").stat().st_size > 0
          and any(p.is_file() and p.stat().st_size for p in (directory / "video").rglob("*.mp4"))):
        state, stage = "completed", "实例已发布"
    output = str(directory.relative_to(root))
    marker = directory / "generation-job.json"
    job_id = object_at(marker).get("job_id") if marker.is_file() else None
    return dict(id=output, kind="bench", task=task_id, title=task.get("title") or task.get("instruction") or task_id,
                instance=directory.name, output=output, status=state, stage=stage,
                updated_at=timestamp((score_path if score else path).stat().st_mtime),
                frames=score.get("frames"), duration_s=score.get("duration_s"),
                note=score.get("reason", ""), preview=(directory / "start_finish.jpg").is_file()), job_id


def batch_record(path, root, locks):
    data = object_at(path)
    directory = path.with_suffix("")
    summary_path = directory / "summary.json"
    summary = object_at(summary_path) if summary_path.is_file() else {}
    if summary.get("mode") == "mock":
        return None
    reported = summary.get("status", "prepared")
    states = {"prepared": ("queued", "清单已准备"), "running": ("running", "采集中"),
              "halted": ("halted", "批次已停止"), "interrupted": ("interrupted", "采集中断"),
              "completed_pending_review": ("completed", "采集结束 · 待复核")}
    status, stage = states.get(reported, ("unknown", reported))
    if status == "running":
        # Observe the runner's flock through procfs without acquiring its dispatch lock.
        lock = directory / ".lock"
        info = lock.stat() if lock.exists() else None
        key = (os.major(info.st_dev), os.minor(info.st_dev), info.st_ino) if info else None
        if key not in locks:
            status, stage = "unknown", "清单曾记录运行，当前未确认"
    site_id = ((data.get("site_plan") or {}).get("site_ref") or {}).get("id")
    items = data.get("manifest", {}).get("items", [])
    case_status = {row["case_id"]: row.get("status") for row in summary.get("items", [])}
    tasks = {}
    for item in items:
        if not item.get("task_id"):
            continue
        counts = tasks.setdefault(item["task_id"], {"total": 0, "passed": 0, "failed": 0})
        counts["total"] += 1
        state = case_status.get(item["case_id"])
        counts["passed"] += state == "auto_qa_pass_pending_review"
        counts["failed"] += state == "auto_qa_failed"
    return dict(id=path.stem, kind="batch", task=path.stem, title=data.get("name") or path.stem,
                instance=path.stem, output=str(directory.relative_to(root)), site_id=site_id,
                status=status, stage=stage, updated_at=timestamp((summary_path if summary else path).stat().st_mtime),
                done=summary.get("completed_items", 0),
                total=summary.get("total", len(items)), tasks=tasks,
                passed=summary.get("auto_qa_pass_pending_review", 0), failed=summary.get("auto_qa_failed", 0),
                note=summary.get("stop_reason") or "")


def runner_locks():
    try:
        table = Path("/proc/locks").read_text()
    except OSError:
        return set()
    pattern = r"FLOCK\s+ADVISORY\s+WRITE\s+\d+\s+([\da-fA-F]+):([\da-fA-F]+):(\d+)"
    return {(int(major, 16), int(minor, 16), int(inode))
            for major, minor, inode in re.findall(pattern, table)}


def snapshot(root):
    root = Path(root).resolve(strict=True)
    if not root.is_dir() or not any((root / key).is_dir() for key in ("runs", "system", "benchmarks", "evaluation")):
        raise ValueError("找不到 bench 数据目录")
    jobs, warnings = [], []
    tracked = {}
    read_errors = (OSError, ValueError, KeyError, TypeError, AttributeError)

    def warn(path, exc):
        warnings.append("{} · {}".format(path.relative_to(root), str(exc)[:180]))

    for path in (root / "system/bench-jobs").glob("*.json"):
        try:
            row = job_record(path)
            tracked[row["id"]] = row
        except read_errors as exc:
            warn(path, exc)
    for path in (root / "runs").glob("????-??-??/*/task.json"):
        if path.parent.name.startswith("."):
            continue  # A publication can still be in its private staging directory.
        try:
            run, job_id = published_run(path, root)
            record = tracked.get(job_id)
            if record and run["output"] == record["output"]:
                record.update(run, id=job_id, title=record["title"])
            else:
                jobs.append(run)
        except read_errors as exc:
            warn(path, exc)
    jobs.extend(tracked.values())

    locks = runner_locks()
    for path in (root / "system/console/batches").glob("BATCH_*.json"):
        try:
            row = batch_record(path, root, locks)
            if row:
                jobs.append(row)
        except read_errors as exc:
            warn(path, exc)

    for suite in (root / "evaluation").glob("*/metrics.json"):
        try:
            results = object_at(suite)
            for design in suite.parent.glob("*/design.json"):
                code = design.parent.name
                metrics = results.get(code)
                if not isinstance(metrics, dict):
                    continue
                output = str(design.parent.relative_to(root))
                jobs.append(dict(id=output, kind="evaluation", task=code, title=code,
                                 instance=suite.parent.name, output=output, status="completed", stage="已有评测指标",
                                 frames=metrics.get("samples"), duration_s=metrics.get("duration_s"),
                                 updated_at=timestamp(suite.stat().st_mtime)))
        except read_errors as exc:
            warn(suite, exc)
    return {"jobs": jobs, "gpus": gpu_inventory(), "warnings": warnings, "updated_at": timestamp()}


if __name__ == "__main__":
    print(json.dumps(snapshot(sys.argv[1]), ensure_ascii=True, allow_nan=False))
