#!/usr/bin/env python3
"""Isolated one-click SwarmCV Gate-D3 expert telemetry collection.

This manager only invokes audited, fixed commands against the dedicated AirSim
Blocks instance on 127.0.0.1:41471.  It never connects to or stops the standard
CitySample collection endpoint on 41461.
"""
from __future__ import annotations

import copy
from datetime import datetime, timedelta, timezone
import fcntl
import json
import os
from pathlib import Path
import re
import shutil
import signal
import subprocess
import threading
import time
import traceback
import uuid
from typing import Any, Iterable


PRESET = "three_uav_pillar_avoidance_v1"
EPISODE_RE = re.compile(r"EXPERT_SWARM_D3_[0-9]{8}T[0-9]{6}Z\Z")
ACTIVE_STAGES = {
    "queued", "stopping_isolated", "launching_isolated", "spawning_obstacle",
    "flying", "importing", "stopping",
}
ALLOWED_ARTIFACT_SUFFIXES = {".json", ".jsonl", ".csv", ".sha256", ".md"}


class SwarmInputError(ValueError):
    pass


class SwarmConflict(RuntimeError):
    pass


class _Cancelled(RuntimeError):
    pass


def _utc() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="milliseconds").replace("+00:00", "Z")


def _dump(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2, sort_keys=True, allow_nan=False) + "\n", encoding="utf-8")
    os.replace(temporary, path)


class SwarmExpertManager:
    """Own one isolated Gate-D3 job and expose persisted status to the console."""

    def __init__(self, data_root: Path, workspace_root: Path | None = None, python: Path | None = None):
        self.data_root = Path(data_root).resolve()
        self.workspace_root = (Path(workspace_root) if workspace_root else Path(__file__).resolve().parents[3]).resolve()
        self.swarmcv_root = self.workspace_root / "swarmcv"
        self.python = Path(os.path.abspath(Path(python) if python else self.workspace_root / ".venv-airsim/bin/python"))
        self.launch_script = self.swarmcv_root / "expert/swarm_formation/isolated_airsim/launch.sh"
        self.stop_script = self.swarmcv_root / "expert/swarm_formation/isolated_airsim/stop.sh"
        self.obstacle_script = self.swarmcv_root / "expert/swarm_formation/isolated_airsim/manage_test_obstacle.py"
        self.runner = self.swarmcv_root / "expert/swarm_formation/integration/run_gate_d3.py"
        self.importer = self.data_root / "importers/import_swarmcv_episode.py"
        self.source_episode = self.swarmcv_root / "runs/airsim-shadow-observed-reservations-atomic-handoff-floor03-repeatability-20261017T152200Z/episode-1"
        self.control_lease = self.swarmcv_root / ".isolated-airsim-control.lock"
        self.output_root = self.data_root / "expert_episodes"
        self.jobs_root = self.output_root / "system/jobs"
        self.lock = threading.RLock()
        self.cancel = threading.Event()
        self.thread: threading.Thread | None = None
        self.process: subprocess.Popen | None = None
        self.current: dict[str, Any] | None = self._load_latest_job()
        self._interrupted_process_pid: int | None = None
        if self.current and self.current.get("stage") in ACTIVE_STAGES:
            self.current.update(
                stage="failed",
                finished_at_utc=_utc(),
                error="service_interrupted",
                message="服务重启时发现未完成的编队避障任务；原始运行目录和日志已保留。",
            )
            self._persist()

    def _load_latest_job(self) -> dict[str, Any] | None:
        paths = sorted(self.jobs_root.glob("SWARM_JOB_*.json"), reverse=True) if self.jobs_root.is_dir() else []
        for path in paths:
            try:
                value = json.loads(path.read_text(encoding="utf-8"))
                if isinstance(value, dict):
                    return value
            except (OSError, json.JSONDecodeError):
                continue
        return None

    def _persist(self) -> None:
        if not self.current:
            return
        _dump(self.jobs_root / f"{self.current['id']}.json", self.current)

    def _set(self, stage: str, message: str, **values: Any) -> None:
        with self.lock:
            if not self.current:
                return
            self.current.update(stage=stage, message=message, updated_at_utc=_utc(), **values)
            self._persist()

    def busy(self) -> bool:
        with self.lock:
            thread_alive = self.thread is not None and self.thread.is_alive()
            process_alive = self.process is not None and self.process.poll() is None
            return thread_alive or process_alive

    def status(self) -> dict[str, Any]:
        with self.lock:
            job = copy.deepcopy(self.current)
            return {
                "busy": self.busy(),
                "preset": PRESET,
                "endpoint": "127.0.0.1:41471",
                "collection_endpoint_untouched": "127.0.0.1:41461",
                "environment": "AirSim Blocks isolated instance",
                "vehicles": ["ShadowDrone1", "ShadowDrone2", "ShadowDrone3"],
                "lidar": "ShadowLidar",
                "rgb_available": False,
                "output_class": "expert_telemetry",
                "job": job,
                "lingering_process_pid": self._interrupted_process_pid,
            }

    def episodes(self) -> list[dict[str, Any]]:
        result: list[dict[str, Any]] = []
        if not self.output_root.is_dir():
            return result
        for path in sorted(self.output_root.glob("EXPERT_SWARM_D3_*/manifest.json"), reverse=True):
            try:
                manifest = json.loads(path.read_text(encoding="utf-8"))
                if not EPISODE_RE.fullmatch(str(manifest.get("id", ""))):
                    continue
                manifest["path"] = str(path.parent.resolve())
                result.append(manifest)
            except (OSError, json.JSONDecodeError):
                continue
        return result

    def artifact(self, episode_id: str, relative_parts: Iterable[str]) -> Path:
        if not EPISODE_RE.fullmatch(episode_id):
            raise KeyError("找不到该 expert episode")
        directory = (self.output_root / episode_id).resolve()
        if not (directory / "manifest.json").is_file():
            raise KeyError("找不到该 expert episode")
        target = (directory / Path(*relative_parts)).resolve()
        if not target.is_relative_to(directory) or target.is_symlink():
            raise PermissionError("路径越界")
        if target.suffix.lower() not in ALLOWED_ARTIFACT_SUFFIXES:
            raise PermissionError("不允许访问此类 expert artifact")
        return target

    def _validate_start(self, raw: Any) -> None:
        if not isinstance(raw, dict):
            raise SwarmInputError("请求体必须是对象")
        unknown = set(raw) - {"preset", "safety_confirmed"}
        if unknown:
            raise SwarmInputError("编队避障接口不接受自定义命令、路径、端口或飞行参数")
        if raw.get("preset") != PRESET:
            raise SwarmInputError("只允许已验证预置 three_uav_pillar_avoidance_v1")
        if raw.get("safety_confirmed") is not True:
            raise SwarmInputError("必须确认隔离实例、无 RGB 输出和安全停止条件")

    def _preflight(self) -> None:
        required_files = [self.python, self.launch_script, self.stop_script, self.obstacle_script, self.runner, self.importer]
        missing = [str(path) for path in required_files if not path.is_file()]
        if missing:
            raise SwarmConflict("编队避障依赖缺失：" + ", ".join(missing))
        if not os.access(self.launch_script, os.X_OK) or not os.access(self.stop_script, os.X_OK):
            raise SwarmConflict("隔离 AirSim 启停脚本不可执行")
        if not self.source_episode.is_dir():
            raise SwarmConflict("已验证的 Swarm-Formation planner reference 不存在")
        if shutil.disk_usage(self.data_root).free < 5 * 1024**3:
            raise SwarmConflict("剩余空间不足 5 GiB，拒绝启动编队避障采集")
        self.control_lease.parent.mkdir(parents=True, exist_ok=True)
        with self.control_lease.open("a+", encoding="utf-8") as handle:
            try:
                fcntl.flock(handle.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError as exc:
                handle.seek(0)
                owner = handle.read().strip() or "unknown owner"
                raise SwarmConflict(f"隔离 AirSim 飞控租约正被占用：{owner}") from exc
            finally:
                try:
                    fcntl.flock(handle.fileno(), fcntl.LOCK_UN)
                except OSError:
                    pass

    def _reserve_names(self) -> tuple[str, Path, str, Path]:
        stamp_time = datetime.now(timezone.utc).replace(microsecond=0)
        while True:
            stamp = stamp_time.strftime("%Y%m%dT%H%M%SZ")
            run_dir = self.swarmcv_root / "runs" / f"gate-d3-live-{stamp}"
            episode_id = f"EXPERT_SWARM_D3_{stamp}"
            if not run_dir.exists() and not (self.output_root / episode_id).exists():
                break
            stamp_time += timedelta(seconds=1)
        isolated_run = self.swarmcv_root / "runs" / f"isolated-airsim-ui-{stamp}"
        return stamp, run_dir, episode_id, isolated_run

    def start(self, raw: Any) -> dict[str, Any]:
        self._validate_start(raw)
        with self.lock:
            if self.busy():
                raise SwarmConflict("已有编队避障任务正在运行，请等待或安全停止")
            self._preflight()
            stamp, run_dir, episode_id, isolated_run = self._reserve_names()
            job_id = f"SWARM_JOB_{stamp}_{uuid.uuid4().hex[:8]}"
            self.cancel = threading.Event()
            self._interrupted_process_pid = None
            self.current = {
                "id": job_id,
                "preset": PRESET,
                "stage": "queued",
                "message": "任务已创建，等待重启隔离 AirSim",
                "created_at_utc": _utc(),
                "updated_at_utc": _utc(),
                "run_dir": str(run_dir),
                "isolated_run_dir": str(isolated_run),
                "expected_episode_id": episode_id,
                "episode_id": None,
                "log_path": str(self.jobs_root / f"{job_id}.log"),
                "endpoint": "127.0.0.1:41471",
                "collection_endpoint_untouched": "127.0.0.1:41461",
            }
            self._persist()
            self.thread = threading.Thread(
                target=self._work,
                args=(run_dir, episode_id, isolated_run),
                name="swarm-expert-worker",
                daemon=True,
            )
            self.thread.start()
            return copy.deepcopy(self.current)

    def stop(self) -> dict[str, Any]:
        with self.lock:
            if not self.busy() or not self.current:
                raise SwarmConflict("没有正在运行的编队避障任务")
            self.cancel.set()
            self.current.update(stage="stopping", message="已请求安全停止；正在中断命令并等待无人机清理/降落", updated_at_utc=_utc())
            self._persist()
            process = self.process
            if process is not None and process.poll() is None:
                signum = signal.SIGINT if self.current.get("active_command") == "gate_d3" else signal.SIGTERM
                try:
                    os.killpg(process.pid, signum)
                except ProcessLookupError:
                    pass
            return copy.deepcopy(self.current)

    def shutdown(self, timeout: float = 100.0) -> None:
        if self.busy():
            try:
                self.stop()
            except SwarmConflict:
                pass
        thread = self.thread
        if thread:
            thread.join(timeout=timeout)

    def _log(self, line: str) -> None:
        with self.lock:
            if not self.current:
                return
            path = Path(self.current["log_path"])
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("a", encoding="utf-8") as handle:
            handle.write(f"[{_utc()}] {line}\n")

    def _run(self, name: str, command: list[str], *, cwd: Path, env: dict[str, str] | None = None, interrupt_signal: int = signal.SIGTERM, cancel_timeout: float = 100.0) -> None:
        if self.cancel.is_set():
            raise _Cancelled("stop requested")
        self._log(f"START {name}: " + " ".join(command))
        log_path = Path(self.current["log_path"])  # type: ignore[index]
        with log_path.open("a", encoding="utf-8") as output:
            process = subprocess.Popen(
                command,
                cwd=str(cwd),
                env=env,
                stdin=subprocess.DEVNULL,
                stdout=output,
                stderr=subprocess.STDOUT,
                start_new_session=True,
                text=True,
            )
            with self.lock:
                self.process = process
                if self.current:
                    self.current["active_command"] = name
                    self.current["active_pid"] = process.pid
                    self._persist()
            signalled = False
            deadline = 0.0
            while True:
                try:
                    return_code = process.wait(timeout=0.5)
                    break
                except subprocess.TimeoutExpired:
                    if self.cancel.is_set() and not signalled:
                        try:
                            os.killpg(process.pid, interrupt_signal)
                        except ProcessLookupError:
                            pass
                        signalled = True
                        deadline = time.monotonic() + cancel_timeout
                        self._log(f"SIGNAL {name}: {signal.Signals(interrupt_signal).name}")
                    if signalled and time.monotonic() >= deadline:
                        with self.lock:
                            self._interrupted_process_pid = process.pid
                        raise RuntimeError(f"{name} 收到停止信号后仍未退出；未自动 SIGKILL，拒绝启动后续任务")
            with self.lock:
                if self.process is process:
                    self.process = None
                if self.current:
                    self.current.pop("active_pid", None)
                    self.current.pop("active_command", None)
                    self._persist()
        self._log(f"END {name}: exit={return_code}")
        if self.cancel.is_set():
            raise _Cancelled("stop requested")
        if return_code != 0:
            raise RuntimeError(f"{name} 退出码为 {return_code}；详见任务日志")

    def _best_effort_stop_isolated(self) -> None:
        self._log("CLEANUP stop isolated AirSim")
        try:
            with Path(self.current["log_path"]).open("a", encoding="utf-8") as output:  # type: ignore[index]
                process = subprocess.Popen(
                    [str(self.stop_script)], cwd=str(self.swarmcv_root), stdin=subprocess.DEVNULL,
                    stdout=output, stderr=subprocess.STDOUT, start_new_session=True, text=True,
                )
                process.wait(timeout=40)
        except Exception as exc:
            self._log(f"CLEANUP WARNING: {type(exc).__name__}: {exc}")

    def _work(self, run_dir: Path, episode_id: str, isolated_run: Path) -> None:
        try:
            self._set("stopping_isolated", "正在停止旧的隔离 Blocks 41471；不会操作 CitySample 41461")
            self._run("stop_isolated", [str(self.stop_script)], cwd=self.swarmcv_root, cancel_timeout=40)

            self._set("launching_isolated", "正在启动全新的隔离 AirSim Blocks 41471")
            env = dict(os.environ)
            env["SWARMCV_ISOLATED_AIRSIM_RUN_DIR"] = str(isolated_run)
            self._run("launch_isolated", [str(self.launch_script)], cwd=self.swarmcv_root, env=env, cancel_timeout=40)

            obstacle_report = isolated_run / "test_obstacle.json"
            self._set("spawning_obstacle", "正在生成已验证的固定柱体障碍")
            self._run(
                "spawn_obstacle",
                [str(self.python), str(self.obstacle_script), "--spawn", "--port", "41471",
                 "--position-ned", "0.8", "7.0", "-0.6", "--scale", "1.5", "1.5", "4.0",
                 "--output", str(obstacle_report)],
                cwd=self.swarmcv_root,
                cancel_timeout=30,
            )

            self._set("flying", "三架无人机正在真实闭环编队飞行，并执行建筑物/机间避障")
            self._run(
                "gate_d3",
                [str(self.python), str(self.runner), "--output-dir", str(run_dir), "--port", "41471",
                 "--source-episode", str(self.source_episode), "--max-flight-s", "85"],
                cwd=self.swarmcv_root,
                interrupt_signal=signal.SIGINT,
                cancel_timeout=110,
            )
            report_path = run_dir / "gate_d3_report.json"
            report = json.loads(report_path.read_text(encoding="utf-8"))
            if report.get("status") != "passed" or report.get("collision_free") is not True:
                raise RuntimeError("Gate-D3 未通过碰撞与安全门禁，保留原始 run 且不导入成功样本")

            self._set("importing", "飞行安全门禁通过，正在校验并导入 expert telemetry")
            self._run(
                "import_episode",
                [str(self.python), str(self.importer), "--source-run", str(run_dir),
                 "--output-root", str(self.output_root), "--episode-id", episode_id],
                cwd=self.data_root,
                cancel_timeout=30,
            )
            manifest_path = self.output_root / episode_id / "manifest.json"
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
            self._set(
                "completed",
                "真实编队避障采集完成；expert telemetry 已通过门禁并写入数据集",
                episode_id=episode_id,
                episode_path=str(manifest_path.parent.resolve()),
                metrics=manifest.get("metrics", {}),
                quality_pass=manifest.get("quality_pass") is True,
                finished_at_utc=_utc(),
            )
        except _Cancelled:
            self._best_effort_stop_isolated()
            self._set(
                "stopped",
                "编队避障任务已安全停止；失败/中断 run 和日志已保留，未导入成功 episode",
                finished_at_utc=_utc(),
            )
        except BaseException as exc:
            traceback.print_exc()
            self._best_effort_stop_isolated()
            self._log(f"FAILED: {type(exc).__name__}: {exc}")
            self._set(
                "failed",
                "编队避障任务失败；原始 run 和日志已保留，未覆盖已有样本",
                error=f"{type(exc).__name__}: {exc}",
                finished_at_utc=_utc(),
            )
        finally:
            with self.lock:
                if self.process is not None and self.process.poll() is not None:
                    self.process = None
                if self.current:
                    self.current.pop("active_pid", None)
                    self.current.pop("active_command", None)
                    self._persist()
