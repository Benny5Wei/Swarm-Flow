"""Strict Zero-Privilege Closed-Loop Evaluation Environment, Daemon, and Pilot CLI."""
from __future__ import annotations

import argparse
import copy
from collections import deque
import json
import math
import os
from pathlib import Path
import shlex
import socket
import subprocess
import sys
import tarfile
import tempfile
import threading
import time
from typing import Any

import numpy as np

from .process_score import (
    build_dashboard_summary,
    compute_process_score,
    run_unmodified_evaluator,
)
from .runtime_events import (
    RuntimeEventTracker,
    format_eval_trajectory,
    wrap_deg,
    yaw_degrees_from_quat,
)
from .sim_backends import AirSimBackend, BaseSimBackend, MockSimBackend, UnrealZooBackend, pick_free_port
from .task_registry import (
    PRIVILEGED_KEY_SUBSTRINGS,
    REPO_ROOT,
    TaskConfig,
    resolve_task_config,
)
from .video_compose import FaststartVideoWriter, compose_eval_frame, save_png_bgr

def _cfs_repo_root() -> str:
    configured = os.environ.get("SWARM_FLOW_CFS_ROOT")
    if configured:
        if not Path(configured).is_absolute():
            raise ValueError("SWARM_FLOW_CFS_ROOT must be an absolute path")
        return configured
    local_pool = Path("/mnt/dolphinfs/ssd_pool")
    if REPO_ROOT.is_relative_to(local_pool):
        return str(Path("/cfs/mlp/training") / REPO_ROOT.relative_to(local_pool))
    return str(REPO_ROOT)


FORBIDDEN_EXTRA_KEYS: tuple[str, ...] = (
    "overview",
    "position_world_ned_m",
    "position_ue_cm",
    "spawn_origins",
    "ground_z_ned_m",
)

ACTION_SCHEMA: dict[str, Any] = {
    "description": (
        "Per-drone closed-loop motion command dictionary keyed by drone_id. "
        "Yaw rotates smoothly toward target_yaw_deg (or own_yaw_deg + dyaw_deg); "
        "dfwd_m and dright_m translate in body horizontal frame along the target heading; "
        "+dup_m climbs upward in meters."
    ),
    "fields": {
        "dfwd_m": "float (default 0.0): forward displacement in meters along target heading (alias: delta_forward_m)",
        "dright_m": "float (default 0.0): rightward displacement in meters (alias: delta_right_m)",
        "dup_m": "float (default 0.0): upward climb displacement in meters (alias: delta_up_m)",
        "dyaw_deg": "float (default 0.0): relative clockwise yaw change in degrees",
        "target_yaw_deg": "float (optional): absolute NED heading in degrees (0=N, +90=E, -90=W, +-180=S; alias: yaw_deg)",
        "yaw_rate_dps": "float (optional): yaw rate in deg/s when target_yaw_deg and dyaw_deg are omitted",
        "speed_mps": "float (default 3.0, max 8.0): desired cruise speed in m/s",
        "duration_s": "float (optional, 0.1..15.0): step duration in seconds (alias: hover_s)",
        "heading_deg": "absolute compass heading, clockwise from North (alias: target_yaw_deg)",
        "dx": "northward meters in local NED (alias: dx_m)",
        "dy": "eastward meters in local NED (alias: dy_m)",
        "forward": "body forward meters (alias: dfwd_m)",
        "right": "body right meters (alias: dright_m)",
        "radio_msg": "str | dict broadcast to peers via radio_inbox",
        "declare_finding": "optional object with target_id, branch, mode or door_state (alias: radio_report)",
    },
}


def assert_zero_privilege_payload(payload: Any, _path: str = "root") -> None:
    """Recursively assert that payload contains ZERO privileged keys, world coords, or overview paths."""
    if isinstance(payload, dict):
        for k, v in payload.items():
            kl = str(k).lower()
            for tok in PRIVILEGED_KEY_SUBSTRINGS:
                if tok in kl:
                    raise AssertionError(f"Zero-privilege violation at {_path}.{k}: matches forbidden token {tok!r}")
            for tok in FORBIDDEN_EXTRA_KEYS:
                if tok in kl:
                    raise AssertionError(f"Zero-privilege violation at {_path}.{k}: matches forbidden key {tok!r}")
            if kl in ("fpv_image", "fpv_images"):
                assert_zero_privilege_payload(v, f"{_path}.{k}")
                _assert_no_overview_path(v, f"{_path}.{k}")
            else:
                assert_zero_privilege_payload(v, f"{_path}.{k}")
    elif isinstance(payload, list):
        for idx, item in enumerate(payload):
            assert_zero_privilege_payload(item, f"{_path}[{idx}]")


def _assert_no_overview_path(val: Any, path: str) -> None:
    if isinstance(val, str):
        low = Path(val).name.lower()
        if "overview" in low or "demo" in low:
            raise AssertionError(f"Zero-privilege violation at {path}: non-FPV image path {val!r}")
    elif isinstance(val, dict):
        for k, v in val.items():
            if "overview" in str(k).lower():
                raise AssertionError(f"Zero-privilege violation at {path}.{k}: overview channel exposed")
            _assert_no_overview_path(v, f"{path}.{k}")


def _min_jerk(u: float) -> float:
    u = min(1.0, max(0.0, float(u)))
    return u * u * u * (10.0 - 15.0 * u + 6.0 * u * u)


def _min_jerk_deriv(u: float) -> float:
    u = min(1.0, max(0.0, float(u)))
    return 30.0 * (u * u) * ((1.0 - u) ** 2)


def _extract_yaw_deg(agent: dict[str, Any]) -> float:
    if "yaw_deg" in agent:
        return float(agent["yaw_deg"])
    q = agent.get("quaternion_xyzw")
    if isinstance(q, list) and len(q) == 4:
        return yaw_degrees_from_quat(q)
    return 0.0


def _atomic_write_json(path: Path, data: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    tmp.replace(path)


class ZeroPrivilegeSession:
    """Manages one closed-loop, strict zero-privilege CoFly-S evaluation episode."""

    def __init__(
        self,
        task_id: str,
        *,
        session_dir: Path | None = None,
        results_dir: Path | None = None,
        mock: bool = False,
        graphics_adapter: int = 0,
        sim_port: int = 0,
        model: str = "gemini-4-hydrogen-high",
        record_video: bool = True,
    ) -> None:
        self.cfg: TaskConfig = resolve_task_config(task_id)
        self.session_dir = Path(session_dir or f"/tmp/zpeval_{self.cfg.task_id}")
        self.session_dir.mkdir(parents=True, exist_ok=True)
        self.results_dir = Path(results_dir or (REPO_ROOT / "tools/cofly_eval/results" / f"{self.cfg.task_id}_hydrogen_zp"))
        self.results_dir.mkdir(parents=True, exist_ok=True)
        self.mock = bool(mock)
        self.graphics_adapter = int(graphics_adapter)
        self.sim_port = int(sim_port)
        self.model = model
        self.record_video = bool(record_video)

        self.work_dir = self.session_dir / "_sim_work"
        self.tracker = RuntimeEventTracker(self.cfg)
        self.backend: BaseSimBackend = self._make_backend()

        self.started = False
        self.finished = False
        self.step_index = 0
        self.zero_ns: int | None = None
        self.last_stamp_ns: int | None = None
        self.last_agents: dict[str, dict[str, Any]] = {}
        self.frames: list[dict[str, Any]] = []
        self.radio_alerts: list[dict[str, Any]] = []
        self.messages = []
        self.findings = []
        self.burst = []
        self.recent = deque(maxlen=2)
        self.evaluator_source = self.cfg.evaluator_path.read_text()
        self.video_writer: FaststartVideoWriter | None = None
        if self.record_video:
            from .trajectory_minimap import LiveMinimapTracker

            self.minimap_tracker: Any = LiveMinimapTracker(
                self.cfg.drone_ids,
                spawn_poses_ned_m=self.cfg.spawn_poses_ned_m,
                spec_data=self.cfg.raw_spec,
            )
        else:
            self.minimap_tracker = None
        self._spawn_pos: dict[str, list[float]] = {
            n: list(self.cfg.spawn_poses_ned_m[n]["pos_ned_m"]) for n in self.cfg.drone_ids
        }

    def _make_backend(self) -> BaseSimBackend:
        if self.mock:
            return MockSimBackend(self.cfg, self.work_dir)
        if self.cfg.backend == "airsim":
            return AirSimBackend(
                self.cfg,
                self.work_dir,
                graphics_adapter=self.graphics_adapter,
                port=self.sim_port,
            )
        return UnrealZooBackend(
            self.cfg,
            self.work_dir,
            graphics_adapter=self.graphics_adapter,
            port=self.sim_port,
        )

    def _record_frame_and_video(
        self,
        stamp_ns: int,
        agents: dict[str, dict[str, Any]],
        images_bgr: dict[str, np.ndarray],
        *,
        frame_events: list[dict[str, Any]] | None = None,
        radio_messages: list[dict[str, Any]] | None = None,
    ) -> float:
        if self.zero_ns is None:
            self.zero_ns = int(stamp_ns)
        t_s = (int(stamp_ns) - self.zero_ns) / 1e9
        frame_idx = len(self.frames)

        frame_rec: dict[str, Any] = {
            "frame": frame_idx,
            "simulation_timestamp_ns": int(stamp_ns),
            "t_s": round(t_s, 6),
            "agents": copy.deepcopy(agents),
        }
        if frame_events:
            frame_rec["events"] = list(frame_events)
            for event in frame_events:
                if event.get("mechanism") == "simulator_power_loss":
                    frame_rec["dropout_event"] = event
                    images_bgr.pop(event["agent"], None)
        if radio_messages:
            frame_rec["radio_messages"] = list(radio_messages)
        self.recent.append((t_s, images_bgr))
        self.frames.append(frame_rec)
        self.last_stamp_ns = int(stamp_ns)
        self.last_agents = agents

        if self.record_video and self.video_writer is not None:
            hud = compose_eval_frame(
                images_bgr,
                task_id=self.cfg.task_id,
                scene_id=self.cfg.scene_id,
                drone_ids=self.cfg.drone_ids,
                agents=agents,
                t_s=t_s,
                step_idx=self.step_index,
                faulted_drones=self.tracker.faulted_drones,
                minimap_tracker=self.minimap_tracker,
            )
            self.video_writer.add_bgr(hud, int(stamp_ns), self.zero_ns)
        return t_s

    def _save_step_fpv(
        self, images_bgr: dict[str, np.ndarray], prefix: str = "", *, exclude: str | None = None
    ) -> dict[str, str]:
        step_dir = self.session_dir / f"step_{self.step_index:03d}"
        step_dir.mkdir(parents=True, exist_ok=True)
        fpv_paths: dict[str, str] = {}
        for n in self.cfg.drone_ids:
            if n in (self.tracker.waiting, exclude) or n not in images_bgr:
                continue
            out_png = step_dir / f"{prefix}fpv_{n}.png"
            save_png_bgr(out_png, images_bgr[n])
            fpv_paths[n] = str(out_png)
        return fpv_paths

    def _build_pilot_obs(self, fpv_paths: dict[str, str], *, include_schema: bool) -> dict[str, Any]:
        t_s = ((self.last_stamp_ns - self.zero_ns) / 1e9) if (self.last_stamp_ns and self.zero_ns) else 0.0
        drones: dict[str, dict[str, Any]] = {}
        for n in self.cfg.drone_ids:
            ag = self.last_agents[n]
            pos = ag["position_world_ned_m"]
            sp = self._spawn_pos[n]
            vel = ag.get("velocity_world_ned_mps") or [0.0, 0.0, 0.0]
            faulted = n in self.tracker.faulted_drones
            if n == self.tracker.waiting:
                drones[n] = {"present": True, "active": False, "controllable": False, "faulted": False}
                continue
            north, east = self.backend.horizontal_axes(pos[0] - sp[0], pos[1] - sp[1])
            drones[n] = {
                "present": True,
                "controllable": not faulted,
                "radio_inbox": [msg for msg in self.messages if msg["from"] != n],
                "own_local_xyz_m": [round(v, 3) for v in (north, east, pos[2] - sp[2])],
                "own_yaw_deg": round(self.backend.convert_heading(_extract_yaw_deg(ag)), 2),
                "own_speed_mps": round(math.hypot(*vel), 3),
                "agl_m": round(self.cfg.ground_z_ned_m - pos[2], 3),
                "active": not faulted,
                "faulted": faulted,
                "collision": bool(ag.get("collision", False)),
            }
            if n in fpv_paths:
                drones[n]["fpv_image"] = fpv_paths[n]
            if n in self.tracker.payloads:
                drones[n]["payload_type"] = self.tracker.payloads[n]
                drones[n]["payload_simulated"] = True
        payload: dict[str, Any] = {
            "task_id": self.cfg.task_id,
            "level": self.cfg.level,
            "scene_hint": self.cfg.scene_hint,
            "prompt_zh": self.cfg.prompt_zh,
            "drone_ids": list(self.cfg.drone_ids),
            "hz": self.cfg.hz,
            "step_index": self.step_index,
            "sim_time_s": round(t_s, 3),
            "drones": drones,
            "fpv_images": dict(fpv_paths),
            "radio_alerts": list(self.radio_alerts),
            "step_interrupted": bool(self.burst),
            "frame_burst": self.burst,
        }
        if include_schema:
            payload["action_schema"] = copy.deepcopy(ACTION_SCHEMA)
        assert_zero_privilege_payload(payload)
        return payload

    def _write_running_summary(self, sim_time_s: float) -> None:
        summary = build_dashboard_summary(
            self.cfg,
            status="running",
            steps_taken=self.step_index,
            duration_s=sim_time_s,
            model=self.model,
            notes=f"Running zero-privilege closed-loop eval ({'mock' if self.mock else self.cfg.backend}).",
        )
        summary["camera_alignment"] = self.backend.camera_alignment
        _atomic_write_json(self.results_dir / "summary.json", summary)

    def start(self) -> dict[str, Any]:
        """Launch simulator, initialize scene, save step_000 FPV PNGs, and return pilot observation."""
        if self.started:
            return self.status()
        if self.record_video:
            try:
                self.video_writer = FaststartVideoWriter(
                    self.results_dir / "eval_video.mp4",
                    nominal_hz=self.cfg.hz,
                    has_minimap=True,
                )
            except RuntimeError:
                self.video_writer = None

        _atomic_write_json(self.results_dir / "evaluation_inputs.json", {
            "spec": self.cfg.raw_spec,
            "evaluator_source": self.evaluator_source,
            "prompt_zh": self.cfg.prompt_zh,
            "trajectory_format": self.cfg.trajectory_format,
        })
        stamp_ns, agents, images_bgr = self.backend.start()
        evs, alerts = self.tracker.on_substep(
            frame_idx=0, t_s=0.0, agents=agents, ue_client=self.backend.ue_client
        )
        self.radio_alerts.extend(alerts)
        self._record_frame_and_video(stamp_ns, agents, images_bgr, frame_events=evs)
        fpv_paths = self._save_step_fpv(images_bgr)
        self._last_fpv_paths = fpv_paths
        self.started = True
        self._write_running_summary(0.0)
        return self._build_pilot_obs(fpv_paths, include_schema=True)

    def _parse_drone_cmd(
        self,
        drone_id: str,
        raw_cmd: dict[str, Any],
        cur_pos: list[float],
        cur_yaw: float,
        dur_s: float,
    ) -> dict[str, Any]:
        if drone_id in self.tracker.faulted_drones:
            if self.tracker.simulator_power_loss:
                return {"p0": cur_pos, "p1": cur_pos, "y0": cur_yaw, "y1": cur_yaw, "max_speed": 0.0}
            park = self.tracker.dropout_safe_park_ned.get(drone_id, cur_pos)
            return {"p0": cur_pos, "p1": list(park), "y0": cur_yaw, "y1": cur_yaw, "max_speed": 4.0}

        native_yaw = cur_yaw
        cur_yaw = self.backend.convert_heading(cur_yaw)
        dfwd = float(raw_cmd.get("dfwd_m", raw_cmd.get("forward", raw_cmd.get("delta_forward_m", 0.0))))
        dright = float(raw_cmd.get("dright_m", raw_cmd.get("right", raw_cmd.get("delta_right_m", 0.0))))
        dup = float(raw_cmd.get("dup_m", raw_cmd.get("delta_up_m", 0.0)))
        max_spd = min(8.0, max(0.5, float(raw_cmd.get("speed_mps", 3.0))))

        heading = raw_cmd.get("heading_deg", raw_cmd.get("target_yaw_deg", raw_cmd.get("yaw_deg")))
        if heading is not None:
            y1 = wrap_deg(float(heading))
        elif "dyaw_deg" in raw_cmd:
            y1 = wrap_deg(cur_yaw + float(raw_cmd["dyaw_deg"]))
        elif "yaw_rate_dps" in raw_cmd:
            y1 = wrap_deg(cur_yaw + float(raw_cmd["yaw_rate_dps"]) * dur_s)
        else:
            y1 = cur_yaw

        rad = math.radians(y1)
        fx, fy = math.cos(rad), math.sin(rad)
        rx, ry = -fy, fx
        north = dfwd * fx + dright * rx + float(raw_cmd.get("dx", raw_cmd.get("dx_m", 0.0)))
        east = dfwd * fy + dright * ry + float(raw_cmd.get("dy", raw_cmd.get("dy_m", 0.0)))
        dx, dy = self.backend.horizontal_axes(north, east)
        dz = -dup
        dist = math.sqrt(dx * dx + dy * dy + dz * dz)
        max_dist = max_spd * dur_s
        if dist > max_dist and dist > 1e-6:
            scale = max_dist / dist
            dx, dy, dz = dx * scale, dy * scale, dz * scale
        p1 = [cur_pos[0] + dx, cur_pos[1] + dy, cur_pos[2] + dz]
        return {"p0": list(cur_pos), "p1": p1, "y0": native_yaw, "y1": self.backend.convert_heading(y1), "max_speed": max_spd}

    def step(self, actions: dict[str, Any] | None = None, *, duration_s: float | None = None) -> dict[str, Any]:
        """Execute high-level per-drone actions over duration_s with smooth closed-loop substepping."""
        if not self.started:
            raise RuntimeError("Session has not started; call start() first")
        if self.finished:
            raise RuntimeError("Session already finished")

        actions = {
            name: cmd for name, cmd in (actions or {}).items()
            if name in self.cfg.drone_ids and name != self.tracker.waiting and name not in self.tracker.faulted_drones
        }
        dur_cands: list[float] = []
        if duration_s is not None:
            dur_cands.append(float(duration_s))
        for n in self.cfg.drone_ids:
            cmd = actions.get(n)
            if isinstance(cmd, dict):
                if "duration_s" in cmd:
                    dur_cands.append(float(cmd["duration_s"]))
                elif "hover_s" in cmd:
                    dur_cands.append(float(cmd["hover_s"]))
        if not dur_cands:
            # Infer reasonable duration from requested displacement & speed
            inferred = 1.0
            for n in self.cfg.drone_ids:
                cmd = actions.get(n)
                if isinstance(cmd, dict):
                    df = float(cmd.get("dfwd_m", cmd.get("forward", cmd.get("delta_forward_m", 0.0))))
                    dr = float(cmd.get("dright_m", cmd.get("right", cmd.get("delta_right_m", 0.0))))
                    du = float(cmd.get("dup_m", cmd.get("delta_up_m", 0.0)))
                    spd = max(0.5, float(cmd.get("speed_mps", 3.0)))
                    dy = abs(float(cmd.get("dyaw_deg", 0.0)))
                    dx_m = float(cmd.get("dx", cmd.get("dx_m", 0.0)))
                    dy_m = float(cmd.get("dy", cmd.get("dy_m", 0.0)))
                    dist = math.hypot(math.hypot(df, dr) + math.hypot(dx_m, dy_m), du)
                    inferred = max(inferred, dist / spd, dy / 45.0)
            dur_s = min(15.0, max(0.5, inferred))
        else:
            dur_s = min(15.0, max(self.cfg.dt_s, max(dur_cands)))

        n_substeps = max(1, int(round(dur_s * self.cfg.hz)))
        eff_dur = n_substeps * self.cfg.dt_s

        plans: dict[str, dict[str, Any]] = {}
        radio_msgs = []
        reports = []
        for n in self.cfg.drone_ids:
            ag = self.last_agents[n]
            raw_cmd = actions.get(n) if isinstance(actions.get(n), dict) else {}
            plans[n] = self._parse_drone_cmd(
                n,
                raw_cmd,
                ag["position_world_ned_m"],
                _extract_yaw_deg(ag),
                eff_dur,
            )
            if "radio_msg" in raw_cmd and raw_cmd["radio_msg"] is not None:
                assert_zero_privilege_payload(raw_cmd["radio_msg"])
                radio_msgs.append({"from": n, "message": raw_cmd["radio_msg"], "t_s": self.frames[-1]["t_s"]})
            report = raw_cmd.get("declare_finding", raw_cmd.get("radio_report"))
            if report is not None:
                reports.append(self._finding(n, report))

        self.messages = radio_msgs
        self.findings.extend(reports)
        self.burst = []

        self.step_index += 1
        t_s = ((self.last_stamp_ns - self.zero_ns) / 1e9) if (self.last_stamp_ns and self.zero_ns) else 0.0
        images_bgr: dict[str, np.ndarray] = {}

        for sub in range(n_substeps):
            u_mid = (sub + 0.5) / n_substeps
            b = _min_jerk(u_mid)
            db = _min_jerk_deriv(u_mid) / eff_dur
            targets: dict[str, dict[str, Any]] = {}
            for n in self.cfg.drone_ids:
                pl = plans[n]
                p0, p1 = pl["p0"], pl["p1"]
                dyaw = wrap_deg(pl["y1"] - pl["y0"])
                targets[n] = {
                    "pos_ned_m": [p0[k] + b * (p1[k] - p0[k]) for k in range(3)],
                    "ff_vel_mps": [db * (p1[k] - p0[k]) for k in range(3)],
                    "yaw_deg": wrap_deg(pl["y0"] + b * dyaw),
                    "ff_yaw_dps": db * dyaw,
                    "max_speed_mps": pl["max_speed"],
                }

            stamp_ns, agents, images_bgr = self.backend.step_tick(targets, self.last_agents)
            next_t_s = (stamp_ns - self.zero_ns) / 1e9
            evs, alerts = self.tracker.on_substep(
                frame_idx=len(self.frames),
                t_s=next_t_s,
                agents=agents,
                ue_client=self.backend.ue_client,
                timestamp_ns=stamp_ns,
                inject_power_loss=(self.backend.inject_power_loss
                                   if self.tracker.simulator_power_loss and not self.mock else None),
            )
            self.radio_alerts.extend(alerts)
            sub_radios = radio_msgs if (sub == 0 and radio_msgs) else None
            t_s = self._record_frame_and_video(
                stamp_ns,
                agents,
                images_bgr,
                frame_events=evs + reports if sub == 0 else evs,
                radio_messages=sub_radios,
            )
            if evs:
                self._capture_event(evs)
                t_s, images_bgr = self.recent[-1]
                break

        fpv_paths = self._save_step_fpv(images_bgr)
        self._last_fpv_paths = fpv_paths
        self._write_running_summary(t_s)
        return self._build_pilot_obs(fpv_paths, include_schema=False)

    def _finding(self, name: str, report: dict) -> dict:
        fields = {"target_id", "branch", "mode", "door_state", "open_side", "passage_mode"}
        if not isinstance(report, dict) or not report or not report.keys() <= fields:
            raise ValueError("Invalid finding fields")
        if not all(isinstance(value, str) for value in report.values()):
            raise ValueError("Finding values must be strings")
        event = {"event": "declare_finding", "reporter": name, "t_s": self.frames[-1]["t_s"], **report}
        if self.tracker.key == "L3-6":
            side = report.get("branch", report.get("open_side"))
            mode = report.get("mode", report.get("passage_mode"))
            if side not in {"left", "right"} or mode not in {"column_full", "batched_limited"}:
                raise ValueError("Supply a branch and passage mode")
            event.update(event="scout_report", open_side=side, passage_mode=mode,
                         blocked_side="right" if side == "left" else "left")
        return event

    def _capture_event(self, events: list[dict]) -> None:
        for index, (stamp, images) in enumerate(self.recent):
            joined = self.tracker.join_event
            exclude = joined["drone"] if index == 0 and joined in events else None
            paths = self._save_step_fpv(images, f"burst_{index}_", exclude=exclude)
            self.burst.append({"t_s": stamp, "fpv_images": paths})
        if any(event["ue_verified"] and event.get("mechanism") != "simulator_power_loss" for event in events):
            # Prop changes happen after image acquisition. Advance one hold tick for post-change FPV.
            hold = {
                name: {"pos_ned_m": a["position_world_ned_m"], "ff_vel_mps": [0, 0, 0],
                       "yaw_deg": _extract_yaw_deg(a), "ff_yaw_dps": 0, "max_speed_mps": 1.0}
                for name, a in self.last_agents.items()
            }
            stamp, agents, images = self.backend.step_tick(hold, self.last_agents)
            now = self._record_frame_and_video(stamp, agents, images)
            self.burst.append({"t_s": now, "fpv_images": self._save_step_fpv(images, "post_")})

    def _finding_result(self) -> bool | None:
        if not self.findings:
            return None
        report = self.findings[0]
        task = self.cfg.internal_task
        if self.tracker.key == "L2-17":
            if "bay" in task:
                target = task["bay"]["target_berth"]
            else:
                target = next(b["bay_id"] for b in task["bays"]
                              if all(b[k] == v for k, v in task["target_predicate"].items()))
            return report.get("target_id") == target
        if self.tracker.key == "L3-6":
            plan = task["semantic_plan"]
            return (report["open_side"] == plan["reported_open_side"]
                    and report["passage_mode"] == plan["reported_passage_mode"])
        if self.tracker.key == "L3-9" and "yard" in task:
            yard = task["yard"]
            target = yard["target_truck"]
            truck = yard["post_occlusion"]["trucks"][target]
            return report.get("target_id") == target and report.get("door_state") == truck["door_state"]
        return None

    def status(self) -> dict[str, Any]:
        """Return latest strict zero-privilege observation without advancing simulation."""
        if not self.started:
            raise RuntimeError("Session has not started")
        return self._build_pilot_obs(self._last_fpv_paths, include_schema=False)

    def finish(self) -> dict[str, Any]:
        """Shut down simulator, evaluate trajectory with unmodified evaluator.py, and write deliverables."""
        if self.finished:
            summary_path = self.results_dir / "summary.json"
            if summary_path.is_file():
                return json.loads(summary_path.read_text(encoding="utf-8"))
        self.finished = True
        try:
            if self.video_writer is not None:
                self.video_writer.close()
                self.video_writer = None
        finally:
            self.backend.close()

        traj_payload = format_eval_trajectory(
            self.cfg,
            self.frames,
            self.tracker,
            overview_camera_meta=self.backend.overview_camera_meta,
            measured_ground_z_ned_m=self.backend.measured_ground_z_ned_m,
            scene_objects_override=self.backend.scene_objects_override,
            failure_ground_actor=self.backend.failure_ground_actor,
        )
        traj_path = self.results_dir / "eval_trajectory.json"
        _atomic_write_json(traj_path, traj_payload)

        if self.cfg.evaluator_path.read_text() != self.evaluator_source:
            raise RuntimeError("Evaluator changed during the session")
        too_short = (
            self.cfg.evaluator_cli_style == "score_task_spec"
            and len(self.frames) < self.cfg.raw_spec["criteria"]["min_sample_count"]
        )
        if too_short:
            metrics = {"success": False, "reason": "insufficient_samples", "frames": len(self.frames)}
        elif self.cfg.eval_support_tier == "requires_dynamic_scene":
            metrics = {"success": False, "reason": "requires_dynamic_scene"}
        else:
            score_spec = self.cfg.raw_spec
            if self.backend.failure_ground_actor is not None:
                score_spec = copy.deepcopy(score_spec)
                score_spec["site"]["ground_z_ned_m"] = self.backend.measured_ground_z_ned_m
                inputs_path = self.results_dir / "evaluation_inputs.json"
                inputs = json.loads(inputs_path.read_text())
                inputs["evaluator_spec"] = score_spec
                _atomic_write_json(inputs_path, inputs)
            metrics = run_unmodified_evaluator(self.cfg, traj_path, spec_override=score_spec)
        metrics["finding_correct"] = self._finding_result()
        metrics["eval_support_tier"] = self.cfg.eval_support_tier
        metrics["score_valid"] = self.cfg.eval_support_tier == "full" and not self.mock and not too_short
        _atomic_write_json(self.results_dir / "metrics.json", metrics)

        ps = compute_process_score(metrics, self.cfg)
        ps["score_valid"] = metrics["score_valid"]
        ps["finding_correct"] = metrics["finding_correct"]
        _atomic_write_json(self.results_dir / "process_score.json", ps)

        vid_path = self.results_dir / "eval_video.mp4"
        vid_rel = f"{self.results_dir.name}/eval_video.mp4" if vid_path.is_file() else ""
        dur_s = ((self.last_stamp_ns - self.zero_ns) / 1e9) if (self.last_stamp_ns and self.zero_ns) else 0.0
        summary = build_dashboard_summary(
            self.cfg,
            status="completed" if self.cfg.eval_support_tier == "full" else "unsupported",
            process_score_data=ps,
            steps_taken=self.step_index,
            duration_s=dur_s,
            model=self.model,
            video_relpath=vid_rel,
            notes=f"Completed zero-privilege eval ({'mock' if self.mock else self.cfg.backend}).",
        )
        summary["camera_alignment"] = self.backend.camera_alignment
        summary["score_valid"] = metrics["score_valid"]
        summary["finding_correct"] = metrics["finding_correct"]
        summary["evaluation_inputs"] = "evaluation_inputs.json"
        if too_short:
            summary.update(status="insufficient_samples", notes="Trajectory shorter than evaluator minimum.")
        if self.cfg.eval_support_tier != "full":
            summary["notes"] = f"Diagnostic only: {self.cfg.eval_support_tier}"
            summary["process_score_pct"] = None
            summary["binary_success"] = None
        _atomic_write_json(self.results_dir / "summary.json", summary)
        return summary


# ---------------------------------------------------------------------------
# Local TCP Daemon & ZW <-> CFS Remote Orchestration
# ---------------------------------------------------------------------------

def _send_tcp_rpc(port: int, req: dict[str, Any], timeout: float = 1800.0) -> dict[str, Any]:
    data = (json.dumps(req, ensure_ascii=False) + "\n").encode("utf-8")
    with socket.create_connection(("127.0.0.1", port), timeout=timeout) as sock:
        sock.sendall(data)
        sock.shutdown(socket.SHUT_WR)
        chunks: list[bytes] = []
        while True:
            buf = sock.recv(65536)
            if not buf:
                break
            chunks.append(buf)
    resp = json.loads(b"".join(chunks).decode("utf-8"))
    if not resp.get("ok"):
        raise RuntimeError(resp.get("error") or "Daemon RPC failed")
    return resp["result"]


def _serve_daemon(args: argparse.Namespace) -> None:
    session_dir = Path(args.session_dir)
    ready_path = session_dir / "ready.json"
    if ready_path.exists():
        ready_path.unlink()

    port = args.port if args.port > 0 else pick_free_port()
    session = ZeroPrivilegeSession(
        args.task,
        session_dir=session_dir,
        results_dir=Path(args.results_dir) if args.results_dir else None,
        mock=args.mock,
        graphics_adapter=args.gpu,
        sim_port=args.sim_port,
        model=args.model,
    )
    stop_event = threading.Event()
    srv = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    srv.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    srv.bind(("127.0.0.1", port))
    srv.listen(8)
    srv.settimeout(1.0)

    try:
        start_obs = session.start()
        _atomic_write_json(ready_path, {"ok": True, "port": port, "start": start_obs})
    except Exception as exc:
        try:
            session.backend.close()
        except Exception:
            pass
        srv.close()
        _atomic_write_json(ready_path, {"ok": False, "error": repr(exc)})
        raise

    try:
        while not stop_event.is_set():
            try:
                conn, _ = srv.accept()
            except socket.timeout:
                continue
            with conn:
                chunks: list[bytes] = []
                while True:
                    buf = conn.recv(65536)
                    if not buf:
                        break
                    chunks.append(buf)
                try:
                    req = json.loads(b"".join(chunks).decode("utf-8"))
                    cmd = req.get("cmd")
                    if cmd == "ping":
                        out: Any = {"pong": True}
                    elif cmd == "step":
                        out = session.step(req.get("actions"), duration_s=req.get("duration_s"))
                    elif cmd == "status":
                        out = session.status()
                    elif cmd == "finish":
                        out = session.finish()
                        stop_event.set()
                    else:
                        raise ValueError(f"Unknown RPC cmd: {cmd!r}")
                    resp = {"ok": True, "result": out}
                except Exception as exc:
                    resp = {"ok": False, "error": repr(exc)}
                conn.sendall((json.dumps(resp, ensure_ascii=False) + "\n").encode("utf-8"))
    finally:
        srv.close()
        if not session.finished:
            session.backend.close()


def _ssh_base(host: str, ssh_port: int = 8000, user: str = "hadoop-aipnlp") -> list[str]:
    return [
        "ssh",
        "-o", "BatchMode=yes",
        "-o", "ConnectTimeout=15",
        "-p", str(ssh_port),
        f"{user}@{host}",
    ]


def _sync_harness_to_cfs(host: str, ssh_port: int, remote_root: str) -> None:
    root = shlex.quote(remote_root)
    eval_dir = REPO_ROOT / "tools/cofly_eval"
    with tempfile.NamedTemporaryFile(suffix=".tar.gz") as tf:
        with tarfile.open(tf.name, "w:gz") as tar:
            for pyf in sorted(eval_dir.glob("*.py")):
                tar.add(pyf, arcname=f"tools/cofly_eval/{pyf.name}")
        cmd = [*_ssh_base(host, ssh_port), f"mkdir -p {root}/tools/cofly_eval && tar -xzf - -C {root}"]
        with open(tf.name, "rb") as fh:
            subprocess.run(cmd, stdin=fh, check=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE, timeout=60)


def _pull_remote_dir(host: str, ssh_port: int, remote_dir: str, local_dir: Path) -> None:
    local_dir.mkdir(parents=True, exist_ok=True)
    cmd = [*_ssh_base(host, ssh_port), f"tar -czf - -C {shlex.quote(remote_dir)} ."]
    proc = subprocess.run(cmd, stdin=subprocess.DEVNULL, check=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE, timeout=120)
    with tempfile.NamedTemporaryFile(suffix=".tar.gz") as tf:
        tf.write(proc.stdout)
        tf.flush()
        with tarfile.open(tf.name, "r:gz") as tar:
            tar.extractall(local_dir, filter="data")


def _rewrite_fpv_paths_to_local(obs: dict[str, Any], local_session_dir: Path) -> dict[str, Any]:
    obs = copy.deepcopy(obs)
    step_name = f"step_{int(obs['step_index']):03d}"
    for n, d_info in (obs.get("drones") or {}).items():
        if "fpv_image" not in d_info:
            continue
        local_png = str(local_session_dir / step_name / f"fpv_{n}.png")
        d_info["fpv_image"] = local_png
        if "fpv_images" in obs:
            obs["fpv_images"][n] = local_png
    for frame in obs.get("frame_burst", []):
        for name, path in frame["fpv_images"].items():
            frame["fpv_images"][name] = str(local_session_dir / step_name / Path(path).name)
    assert_zero_privilege_payload(obs)
    return obs


def _session_meta_path(session_dir: Path) -> Path:
    return session_dir / "session_meta.json"


def _cli_start(args: argparse.Namespace) -> None:
    cfg = resolve_task_config(args.task)
    session_dir = Path(args.session_dir or f"/tmp/zpeval_{cfg.task_id}")
    session_dir.mkdir(parents=True, exist_ok=True)
    results_dir = Path(args.results_dir or (REPO_ROOT / "tools/cofly_eval/results" / f"{cfg.task_id}_hydrogen_zp"))
    results_dir.mkdir(parents=True, exist_ok=True)

    if args.cfs_host:
        remote_root = _cfs_repo_root()
        _sync_harness_to_cfs(args.cfs_host, args.ssh_port, remote_root)
        remote_session = f"/tmp/zpeval_{cfg.task_id}_{os.urandom(8).hex()}"
        remote_results = f"{remote_root}/tools/cofly_eval/results/{cfg.task_id}_hydrogen_zp"
        py_bin = f"{remote_root}/.venv-airsim/bin/python"
        remote_argv = [
            py_bin,
            "-m",
            "tools.cofly_eval.zero_priv_env",
            "_serve",
            "--task", cfg.task_id,
            "--session-dir", remote_session,
            "--results-dir", remote_results,
            "--gpu", str(args.gpu),
            "--sim-port", str(args.sim_port),
            "--model", args.model,
        ]
        if args.mock:
            remote_argv.append("--mock")
        launcher_py = (
            f"import os, subprocess; "
            f"os.mkdir({remote_session!r}, mode=0o700); "
            f"os.makedirs({remote_results!r}, exist_ok=True); "
            f"os.chdir({remote_root!r}); "
            f"log = open({remote_session + '/daemon.log'!r}, 'wb'); "
            f"p = subprocess.Popen({remote_argv!r}, stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT, start_new_session=True, close_fds=True); "
            f"open({remote_session + '/daemon.pid'!r}, 'w').write(str(p.pid))"
        )
        remote_cmd = f"{shlex.quote(py_bin)} -c {shlex.quote(launcher_py)}"
        subprocess.run(
            [*_ssh_base(args.cfs_host, args.ssh_port), remote_cmd],
            stdin=subprocess.DEVNULL,
            capture_output=True,
            text=True,
            timeout=30,
            check=True,
        )

        deadline = time.monotonic() + float(args.startup_timeout)
        ready: dict[str, Any] | None = None
        while time.monotonic() < deadline:
            chk = subprocess.run(
                [
                    *_ssh_base(args.cfs_host, args.ssh_port),
                    f"if [ -f {remote_session}/ready.json ]; then cat {remote_session}/ready.json; "
                    f"elif [ -f {remote_session}/daemon.pid ] && ! kill -0 $(cat {remote_session}/daemon.pid) 2>/dev/null; then "
                    f"echo '__DEAD__'; tail -n 30 {remote_session}/daemon.log 2>/dev/null || true; fi",
                ],
                stdin=subprocess.DEVNULL,
                capture_output=True,
                text=True,
                timeout=30,
                check=False,
            )
            txt = chk.stdout.strip()
            if txt.startswith("__DEAD__"):
                raise RuntimeError(f"Remote CFS daemon exited before ready:\n{txt}")
            if txt:
                ready = json.loads(txt)
                break
            time.sleep(2.0)
        if not ready:
            raise TimeoutError(f"Remote CFS UE startup timed out after {args.startup_timeout}s")
        if not ready.get("ok"):
            raise RuntimeError(f"Remote CFS UE failed to start: {ready.get('error')}")

        remote_port = int(ready["port"])
        step_dir = session_dir / "step_000"
        _pull_remote_dir(args.cfs_host, args.ssh_port, f"{remote_session}/step_000", step_dir)
        obs = _rewrite_fpv_paths_to_local(ready["start"], session_dir)
        _atomic_write_json(
            _session_meta_path(session_dir),
            {
                "task_id": cfg.task_id,
                "mode": "cfs_ssh",
                "cfs_host": args.cfs_host,
                "ssh_port": args.ssh_port,
                "remote_port": remote_port,
                "remote_root": remote_root,
                "remote_session_dir": remote_session,
                "remote_results_dir": remote_results,
                "local_session_dir": str(session_dir),
                "local_results_dir": str(results_dir),
            },
        )
        # Mirror initial running summary.json on ZW for dashboard
        _atomic_write_json(
            results_dir / "summary.json",
            build_dashboard_summary(
                cfg,
                status="running",
                steps_taken=0,
                duration_s=0.0,
                model=args.model,
                notes=f"Running live CFS eval on {args.cfs_host} GPU {args.gpu}.",
            ),
        )
        print(json.dumps(obs, ensure_ascii=False, indent=2))
        return

    _start_local_daemon(args, cfg, session_dir, results_dir)


def _start_local_daemon(args: argparse.Namespace, cfg: TaskConfig, session_dir: Path, results_dir: Path) -> None:
    port = pick_free_port()
    ready_path = session_dir / "ready.json"
    if ready_path.exists():
        ready_path.unlink()
    cmd = [
        sys.executable,
        "-m",
        "tools.cofly_eval.zero_priv_env",
        "_serve",
        "--task", cfg.task_id,
        "--session-dir", str(session_dir),
        "--results-dir", str(results_dir),
        "--port", str(port),
        "--gpu", str(args.gpu),
        "--sim-port", str(args.sim_port),
        "--model", args.model,
    ]
    if args.mock:
        cmd.append("--mock")
    log_fh = (session_dir / "daemon.log").open("wb")
    try:
        proc = subprocess.Popen(cmd, cwd=str(REPO_ROOT), stdout=log_fh, stderr=subprocess.STDOUT, start_new_session=True)
    finally:
        log_fh.close()

    deadline = time.monotonic() + float(args.startup_timeout)
    ready = None
    while time.monotonic() < deadline:
        if ready_path.is_file():
            ready = json.loads(ready_path.read_text(encoding="utf-8"))
            break
        if proc.poll() is not None:
            log_tail = (session_dir / "daemon.log").read_text(errors="ignore")[-1500:]
            raise RuntimeError(f"Daemon exited early ({proc.returncode}):\n{log_tail}")
        time.sleep(0.1 if args.mock else 1.0)
    if not ready:
        raise TimeoutError(f"Local daemon startup timed out after {args.startup_timeout}s")
    if not ready.get("ok"):
        raise RuntimeError(f"Daemon failed to start: {ready.get('error')}")

    _atomic_write_json(
        _session_meta_path(session_dir),
        {
            "task_id": cfg.task_id,
            "mode": "local",
            "port": port,
            "pid": proc.pid,
            "local_session_dir": str(session_dir),
            "local_results_dir": str(results_dir),
        },
    )
    obs = ready["start"]
    assert_zero_privilege_payload(obs)
    print(json.dumps(obs, ensure_ascii=False, indent=2))


def _load_meta(args: argparse.Namespace) -> tuple[Path, dict[str, Any]]:
    cfg = resolve_task_config(args.task)
    session_dir = Path(args.session_dir or f"/tmp/zpeval_{cfg.task_id}")
    meta = json.loads(_session_meta_path(session_dir).read_text(encoding="utf-8"))
    return session_dir, meta


def _call_session_rpc(meta: dict[str, Any], req: dict[str, Any]) -> dict[str, Any]:
    if meta["mode"] == "local":
        return _send_tcp_rpc(int(meta["port"]), req)
    root = shlex.quote(meta.get("remote_root") or _cfs_repo_root())
    cmd = [
        *_ssh_base(meta["cfs_host"], int(meta["ssh_port"])),
        f"cd {root} && {root}/.venv-airsim/bin/python -m tools.cofly_eval.zero_priv_env _rpc --port {int(meta['remote_port'])}",
    ]
    proc = subprocess.run(cmd, input=json.dumps(req, ensure_ascii=False), text=True, capture_output=True, check=False)
    if proc.returncode != 0:
        raise RuntimeError(f"Remote RPC failed (rc={proc.returncode}):\n{proc.stderr}\n{proc.stdout}")
    return json.loads(proc.stdout)


def _cli_step(args: argparse.Namespace) -> None:
    session_dir, meta = _load_meta(args)
    if args.actions_file:
        actions = json.loads(Path(args.actions_file).read_text(encoding="utf-8"))
    elif args.actions:
        actions = json.loads(args.actions)
    else:
        actions = {}
    obs = _call_session_rpc(meta, {"cmd": "step", "actions": actions, "duration_s": args.duration_s})
    if meta["mode"] == "cfs_ssh":
        step_name = f"step_{int(obs['step_index']):03d}"
        _pull_remote_dir(
            meta["cfs_host"],
            int(meta["ssh_port"]),
            f"{meta['remote_session_dir']}/{step_name}",
            session_dir / step_name,
        )
        obs = _rewrite_fpv_paths_to_local(obs, session_dir)
        cfg = resolve_task_config(meta["task_id"])
        _atomic_write_json(
            Path(meta["local_results_dir"]) / "summary.json",
            build_dashboard_summary(
                cfg,
                status="running",
                steps_taken=int(obs["step_index"]),
                duration_s=float(obs["sim_time_s"]),
                notes=f"Running live CFS eval on {meta['cfs_host']}.",
            ),
        )
    assert_zero_privilege_payload(obs)
    print(json.dumps(obs, ensure_ascii=False, indent=2))


def _cli_status(args: argparse.Namespace) -> None:
    session_dir, meta = _load_meta(args)
    obs = _call_session_rpc(meta, {"cmd": "status"})
    if meta["mode"] == "cfs_ssh":
        obs = _rewrite_fpv_paths_to_local(obs, session_dir)
    assert_zero_privilege_payload(obs)
    print(json.dumps(obs, ensure_ascii=False, indent=2))


def _cli_finish(args: argparse.Namespace) -> None:
    cfg = resolve_task_config(args.task)
    session_dir = Path(args.session_dir or f"/tmp/zpeval_{cfg.task_id}")
    meta_path = _session_meta_path(session_dir)
    if not meta_path.is_file():
        print(json.dumps({"task_id": cfg.task_id, "status": "not_started", "note": "No active session_meta.json; nothing to shut down."}, ensure_ascii=False, indent=2))
        return
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    summary = _call_session_rpc(meta, {"cmd": "finish"})
    if meta["mode"] == "cfs_ssh":
        _pull_remote_dir(
            meta["cfs_host"],
            int(meta["ssh_port"]),
            meta["remote_results_dir"],
            Path(meta["local_results_dir"]),
        )
    print(json.dumps(summary, ensure_ascii=False, indent=2))


def _cli_rpc(args: argparse.Namespace) -> None:
    req = json.loads(sys.stdin.read())
    res = _send_tcp_rpc(args.port, req)
    print(json.dumps(res, ensure_ascii=False))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)

    p_start = sub.add_parser("start", help="Start a zero-privilege closed-loop eval session")
    p_start.add_argument("--task", required=True)
    p_start.add_argument("--mock", action="store_true", help="Run offline deterministic mock simulator")
    p_start.add_argument("--cfs-host", default=None, help="Remote CFS GPU host IP (runs UE via ssh -p 8000)")
    p_start.add_argument("--ssh-port", type=int, default=8000)
    p_start.add_argument("--gpu", type=int, default=0, help="GPU adapter index on target host")
    p_start.add_argument("--sim-port", type=int, default=0, help="Simulator RPC port (0=auto)")
    p_start.add_argument("--session-dir", default=None)
    p_start.add_argument("--results-dir", default=None)
    p_start.add_argument("--model", default="gemini-4-hydrogen-high")
    p_start.add_argument("--startup-timeout", type=int, default=1800)

    p_step = sub.add_parser("step", help="Execute per-drone actions and get new onboard FPV + telemetry")
    p_step.add_argument("--task", required=True)
    p_step.add_argument("--actions", default=None, help="JSON string mapping drone_id -> motion command")
    p_step.add_argument("--actions-file", default=None, help="Path to JSON actions file")
    p_step.add_argument("--duration-s", type=float, default=None)
    p_step.add_argument("--session-dir", default=None)

    p_status = sub.add_parser("status", help="Read latest zero-privilege observation")
    p_status.add_argument("--task", required=True)
    p_status.add_argument("--session-dir", default=None)

    p_finish = sub.add_parser("finish", help="Shut down simulator, run unmodified evaluator.py, write results")
    p_finish.add_argument("--task", required=True)
    p_finish.add_argument("--session-dir", default=None)

    p_serve = sub.add_parser("_serve", help=argparse.SUPPRESS)
    p_serve.add_argument("--task", required=True)
    p_serve.add_argument("--session-dir", required=True)
    p_serve.add_argument("--results-dir", default=None)
    p_serve.add_argument("--port", type=int, default=0)
    p_serve.add_argument("--mock", action="store_true")
    p_serve.add_argument("--gpu", type=int, default=0)
    p_serve.add_argument("--sim-port", type=int, default=0)
    p_serve.add_argument("--model", default="gemini-4-hydrogen-high")

    p_rpc = sub.add_parser("_rpc", help=argparse.SUPPRESS)
    p_rpc.add_argument("--port", type=int, required=True)

    args = parser.parse_args()
    dispatch = {
        "start": _cli_start,
        "step": _cli_step,
        "status": _cli_status,
        "finish": _cli_finish,
        "_serve": _serve_daemon,
        "_rpc": _cli_rpc,
    }
    dispatch[args.command](args)


if __name__ == "__main__":
    main()
