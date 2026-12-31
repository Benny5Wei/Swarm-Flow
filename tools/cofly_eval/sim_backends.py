"""Simulator backends (Mock, AirSim UE 5.8.3, UnrealZoo UE 5.7) for Zero-Privilege CoFly-S evaluation."""
from __future__ import annotations

import copy
import inspect
import json
import math
import os
from pathlib import Path
import shutil
import socket
import subprocess
import sys
import time
import uuid
from typing import Any

import numpy as np

from .runtime_events import euler_zyx_to_quat, uses_simulator_power_loss, wrap_deg
from .task_registry import BENCHMARKS_ROOT, REPO_ROOT, SERVICE_ROOT, TaskConfig, _load_module
from .video_compose import render_synthetic_fpv_bgr

DEFAULT_UZ_ROOT = REPO_ROOT / "downloads/unrealzoo"
DEFAULT_UZ_RUNTIME = DEFAULT_UZ_ROOT / "UnrealZoo_UE5_7_Linux_v3.1.5"
VULKAN_DEPS_CANDIDATES: tuple[str, ...] = (
    "/usr/local/lib/python3.11/dist-packages/isaacsim/extscache/omni.gpu_foundation-0.0.0+69cbf6ad.lx64.r.cp311/bin/deps",
    "/opt/env_isaacsim51/lib/python3.11/site-packages/isaacsim/extscache/omni.gpu_foundation-0.0.0+69cbf6ad.lx64.r.cp311/bin/deps",
)
DRONE_ASSET_PATH = "/Game/Drone_Pack/Drone_Bp/BP_Drone_customized.BP_Drone_customized"


def pick_free_port() -> int:
    """Bind an ephemeral localhost TCP port and return it."""
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def _ue_env_with_vulkan() -> dict[str, str]:
    env = os.environ.copy()
    tools_bin = str(REPO_ROOT / ".tools/bin")
    if Path(tools_bin).is_dir():
        env["PATH"] = f"{tools_bin}:{env.get('PATH', '')}"
    for cand in VULKAN_DEPS_CANDIDATES:
        if Path(cand).is_dir():
            prev = env.get("LD_LIBRARY_PATH", "")
            env["LD_LIBRARY_PATH"] = f"{cand}:{prev}" if prev else cand
            break
    return env


def _cam_world_pose_ned(pos_ned: list[float], yaw_deg: float, pitch_deg: float) -> dict[str, Any]:
    return {
        "position_world_ned_m": list(pos_ned),
        "quaternion_xyzw": euler_zyx_to_quat(0.0, pitch_deg, yaw_deg),
    }


class BaseSimBackend:
    """Common interface for Mock, AirSim, and UnrealZoo closed-loop simulation backends."""

    def __init__(self, cfg: TaskConfig, work_dir: Path) -> None:
        self.cfg = cfg
        self.work_dir = Path(work_dir)
        self.work_dir.mkdir(parents=True, exist_ok=True)
        self.overview_camera_meta: dict[str, Any] = copy.deepcopy(cfg.overview_camera)
        self.measured_ground_z_ned_m: float | None = None
        self.scene_objects_override: dict[str, Any] | None = None
        self.ue_client: Any = None
        self.camera_alignment: dict[str, dict[str, float]] = {}
        self.failed_camera: str | None = None
        self.failure_ground_actor: list[str] | None = None

    # The native evaluator frame stays unchanged. Both conversions are involutions.
    def horizontal_axes(self, x: float, y: float) -> tuple[float, float]:
        return (y, x) if self.cfg.backend == "unrealzoo" else (x, y)

    def convert_heading(self, yaw: float) -> float:
        return wrap_deg(90.0 - yaw if self.cfg.backend == "unrealzoo" else yaw)

    def start(self) -> tuple[int, dict[str, dict[str, Any]], dict[str, np.ndarray]]:
        """Launch simulator, configure scene & cameras, and return (stamp_ns, agents, bgr_images)."""
        raise NotImplementedError

    def step_tick(
        self,
        targets: dict[str, dict[str, Any]],
        agents: dict[str, dict[str, Any]],
    ) -> tuple[int, dict[str, dict[str, Any]], dict[str, np.ndarray]]:
        """Apply velocity/yaw closed-loop commands, advance 1 tick, and return (stamp_ns, agents, bgr_images)."""
        raise NotImplementedError

    def close(self) -> None:
        """Cleanly shut down simulator process and temporary files."""


class MockSimBackend(BaseSimBackend):
    """Deterministic offline kinematic backend for unit tests and fast zero-privilege verification."""

    def __init__(self, cfg: TaskConfig, work_dir: Path) -> None:
        super().__init__(cfg, work_dir)
        self.tick = 0
        self.zero_ns = 1_700_000_000_000_000_000
        self.state: dict[str, dict[str, Any]] = {}
        for n in cfg.drone_ids:
            sp = cfg.spawn_poses_ned_m[n]
            self.state[n] = {
                "pos": [float(v) for v in sp["pos_ned_m"]],
                "vel": [0.0, 0.0, 0.0],
                "yaw": float(sp["yaw_deg"]),
                "collision": False,
            }

    def _build_agents(self, stamp_ns: int) -> dict[str, dict[str, Any]]:
        cam_cfg = self.cfg.camera_mount
        pitch = float(cam_cfg.get("pitch_deg", -6.0))
        hfov = float(cam_cfg.get("hfov_deg", 86.0))
        size_px = list(cam_cfg.get("size_px", [1280, 720]))
        agents: dict[str, dict[str, Any]] = {}
        for n in self.cfg.drone_ids:
            st = self.state[n]
            pos = list(st["pos"])
            yaw = float(st["yaw"])
            cam_pose = _cam_world_pose_ned(pos, yaw, pitch)
            agents[n] = {
                "position_world_ned_m": pos,
                "position_ue_cm": [pos[0] * 100.0, pos[1] * 100.0, -pos[2] * 100.0],
                "velocity_world_ned_mps": list(st["vel"]),
                "quaternion_xyzw": euler_zyx_to_quat(0.0, 0.0, yaw),
                "yaw_deg": yaw,
                "landed_state": 1,
                "collision": bool(st["collision"]),
                "collision_object": "Ground" if st["collision"] else "",
                "camera": {
                    **cam_pose,
                    "hfov_deg": hfov,
                    "size_px": size_px,
                    "pitch_deg": pitch,
                    "simulation_timestamp_ns": stamp_ns,
                },
            }
        return agents

    def _render_images(self, agents: dict[str, dict[str, Any]]) -> dict[str, np.ndarray]:
        cam_cfg = self.cfg.camera_mount
        w, h = [int(v) for v in cam_cfg.get("size_px", [1280, 720])]
        pitch = float(cam_cfg.get("pitch_deg", -6.0))
        all_pos = {n: agents[n]["position_world_ned_m"] for n in self.cfg.drone_ids}
        imgs: dict[str, np.ndarray] = {}
        for n in self.cfg.drone_ids:
            imgs[n] = render_synthetic_fpv_bgr(
                n,
                agents[n]["position_world_ned_m"],
                float(agents[n]["yaw_deg"]),
                pitch,
                width=w,
                height=h,
                scene_id=self.cfg.scene_id,
            )
        ov_pos = self.overview_camera_meta.get("position_world_ned_m", [0.0, 0.0, -30.0])
        ov_pyr = self.overview_camera_meta.get("rotation_pyr_deg", [-25.0, 0.0, 0.0])
        imgs["overview"] = render_synthetic_fpv_bgr(
            "overview",
            list(ov_pos),
            float(ov_pyr[1]),
            float(ov_pyr[0]),
            width=1280,
            height=720,
            is_overview=True,
            scene_id=self.cfg.scene_id,
            all_positions=all_pos,
        )
        return imgs

    def start(self) -> tuple[int, dict[str, dict[str, Any]], dict[str, np.ndarray]]:
        stamp_ns = self.zero_ns
        agents = self._build_agents(stamp_ns)
        return stamp_ns, agents, self._render_images(agents)

    def step_tick(
        self,
        targets: dict[str, dict[str, Any]],
        agents: dict[str, dict[str, Any]],
    ) -> tuple[int, dict[str, dict[str, Any]], dict[str, np.ndarray]]:
        dt = self.cfg.dt_s
        for n in self.cfg.drone_ids:
            st = self.state[n]
            cmd = targets[n]
            pos = np.array(st["pos"], dtype=float)
            ref_pos = np.array(cmd["pos_ned_m"], dtype=float)
            ff = np.array(cmd["ff_vel_mps"], dtype=float)
            vel = ff + 4.5 * (ref_pos - pos)
            spd = float(np.linalg.norm(vel))
            max_spd = float(cmd.get("max_speed_mps", 8.5))
            if spd > max_spd and spd > 1e-9:
                vel *= max_spd / spd
            nxt = pos + vel * dt
            # Simple ground contact check
            if nxt[2] >= self.cfg.ground_z_ned_m - 0.15:
                nxt[2] = self.cfg.ground_z_ned_m - 0.15
                st["collision"] = True
            else:
                st["collision"] = False
            st["pos"] = nxt.tolist()
            st["vel"] = vel.tolist()
            dyaw = wrap_deg(float(cmd["yaw_deg"]) - st["yaw"])
            max_dyaw = 120.0 * dt
            st["yaw"] = wrap_deg(st["yaw"] + max(-max_dyaw, min(max_dyaw, dyaw)))

        self.tick += 1
        stamp_ns = self.zero_ns + int(round(self.tick * dt * 1e9))
        new_agents = self._build_agents(stamp_ns)
        return stamp_ns, new_agents, self._render_images(new_agents)


class AirSimBackend(BaseSimBackend):
    """Live AirSim UE 5.8.3 backend (Coast, Canyon, Forest, CitySample)."""

    def __init__(
        self,
        cfg: TaskConfig,
        work_dir: Path,
        *,
        graphics_adapter: int = 0,
        port: int = 0,
        startup_timeout: int = 1800,
        settle_seconds: float | None = None,
    ) -> None:
        super().__init__(cfg, work_dir)
        self.graphics_adapter = int(graphics_adapter)
        self.port = int(port) if port > 0 else pick_free_port()
        self.startup_timeout = int(startup_timeout)
        self.settle_seconds = settle_seconds
        self.game: subprocess.Popen[bytes] | None = None
        self.client: Any = None
        self.capture: Any = None
        self.spawn_origins: dict[str, list[float]] = {}
        self._air: Any = None
        self._xyz: Any = None
        self._quat: Any = None
        self.streaming_origin: list[float] | None = None
        self.motor_power_command: Any = None

    def _spawn_task_props(self) -> None:
        slug = self.cfg.task_slug
        if slug == "cofly_l2_9_scout_bypass":
            if (self.cfg.task_id == "L2-9"
                    and self.cfg.raw_spec.get("task_version") in {
                        "cofly-s-l2-9-s1-surveyed-city-v2", "cofly-s-l2-9-s1-surveyed-city-v4",
                    }
                    and self.cfg.raw_spec.get("maneuver") == "scout"):
                return
            ctrl = _load_module("_zpe_l2_9_ctrl", self.cfg.suite_dir / "controller.py")
            ctrl.spawn_barrier_wall(self.client, self.cfg.internal_task, self.work_dir)
        elif slug == "cofly_l3_6_scout_constrained_pass":
            ctrl = _load_module("_zpe_l3_6_ctrl", self.cfg.suite_dir / "controller.py")
            ctrl.spawn_scene_constraints(self.client, self.cfg.internal_task, self.work_dir)
        elif slug == "cofly_l2_11_orbit_locate_verify":
            rb = _load_module("_zpe_l2_11_rb", self.cfg.suite_dir / "run_benchmark.py")
            self.scene_objects_override = rb.spawn_tower_red_marker(
                self.client, self.cfg.internal_task, self.work_dir
            )

    def start(self) -> tuple[int, dict[str, dict[str, Any]], dict[str, np.ndarray]]:
        svc = str(SERVICE_ROOT)
        if svc not in sys.path:
            sys.path.insert(0, svc)
        import cosysairsim as air
        from capture_streaming import wait_ready
        from image_capture import ImageCapture
        from landmark_framing import quaternion, xyz
        from runtime import SCENES, CameraRig, apply_collection_lighting, launch_args_for, settings_for

        self._air = air
        self._xyz = xyz
        self._quat = quaternion

        names = list(self.cfg.drone_ids)
        self.spawn_origins = {n: list(self.cfg.spawn_poses_ned_m[n]["pos_ned_m"]) for n in names}
        init_headings = {n: float(self.cfg.spawn_poses_ned_m[n]["yaw_deg"]) for n in names}

        req = {
            "scene_id": self.cfg.scene_id,
            "capture": {},
            "initial_state": {"mode": "airborne_formation", "heading_degrees": 0.0},
            "spawn_positions_ned_m": [
                {"vehicle_name": n, "x": self.spawn_origins[n][0], "y": self.spawn_origins[n][1], "z": self.spawn_origins[n][2]}
                for n in names
            ],
        }
        settings = settings_for(req, init_headings)
        token = uuid.uuid4().hex
        settings.update(SettingsVersion=1.2, ApiServerPort=self.port, BenchmarkInstance=token)
        for v in settings["Vehicles"].values():
            v.pop("Sensors", None)
        settings_path = self.work_dir / "airsim-settings.json"
        settings_path.write_text(json.dumps(settings, indent=2), encoding="utf-8")

        streaming_req = None
        if self.cfg.scene_id == "citysample":
            bay_origin = list((self.cfg.internal_task.get("bay") or {}).get("origin_world_ned_m") or self.spawn_origins[names[0]])
            streaming_req = self.work_dir / "streaming-request.json"
            streaming_req.write_text(
                json.dumps({
                    "schema": "capture-region-streaming-v1",
                    "nonce": token,
                    "result_path": str(self.work_dir / "streaming-response.json"),
                    "radius_m": 150.0,
                    "center_world_ned_m": bay_origin,
                }, indent=2),
                encoding="utf-8",
            )

        scene = SCENES[self.cfg.scene_id]
        launch_kwargs: dict[str, Any] = {
            "capture": req["capture"],
            "streaming_request": streaming_req,
        }
        if "user_requested_scene" in inspect.signature(launch_args_for).parameters:
            launch_kwargs["user_requested_scene"] = self.cfg.scene_id
        args = launch_args_for(
            scene,
            settings_path,
            self.work_dir / "ue.log",
            **launch_kwargs,
        )
        suffix = f"zpe_{self.cfg.task_id}_{uuid.uuid4().hex[:6]}"
        args.extend(["-Multiprocess", "-unattended", f"-saveddirsuffix={suffix}", f"-graphicsadapter={self.graphics_adapter}"])

        log_fh = (self.work_dir / "launcher.log").open("wb")
        try:
            self.game = subprocess.Popen(args, stdout=log_fh, stderr=subprocess.STDOUT, env=_ue_env_with_vulkan())
        finally:
            log_fh.close()

        deadline = time.monotonic() + self.startup_timeout
        while time.monotonic() < deadline:
            if self.game.poll() is not None:
                raise RuntimeError(f"AirSim UE exited early ({self.game.returncode}); see {self.work_dir / 'ue.log'}")
            try:
                with socket.create_connection(("127.0.0.1", self.port), timeout=0.5):
                    break
            except OSError:
                time.sleep(0.5)
        else:
            raise TimeoutError(f"AirSim UE port {self.port} timed out after {self.startup_timeout}s")

        time.sleep(0.8)
        self.client = air.MultirotorClient(ip="127.0.0.1", port=self.port, timeout_value=300)
        if json.loads(self.client.getSettingsString()).get("BenchmarkInstance") != token:
            raise RuntimeError("Connected to unexpected AirSim UE instance")
        if set(self.client.listVehicles()) != set(names):
            raise RuntimeError(f"Expected vehicles {names}, got {self.client.listVehicles()}")
        self.ue_client = self.client

        self.client.simPause(True)
        if streaming_req is not None:
            streaming = wait_ready(streaming_req, self.game, timeout=180.0)
            if uses_simulator_power_loss(self.cfg):
                self.streaming_origin = streaming["coordinate_frame"]["origin_ue_cm"]
        default_settle = 15.0 if self.cfg.scene_id in ("canyon", "citysample") else 3.0
        time.sleep(self.settle_seconds if self.settle_seconds is not None else default_settle)

        self.client.simPause(True)
        self.client.reset()
        self.client.simPause(True)
        apply_collection_lighting(self.client, {"scene_id": self.cfg.scene_id, "capture": {}})
        for cmd in ("r.MotionBlurQuality 0", "r.DepthOfFieldQuality 0", "r.LensFlareQuality 0"):
            self.client.simRunConsoleCommand(cmd)

        for n in names:
            self.client.enableApiControl(True, vehicle_name=n)
            if not self.client.armDisarm(True, vehicle_name=n):
                raise RuntimeError(f"Failed to arm {n}")

        self._spawn_task_props()

        cam_cfg = self.cfg.camera_mount
        pitch_rad = math.radians(float(cam_cfg.get("pitch_deg", -6.0)))
        hfov = float(cam_cfg.get("hfov_deg", 86.0))
        for n in names:
            self.client.simSetCameraPose(
                "0",
                air.Pose(air.Vector3r(), air.Quaternionr(0.0, math.sin(pitch_rad / 2.0), 0.0, math.cos(pitch_rad / 2.0))),
                vehicle_name=n,
            )
            self.client.simSetCameraFov("0", hfov, vehicle_name=n)

        rig = CameraRig(self.client, self.spawn_origins)
        ov = self.cfg.overview_camera
        eye = ov.get("position_world_ned_m", [-25.0, 0.0, -35.0])
        if "look_at_world_ned_m" in ov:
            look = ov["look_at_world_ned_m"]
            dx, dy, dz = (b - a for a, b in zip(eye, look))
            rot = air.euler_to_quaternion(0.0, -math.atan2(dz, math.hypot(dx, dy)), math.atan2(dy, dx))
        else:
            p_deg, y_deg, r_deg = ov.get("rotation_pyr_deg", [-25.0, 0.0, 0.0])
            rot = air.euler_to_quaternion(math.radians(r_deg), math.radians(p_deg), math.radians(y_deg))
        self.client.simSetCameraPose(
            "overview",
            air.Pose(air.Vector3r(*(np.array(eye) - np.array(rig.offset))), rot),
            vehicle_name="Drone1",
        )
        self.client.simSetCameraFov("overview", float(ov.get("hfov_deg", 80.0)), vehicle_name="Drone1")
        rb = self.client.simGetCameraInfo("overview", vehicle_name="Drone1")
        self.overview_camera_meta = {
            "position_world_ned_m": [h + p for h, p in zip(self.spawn_origins["Drone1"], xyz(rb.pose.position))],
            "quaternion_xyzw": quaternion(rb.pose.orientation),
            "hfov_deg": float(rb.fov),
            "size_px": list(ov.get("size_px", [1280, 720])),
        }
        self.capture = ImageCapture(self.client, tuple(names), mode="batch")
        return self._read_synced()

    def inject_power_loss(self, name: str, position: list[float], _timestamp_ns: int) -> None:
        city_scene = _load_module("_review_native_ground", BENCHMARKS_ROOT / "cofly_l2_6_hold_and_orbit/city_scene.py")
        probe_dir = self.work_dir.resolve() / "fault-ground"
        probe_dir.mkdir()
        end = [position[0], position[1], position[2] + 40.0]
        hit, = city_scene.probe_site(
            self.client, probe_dir, self.streaming_origin, {}, {"failure_ground": [[position, end]]},
        )["failure_ground"]
        if hit is None or 40.0 * hit["fraction"] < 2.0:
            raise RuntimeError(f"No usable landing surface below {name} at power loss")
        self.failure_ground_actor = list(dict.fromkeys((hit["actor"], hit["object"])))
        self.measured_ground_z_ned_m = position[2] + 40.0 * hit["fraction"]
        self.motor_power_command = self.client.moveByMotorPWMsAsync(0.0, 0.0, 0.0, 0.0, 3600.0, vehicle_name=name)
        self.capture.channels = [row for row in self.capture.channels if row[1] != name]
        self.failed_camera = name

    def _read_synced(self) -> tuple[int, dict[str, dict[str, Any]], dict[str, np.ndarray]]:
        agents: dict[str, dict[str, Any]] = {}
        stamps: list[int] = []
        for n in self.cfg.drone_ids:
            k = self.client.simGetGroundTruthKinematics(vehicle_name=n)
            st = self.client.getMultirotorState(vehicle_name=n)
            home = self.spawn_origins[n]
            col = self.client.simGetCollisionInfo(vehicle_name=n)
            q_xyzw = self._quat(k.orientation)
            qx, qy, qz, qw = q_xyzw
            yaw_deg = math.degrees(math.atan2(2.0 * (qw * qz + qx * qy), 1.0 - 2.0 * (qy * qy + qz * qz)))
            agents[n] = {
                "position_world_ned_m": [h + p for h, p in zip(home, self._xyz(k.position))],
                "velocity_world_ned_mps": self._xyz(k.linear_velocity),
                "quaternion_xyzw": q_xyzw,
                "yaw_deg": yaw_deg,
                "landed_state": int(st.landed_state),
                "collision": bool(col.has_collided),
                "collision_object": str(col.object_name or ""),
            }
            if n == self.failed_camera:
                agents[n]["camera_lost"] = True
            stamps.append(int(st.timestamp))
        if len(set(stamps)) != 1 or not self.client.simIsPause():
            raise RuntimeError(f"Unsynchronized AirSim drone state: {stamps}")
        stamp_ns = stamps[0]

        _, channels, responses, _, _ = next(self.capture.groups())
        hfov = float(self.cfg.camera_mount.get("hfov_deg", 86.0))
        images_bgr: dict[str, np.ndarray] = {}
        for (name, _), resp in zip(channels, responses):
            if resp.time_stamp != stamp_ns:
                raise RuntimeError(f"{name} state/image stamp mismatch: {stamp_ns} vs {resp.time_stamp}")
            rgb = np.frombuffer(resp.image_data_uint8, np.uint8).reshape((resp.height, resp.width, 3))
            images_bgr[name] = rgb[:, :, ::-1].copy()
            if name in agents:
                home = self.spawn_origins[name]
                agents[name]["camera"] = {
                    "position_world_ned_m": [h + p for h, p in zip(home, self._xyz(resp.camera_position))],
                    "quaternion_xyzw": self._quat(resp.camera_orientation),
                    "hfov_deg": hfov,
                    "size_px": [resp.width, resp.height],
                    "simulation_timestamp_ns": int(resp.time_stamp),
                }
        return stamp_ns, agents, images_bgr

    def step_tick(
        self,
        targets: dict[str, dict[str, Any]],
        agents: dict[str, dict[str, Any]],
    ) -> tuple[int, dict[str, dict[str, Any]], dict[str, np.ndarray]]:
        air = self._air
        for n in self.cfg.drone_ids:
            if n == self.failed_camera:
                continue
            cmd = targets[n]
            pos = np.array(agents[n]["position_world_ned_m"], dtype=float)
            vel = np.array(agents[n]["velocity_world_ned_mps"], dtype=float)
            ref = np.array(cmd["pos_ned_m"], dtype=float)
            ff = np.array(cmd["ff_vel_mps"], dtype=float)
            v_cmd = ff + 3.20 * (ref - pos) - 0.45 * (vel - ff)
            spd = float(np.linalg.norm(v_cmd))
            max_spd = float(cmd.get("max_speed_mps", 8.5))
            if spd > max_spd and spd > 1e-9:
                v_cmd *= max_spd / spd
            self.client.moveByVelocityAsync(
                float(v_cmd[0]),
                float(v_cmd[1]),
                float(v_cmd[2]),
                0.4,
                drivetrain=air.DrivetrainType.MaxDegreeOfFreedom,
                yaw_mode=air.YawMode(is_rate=False, yaw_or_rate=float(cmd["yaw_deg"])),
                vehicle_name=n,
            )
        self.client.simContinueForTime(self.cfg.dt_s)
        return self._read_synced()

    def close(self) -> None:
        if self.client is not None:
            try:
                self.client.client.close()
            except Exception:
                pass
            self.client = None
        if self.game is not None and self.game.poll() is None:
            self.game.terminate()
            try:
                self.game.wait(timeout=30)
            except subprocess.TimeoutExpired:
                self.game.kill()
                self.game.wait()
        shutil.rmtree(self.work_dir, ignore_errors=True)


class UnrealZooBackend(BaseSimBackend):
    """Live UnrealZoo UE 5.7 backend (ContainerYard_Night, AncientRuins)."""

    STEP_TICKS = 6  # 60Hz FixedFrameRate -> 6 ticks = 0.1s (10Hz)

    def __init__(
        self,
        cfg: TaskConfig,
        work_dir: Path,
        *,
        graphics_adapter: int = 0,
        port: int = 0,
        startup_timeout: int = 180,
    ) -> None:
        super().__init__(cfg, work_dir)
        self.graphics_adapter = int(graphics_adapter)
        self.port = int(port) if port > 0 else pick_free_port()
        self.startup_timeout = int(startup_timeout)
        self.proc: subprocess.Popen[bytes] | None = None
        self.api: Any = None
        self.cam_ids: dict[str, int] = {}
        self.tick = 0
        self.zero_ns = 1_000_000_000_000
        self.prev_pos_ned: dict[str, list[float]] = {}
        self.motor_loss: Any = None

    def inject_power_loss(self, name: str, position: list[float], timestamp_ns: int) -> None:
        base = self.cfg.task_slug.split("/")[0]
        module = _load_module("_review_motor_loss", BENCHMARKS_ROOT / base / "motor_loss.py")
        self.motor_loss = module.MotorLoss(self.api.client, name, position, (timestamp_ns - self.zero_ns) / 1e9)
        self.failed_camera = name

    @staticmethod
    def _parse_floats(text: str, expected: int = 3) -> list[float]:
        parts = str(text).strip().split()
        if len(parts) < expected:
            raise RuntimeError(f"Unexpected UnrealCV numeric response: {text!r}")
        return [float(parts[i]) for i in range(expected)]

    @staticmethod
    def _parse_hit(text: str) -> bool:
        return bool(int(json.loads(str(text)).get("Hit", 0)))

    def _step_wait(self, ticks: int = STEP_TICKS, timeout_s: float = 15.0) -> None:
        client = self.api.client
        res_q = client.request(f"vset /action/game/step_ticks {int(ticks)}")
        if "error" in str(res_q).lower():
            raise RuntimeError(f"UnrealZoo step_ticks failed: {res_q}")
        deadline = time.monotonic() + timeout_s
        while time.monotonic() < deadline:
            if str(client.request("vget /action/game/is_paused")).strip().lower() == "true":
                return
            time.sleep(0.003)
        raise RuntimeError("Timed out waiting for UnrealZoo step_ticks auto-pause")

    def _spawn_task_props(self) -> None:
        client = self.api.client
        slug = self.cfg.task_slug
        if self.cfg.task_id.split("__")[0] == "L2-17":
            ctrl = _load_module("_zpe_l2_17_ctrl", self.cfg.suite_dir / "controller.py")
            ctrl.spawn_container_trucks(client, self.cfg.internal_task)
        elif slug == "cofly_l3_1_high_low_search":
            for sid, sp in (self.cfg.internal_task.get("suspects") or {}).items():
                yaw = 35.0 if sid == "S1" else 180.0
                self.api.new_obj_fromPath(sp["asset_path"], sp["actor_name"], sp["pos_ue_cm"], [0.0, yaw, 0.0])
        elif "mission" in self.cfg.internal_task or "stations_native" in self.cfg.internal_task:
            return
        elif slug == "cofly_l3_10_cross_memory_verify":
            ctrl = _load_module("_zpe_l3_10_ctrl", self.cfg.suite_dir / "controller.py")
            ctrl.spawn_l3_10_props(client, self.cfg.internal_task)
        elif slug == "cofly_l3_13_cross_round_change":
            ctrl = _load_module("_zpe_l3_13_ctrl", self.cfg.suite_dir / "controller.py")
            ctrl.spawn_l3_13_props(client, self.cfg.internal_task)

    def start(self) -> tuple[int, dict[str, dict[str, Any]], dict[str, np.ndarray]]:
        if not DEFAULT_UZ_RUNTIME.is_dir():
            raise FileNotFoundError(f"UnrealZoo runtime not found: {DEFAULT_UZ_RUNTIME}")
        if self.work_dir.exists():
            shutil.rmtree(self.work_dir)
        app = "UnrealZoo_UE5_7"
        bin_rel = Path(app, "Binaries/Linux")
        (self.work_dir / bin_rel).mkdir(parents=True, exist_ok=True)
        for rel in (
            Path("Engine"),
            Path(app, "Content"),
            Path(app, "Plugins"),
            bin_rel / "libmujoco.so.3.9.0",
            bin_rel / "mujoco_plugin",
        ):
            src = DEFAULT_UZ_RUNTIME / rel
            if src.exists():
                (self.work_dir / rel).symlink_to(src)
        executable = self.work_dir / bin_rel / app
        shutil.copyfile(DEFAULT_UZ_RUNTIME / bin_rel / app, executable)
        executable.chmod(0o700)
        hfov = int(round(float(self.cfg.camera_mount.get("hfov_deg", 86.0))))
        (executable.parent / "unrealcv.ini").write_text(
            f"[UnrealCV.Core]\nPort={self.port}\nWidth=1280\nHeight=720\nFOV={hfov}\n"
            "DisableSKMAnnotation=true\nEnableInput=true\nEnableRightEye=false\n",
            encoding="utf-8",
        )
        log_path = self.work_dir / "ue.log"
        cmd = [
            str(executable),
            app,
            self.cfg.map_asset,
            "-RenderOffScreen",
            f"-graphicsadapter={self.graphics_adapter}",
            "-ResX=1280",
            "-ResY=720",
            "-nosplash",
            "-nosound",
            "-ExecCmds=r.DynamicGlobalIlluminationMethod 0,r.ReflectionMethod 0,r.Shadow.Virtual.Enable 0",
            "-ini:Engine:[/Script/Engine.Engine]:bUseFixedFrameRate=True,[/Script/Engine.Engine]:FixedFrameRate=60.0",
            f"-abslog={log_path}",
        ]
        self.proc = subprocess.Popen(
            cmd,
            cwd=str(self.work_dir),
            env=_ue_env_with_vulkan(),
            stdout=subprocess.DEVNULL,
            stderr=subprocess.STDOUT,
        )
        for pkg in (DEFAULT_UZ_ROOT / "runtime-packages", DEFAULT_UZ_ROOT / "unrealzoo-gym"):
            if pkg.is_dir() and str(pkg) not in sys.path:
                sys.path.insert(0, str(pkg))
        from gym_unrealcv.envs.agent.character import Character_API

        port_tok = f"Start listening on {self.port}"
        deadline = time.monotonic() + self.startup_timeout
        while time.monotonic() < deadline:
            if self.proc.poll() is not None:
                tail = log_path.read_text(errors="ignore")[-1500:] if log_path.is_file() else ""
                raise RuntimeError(f"UnrealZoo exited early ({self.proc.returncode}):\n{tail}")
            if log_path.is_file():
                txt = log_path.read_text(errors="ignore")
                if port_tok in txt and "Sampling complete" in txt:
                    break
            time.sleep(0.3)
        else:
            raise TimeoutError(f"UnrealZoo {self.cfg.map_asset} timed out after {self.startup_timeout}s")

        time.sleep(0.8)
        self.api = Character_API(port=self.port, ip="127.0.0.1", resolution=(1280, 720), comm_mode="tcp")
        self.api.check_connection()
        client = self.api.client
        self.ue_client = client

        client.request("vset /action/game/pause")
        for cvar in ("r.BloomQuality 0", "r.MotionBlurQuality 0", "r.DepthOfFieldQuality 0", "r.LensFlareQuality 0"):
            client.request(f"vrun {cvar}")

        self._spawn_task_props()
        self._reset_drone_cameras()
        return self._read_synced()

    def _reset_drone_cameras(self) -> None:
        client = self.api.client
        ov = self.cfg.overview_camera
        if "ue_cm" in ov:
            ex, ey, ez = ov["ue_cm"]
        else:
            pos = ov.get("position_world_ned_m", [-25.0, 0.0, -35.0])
            ex, ey, ez = pos[0] * 100.0, pos[1] * 100.0, -pos[2] * 100.0
        p_deg, y_deg, r_deg = ov.get("rotation_pyr_deg", [-25.0, 0.0, 0.0])
        client.request(f"vset /camera/0/location {ex} {ey} {ez}")
        client.request(f"vset /camera/0/rotation {p_deg} {y_deg} {r_deg}")
        client.request(f"vset /camera/0/fov {float(ov.get('hfov_deg', 80.0))}")

        cam_cfg = self.cfg.camera_mount
        pitch = float(cam_cfg.get("pitch_deg", -20.0))
        names = list(self.cfg.drone_ids)
        arrival_versions = {
            "L1-1__s2_cargo_port": (
                "cofly-s-l1-1-arrive-cargo_port-single-landmark-v2",
                "cofly-s-l1-1-arrive-cargo_port-four-v-v4",
            ),
            "L1-1__s3_pyramid": (
                "cofly-s-l1-1-arrive-pyramid-single-landmark-v2",
                "cofly-s-l1-1-arrive-pyramid-single-landmark-v3",
            ),
        }
        revised_arrival = self.cfg.raw_spec.get("task_version") in arrival_versions.get(self.cfg.task_id, ())
        revised_yaw = revised_arrival or uses_simulator_power_loss(self.cfg) or 'stations_native' in self.cfg.internal_task
        blueprint_yaw = self.cfg.task_slug == "cofly_l3_1_high_low_search" or revised_yaw
        spawn_ue: dict[str, list[float]] = {}
        for idx, n in enumerate(names):
            sp = self.cfg.spawn_poses_ned_m[n]
            p_ned = sp["pos_ned_m"]
            ue_cm = [p_ned[0] * 100.0, p_ned[1] * 100.0, -p_ned[2] * 100.0]
            spawn_ue[n] = ue_cm
            yaw = float(sp["yaw_deg"])
            tmp_ue = [ue_cm[0], ue_cm[1], ue_cm[2] + 1500.0 + 400.0 * idx]
            self.api.new_obj_fromPath(DRONE_ASSET_PATH, n, tmp_ue, [0.0, yaw, 0.0])
            client.request(f"vset /object/{n}/scale 0.1 0.1 0.1")
            client.request(f"vset /object/{n}/location {ue_cm[0]} {ue_cm[1]} {ue_cm[2]}")
            client.request(f"vbp {n} set_random 0")
            client.request(f"vbp {n} set_interval 1000")
            client.request(f"vbp {n} set_phy 1")
            if blueprint_yaw:
                client.request(f"vbp {n} set_rotation {wrap_deg(yaw - 180.0) if revised_yaw else yaw - 180.0:.2f}")
            else:
                client.request(f"vset /object/{n}/rotation 0.0 {yaw:.2f} 0.0")
            client.request(f"vbp {n} nav_update_collision")
            client.request(f"vbp {n} set_move 0 0 0 0")
            client.request(f"vbp {n} set_app {idx % 3}")

        for _ in range(4):
            self._step_wait(self.STEP_TICKS)

        for n in names:
            ue_cm = spawn_ue[n]
            yaw = float(self.cfg.spawn_poses_ned_m[n]["yaw_deg"])
            client.request(f"vset /object/{n}/location {ue_cm[0]} {ue_cm[1]} {ue_cm[2]}")
            if blueprint_yaw:
                client.request(f"vbp {n} set_rotation {wrap_deg(yaw - 180.0) if revised_yaw else yaw - 180.0:.2f}")
            else:
                client.request(f"vset /object/{n}/rotation 0.0 {yaw:.2f} 0.0")
            client.request(f"vbp {n} set_cam 0 40 0 0 {pitch:.1f} 90.0")

        cam_tokens = str(client.request("vget /cameras")).strip().split()
        self.cam_ids = {"overview": 0}
        for n in names:
            matched = [idx for idx, tok in enumerate(cam_tokens) if f"CID-{n}-" in tok]
            if not matched:
                raise RuntimeError(f"Camera not found for {n} in {cam_tokens}")
            self.cam_ids[n] = matched[0]
            client.request(f"vset /camera/{self.cam_ids[n]}/fov {float(cam_cfg.get('hfov_deg', 86.0))}")

        for _ in range(2):
            self._step_wait(2)
            for cid in self.cam_ids.values():
                client.request(f"vget /camera/{cid}/lit bmp", timeout=30)

        for n in names:
            ue_cm = spawn_ue[n]
            yaw = float(self.cfg.spawn_poses_ned_m[n]["yaw_deg"])
            client.request(f"vset /object/{n}/location {ue_cm[0]} {ue_cm[1]} {ue_cm[2]}")
            if blueprint_yaw:
                client.request(f"vbp {n} set_rotation {wrap_deg(yaw - 180.0) if revised_yaw else yaw - 180.0:.2f}")
            else:
                client.request(f"vset /object/{n}/rotation 0.0 {yaw:.2f} 0.0")
            client.request(f"vbp {n} set_move 0 0 0 0")
        self._calibrate_cameras(pitch)

    def _calibrate_cameras(self, pitch: float) -> None:
        client = self.api.client
        offsets = dict.fromkeys(self.cfg.drone_ids, 90.0)
        max_adjustments = 3
        for attempt in range(max_adjustments + 1):
            self._step_wait(2)
            corrections = {}
            for n in self.cfg.drone_ids:
                cid = self.cam_ids[n]
                client.request(f"vget /camera/{cid}/lit bmp", timeout=30)
                body = self._parse_floats(client.request(f"vget /object/{n}/rotation"))[1]
                camera = self._parse_floats(client.request(f"vget /camera/{cid}/rotation"))[1]
                error = wrap_deg(camera - body)
                self.camera_alignment[n] = {"error_deg": round(error, 4), "adjustments": attempt}
                if not abs(error) <= 2.0:
                    corrections[n] = error
            if not corrections:
                return
            if attempt == max_adjustments:
                raise RuntimeError(f"Camera alignment exceeds 2 degrees: {self.camera_alignment}")
            for n, error in corrections.items():
                offsets[n] = wrap_deg(offsets[n] - error)
                client.request(f"vbp {n} set_cam 0 40 0 0 {pitch:.1f} {offsets[n]:.3f}")

    def _read_synced(self) -> tuple[int, dict[str, dict[str, Any]], dict[str, np.ndarray]]:
        client = self.api.client
        cam_cfg = self.cfg.camera_mount
        stamp_ns = self.zero_ns + int(round(self.tick * self.cfg.dt_s * 1e9))
        agents: dict[str, dict[str, Any]] = {}
        for n in self.cfg.drone_ids:
            loc_ue = self._parse_floats(client.request(f"vget /object/{n}/location"), 3)
            rot_pyr = self._parse_floats(client.request(f"vget /object/{n}/rotation"), 3)
            hit = self._parse_hit(client.request(f"vbp {n} get_hit"))
            pos_ned = [loc_ue[0] / 100.0, loc_ue[1] / 100.0, -loc_ue[2] / 100.0]
            if n in self.prev_pos_ned and self.cfg.dt_s > 0:
                vel_ned = [(pos_ned[k] - self.prev_pos_ned[n][k]) / self.cfg.dt_s for k in range(3)]
            else:
                vel_ned = [0.0, 0.0, 0.0]
            self.prev_pos_ned[n] = pos_ned
            agents[n] = {
                "position_world_ned_m": pos_ned,
                "position_ue_cm": loc_ue,
                "velocity_world_ned_mps": vel_ned,
                "quaternion_xyzw": euler_zyx_to_quat(rot_pyr[2], rot_pyr[0], rot_pyr[1]),
                "yaw_deg": rot_pyr[1],
                "collision": hit,
            }
            if n == self.failed_camera:
                agents[n]["camera_lost"] = True
            else:
                cid = self.cam_ids[n]
                cam_loc_ue = self._parse_floats(client.request(f"vget /camera/{cid}/location"), 3)
                cam_rot_pyr = self._parse_floats(client.request(f"vget /camera/{cid}/rotation"), 3)
                agents[n]["camera"] = {
                    "position_world_ned_m": [cam_loc_ue[0] / 100.0, cam_loc_ue[1] / 100.0, -cam_loc_ue[2] / 100.0],
                    "quaternion_xyzw": euler_zyx_to_quat(cam_rot_pyr[2], cam_rot_pyr[0], cam_rot_pyr[1]),
                    "hfov_deg": float(cam_cfg.get("hfov_deg", 86.0)),
                    "size_px": list(cam_cfg.get("size_px", [1280, 720])),
                    "pitch_deg": cam_rot_pyr[0],
                    "simulation_timestamp_ns": stamp_ns,
                }

        images_bgr: dict[str, np.ndarray] = {}
        for key in ("overview", *self.cfg.drone_ids):
            if key == self.failed_camera:
                continue
            raw = client.request(f"vget /camera/{self.cam_ids[key]}/lit bmp", timeout=30)
            images_bgr[key] = self.api.decoder.decode_img(raw, "bmp", False)
        return stamp_ns, agents, images_bgr

    def step_tick(
        self,
        targets: dict[str, dict[str, Any]],
        agents: dict[str, dict[str, Any]],
    ) -> tuple[int, dict[str, dict[str, Any]], dict[str, np.ndarray]]:
        client = self.api.client
        for n in self.cfg.drone_ids:
            if n == self.failed_camera:
                continue
            cmd = targets[n]
            pos_ue = np.array(agents[n]["position_ue_cm"], dtype=float)
            vel_ned = agents[n]["velocity_world_ned_mps"]
            vel_ue = np.array([vel_ned[0] * 100.0, vel_ned[1] * 100.0, -vel_ned[2] * 100.0], dtype=float)
            ref_ned = cmd["pos_ned_m"]
            tgt_ue = np.array([ref_ned[0] * 100.0, ref_ned[1] * 100.0, -ref_ned[2] * 100.0], dtype=float)
            ff = cmd["ff_vel_mps"]
            ff_ue = np.array([ff[0] * 100.0, ff[1] * 100.0, -ff[2] * 100.0], dtype=float)
            v_cmd_ue = ff_ue + 2.2 * (tgt_ue - pos_ue) - 0.18 * vel_ue

            yaw_rad = math.radians(float(agents[n]["yaw_deg"]))
            fx, fy = math.cos(yaw_rad), math.sin(yaw_rad)
            rx, ry = -math.sin(yaw_rad), math.cos(yaw_rad)
            v_fwd = v_cmd_ue[0] * fx + v_cmd_ue[1] * fy
            v_lat = v_cmd_ue[0] * rx + v_cmd_ue[1] * ry
            v_z = v_cmd_ue[2]

            norm_fwd = float(np.clip(v_fwd / 950.0, -1.0, 1.0))
            norm_lat = float(np.clip(v_lat / 950.0, -1.0, 1.0))
            norm_z = float(np.clip(v_z / 350.0, -1.0, 1.0))
            yaw_err = wrap_deg(float(cmd["yaw_deg"]) - float(agents[n]["yaw_deg"]))
            ff_yaw = float(cmd.get("ff_yaw_dps", 0.0))
            norm_yaw = float(np.clip((1.8 * yaw_err + 0.8 * ff_yaw) / 36.0, -0.5, 0.5))
            client.request(f"vbp {n} set_move {norm_fwd:.4f} {norm_lat:.4f} {norm_z:.4f} {norm_yaw:.4f}")

        if self.motor_loss is not None:
            self.motor_loss.advance((self.tick + 1) * self.cfg.dt_s)
        self._step_wait(self.STEP_TICKS)
        self.tick += 1
        return self._read_synced()

    def close(self) -> None:
        if self.api is not None:
            try:
                self.api.client.disconnect()
            except Exception:
                pass
            self.api = None
        if self.proc is not None and self.proc.poll() is None:
            self.proc.terminate()
            try:
                self.proc.wait(timeout=15)
            except subprocess.TimeoutExpired:
                self.proc.kill()
                self.proc.wait()
        shutil.rmtree(self.work_dir, ignore_errors=True)
