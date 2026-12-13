#!/usr/bin/env python3
"""Collect a synchronized three-drone CitySample / AirSim flight sample.

The program is deliberately task-catalog driven: it reads the language instruction and
semantic plan from task_catalog, writes an immutable run directory, and records enough
metadata to replay or audit the flight.  M01, M02, M03, and M04 are implemented maneuvers.
"""
from __future__ import annotations

import argparse
import asyncio
import csv
import json
import math
import os
import shutil
import struct
import subprocess
import sys
import threading
import time
import traceback
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable
import cosysairsim as airsim

# try:
#     import cosysairsim as airsim
# except ImportError as exc:  # pragma: no cover - environment error
#     raise SystemExit(
#         "cosysairsim is required. Run with ./.venv-airsim/bin/python."
#     ) from exc

ROOT = Path(__file__).resolve().parents[3]
DATASET_ROOT = ROOT / "datasets" / "multidrone_language"
DEFAULT_SETTINGS = DATASET_ROOT / "config" / "citysample-three-drone-settings.json"
DEFAULT_SITE = DATASET_ROOT / "config" / "citysample-collection-site.json"
TRAJECTORY_COLUMNS = [
    "timestamp_ns", "drone_id", "x_ned_m", "y_ned_m", "z_ned_m",
    "vx_mps", "vy_mps", "vz_mps", "roll_rad", "pitch_rad", "yaw_rad",
    "wx_radps", "wy_radps", "wz_radps", "landed_state", "collision",
]
DRONES = ("Drone1", "Drone2", "Drone3")
FPV_MIN_NATIVE_WIDTH = 1920
FPV_MIN_NATIVE_HEIGHT = 1080
THIRD_PERSON_CAMERA_NAME = "overview"
THIRD_PERSON_CAMERA_VEHICLE = "Drone1"
THIRD_PERSON_MIN_NATIVE_WIDTH = 1920
THIRD_PERSON_MIN_NATIVE_HEIGHT = 1080
# The overview camera remains high enough to clear CitySample roofs, then narrows
# its native horizontal FOV just enough to make the whole active formation legible.
# These bounds are intentionally expressed in camera geometry rather than world-map
# coordinates, so the policy applies unchanged to every validated collection site.
THIRD_PERSON_FOV_DEGREES = 55.0
THIRD_PERSON_MIN_FOV_DEGREES = 45.0
THIRD_PERSON_MAX_FOV_DEGREES = 75.0
THIRD_PERSON_FRAMING_HALF_FRACTION = 0.38
THIRD_PERSON_FRAMING_PADDING_M = 2.0
# A lower bound on the expected pixel-center separation of the closest two
# drones.  Together with settings-created visual pawns this prevents a valid
# overview from degenerating into an indistinguishable single-dot recording.
THIRD_PERSON_MIN_PROJECTED_SEPARATION_PIXELS = 40.0
THIRD_PERSON_ASPECT_RATIO = THIRD_PERSON_MIN_NATIVE_WIDTH / THIRD_PERSON_MIN_NATIVE_HEIGHT
# The PNG frame sequences are authoritative; review MP4s are encoded close to visually lossless.
VIDEO_CODEC = "libx264"
VIDEO_PRESET = "slow"
VIDEO_CRF = 14
# Run at collection start so moving vehicles are not temporally smeared by Unreal post-processing.
RENDER_QUALITY_COMMANDS = ("r.MotionBlurQuality 0", "r.DefaultFeature.MotionBlur 0")
PNG_SIGNATURE = b"\x89PNG\r\n\x1a\n"


class CollectionError(RuntimeError):
    """A controlled, reportable collection failure."""


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="milliseconds").replace("+00:00", "Z")


def json_dump(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        json.dump(payload, handle, ensure_ascii=False, indent=2)
        handle.write("\n")


def safe_float(value: Any) -> float | None:
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def enum_value(value: Any) -> str:
    if hasattr(value, "value"):
        return str(value.value)
    return str(value)


def quaternion_to_euler(q: Any) -> tuple[float, float, float]:
    """Return roll, pitch, yaw in radians; works with AirSim Quaternionr."""
    x, y, z, w = (float(q.x_val), float(q.y_val), float(q.z_val), float(q.w_val))
    sinr_cosp = 2.0 * (w * x + y * z)
    cosr_cosp = 1.0 - 2.0 * (x * x + y * y)
    roll = math.atan2(sinr_cosp, cosr_cosp)
    sinp = 2.0 * (w * y - z * x)
    pitch = math.copysign(math.pi / 2.0, sinp) if abs(sinp) >= 1.0 else math.asin(sinp)
    siny_cosp = 2.0 * (w * z + x * y)
    cosy_cosp = 1.0 - 2.0 * (y * y + z * z)
    yaw = math.atan2(siny_cosp, cosy_cosp)
    return roll, pitch, yaw


def vector_xyz(vector: Any) -> tuple[float | None, float | None, float | None]:
    return (safe_float(getattr(vector, "x_val", None)), safe_float(getattr(vector, "y_val", None)), safe_float(getattr(vector, "z_val", None)))


def png_dimensions(image: bytes) -> tuple[int, int]:
    """Read a PNG's native pixel dimensions directly from its IHDR chunk."""
    if len(image) < 24 or not image.startswith(PNG_SIGNATURE) or image[12:16] != b"IHDR":
        raise CollectionError("Scene camera did not return a valid PNG image")
    width, height = struct.unpack(">II", image[16:24])
    if width < 1 or height < 1:
        raise CollectionError(f"Scene camera returned invalid PNG dimensions: {width}x{height}")
    return width, height


@dataclass(frozen=True)
class Site:
    site_id: str
    validated: bool
    home_x: float
    home_y: float
    ground_z: float
    flight_height: float
    raw: dict[str, Any]

    @property
    def flight_z(self) -> float:
        # AirSim uses NED coordinates: higher in the world means a more negative Z.
        return self.ground_z - self.flight_height


class RunWriter:
    def __init__(self, run_dir: Path) -> None:
        self.run_dir = run_dir
        self.events: list[dict[str, Any]] = []
        self.state_lock = threading.Lock()
        self.frame_rows: dict[str, list[tuple[int, str]]] = {drone: [] for drone in DRONES}
        self.frame_resolution_counts: dict[str, dict[tuple[int, int], int]] = {drone: {} for drone in DRONES}
        self.third_person_frame_rows: list[dict[str, Any]] = []
        self.third_person_resolution_counts: dict[tuple[int, int], int] = {}
        self.third_person_runtime: dict[str, Any] = {}
        self.trajectory_rows: list[dict[str, Any]] = []
        self.capture_errors: list[str] = []
        # Ground contact while the line is being placed is expected; collision
        # events become quality-relevant immediately before the takeoff phase.
        self.record_collision_events = False
        # Set from the archived AirSim settings before a maneuver begins.
        self.simulation_clock_speed = 1.0

    def event(self, name: str, status: str, **details: Any) -> None:
        event = {"timestamp_utc": utc_now(), "timestamp_ns": time.time_ns(), "name": name, "status": status}
        if details:
            event["details"] = details
        with self.state_lock:
            self.events.append(event)

    def frame_capture_summary(self) -> dict[str, Any]:
        with self.state_lock:
            per_drone = {
                drone: {
                    "frame_count": len(self.frame_rows[drone]),
                    "native_resolution_counts": [
                        {"width": width, "height": height, "frames": count}
                        for (width, height), count in sorted(self.frame_resolution_counts[drone].items())
                    ],
                }
                for drone in DRONES
            }
        for drone, entry in per_drone.items():
            resolutions = entry["native_resolution_counts"]
            entry["meets_minimum_native_resolution"] = bool(resolutions) and all(
                item["width"] >= FPV_MIN_NATIVE_WIDTH and item["height"] >= FPV_MIN_NATIVE_HEIGHT
                for item in resolutions
            )
        return {
            "schema_version": "1.0",
            "image_type": "Scene",
            "camera_name": "0",
            "minimum_required_native_resolution": {
                "width": FPV_MIN_NATIVE_WIDTH,
                "height": FPV_MIN_NATIVE_HEIGHT,
            },
            "per_drone": per_drone,
        }

    def third_person_capture_summary(self) -> dict[str, Any]:
        with self.state_lock:
            resolutions = [
                {"width": width, "height": height, "frames": count}
                for (width, height), count in sorted(self.third_person_resolution_counts.items())
            ]
            frame_count = len(self.third_person_frame_rows)
        return {
            "schema_version": "1.0",
            "image_type": "Scene",
            "camera_name": THIRD_PERSON_CAMERA_NAME,
            "camera_vehicle": THIRD_PERSON_CAMERA_VEHICLE,
            "tracking_mode": "formation_centroid_topdown_follow",
            "runtime_camera": dict(self.third_person_runtime),
            "framing_verification": {
                "frames_within_target_fraction": sum(
                    1 for row in self.third_person_frame_rows
                    if float(row.get("projected_half_extent_fraction", math.inf)) <= THIRD_PERSON_FRAMING_HALF_FRACTION
                ),
                "target_half_frame_fraction": THIRD_PERSON_FRAMING_HALF_FRACTION,
                "observed_fov_degrees": sorted({round(float(row["fov_degrees"]), 3) for row in self.third_person_frame_rows if row.get("fov_degrees") is not None}),
                "frames_meeting_min_projected_vehicle_separation": sum(
                    1 for row in self.third_person_frame_rows
                    if float(row.get("minimum_projected_pairwise_separation_px", 0.0)) >= THIRD_PERSON_MIN_PROJECTED_SEPARATION_PIXELS
                ),
                "minimum_projected_vehicle_separation_px": THIRD_PERSON_MIN_PROJECTED_SEPARATION_PIXELS,
            },
            "minimum_required_native_resolution": {
                "width": THIRD_PERSON_MIN_NATIVE_WIDTH,
                "height": THIRD_PERSON_MIN_NATIVE_HEIGHT,
            },
            "frame_count": frame_count,
            "native_resolution_counts": resolutions,
            "meets_minimum_native_resolution": bool(resolutions) and all(
                item["width"] >= THIRD_PERSON_MIN_NATIVE_WIDTH and item["height"] >= THIRD_PERSON_MIN_NATIVE_HEIGHT
                for item in resolutions
            ),
        }

    def write_outputs(self) -> None:
        json_dump(self.run_dir / "events.json", self.events)
        json_dump(self.run_dir / "video" / "fpv_capture_summary.json", self.frame_capture_summary())
        json_dump(self.run_dir / "video" / "third_person_capture_summary.json", self.third_person_capture_summary())
        trajectory_dir = self.run_dir / "trajectory"
        trajectory_dir.mkdir(parents=True, exist_ok=True)
        with (trajectory_dir / "all_drones_20hz.csv").open("w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=TRAJECTORY_COLUMNS)
            writer.writeheader()
            writer.writerows(self.trajectory_rows)
        for drone in DRONES:
            with (trajectory_dir / f"{drone}.csv").open("w", newline="", encoding="utf-8") as handle:
                writer = csv.DictWriter(handle, fieldnames=TRAJECTORY_COLUMNS)
                writer.writeheader()
                writer.writerows(row for row in self.trajectory_rows if row["drone_id"] == drone)
            video_dir = self.run_dir / "video" / drone
            with (video_dir / "frame_timestamps.csv").open("w", newline="", encoding="utf-8") as handle:
                writer = csv.writer(handle)
                writer.writerow(["timestamp_ns", "frame_file"])
                writer.writerows(self.frame_rows[drone])
        with (self.run_dir / "video" / "third_person" / "frame_timestamps.csv").open("w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=[
                "timestamp_ns", "frame_file",
                "camera_x_ned_m", "camera_y_ned_m", "camera_z_ned_m",
                "camera_command_x_ned_m", "camera_command_y_ned_m", "camera_command_z_ned_m",
                "target_x_ned_m", "target_y_ned_m", "target_z_ned_m",
                "formation_radius_xy_m", "formation_vertical_halfspan_m",
                "heading_x", "heading_y",
                "rear_standoff_m", "side_standoff_m", "height_standoff_m",
                "fov_degrees", "projected_half_extent_fraction", "framing_padding_m",
                "minimum_pairwise_spacing_m", "minimum_projected_pairwise_separation_px",
            ])
            writer.writeheader()
            writer.writerows(self.third_person_frame_rows)


class Sampler(threading.Thread):
    """Single scheduling loop for trajectory, FPV and third-person capture."""

    def __init__(self, ip: str, port: int, timeout: float, writer: RunWriter, state_hz: float, image_hz: float, third_person_hz: float, drone: str, stream: str) -> None:
        if stream not in {"state", "frame", "third_person"}:
            raise ValueError(f"unsupported sampler stream: {stream}")
        super().__init__(name=f"airsim-{stream}-sampler-{drone}", daemon=True)
        # msgpackrpc is asyncio-loop bound.  The sampler deliberately owns a
        # separate client and loop instead of sharing the motion-control client
        # from the main thread.
        self.ip = ip
        self.port = port
        self.timeout = timeout
        self.client: Any | None = None
        self.writer = writer
        self.drone = drone
        self.stream = stream
        self.state_period = 1.0 / state_hz
        self.image_period = 1.0 / image_hz
        self.third_person_period = 1.0 / third_person_hz
        self.stop_event = threading.Event()
        self.finished = threading.Event()
        self.sample_count = 0
        self.frame_count: dict[str, int] = {drone: 0 for drone in DRONES}
        self.third_person_frame_count = 0
        # The overview camera belongs to one sampler thread.  Keep its own
        # motion history so framing follows the semantic flight direction
        # rather than assuming every task moves along global +X.
        self.last_tracking_target: tuple[float, float, float] | None = None
        self.last_tracking_time_s: float | None = None
        self.last_tracking_heading_xy: tuple[float, float] = (1.0, 0.0)
        self.external_camera_coordinate_offset: tuple[float, float, float] | None = None
        self.collision_timestamps: dict[str, int] = {drone: 0 for drone in DRONES}

    def stop(self) -> None:
        self.stop_event.set()
        self.join(timeout=10)

    def _record_state(self, drone: str) -> None:
        timestamp_ns = time.time_ns()
        state = self.client.getMultirotorState(vehicle_name=drone)
        kin = state.kinematics_estimated
        x, y, z = vector_xyz(kin.position)
        vx, vy, vz = vector_xyz(kin.linear_velocity)
        wx, wy, wz = vector_xyz(kin.angular_velocity)
        roll, pitch, yaw = quaternion_to_euler(kin.orientation)
        collision = self.client.simGetCollisionInfo(vehicle_name=drone)
        collision_timestamp = int(getattr(collision, "time_stamp", 0) or 0)
        collision_event = bool(
            getattr(collision, "has_collided", False)
            and collision_timestamp > self.collision_timestamps[drone]
        )
        self.collision_timestamps[drone] = max(self.collision_timestamps[drone], collision_timestamp)
        row = {
            "timestamp_ns": timestamp_ns,
            "drone_id": drone,
            "x_ned_m": x, "y_ned_m": y, "z_ned_m": z,
            "vx_mps": vx, "vy_mps": vy, "vz_mps": vz,
            "roll_rad": roll, "pitch_rad": pitch, "yaw_rad": yaw,
            "wx_radps": wx, "wy_radps": wy, "wz_radps": wz,
            "landed_state": enum_value(getattr(state, "landed_state", "unknown")),
            # AirSim retains has_collided after an older contact; trajectory rows
            # therefore encode a new collision event rather than that latched state.
            "collision": collision_event and self.writer.record_collision_events,
        }
        with self.writer.state_lock:
            self.writer.trajectory_rows.append(row)

    def _calibrate_third_person_camera(self) -> None:
        """Bridge AirSim's external-camera command frame to the task local-NED frame.

        In CitySample, an ``ExternalLocal`` camera reports task-local NED while
        ``simSetCameraPose`` accepts the camera actor's own NED frame.  Their
        origins differ by a stable translation.  We measure it at run start,
        rather than hard-coding a map-specific number, so every restart and
        collection site receives the correct world placement.
        """
        identity = airsim.Pose(airsim.Vector3r(0.0, 0.0, 0.0), airsim.Quaternionr(0.0, 0.0, 0.0, 1.0))
        self.client.simSetCameraPose(THIRD_PERSON_CAMERA_NAME, identity, vehicle_name=THIRD_PERSON_CAMERA_VEHICLE)
        info = self.client.simGetCameraInfo(THIRD_PERSON_CAMERA_NAME, vehicle_name=THIRD_PERSON_CAMERA_VEHICLE)
        offset = vector_xyz(info.pose.position)
        if any(value is None or not math.isfinite(float(value)) for value in offset):
            raise CollectionError("Could not calibrate the external third-person camera coordinate frame")
        self.external_camera_coordinate_offset = (float(offset[0]), float(offset[1]), float(offset[2]))
        self.client.simSetCameraFov(THIRD_PERSON_CAMERA_NAME, THIRD_PERSON_FOV_DEGREES, vehicle_name=THIRD_PERSON_CAMERA_VEHICLE)
        verified = self.client.simGetCameraInfo(THIRD_PERSON_CAMERA_NAME, vehicle_name=THIRD_PERSON_CAMERA_VEHICLE)
        fov = safe_float(getattr(verified, "fov", None))
        if fov is None or abs(fov - THIRD_PERSON_FOV_DEGREES) > 1.0:
            raise CollectionError(
                f"third-person camera FOV verification failed: expected {THIRD_PERSON_FOV_DEGREES}, got {fov}"
            )
        with self.writer.state_lock:
            self.writer.third_person_runtime = {
                "coordinate_frame_calibrated": True,
                "command_to_task_ned_translation_m": {
                    "x": self.external_camera_coordinate_offset[0],
                    "y": self.external_camera_coordinate_offset[1],
                    "z": self.external_camera_coordinate_offset[2],
                },
                "default_fov_degrees": fov,
                "fov_policy_degrees": {
                    "minimum": THIRD_PERSON_MIN_FOV_DEGREES,
                    "maximum": THIRD_PERSON_MAX_FOV_DEGREES,
                },
                "framing_policy": "adaptive_topdown_centroid_follow_with_adaptive_fov",
                "target_half_frame_fraction": THIRD_PERSON_FRAMING_HALF_FRACTION,
                "framing_padding_m": THIRD_PERSON_FRAMING_PADDING_M,
            }

    def _tracking_camera_pose(self) -> tuple[Any, tuple[float, float, float], tuple[float, float, float], dict[str, float]]:
        """Frame the whole formation with an adaptive bird's-eye external camera.

        CitySample's validated corridor is bounded by tall buildings; oblique
        follow shots can be blocked by facades.  The camera therefore follows
        directly above the formation centroid, with a small direction-aligned
        rear offset.  Its altitude expands with the formation footprint.  This
        preserves an unobstructed view of takeoff, transition, translation and
        landing for arbitrary local flight directions.
        """
        if self.external_camera_coordinate_offset is None:
            raise CollectionError("third-person camera has not been calibrated")
        positions: list[tuple[float, float, float]] = []
        for drone in DRONES:
            position = self.client.getMultirotorState(vehicle_name=drone).kinematics_estimated.position
            xyz = vector_xyz(position)
            if any(value is None for value in xyz):
                raise CollectionError(f"Could not read {drone} position for third-person camera")
            positions.append((float(xyz[0]), float(xyz[1]), float(xyz[2])))

        target = tuple(sum(point[axis] for point in positions) / len(positions) for axis in range(3))
        now = time.monotonic()
        if self.last_tracking_target is not None and self.last_tracking_time_s is not None:
            elapsed_s = max(now - self.last_tracking_time_s, 1e-6)
            motion_x = (target[0] - self.last_tracking_target[0]) / elapsed_s
            motion_y = (target[1] - self.last_tracking_target[1]) / elapsed_s
            motion_norm = math.hypot(motion_x, motion_y)
            # Ignore low-speed centroid jitter while drones only rearrange.
            if motion_norm >= 0.10:
                self.last_tracking_heading_xy = (motion_x / motion_norm, motion_y / motion_norm)
        self.last_tracking_target = target
        self.last_tracking_time_s = now

        radius_xy = max(math.hypot(point[0] - target[0], point[1] - target[1]) for point in positions)
        vertical_span_m = max(abs(point[2] - target[2]) for point in positions)
        forward_x, forward_y = self.last_tracking_heading_xy
        rear_standoff_m = 4.0 + 0.25 * radius_xy
        # Maintain enough elevation to clear CitySample roofs.  Rather than
        # retaining one very wide FOV (which makes aircraft too small), choose
        # the narrowest FOV that leaves a 2 m safety margin around the moving
        # formation.  The centroid tracker means this works for any start site
        # or forward direction without a fixed world-space camera location.
        height_standoff_m = max(45.0, 36.0 + 3.0 * max(radius_xy, vertical_span_m))
        required_half_extent_m = max(radius_xy, vertical_span_m) + THIRD_PERSON_FRAMING_PADDING_M
        vertical_fov_rad = 2.0 * math.atan(
            required_half_extent_m / max(height_standoff_m * THIRD_PERSON_FRAMING_HALF_FRACTION, 1e-6)
        )
        requested_fov_degrees = math.degrees(
            2.0 * math.atan(math.tan(vertical_fov_rad / 2.0) * THIRD_PERSON_ASPECT_RATIO)
        )
        requested_fov_degrees = min(
            THIRD_PERSON_MAX_FOV_DEGREES,
            max(THIRD_PERSON_MIN_FOV_DEGREES, requested_fov_degrees),
        )
        actual_vertical_fov_rad = 2.0 * math.atan(
            math.tan(math.radians(requested_fov_degrees) / 2.0) / THIRD_PERSON_ASPECT_RATIO
        )
        projected_half_extent_fraction = radius_xy / max(
            height_standoff_m * math.tan(actual_vertical_fov_rad / 2.0), 1e-6
        )
        camera = (
            target[0] - forward_x * rear_standoff_m,
            target[1] - forward_y * rear_standoff_m,
            target[2] - height_standoff_m,
        )
        pairwise_distances_m = [
            math.dist(positions[first], positions[second])
            for first in range(len(positions))
            for second in range(first + 1, len(positions))
        ]
        minimum_pairwise_spacing_m = min(pairwise_distances_m)
        max_camera_subject_distance_m = max(math.dist(camera, point) for point in positions)
        focal_length_px = THIRD_PERSON_MIN_NATIVE_WIDTH / (2.0 * math.tan(math.radians(requested_fov_degrees) / 2.0))
        # Conservative pinhole estimate: even the closest pair, viewed at the
        # farthest subject distance, remains visually separable in the native
        # 1280-pixel-wide overview image.
        minimum_projected_pairwise_separation_px = (
            focal_length_px * minimum_pairwise_spacing_m / max(max_camera_subject_distance_m, 1e-6)
        )
        dx, dy, dz = (target[axis] - camera[axis] for axis in range(3))
        horizontal = math.hypot(dx, dy)
        yaw = math.atan2(dy, dx)
        pitch = -math.atan2(dz, max(horizontal, 1e-6))
        orientation = airsim.utils.euler_to_quaternion(0.0, pitch, yaw)
        framing = {
            "formation_radius_xy_m": radius_xy,
            "formation_vertical_halfspan_m": vertical_span_m,
            "heading_x": forward_x,
            "heading_y": forward_y,
            "rear_standoff_m": rear_standoff_m,
            "side_standoff_m": 0.0,
            "height_standoff_m": height_standoff_m,
            "fov_degrees": requested_fov_degrees,
            "projected_half_extent_fraction": projected_half_extent_fraction,
            "framing_padding_m": THIRD_PERSON_FRAMING_PADDING_M,
            "minimum_pairwise_spacing_m": minimum_pairwise_spacing_m,
            "minimum_projected_pairwise_separation_px": minimum_projected_pairwise_separation_px,
        }
        return airsim.Pose(airsim.Vector3r(*camera), orientation), camera, target, framing

    def _record_third_person(self) -> None:
        timestamp_ns = time.time_ns()
        pose, camera, target, framing = self._tracking_camera_pose()
        offset = self.external_camera_coordinate_offset
        if offset is None:  # guarded by _tracking_camera_pose; retained for type safety
            raise CollectionError("third-person camera has not been calibrated")
        command_camera = tuple(camera[axis] - offset[axis] for axis in range(3))
        command_pose = airsim.Pose(airsim.Vector3r(*command_camera), pose.orientation)
        requested_fov = float(framing["fov_degrees"])
        self.client.simSetCameraFov(THIRD_PERSON_CAMERA_NAME, requested_fov, vehicle_name=THIRD_PERSON_CAMERA_VEHICLE)
        verified_fov = safe_float(getattr(
            self.client.simGetCameraInfo(THIRD_PERSON_CAMERA_NAME, vehicle_name=THIRD_PERSON_CAMERA_VEHICLE), "fov", None
        ))
        if verified_fov is None or abs(verified_fov - requested_fov) > 1.0:
            raise CollectionError(
                f"third-person adaptive FOV verification failed: expected {requested_fov:.2f}, got {verified_fov}"
            )
        framing["fov_degrees"] = verified_fov
        self.client.simSetCameraPose(THIRD_PERSON_CAMERA_NAME, command_pose, vehicle_name=THIRD_PERSON_CAMERA_VEHICLE)
        image = self.client.simGetImage(THIRD_PERSON_CAMERA_NAME, airsim.ImageType.Scene, vehicle_name=THIRD_PERSON_CAMERA_VEHICLE)
        if not image:
            raise CollectionError("third-person camera returned an empty Scene image")
        width, height = png_dimensions(image)
        frames_dir = self.writer.run_dir / "video" / "third_person" / "frames"
        filename = f"{self.third_person_frame_count:06d}_{timestamp_ns}.png"
        (frames_dir / filename).write_bytes(image)
        with self.writer.state_lock:
            self.writer.third_person_frame_rows.append({
                "timestamp_ns": timestamp_ns,
                "frame_file": filename,
                "camera_x_ned_m": camera[0], "camera_y_ned_m": camera[1], "camera_z_ned_m": camera[2],
                "camera_command_x_ned_m": command_camera[0], "camera_command_y_ned_m": command_camera[1], "camera_command_z_ned_m": command_camera[2],
                "target_x_ned_m": target[0], "target_y_ned_m": target[1], "target_z_ned_m": target[2],
                **framing,
            })
            resolution = (width, height)
            self.writer.third_person_resolution_counts[resolution] = self.writer.third_person_resolution_counts.get(resolution, 0) + 1
        self.third_person_frame_count += 1

    def _record_frame(self, drone: str) -> None:
        timestamp_ns = time.time_ns()
        image = self.client.simGetImage("0", airsim.ImageType.Scene, vehicle_name=drone)
        if not image:
            raise CollectionError(f"{drone} returned an empty Scene image from camera 0")
        width, height = png_dimensions(image)
        frames_dir = self.writer.run_dir / "video" / drone / "frames"
        filename = f"{self.frame_count[drone]:06d}_{timestamp_ns}.png"
        (frames_dir / filename).write_bytes(image)
        with self.writer.state_lock:
            self.writer.frame_rows[drone].append((timestamp_ns, filename))
            resolution = (width, height)
            self.writer.frame_resolution_counts[drone][resolution] = (
                self.writer.frame_resolution_counts[drone].get(resolution, 0) + 1
            )
        self.frame_count[drone] += 1

    def run(self) -> None:
        event_loop = asyncio.new_event_loop()
        asyncio.set_event_loop(event_loop)
        next_state, next_image, next_third_person = time.monotonic(), time.monotonic(), time.monotonic()
        try:
            self.client = airsim.MultirotorClient(ip=self.ip, port=self.port, timeout_value=self.timeout)
            self.client.confirmConnection()
            if self.stream == "third_person":
                self._calibrate_third_person_camera()
            if self.stream == "state":
                info = self.client.simGetCollisionInfo(vehicle_name=self.drone)
                self.collision_timestamps[self.drone] = int(getattr(info, "time_stamp", 0) or 0)
            while not self.stop_event.is_set():
                now = time.monotonic()
                if self.stream == "state" and now >= next_state:
                    try:
                        self._record_state(self.drone)
                    except Exception as exc:
                        message = f"state/{self.drone}: {type(exc).__name__}: {exc}"
                        with self.writer.state_lock:
                            self.writer.capture_errors.append(message)
                    self.sample_count += 1
                    next_state += self.state_period
                    if now - next_state > self.state_period:
                        next_state = now + self.state_period
                if self.stream == "frame" and now >= next_image:
                    try:
                        self._record_frame(self.drone)
                    except Exception as exc:
                        message = f"frame/{self.drone}: {type(exc).__name__}: {exc}"
                        with self.writer.state_lock:
                            self.writer.capture_errors.append(message)
                    next_image += self.image_period
                    if now - next_image > self.image_period:
                        next_image = now + self.image_period
                if self.stream == "third_person" and now >= next_third_person:
                    try:
                        self._record_third_person()
                    except Exception as exc:
                        message = f"third_person: {type(exc).__name__}: {exc}"
                        with self.writer.state_lock:
                            self.writer.capture_errors.append(message)
                    next_third_person += self.third_person_period
                    if now - next_third_person > self.third_person_period:
                        next_third_person = now + self.third_person_period
                time.sleep(0.002)
        except Exception as exc:
            with self.writer.state_lock:
                self.writer.capture_errors.append(f"sampler/{self.drone}: {type(exc).__name__}: {exc}")
        finally:
            try:
                event_loop.close()
            finally:
                asyncio.set_event_loop(None)
                self.finished.set()


def load_json(path: Path) -> dict[str, Any]:
    with path.open(encoding="utf-8") as handle:
        return json.load(handle)


def resolve_run_dir(task_id: str, explicit_run_id: str | None, slug: str, output_root: Path | None = None) -> Path:
    date_path = datetime.now().strftime("%Y-%m-%d")
    if explicit_run_id:
        sample_id = explicit_run_id
    else:
        sample_id = f"{task_id}_{slug}_{datetime.now().strftime('%H%M%S')}"
    if "/" in sample_id or sample_id in {"", ".", ".."}:
        raise CollectionError("run id must be a simple directory name")
    # Validation has a separate explicit root and cannot be confused with formal data.
    run_dir = output_root / sample_id if output_root else DATASET_ROOT / "runs" / date_path / sample_id
    if run_dir.exists():
        raise CollectionError(f"Refusing to overwrite existing run directory: {run_dir}")
    return run_dir


def setup_run_directory(run_dir: Path, task: dict[str, Any], site: Site, settings_path: Path) -> RunWriter:
    for drone in DRONES:
        (run_dir / "video" / drone / "frames").mkdir(parents=True, exist_ok=False)
    (run_dir / "video" / "third_person" / "frames").mkdir(parents=True, exist_ok=False)
    (run_dir / "trajectory").mkdir(parents=True)
    (run_dir / "preview").mkdir(parents=True)
    (run_dir / "config").mkdir(parents=True)
    shutil.copy2(settings_path, run_dir / "config" / "airsim-settings.json")
    json_dump(run_dir / "instruction.json", task)
    json_dump(run_dir / "config" / "collection-site.json", site.raw)
    json_dump(run_dir / "config" / "execution-plan.json", build_execution_plan(task, site))
    return RunWriter(run_dir)


def build_execution_plan(task: dict[str, Any], site: Site) -> dict[str, Any]:
    x, y, z = site.home_x, site.home_y, site.flight_z
    if task["task_id"] == "M02":
        distance_m = 10.0
        return {
            "coordinate_system": "AirSim local NED (x forward, y right, z down)",
            "site_id": site.site_id,
            "task_id": task["task_id"],
            "flight_z_ned_m": z,
            "resolved_takeoff_height_m": -z,
            "ground_z_ned_m": site.ground_z,
            "velocity_mps": 2.0,
            "formations": {
                "line_ground": {"Drone1": [x, y - 3.0, site.ground_z - 0.30], "Drone2": [x, y, site.ground_z - 0.30], "Drone3": [x, y + 3.0, site.ground_z - 0.30]},
                "line_air": {"Drone1": [x, y - 3.0, z], "Drone2": [x, y, z], "Drone3": [x, y + 3.0, z]},
                "line_forward": {"Drone1": [x + distance_m, y - 3.0, z], "Drone2": [x + distance_m, y, z], "Drone3": [x + distance_m, y + 3.0, z]}
            },
            "transitions": [
                "vertical_takeoff_to_lateral_line",
                "translate_lateral_line_forward_10m",
                "AirSim_landAsync_with_controlled_descent_fallback"
            ]
        }
    if task["task_id"] == "M04":
        triangle_forward_m = 3.0
        v_forward_m = 3.0
        apex_lead_m = 3.0
        total_forward_m = triangle_forward_m + v_forward_m
        return {
            "coordinate_system": "AirSim local NED (x forward, y right, z down)",
            "site_id": site.site_id,
            "task_id": task["task_id"],
            "flight_z_ned_m": z,
            "resolved_takeoff_height_m": -z,
            "ground_z_ned_m": site.ground_z,
            "velocity_mps": 2.0,
            "formations": {
                "line_ground": {"Drone1": [x, y - 3.0, site.ground_z - 0.30], "Drone2": [x, y, site.ground_z - 0.30], "Drone3": [x, y + 3.0, site.ground_z - 0.30]},
                "line_air": {"Drone1": [x, y - 3.0, z], "Drone2": [x, y, z], "Drone3": [x, y + 3.0, z]},
                "triangle": {"Drone1": [x, y - 1.5, z], "Drone2": [x + apex_lead_m, y, z], "Drone3": [x, y + 1.5, z]},
                "triangle_forward": {"Drone1": [x + triangle_forward_m, y - 1.5, z], "Drone2": [x + triangle_forward_m + apex_lead_m, y, z], "Drone3": [x + triangle_forward_m, y + 1.5, z]},
                "v_formation": {"Drone1": [x + triangle_forward_m, y - 3.0, z], "Drone2": [x + triangle_forward_m + apex_lead_m, y, z], "Drone3": [x + triangle_forward_m, y + 3.0, z]},
                "v_forward": {"Drone1": [x + total_forward_m, y - 3.0, z], "Drone2": [x + total_forward_m + apex_lead_m, y, z], "Drone3": [x + total_forward_m, y + 3.0, z]},
                "line_forward": {"Drone1": [x + total_forward_m, y - 3.0, z], "Drone2": [x + total_forward_m, y, z], "Drone3": [x + total_forward_m, y + 3.0, z]},
            },
            "transitions": [
                "vertical_takeoff_to_lateral_line",
                "lateral_line_to_compact_triangle",
                "translate_triangle_forward_3m",
                "expand_triangle_to_v_formation",
                "translate_v_formation_forward_3m",
                "v_formation_to_lateral_line",
                "AirSim_landAsync_with_controlled_descent_fallback",
            ],
        }
    if task["task_id"] == "M03":
        distance_m = 12.0
        apex_lead_m = 3.0
        return {
            "coordinate_system": "AirSim local NED (x forward, y right, z down)",
            "site_id": site.site_id,
            "task_id": task["task_id"],
            "flight_z_ned_m": z,
            "resolved_takeoff_height_m": -z,
            "ground_z_ned_m": site.ground_z,
            "velocity_mps": 2.0,
            "formations": {
                "line_ground": {"Drone1": [x, y - 3.0, site.ground_z - 0.30], "Drone2": [x, y, site.ground_z - 0.30], "Drone3": [x, y + 3.0, site.ground_z - 0.30]},
                "line_air": {"Drone1": [x, y - 3.0, z], "Drone2": [x, y, z], "Drone3": [x, y + 3.0, z]},
                "v_formation": {"Drone1": [x, y - 3.0, z], "Drone2": [x + apex_lead_m, y, z], "Drone3": [x, y + 3.0, z]},
                "v_forward": {"Drone1": [x + distance_m, y - 3.0, z], "Drone2": [x + distance_m + apex_lead_m, y, z], "Drone3": [x + distance_m, y + 3.0, z]},
                "line_forward": {"Drone1": [x + distance_m, y - 3.0, z], "Drone2": [x + distance_m, y, z], "Drone3": [x + distance_m, y + 3.0, z]}
            },
            "transitions": [
                "vertical_takeoff_to_lateral_line",
                "lateral_line_to_v_formation_with_apex_lead",
                "translate_v_formation_forward_12m",
                "v_formation_to_lateral_line",
                "AirSim_landAsync_with_controlled_descent_fallback"
            ]
        }
    if task["task_id"] != "M01":
        raise CollectionError(f"Unsupported task id in execution plan: {task['task_id']}")
    return {
        "coordinate_system": "AirSim local NED (x forward, y right, z down)",
        "site_id": site.site_id,
        "task_id": task["task_id"],
        "flight_z_ned_m": z,
        "ground_z_ned_m": site.ground_z,
        "velocity_mps": 2.0,
        "formations": {
            "line_ground": {"Drone1": [x, y - 3.0, site.ground_z - 0.30], "Drone2": [x, y, site.ground_z - 0.30], "Drone3": [x, y + 3.0, site.ground_z - 0.30]},
            "line_air": {"Drone1": [x, y - 3.0, z], "Drone2": [x, y, z], "Drone3": [x, y + 3.0, z]},
            # A 1.5 m lateral transition exceeds the SimpleFlight arrival radius,
            # while retaining a compact, symmetric triangle inside the 6 m line.
            "triangle": {"Drone1": [x, y - 1.5, z], "Drone2": [x + 3.0, y, z], "Drone3": [x, y + 1.5, z]},
            "triangle_forward": {"Drone1": [x + 8.0, y - 1.5, z], "Drone2": [x + 11.0, y, z], "Drone3": [x + 8.0, y + 1.5, z]},
            "line_forward": {"Drone1": [x + 8.0, y - 3.0, z], "Drone2": [x + 8.0, y, z], "Drone3": [x + 8.0, y + 3.0, z]},
        },
        "transitions": [
            "vertical_takeoff_to_lateral_line",
            "triangle_x_only_then_y_adjustment",
            "translate_forward_8m",
            "line_y_only_then_x_alignment",
            "AirSim_landAsync_with_controlled_descent_fallback",
        ],
    }


def parse_site(path: Path) -> Site:
    raw = load_json(path)
    home = raw.get("home_ned_m")
    if not isinstance(home, list) or len(home) != 3:
        raise CollectionError("site config home_ned_m must contain [x, y, z]")
    return Site(
        site_id=str(raw.get("site_id", "unknown")),
        validated=bool(raw.get("validated", False)),
        home_x=float(home[0]),
        home_y=float(home[1]),
        ground_z=float(raw.get("ground_z_ned_m", home[2])),
        flight_height=float(raw.get("safe_flight_height_m", 12.0)),
        raw=raw,
    )


def connect(ip: str, port: int, timeout: float) -> Any:
    client = airsim.MultirotorClient(ip=ip, port=port, timeout_value=timeout)
    try:
        client.confirmConnection()
    except Exception as exc:
        raise CollectionError(f"Could not connect to AirSim at {ip}:{port}: {exc}") from exc
    return client


def wait_for_vehicle(client: Any, name: str, timeout_s: float = 15.0) -> bool:
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        if name in client.listVehicles():
            return True
        time.sleep(0.25)
    return False


def ensure_vehicles(client: Any, site: Site, writer: RunWriter) -> None:
    current = set(client.listVehicles())
    missing = sorted(set(DRONES) - current)
    if missing:
        raise CollectionError(
            "The configured physical three-drone fleet is incomplete: "
            f"missing {missing}; AirSim reported {sorted(current)}. "
            "Restart CitySample with citysample-three-drone-settings.json."
        )
    # All vehicles are declared in the AirSim settings.  Unlike dynamically
    # spawned SimpleFlight objects, configured pawns have stable rendered
    # meshes, so the external overview visibly contains all three aircraft.
    for name in DRONES:
        writer.event("vehicle_ready", "ok", vehicle=name, creation="settings_autocreate")
        client.enableApiControl(True, vehicle_name=name)
        client.armDisarm(True, vehicle_name=name)
    # Stage the three rendered actors before samplers start.  This avoids a
    # transient first frame in which freshly loaded pawns share the map origin.
    staged_line = {
        "Drone1": [site.home_x, site.home_y - 3.0, site.ground_z - 0.30],
        "Drone2": [site.home_x, site.home_y, site.ground_z - 0.30],
        "Drone3": [site.home_x, site.home_y + 3.0, site.ground_z - 0.30],
    }
    for name, target in staged_line.items():
        pose_vehicle(client, name, target)
    writer.event("fleet_staged_lateral_line", "ok", targets=staged_line)
    time.sleep(0.5)


def pose_vehicle(client: Any, name: str, target: list[float]) -> None:
    pose = airsim.Pose(airsim.Vector3r(*target), airsim.Quaternionr(0.0, 0.0, 0.0, 1.0))
    client.simSetVehiclePose(pose, True, vehicle_name=name)


def scaled_wall_timeout(simulation_timeout_s: float, writer: RunWriter) -> float:
    """Convert a simulation-time safety timeout to wall time for ClockSpeed < 1."""
    return simulation_timeout_s / max(writer.simulation_clock_speed, 1e-3)


def command_targets(client: Any, targets: dict[str, list[float]], velocity: float, timeout_s: float = 45.0) -> None:
    """Drive all vehicles to their targets, reissuing a completed AirSim leg if needed.

    At a very low ClockSpeed, AirSim may finish one internally planned leg before
    the simulated vehicle reaches its requested point.  A single ``join`` is
    therefore not a reliable arrival signal.  Continue from the live state
    until the position tolerance is met or the caller's wall-clock safety
    budget expires; this preserves the commanded trajectory without inflating
    velocity or accepting a partial takeoff.
    """
    deadline = time.monotonic() + timeout_s
    attempts = 0
    while True:
        remaining_s = deadline - time.monotonic()
        if remaining_s <= 0.0:
            errors = {name: round(target_distance(client, name, target), 3) for name, target in targets.items()}
            raise CollectionError(f"Position command timeout (m): {errors}")
        futures = [
            client.moveToPositionAsync(*target, velocity, timeout_sec=remaining_s, vehicle_name=name)
            for name, target in targets.items()
        ]
        for future in futures:
            future.join()
        errors = {name: target_distance(client, name, target) for name, target in targets.items()}
        # Keep this consistent with the formal phase assertion below.  SimpleFlight
        # can keep an idle vehicle about 0.8 m from an unchanged hold target
        # while another formation member executes a long translation.  Requiring
        # 0.75 m here made an otherwise valid, collision-free phase time out
        # despite the documented 1.0 m arrival tolerance.
        if all(error <= 1.0 for error in errors.values()):
            return
        attempts += 1
        if time.monotonic() >= deadline:
            rounded = {name: round(error, 3) for name, error in errors.items()}
            raise CollectionError(f"Position command timeout after {attempts} legs (m): {rounded}")
        time.sleep(0.10)


def command_velocity_to_targets(client: Any, targets: dict[str, list[float]], speed_mps: float = 1.0, tolerance_m: float = 0.55, timeout_s: float = 20.0) -> None:
    """Closed-loop velocity control for short formation changes below arrival radius."""
    deadline = time.monotonic() + timeout_s
    while True:
        deltas: dict[str, tuple[float, float, float]] = {}
        distances: dict[str, float] = {}
        for name, target in targets.items():
            position = client.getMultirotorState(vehicle_name=name).kinematics_estimated.position
            current = vector_xyz(position)
            if any(value is None for value in current):
                raise CollectionError(f"Could not read current position for {name}")
            delta = tuple(float(target[index]) - float(current[index]) for index in range(3))
            deltas[name] = delta
            distances[name] = math.sqrt(sum(value * value for value in delta))
        if all(distance <= tolerance_m for distance in distances.values()):
            return
        if time.monotonic() >= deadline:
            raise CollectionError(f"Velocity formation control timeout (m): { {name: round(distance, 3) for name, distance in distances.items()} }")
        commands: list[Any] = []
        for name, distance in distances.items():
            if distance <= tolerance_m:
                continue
            delta = deltas[name]
            scale = min(speed_mps / distance, 1.0)
            commands.append(client.moveByVelocityAsync(*(value * scale for value in delta), 1.0, vehicle_name=name))
        for command in commands:
            command.join()


def target_distance(client: Any, name: str, target: list[float]) -> float:
    position = client.getMultirotorState(vehicle_name=name).kinematics_estimated.position
    x, y, z = vector_xyz(position)
    if x is None or y is None or z is None:
        return float("inf")
    return math.dist((x, y, z), tuple(target))


def assert_targets(client: Any, targets: dict[str, list[float]], tolerance_m: float = 1.0, settle_timeout_s: float = 4.0) -> None:
    """Allow the final controller settling interval before enforcing position tolerance."""
    deadline = time.monotonic() + settle_timeout_s
    failures: dict[str, float] = {}
    while True:
        errors = {name: target_distance(client, name, target) for name, target in targets.items()}
        failures = {name: round(error, 3) for name, error in errors.items() if error > tolerance_m}
        if not failures:
            return
        if time.monotonic() >= deadline:
            raise CollectionError(f"Position tolerance failure (m): {failures}")
        time.sleep(0.10)


def collision_snapshot(client: Any) -> dict[str, dict[str, Any]]:
    """Return collision state with AirSim's event timestamp for each vehicle."""
    snapshot: dict[str, dict[str, Any]] = {}
    for name in DRONES:
        info = client.simGetCollisionInfo(vehicle_name=name)
        snapshot[name] = {
            "has_collided": bool(getattr(info, "has_collided", False)),
            "time_stamp": int(getattr(info, "time_stamp", 0) or 0),
            "object_name": str(getattr(info, "object_name", "")),
        }
    return snapshot


def new_collisions(before: dict[str, dict[str, Any]], after: dict[str, dict[str, Any]]) -> dict[str, bool]:
    """Ignore latched collision flags unless a contact event occurred in this phase."""
    return {
        name: bool(after[name]["has_collided"] and after[name]["time_stamp"] > before[name]["time_stamp"])
        for name in DRONES
    }


def execute_m01(client: Any, task: dict[str, Any], site: Site, writer: RunWriter) -> None:
    plan = build_execution_plan(task, site)
    formations = plan["formations"]
    velocity = float(plan["velocity_mps"])

    writer.event("place_lateral_line", "started", targets=formations["line_ground"])
    for name, target in formations["line_ground"].items():
        pose_vehicle(client, name, target)
    # Allow physics to settle intentional road contact before collision QA begins.
    time.sleep(3.0)
    writer.event("place_lateral_line", "completed")

    def phase(name: str, targets: dict[str, list[float]], tolerance: float = 1.0, controller: str = "position") -> None:
        before_collision = collision_snapshot(client)
        if name == "takeoff_lateral_line":
            # Samplers have now observed the settled starting contact; all later
            # collision events are relevant to flight quality.
            writer.record_collision_events = True
        writer.event(name, "started", targets=targets, collision_baseline=before_collision)
        if controller == "velocity":
            command_velocity_to_targets(client, targets, speed_mps=1.0, timeout_s=scaled_wall_timeout(20.0, writer))
        else:
            command_targets(client, targets, velocity, timeout_s=scaled_wall_timeout(45.0, writer))
        assert_targets(client, targets, tolerance, settle_timeout_s=scaled_wall_timeout(4.0, writer))
        after_collision = collision_snapshot(client)
        collisions = new_collisions(before_collision, after_collision)
        writer.event(name, "completed", collision=collisions, collision_state=after_collision)
        if any(collisions.values()):
            raise CollectionError(f"New collision detected during {name}: {collisions}")

    phase("takeoff_lateral_line", formations["line_air"])
    # Transition one axis at a time so paths never cross.
    triangle_x = dict(formations["line_air"])
    triangle_x["Drone2"] = formations["triangle"]["Drone2"]
    phase("line_to_triangle_x", triangle_x)
    phase("line_to_triangle_y", formations["triangle"], controller="velocity")
    phase("triangle_forward_8m", formations["triangle_forward"])
    line_y = dict(formations["triangle_forward"])
    line_y["Drone1"] = [site.home_x + 8.0, site.home_y - 3.0, site.flight_z]
    line_y["Drone3"] = [site.home_x + 8.0, site.home_y + 3.0, site.flight_z]
    phase("triangle_to_line_y", line_y, controller="velocity")
    phase("triangle_to_line_x", formations["line_forward"])
    land_vehicles(client, site, formations["line_forward"], writer)


def execute_m02(client: Any, task: dict[str, Any], site: Site, writer: RunWriter) -> None:
    """Execute M02: lateral line takeoff, maintain formation, fly forward 10 m, land."""
    plan = build_execution_plan(task, site)
    formations = plan["formations"]
    velocity = float(plan["velocity_mps"])

    writer.event("place_lateral_line", "started", targets=formations["line_ground"])
    for name, target in formations["line_ground"].items():
        pose_vehicle(client, name, target)
    time.sleep(3.0)
    writer.event("place_lateral_line", "completed")

    def phase(name: str, targets: dict[str, list[float]]) -> None:
        before_collision = collision_snapshot(client)
        if name == "takeoff_lateral_line":
            writer.record_collision_events = True
        writer.event(name, "started", targets=targets, collision_baseline=before_collision)
        command_targets(client, targets, velocity, timeout_s=scaled_wall_timeout(45.0, writer))
        assert_targets(client, targets, tolerance_m=1.0, settle_timeout_s=scaled_wall_timeout(4.0, writer))
        after_collision = collision_snapshot(client)
        collisions = new_collisions(before_collision, after_collision)
        writer.event(name, "completed", collision=collisions, collision_state=after_collision)
        if any(collisions.values()):
            raise CollectionError(f"New collision detected during {name}: {collisions}")

    phase("takeoff_lateral_line", formations["line_air"])
    phase("line_forward_10m", formations["line_forward"])
    land_vehicles(client, site, formations["line_forward"], writer)


def execute_m04(client: Any, task: dict[str, Any], site: Site, writer: RunWriter) -> None:
    """Execute M04: line takeoff, compact triangle, V, then line landing."""
    plan = build_execution_plan(task, site)
    formations = plan["formations"]
    velocity = float(plan["velocity_mps"])

    writer.event("place_lateral_line", "started", targets=formations["line_ground"])
    for name, target in formations["line_ground"].items():
        pose_vehicle(client, name, target)
    time.sleep(3.0)
    writer.event("place_lateral_line", "completed")

    def phase(name: str, targets: dict[str, list[float]], controller: str = "position") -> None:
        before_collision = collision_snapshot(client)
        if name == "takeoff_lateral_line":
            writer.record_collision_events = True
        writer.event(name, "started", targets=targets, collision_baseline=before_collision)
        if controller == "velocity":
            command_velocity_to_targets(client, targets, speed_mps=1.0, timeout_s=scaled_wall_timeout(20.0, writer))
        else:
            command_targets(client, targets, velocity, timeout_s=scaled_wall_timeout(45.0, writer))
        assert_targets(client, targets, tolerance_m=1.0, settle_timeout_s=scaled_wall_timeout(4.0, writer))
        after_collision = collision_snapshot(client)
        collisions = new_collisions(before_collision, after_collision)
        writer.event(name, "completed", collision=collisions, collision_state=after_collision)
        if any(collisions.values()):
            raise CollectionError(f"New collision detected during {name}: {collisions}")

    phase("takeoff_lateral_line", formations["line_air"])
    triangle_x = dict(formations["line_air"])
    triangle_x["Drone2"] = formations["triangle"]["Drone2"]
    phase("line_to_triangle_x", triangle_x)
    phase("line_to_triangle_y", formations["triangle"], controller="velocity")
    phase("triangle_forward_3m", formations["triangle_forward"])
    phase("triangle_to_v_expand", formations["v_formation"], controller="velocity")
    phase("v_forward_3m", formations["v_forward"])
    phase("v_to_line", formations["line_forward"])
    land_vehicles(client, site, formations["line_forward"], writer)


def execute_m03(client: Any, task: dict[str, Any], site: Site, writer: RunWriter) -> None:
    """Execute M03: line takeoff, V formation, 12 m forward, line recovery, land."""
    plan = build_execution_plan(task, site)
    formations = plan["formations"]
    velocity = float(plan["velocity_mps"])

    writer.event("place_lateral_line", "started", targets=formations["line_ground"])
    for name, target in formations["line_ground"].items():
        pose_vehicle(client, name, target)
    time.sleep(3.0)
    writer.event("place_lateral_line", "completed")

    def phase(name: str, targets: dict[str, list[float]]) -> None:
        before_collision = collision_snapshot(client)
        if name == "takeoff_lateral_line":
            writer.record_collision_events = True
        writer.event(name, "started", targets=targets, collision_baseline=before_collision)
        command_targets(client, targets, velocity, timeout_s=scaled_wall_timeout(45.0, writer))
        assert_targets(client, targets, tolerance_m=1.0, settle_timeout_s=scaled_wall_timeout(4.0, writer))
        after_collision = collision_snapshot(client)
        collisions = new_collisions(before_collision, after_collision)
        writer.event(name, "completed", collision=collisions, collision_state=after_collision)
        if any(collisions.values()):
            raise CollectionError(f"New collision detected during {name}: {collisions}")

    phase("takeoff_lateral_line", formations["line_air"])
    phase("line_to_v_formation", formations["v_formation"])
    phase("v_formation_forward_12m", formations["v_forward"])
    phase("v_to_line_formation", formations["line_forward"])
    land_vehicles(client, site, formations["line_forward"], writer)


def land_vehicles(client: Any, site: Site, targets: dict[str, list[float]], writer: RunWriter) -> None:
    writer.event("land_lateral_line", "started")
    futures = [client.landAsync(timeout_sec=scaled_wall_timeout(60.0, writer), vehicle_name=name) for name in DRONES]
    for future in futures:
        future.join()
    # If AirSim's land routine leaves a vehicle clearly airborne, descend vertically at its present XY.
    fallback: dict[str, list[float]] = {}
    for name in DRONES:
        state = client.getMultirotorState(vehicle_name=name)
        x, y, z = vector_xyz(state.kinematics_estimated.position)
        if x is not None and y is not None and z is not None and z < site.ground_z - 0.75:
            fallback[name] = [x, y, site.ground_z - 0.25]
    if fallback:
        writer.event("land_descent_fallback", "started", targets=fallback)
        command_targets(client, fallback, velocity=1.0, timeout_s=scaled_wall_timeout(45.0, writer))
        for name in fallback:
            client.landAsync(timeout_sec=scaled_wall_timeout(30.0, writer), vehicle_name=name).join()
        writer.event("land_descent_fallback", "completed")
    final_positions = {}
    for name in DRONES:
        pos = client.getMultirotorState(vehicle_name=name).kinematics_estimated.position
        final_positions[name] = list(vector_xyz(pos))
    writer.event("land_lateral_line", "completed", positions_ned_m=final_positions, collision_state=collision_snapshot(client))


def resolve_ffmpeg_command() -> list[str] | None:
    """Resolve a host ffmpeg or the installed Flatpak-platform ffmpeg command."""
    ffmpeg = shutil.which("ffmpeg")
    if ffmpeg:
        return [ffmpeg]
    flatpak = shutil.which("flatpak")
    if flatpak:
        # The platform runtime is installed locally. Grant only the workspace and
        # temporary directory so it can read raw frames and write the derived MP4.
        return [flatpak, "run", f"--filesystem={ROOT}", "--filesystem=/tmp", "--command=ffmpeg", "org.gnome.Platform//50"]
    return None


def encode_videos(run_dir: Path, fps: int, third_person_fps: int, writer: RunWriter, simulated_duration_s: float) -> dict[str, dict[str, Any]]:
    """Encode review videos at the measured native simulation-time cadence.

    PNG frames remain the source data.  The output cadence is never below the
    requested 30 FPS floor and is raised when the renderer produced more
    distinct frames, so MP4 playback remains aligned with the simulated flight
    rather than artificially slowing it down.
    """
    executable = resolve_ffmpeg_command()
    results: dict[str, dict[str, Any]] = {}
    encoding = {"codec": VIDEO_CODEC, "preset": VIDEO_PRESET, "crf": VIDEO_CRF, "pixel_format": "yuv420p"}

    def encode_stream(label: str, frames_dir: Path, output: Path, requested_fps: int) -> None:
        frames = sorted(frames_dir.glob("*.png"))
        if not executable:
            results[label] = {"encoded": False, "reason": "ffmpeg_not_found", "frame_count": len(frames)}
            return
        if not frames:
            results[label] = {"encoded": False, "reason": "no_frames", "frame_count": 0}
            return
        native_simulation_fps = len(frames) / max(simulated_duration_s, 1e-6)
        # Integer CFR keeps broadly compatible MP4 files while preserving the
        # simulation-time duration to within one source frame.  Never lower
        # the cadence to a nominal request when the source is genuinely faster.
        encoded_fps = max(requested_fps, int(round(native_simulation_fps)))
        command = [
            *executable, "-y", "-framerate", str(encoded_fps), "-pattern_type", "glob",
            "-i", str(frames_dir / "*.png"), "-c:v", VIDEO_CODEC, "-preset", VIDEO_PRESET,
            "-crf", str(VIDEO_CRF), "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(output),
        ]
        result = subprocess.run(command, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE, text=True, check=False)
        if result.returncode != 0:
            results[label] = {"encoded": False, "reason": result.stderr[-800:], "frame_count": len(frames)}
            writer.capture_errors.append(f"ffmpeg/{label}: {result.stderr[-300:]}")
            return
        results[label] = {
            "encoded": True, "frame_count": len(frames), "requested_fps": requested_fps,
            "native_simulation_fps": round(native_simulation_fps, 6), "encoded_fps": encoded_fps,
            "file": str(output.relative_to(run_dir)), "encoding": encoding,
        }

    for drone in DRONES:
        encode_stream(drone, run_dir / "video" / drone / "frames", run_dir / "video" / drone / "fpv.mp4", fps)
    encode_stream(
        "third_person", run_dir / "video" / "third_person" / "frames",
        run_dir / "video" / "third_person" / "third_person.mp4", third_person_fps,
    )
    return results


def create_previews(run_dir: Path) -> dict[str, Any]:
    """Copy final camera frames and make a three-camera overview when FFmpeg exists."""
    executable = resolve_ffmpeg_command()
    preview_dir = run_dir / "preview"
    final_frames: list[Path] = []
    copied: dict[str, str] = {}
    for drone in DRONES:
        frames = sorted((run_dir / "video" / drone / "frames").glob("*.png"))
        if not frames:
            continue
        destination = preview_dir / f"{drone}-final.png"
        shutil.copy2(frames[-1], destination)
        final_frames.append(destination)
        copied[drone] = str(destination.relative_to(run_dir))
    third_frames = sorted((run_dir / "video" / "third_person" / "frames").glob("*.png"))
    if third_frames:
        destination = preview_dir / "third-person-final.png"
        shutil.copy2(third_frames[-1], destination)
        copied["third_person"] = str(destination.relative_to(run_dir))
    overview = preview_dir / "overview.png"
    if executable and len(final_frames) == 3:
        command = [*executable, "-y"]
        for frame in final_frames:
            command += ["-i", str(frame)]
        command += ["-filter_complex", "hstack=inputs=3", "-frames:v", "1", str(overview)]
        result = subprocess.run(command, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE, text=True, check=False)
        if result.returncode == 0:
            copied["overview"] = str(overview.relative_to(run_dir))
    return copied


def quality_report(writer: RunWriter, site: Site, expected_state_hz: float, expected_image_hz: float, expected_third_person_hz: float, duration_s: float, video: dict[str, Any], simulation_clock_speed: float) -> dict[str, Any]:
    # Quality is evaluated in simulation time.  CitySample intentionally runs
    # slower than wall time so every 30-FPS video sample is an independently
    # rendered native PNG, never a duplicated or interpolated image.
    simulated_duration_s = duration_s * simulation_clock_speed
    rows = list(writer.trajectory_rows)
    per_drone = {drone: [row for row in rows if row["drone_id"] == drone] for drone in DRONES}
    collision_rows = [row for row in rows if row["collision"]]
    # Contact at the verified launch/landing road surface is retained in the
    # trajectory, but only an event above that surface invalidates a flight.
    airborne_collision_rows = [
        row for row in collision_rows
        if safe_float(row.get("z_ned_m")) is not None and float(row["z_ned_m"]) < site.ground_z - 1.0
    ]
    min_frames = max(1, int(simulated_duration_s * expected_image_hz * 0.90))
    min_third_person_frames = max(1, int(simulated_duration_s * expected_third_person_hz * 0.90))
    min_states = max(1, int(simulated_duration_s * expected_state_hz * 0.90))
    fpv_capture = writer.frame_capture_summary()
    third_person_capture = writer.third_person_capture_summary()
    fpv_resolution_ok = all(
        fpv_capture["per_drone"][drone]["meets_minimum_native_resolution"]
        for drone in DRONES
    )
    observed_fovs = [safe_float(row.get("fov_degrees")) for row in writer.third_person_frame_rows]
    observed_fovs = [fov for fov in observed_fovs if fov is not None]
    framing_fractions = [safe_float(row.get("projected_half_extent_fraction")) for row in writer.third_person_frame_rows]
    framing_fractions = [fraction for fraction in framing_fractions if fraction is not None]
    separations_px = [safe_float(row.get("minimum_projected_pairwise_separation_px")) for row in writer.third_person_frame_rows]
    separations_px = [separation for separation in separations_px if separation is not None]
    checks = {
        "trajectory_present": all(len(per_drone[d]) >= min_states for d in DRONES),
        "fpv_present": all(len(writer.frame_rows[d]) >= min_frames for d in DRONES),
        "fpv_native_resolution_ok": fpv_resolution_ok,
        "third_person_present": len(writer.third_person_frame_rows) >= min_third_person_frames,
        "third_person_native_resolution_ok": third_person_capture["meets_minimum_native_resolution"],
        "third_person_video_encoded": bool(video.get("third_person", {}).get("encoded")),
        "third_person_coordinate_calibrated": bool(third_person_capture.get("runtime_camera", {}).get("coordinate_frame_calibrated")),
        "third_person_fov_verified": bool(observed_fovs) and all(
            THIRD_PERSON_MIN_FOV_DEGREES - 1.0 <= fov <= THIRD_PERSON_MAX_FOV_DEGREES + 1.0
            for fov in observed_fovs
        ),
        "third_person_framing_verified": bool(framing_fractions) and all(
            fraction <= THIRD_PERSON_FRAMING_HALF_FRACTION + 0.02
            for fraction in framing_fractions
        ),
        "third_person_three_vehicle_separation_verified": bool(separations_px) and all(
            separation >= THIRD_PERSON_MIN_PROJECTED_SEPARATION_PIXELS
            for separation in separations_px
        ),
        "no_unexpected_airborne_collision": not airborne_collision_rows,
        "no_capture_errors": not writer.capture_errors,
        "site_validated": site.validated,
        "video_encoded": all(bool(video.get(d, {}).get("encoded")) for d in DRONES),
    }
    return {
        "generated_at_utc": utc_now(),
        "expected_rates_hz": {"trajectory": expected_state_hz, "fpv": expected_image_hz, "third_person": expected_third_person_hz},
        "time_basis": {
            "simulation_clock_speed": simulation_clock_speed,
            "wall_duration_s": round(duration_s, 3),
            "simulated_duration_s": round(simulated_duration_s, 3),
            "source_wall_fps_per_stream": {
                **{drone: round(len(writer.frame_rows[drone]) / max(duration_s, 1e-6), 3) for drone in DRONES},
                "third_person": round(len(writer.third_person_frame_rows) / max(duration_s, 1e-6), 3),
            },
            "source_simulation_fps_per_stream": {
                **{drone: round(len(writer.frame_rows[drone]) / max(simulated_duration_s, 1e-6), 3) for drone in DRONES},
                "third_person": round(len(writer.third_person_frame_rows) / max(simulated_duration_s, 1e-6), 3),
            },
            "minimum_capture_fraction": 0.90,
        },
        "actual_counts": {
            "trajectory_rows_total": len(rows),
            "trajectory_rows_per_drone": {d: len(per_drone[d]) for d in DRONES},
            "fpv_frames_per_drone": {d: len(writer.frame_rows[d]) for d in DRONES},
            "third_person_frames": len(writer.third_person_frame_rows),
        },
        "capture_errors": writer.capture_errors,
        "fpv_native_resolution": fpv_capture,
        "third_person_native_resolution": third_person_capture,
        "collision_events": {
            "total": len(collision_rows),
            "ground_contact_or_below": len(collision_rows) - len(airborne_collision_rows),
            "unexpected_airborne": len(airborne_collision_rows),
        },
        "checks": checks,
        "pass": all(checks.values()),
        "video": video,
    }


def run_smoke_test(args: argparse.Namespace) -> int:
    client = connect(args.ip, args.port, args.timeout)
    vehicles = client.listVehicles()
    payload = {"timestamp_utc": utc_now(), "endpoint": f"{args.ip}:{args.port}", "vehicles": vehicles, "drone1_available": "Drone1" in vehicles}
    print(json.dumps(payload, ensure_ascii=False, indent=2))
    return 0 if payload["drone1_available"] else 2


def configure_render_quality(client: Any, writer: RunWriter) -> None:
    """Disable Unreal motion blur before sampling; failures are recorded, not hidden."""
    results: list[dict[str, Any]] = []
    for command in RENDER_QUALITY_COMMANDS:
        try:
            results.append({"command": command, "accepted": bool(client.simRunConsoleCommand(command))})
        except Exception as exc:
            results.append({"command": command, "accepted": False, "error": f"{type(exc).__name__}: {exc}"})
    writer.event("render_quality_configuration", "ok" if all(r["accepted"] for r in results) else "partial", settings=results)


def collect(args: argparse.Namespace) -> int:
    task_id = args.task.upper()
    task_catalogs = {
        "M01": "m01_line_triangle_forward_line.json",
        "M02": "m02_lateral_line_forward_10m.json",
        "M03": "m03_line_v_forward_12m_line.json",
        "M04": "m04_line_triangle_v_forward_line.json",
    }
    if task_id not in task_catalogs:
        raise CollectionError(f"Unsupported task {args.task!r}; available tasks: {', '.join(task_catalogs)}")
    task_path = DATASET_ROOT / "task_catalog" / task_catalogs[task_id]
    if not task_path.is_file():
        raise CollectionError(f"Task catalog is missing: {task_path}")
    task = load_json(task_path)
    if task.get("task_id") != task_id:
        raise CollectionError(f"Task catalog ID mismatch: requested {task_id}, found {task.get('task_id')!r}")
    site_path = Path(args.site).expanduser().resolve()
    settings_path = Path(args.settings).expanduser().resolve()
    site = parse_site(site_path)
    if not site.validated and not args.allow_unvalidated_site:
        raise CollectionError(
            f"Launch site {site.site_id!r} is not validated. Survey CitySample first, update {site_path}, then run again; "
            "use --allow-unvalidated-site only for a deliberate dry test."
        )
    if not settings_path.is_file():
        raise CollectionError(f"Settings file not found: {settings_path}")
    settings_payload = load_json(settings_path)
    simulation_clock_speed = float(settings_payload.get("ClockSpeed", 1.0))
    if not (0.0 < simulation_clock_speed <= 1.0):
        raise CollectionError("Settings ClockSpeed must be in (0, 1] for auditable capture timing")
    run_slug = {"M01": "line_triangle_forward_line", "M02": "lateral_line_forward_10m", "M03": "line_v_forward_12m_line", "M04": "line_triangle_v_forward_line"}[task_id]
    output_root = Path(args.output_root).expanduser().resolve() if args.output_root else None
    run_dir = resolve_run_dir(task["task_id"], args.run_id, run_slug, output_root)
    writer = setup_run_directory(run_dir, task, site, settings_path)
    writer.simulation_clock_speed = simulation_clock_speed
    manifest = {
        "schema_version": "1.0", "status": "running", "created_at_utc": utc_now(),
        "task_id": task["task_id"], "instruction": task["instruction"], "run_id": run_dir.name,
        "environment": "CitySample 5.8", "simulator": "Cosys-AirSim / SimpleFlight",
        "endpoint": f"{args.ip}:{args.port}", "site_id": site.site_id,
        "collection_class": "validation" if output_root else "formal_dataset",
        "simulation_clock_speed": simulation_clock_speed,
        "artifacts": {"trajectory": "trajectory/all_drones_20hz.csv", "video": "video/", "fpv_capture_summary": "video/fpv_capture_summary.json", "third_person_capture_summary": "video/third_person_capture_summary.json", "third_person_video": "video/third_person/third_person.mp4", "events": "events.json", "quality": "quality_report.json"},
    }
    json_dump(run_dir / "manifest.json", manifest)
    start = time.monotonic()
    samplers: list[Sampler] = []
    client: Any | None = None
    error: str | None = None
    try:
        client = connect(args.ip, args.port, args.timeout)
        writer.event("rpc_connection", "ok", vehicles=client.listVehicles())
        configure_render_quality(client, writer)
        ensure_vehicles(client, site, writer)
        samplers = [
            Sampler(args.ip, args.port, args.timeout, writer, args.state_hz, args.image_hz, args.third_person_hz, drone, stream)
            for drone in DRONES
            for stream in ("state", "frame")
        ]
        samplers.append(Sampler(args.ip, args.port, args.timeout, writer, args.state_hz, args.image_hz, args.third_person_hz, THIRD_PERSON_CAMERA_VEHICLE, "third_person"))
        for sampler in samplers:
            sampler.start()
        writer.event("capture", "started", state_hz=args.state_hz, image_hz=args.image_hz, third_person_hz=args.third_person_hz, third_person_camera=THIRD_PERSON_CAMERA_NAME, third_person_tracking="adaptive_topdown_centroid_follow")
        executors = {"M01": execute_m01, "M02": execute_m02, "M03": execute_m03, "M04": execute_m04}
        executors[task_id](client, task, site, writer)
        writer.event("capture", "completed")
    except Exception as exc:
        error = f"{type(exc).__name__}: {exc}"
        writer.event("collection", "failed", error=error, traceback=traceback.format_exc())
    finally:
        for sampler in samplers:
            sampler.stop()
        if client:
            for name in DRONES:
                try:
                    client.armDisarm(False, vehicle_name=name)
                    client.enableApiControl(False, vehicle_name=name)
                except Exception as exc:
                    writer.capture_errors.append(f"cleanup/{name}: {type(exc).__name__}: {exc}")
        duration_s = time.monotonic() - start
        writer.write_outputs()
        simulated_duration_s = duration_s * simulation_clock_speed
        video = encode_videos(run_dir, int(args.image_hz), int(args.third_person_hz), writer, simulated_duration_s)
        previews = create_previews(run_dir)
        report = quality_report(writer, site, args.state_hz, args.image_hz, args.third_person_hz, duration_s, video, simulation_clock_speed)
        report["preview"] = previews
        if error:
            report["execution_error"] = error
            report["pass"] = False
        json_dump(run_dir / "quality_report.json", report)
        manifest["status"] = "completed" if report["pass"] else "failed"
        manifest["finished_at_utc"] = utc_now()
        manifest["duration_s"] = round(duration_s, 3)
        manifest["quality_pass"] = report["pass"]
        json_dump(run_dir / "manifest.json", manifest)
    print(json.dumps({"run_dir": str(run_dir), "status": manifest["status"], "quality_pass": manifest["quality_pass"]}, ensure_ascii=False))
    return 0 if manifest["quality_pass"] else 2


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--task", default="M01", help="task identifier (M01, M02, M03, or M04)")
    parser.add_argument("--site", default=str(DEFAULT_SITE), help="validated CitySample launch site JSON")
    parser.add_argument("--settings", default=str(DEFAULT_SETTINGS), help="AirSim settings JSON to archive with the run")
    parser.add_argument("--run-id", help="optional unique sample directory name")
    parser.add_argument("--output-root", help="separate parent for validation only; formal data always uses runs/YYYY-MM-DD")
    parser.add_argument("--ip", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=41451)
    parser.add_argument("--timeout", type=float, default=60.0)
    parser.add_argument("--state-hz", type=float, default=20.0)
    parser.add_argument("--image-hz", type=float, default=30.0, help="per-drone FPV rate; minimum 30 FPS of native rendered frames per simulation second")
    parser.add_argument("--third-person-hz", type=float, default=30.0, help="formation-tracking third-person rate; minimum 30 FPS of native rendered frames per simulation second")
    parser.add_argument("--allow-unvalidated-site", action="store_true", help="permit a deliberate dry flight from an unapproved site")
    parser.add_argument("--smoke", action="store_true", help="only verify AirSim RPC and Drone1; creates no dataset run")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    if args.state_hz <= 0 or args.image_hz <= 0 or args.third_person_hz <= 0:
        raise CollectionError("state-hz, image-hz, and third-person-hz must be positive")
    if args.smoke:
        return run_smoke_test(args)
    return collect(args)


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except CollectionError as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        raise SystemExit(2)
