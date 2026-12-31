"""Single-landmark reference planner and AirSim controller."""
from __future__ import annotations

from copy import deepcopy
import math
from pathlib import Path
import sys

import cosysairsim as air
import numpy as np

from .evaluator import inward_yaw_deg, wrap_deg

DATA = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(DATA / "service"))
from image_capture import ImageCapture
from landmark_framing import quaternion, xyz
from runtime import CameraRig, apply_collection_lighting

HZ = 20
STEP = 1.0 / HZ
MAX_SPEED_MPS = 8.5
INIT_HOLD_S = 0.60
FINAL_HOLD_MARGIN_S = 1.5
CRUISE_SPEED_MPS = 2.85


def add_fleet_options(parser):
    parser.add_argument("--drone-count", type=int, help="Aircraft to stage within the surveyed approach")
    parser.add_argument("--formation", choices=("surveyed", "staggered"),
                        help="Choose the surveyed staging or offset alternating aircraft along the approach")


def configure_fleet(spec: dict, count: int | None = None, formation: str | None = None) -> dict:
    """Start from the measured slots so repeated overrides never accumulate offsets."""
    lanes = spec["staging"].get("surveyed_agents", spec["agents"])
    names = list(lanes)
    count = len(spec["names"]) if count is None else count
    if formation is None:
        formation = spec["staging"].get("formation", "surveyed")
    if formation not in ("surveyed", "staggered"):
        raise ValueError(f"Unknown starting formation: {formation}")
    if not 2 <= count <= len(names):
        raise ValueError(f"This approach provides {len(names)} surveyed lanes. Use 2 to {len(names)} aircraft.")
    configured = deepcopy(spec)
    slots = [names[round(i * (len(names) - 1) / (count - 1))] for i in range(count)]
    active = names[:count]
    configured["names"] = active
    configured["agents"] = {name: deepcopy(lanes[slot]) for name, slot in zip(active, slots, strict=True)}
    if formation == "staggered":
        normal = spec["target"]["approach_normal_xy"]
        center = spec["target"]["center_2d_ned_m"]
        depths = [i % 2 for i in range(count)]
        average = sum(depths) / count
        for name, depth in zip(active, depths, strict=True):
            start = configured["agents"][name]["start"]
            shift = 1.2 * (depth - average)
            start["world_ned_m"][:2] = [p + shift * n for p, n in zip(start["world_ned_m"][:2], normal, strict=True)]
            start["yaw_deg"] = inward_yaw_deg(center, start["world_ned_m"][:2])
    configured["staging"]["surveyed_agents"] = deepcopy(lanes)
    configured["staging"]["formation"] = formation
    configured["staging"]["slots"] = [agent["start"] for agent in configured["agents"].values()]
    return configured


def build_approach(spec: dict) -> dict:
    starts = {n: spec["agents"][n]["start"] for n in spec["names"]}
    goals = {n: spec["agents"][n]["hover"] for n in spec["names"]}
    distance = max(math.dist(start["world_ned_m"], goals[n]["world_ned_m"]) for n, start in starts.items())
    transit_s = max(7.5, distance / CRUISE_SPEED_MPS + 0.5)
    return {
        "starts": starts, "goals": goals, "transit_s": transit_s,
        "total_duration_s": INIT_HOLD_S + transit_s + spec["criteria"]["joint_hold_s"] + FINAL_HOLD_MARGIN_S,
    }


def reference_pose(plan: dict, name: str, t_s: float) -> tuple[np.ndarray, float]:
    start, goal = plan["starts"][name], plan["goals"][name]
    p0, p1 = np.asarray(start["world_ned_m"]), np.asarray(goal["world_ned_m"])
    fraction = max(0.0, min(1.0, (t_s - INIT_HOLD_S) / plan["transit_s"]))
    u = fraction ** 3 * (10.0 + fraction * (-15.0 + 6.0 * fraction))
    yaw = wrap_deg(start["yaw_deg"] + u * wrap_deg(goal["yaw_deg"] - start["yaw_deg"]))
    return p0 + u * (p1 - p0), yaw


def setup_cameras(client: air.MultirotorClient, spec: dict, spawn_origins: dict) -> tuple[ImageCapture, dict]:
    """Configure fixed onboard FPV cameras and static overview camera."""
    cam_cfg = spec["camera_mount"]
    ov_cfg = spec["overview_camera"]
    pitch = math.radians(float(cam_cfg["pitch_deg"]))
    hfov = float(cam_cfg["hfov_deg"])
    for n in spec["names"]:
        client.simSetCameraPose(
            "0",
            air.Pose(air.Vector3r(), air.Quaternionr(0.0, math.sin(pitch / 2.0), 0.0, math.cos(pitch / 2.0))),
            vehicle_name=n,
        )
        client.simSetCameraFov("0", hfov, vehicle_name=n)
    rig = CameraRig(client, spawn_origins)
    eye, look = ov_cfg["eye_ned_m"], ov_cfg["look_ned_m"]
    dx, dy, dz = (v - p for p, v in zip(eye, look))
    rot = air.euler_to_quaternion(0.0, -math.atan2(dz, math.hypot(dx, dy)), math.atan2(dy, dx))
    client.simSetCameraPose(
        "overview",
        air.Pose(air.Vector3r(*(np.array(eye) - np.array(rig.offset))), rot),
        vehicle_name="Drone1",
    )
    client.simSetCameraFov("overview", float(ov_cfg["hfov_deg"]), vehicle_name="Drone1")
    readback = client.simGetCameraInfo("overview", vehicle_name="Drone1")
    overview = {
        "position_world_ned_m": [h + p for h, p in zip(spawn_origins["Drone1"], xyz(readback.pose.position))],
        "quaternion_xyzw": quaternion(readback.pose.orientation),
        "hfov_deg": float(readback.fov),
        "size_px": list(ov_cfg["size_px"]),
    }
    return ImageCapture(client, tuple(spec["names"]), mode="batch"), overview


def read_observations(client: air.MultirotorClient, spec: dict, spawn_origins: dict) -> tuple[int, dict]:
    """Read synchronized kinematics and collision state across all paused drones."""
    agents = {}
    stamps = []
    for name in spec["names"]:
        k = client.simGetGroundTruthKinematics(vehicle_name=name)
        st = client.getMultirotorState(vehicle_name=name)
        home = spawn_origins[name]
        col = client.simGetCollisionInfo(vehicle_name=name)
        agents[name] = {
            "position_world_ned_m": [h + p for h, p in zip(home, xyz(k.position))],
            "velocity_world_ned_mps": xyz(k.linear_velocity),
            "quaternion_xyzw": quaternion(k.orientation),
            "landed_state": int(st.landed_state),
            "collision": bool(col.has_collided),
            "collision_object": col.object_name,
        }
        stamps.append(int(st.timestamp))
    if len(set(stamps)) != 1 or not client.simIsPause():
        raise RuntimeError(f"Unsynchronized drone state: {stamps}")
    return stamps[0], agents


def read_images(capture: ImageCapture, spec: dict, spawn_origins: dict, agents: dict, stamp: int) -> dict:
    """Read synchronized RGB camera frames for Drone1..4 and overview."""
    _, channels, responses, _, _ = next(capture.groups())
    hfov = float(spec["camera_mount"]["hfov_deg"])
    images = {}
    for (name, _), response in zip(channels, responses):
        if response.time_stamp != stamp:
            raise RuntimeError(f"{name} state/image stamp mismatch: {stamp} vs {response.time_stamp}")
        images[name] = np.frombuffer(response.image_data_uint8, np.uint8).reshape((response.height, response.width, 3))
        if name in agents:
            home = spawn_origins[name]
            agents[name]["camera"] = {
                "position_world_ned_m": [h + p for h, p in zip(home, xyz(response.camera_position))],
                "quaternion_xyzw": quaternion(response.camera_orientation),
                "hfov_deg": hfov,
                "size_px": [response.width, response.height],
                "simulation_timestamp_ns": response.time_stamp,
            }
    return images


def command_fleet(client: air.MultirotorClient, plan: dict, agents: dict, t: float) -> None:
    """Send closed-loop feedforward + PD velocity commands with smooth target-facing yaw."""
    eps = 0.005
    t_query = t + 0.5 * STEP
    for name, state in agents.items():
        target, yaw = reference_pose(plan, name, t_query)
        nxt, _ = reference_pose(plan, name, t_query + eps)
        prv, _ = reference_pose(plan, name, max(0.0, t_query - eps))
        denom = (t_query + eps) - max(0.0, t_query - eps)
        feedforward = (nxt - prv) / denom if denom > 0 else np.zeros(3, dtype=float)
        pos = np.array(state["position_world_ned_m"], dtype=float)
        vel = np.array(state["velocity_world_ned_mps"], dtype=float)
        velocity = feedforward + 3.20 * (target - pos) - 0.45 * (vel - feedforward)
        speed = float(np.linalg.norm(velocity))
        if speed > MAX_SPEED_MPS:
            velocity *= MAX_SPEED_MPS / speed
        client.moveByVelocityAsync(
            *map(float, velocity),
            0.4,
            drivetrain=air.DrivetrainType.MaxDegreeOfFreedom,
            yaw_mode=air.YawMode(is_rate=False, yaw_or_rate=yaw),
            vehicle_name=name,
        )
        state["reference_world_ned_m"] = target.tolist()
        state["command_velocity_world_ned_mps"] = velocity.tolist()
        state["command_yaw_deg"] = yaw



def prepare_lighting(client: air.MultirotorClient, scene_id: str) -> None:
    apply_collection_lighting(client, {"scene_id": scene_id, "capture": {}})
    for cmd in ("r.MotionBlurQuality 0", "r.DepthOfFieldQuality 0", "r.LensFlareQuality 0"):
        client.simRunConsoleCommand(cmd)
