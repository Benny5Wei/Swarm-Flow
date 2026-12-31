"""Closed-loop SimpleFlight controller, synchronized capture, and 1080p HUD for CoFly-S L2-15."""
from __future__ import annotations

from contextlib import ExitStack
import json
import math
from pathlib import Path
import shutil
import subprocess
import sys

import cosysairsim as air
import cv2
import numpy as np

HERE = Path(__file__).resolve().parent
DATA = HERE.parents[1]
_SERVICE_DIR = DATA / "service"
if _SERVICE_DIR.is_dir() and str(_SERVICE_DIR) not in sys.path:
    sys.path.insert(0, str(_SERVICE_DIR))

from image_capture import ImageCapture  # noqa: E402
from landmark_framing import quaternion, wrap, xyz  # noqa: E402
from runtime import CameraRig, apply_collection_lighting  # noqa: E402

from evaluator import (  # noqa: E402
    ACTIVE_NAMES,
    DROPOUT_AGENT,
    NAMES,
    TAKEOVER_LEAD,
    add_arc_interval,
    evaluate,
    frame_metrics,
    inward_yaw_deg,
    merge_circle_intervals,
    ring_point_ned,
    write_json,
)

HZ = 20
STEP = 1.0 / HZ
MAX_SPEED_MPS = 5.0

# Continuous C2 angular velocity profile (omega_0 = 8.5 deg/s -> ~2.37 m/s on R=16m)
# Zero stop-and-go discontinuities at t_drop or t_resume -> minimal radial/Z/backtrack error.
OMEGA_ORBIT_DPS = 8.5
T_INIT_HOLD = 0.60
T_RAMP_PRE = 2.80
T_PRE_ORBIT = 13.16  # 0.5*8.5*2.8 + 8.5*10.36 = 99.96 -> 100.0 deg exactly with 10.3647 s
T_DROP_S = T_INIT_HOLD + T_PRE_ORBIT  # 13.76 s
T_DROPOUT_EXIT = 5.00
T_REBALANCE = 2.80   # 8.5 * 2.80 = 23.8 deg (Drone2: 216 -> 239.8, Drone1: 192 -> 207.8 = 32d spacing)
T_RESUME_S = T_DROP_S + T_REBALANCE  # 16.56 s
T_RAMP_POST = 4.00
T_POST_ORBIT = 27.29  # 8.5 * 23.294 + 0.5 * 8.5 * 4.0 = 215.0 deg
T_POST_END_S = T_RESUME_S + T_POST_ORBIT  # 43.85 s
T_FINAL_HOLD = 3.00
TOTAL_MOTION_S = T_POST_END_S + T_FINAL_HOLD  # 46.85 s

STREAM_SIZES = {
    "Drone1": (1280, 720),
    "Drone2": (1280, 720),
    "Drone3": (1280, 720),
    "overview": (1280, 720),
    "demo": (1920, 1080),
}

DRONE_COLORS_RGB = {
    "Drone1": (87, 222, 255),   # Cyan-Blue (active trail)
    "Drone2": (52, 211, 153),   # Emerald (active takeover lead)
    "Drone3": (248, 113, 113),  # Coral-Red (dropout node)
}


def _min_jerk(u: float) -> float:
    u = min(1.0, max(0.0, float(u)))
    return u * u * u * (10.0 - 15.0 * u + 6.0 * u * u)


def _min_jerk_integral(u: float) -> float:
    u = min(1.0, max(0.0, float(u)))
    return u * u * u * u * (2.5 - 3.0 * u + u * u)


def _c2_accel_cruise(s: float, duration: float, ramp: float, total_deg: float) -> float:
    """C2 sweep starting from 0 deg/s over `ramp` and cruising steadily at omega_0 through `duration`."""
    if s <= 0.0:
        return 0.0
    omega_0 = total_deg / (duration - 0.5 * ramp)
    if s < ramp:
        return omega_0 * ramp * _min_jerk_integral(s / ramp)
    if s >= duration:
        return total_deg
    return omega_0 * (0.5 * ramp + (s - ramp))


def _c2_cruise_decel(s: float, duration: float, ramp: float, total_deg: float) -> float:
    """C2 sweep cruising from omega_0 and decelerating smoothly to 0 deg/s over final `ramp`."""
    if s <= 0.0:
        return 0.0
    if s >= duration:
        return total_deg
    omega_0 = total_deg / (duration - 0.5 * ramp)
    t_const = duration - ramp
    if s <= t_const:
        return omega_0 * s
    rem = duration - s
    return total_deg - omega_0 * ramp * _min_jerk_integral(rem / ramp)


def reference_pose(
    spec: dict,
    name: str,
    t: float,
    *,
    dropout_az_deg: float | None = None,
    t_drop_actual: float | None = None,
    drop_obs_az: dict[str, float] | None = None,
) -> tuple[np.ndarray, float]:
    """Return 3D world NED reference position and inward yaw (deg) for `name` at time `t`."""
    t2d = spec["target"]["target_2d_ned_m"]
    orb = spec["orbit"]
    r_orb = float(orb["radius_m"])
    z_orb = float(orb["orbit_z_ned_m"])
    init_az = float(orb["initial_azimuths_deg"][name])
    pre_sweep = float(orb["pre_dropout_sweep_deg"])
    post_sweep = float(orb["post_dropout_sweep_deg"])
    park = spec["dropout"]["safe_park"]
    t_drop = T_DROP_S if t_drop_actual is None else float(t_drop_actual)
    omega_0 = pre_sweep / (T_PRE_ORBIT - 0.5 * T_RAMP_PRE)

    if t <= T_INIT_HOLD:
        r, az, z = r_orb, init_az, z_orb
    elif t <= t_drop:
        prog = _c2_accel_cruise(t - T_INIT_HOLD, T_PRE_ORBIT, T_RAMP_PRE, pre_sweep)
        r, az, z = r_orb, init_az + prog, z_orb
    elif name == DROPOUT_AGENT:
        # Smoothly bleed tangential velocity while exiting radially outward to safe park
        s = t - t_drop
        t_tan = 1.60
        az_bp = (init_az + pre_sweep) if dropout_az_deg is None else float(dropout_az_deg)
        if s < t_tan:
            az_drift = omega_0 * (s - t_tan * _min_jerk_integral(s / t_tan))
        else:
            az_drift = omega_0 * 0.5 * t_tan
        u = _min_jerk(s / T_DROPOUT_EXIT)
        r = r_orb + u * (float(park["radius_m"]) - r_orb)
        az = az_bp + az_drift
        z = z_orb + u * (float(park["z_ned_m"]) - z_orb)
    else:
        az_nom_drop = init_az + pre_sweep
        az_start_rebal = (
            az_nom_drop
            if (drop_obs_az is None or name not in drop_obs_az)
            else az_nom_drop + wrap(drop_obs_az[name] - az_nom_drop)
        )
        lead_nom_drop = float(orb["initial_azimuths_deg"][DROPOUT_AGENT]) + pre_sweep
        bp_az = lead_nom_drop if dropout_az_deg is None else lead_nom_drop + wrap(float(dropout_az_deg) - lead_nom_drop)
        lead_rebal_target = bp_az - 0.2
        rebal_target = lead_rebal_target if name == TAKEOVER_LEAD else (lead_rebal_target - float(orb["rebalance_spacing_deg"]))

        t_resume = t_drop + T_REBALANCE
        base_rebal = omega_0 * T_REBALANCE
        extra = (rebal_target - az_start_rebal) - base_rebal
        if t <= t_resume:
            s = t - t_drop
            az = az_start_rebal + omega_0 * s + extra * _min_jerk(s / T_REBALANCE)
        else:
            prog_post = _c2_cruise_decel(t - t_resume, T_POST_ORBIT, T_RAMP_POST, post_sweep)
            az = rebal_target + prog_post
        r, z = r_orb, z_orb

    pos = ring_point_ned(t2d, r, az, z)
    yaw = wrap(inward_yaw_deg(t2d, pos[:2]))
    return np.array(pos, dtype=float), float(yaw)


def overview_camera_spec(spec: dict) -> dict:
    """Compute world NED pose and intrinsics for the static Coast overview camera."""
    ov = spec["overview_camera"]
    eye, look = list(ov["eye_ned_m"]), list(ov["look_ned_m"])
    dx, dy, dz = (v - p for p, v in zip(eye, look))
    pitch = -math.atan2(dz, math.hypot(dx, dy))
    yaw = math.atan2(dy, dx)
    cy, sy = math.cos(yaw / 2.0), math.sin(yaw / 2.0)
    cp, sp = math.cos(pitch / 2.0), math.sin(pitch / 2.0)
    return {
        "position_world_ned_m": eye,
        "quaternion_xyzw": [-sy * sp, cy * sp, sy * cp, cy * cp],
        "hfov_deg": float(ov["hfov_deg"]),
        "size_px": list(ov["size_px"]),
    }


def setup_cameras(client: air.MultirotorClient, spec: dict, spawn_origins: dict) -> tuple[ImageCapture, dict]:
    """Configure fixed onboard FPV cameras and the static elevated Coast overview camera."""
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
    """Read synchronized kinematics and collision state across all 3 paused drones."""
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
        raise RuntimeError(f"Unsynchronized 3-drone state: {stamps}")
    return stamps[0], agents


def read_images(capture: ImageCapture, spec: dict, spawn_origins: dict, agents: dict, stamp: int) -> dict:
    """Read synchronized RGB camera frames for Drone1..3 and overview."""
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


def command_fleet(
    client: air.MultirotorClient,
    spec: dict,
    agents: dict,
    t: float,
    *,
    dropout_az_deg: float | None = None,
    t_drop_actual: float | None = None,
    drop_obs_az: dict[str, float] | None = None,
) -> None:
    """Send closed-loop feedforward + PD velocity commands with smooth inward yaw."""
    eps = 0.005
    t_eval = t + 0.5 * STEP
    for name, state in agents.items():
        target, yaw = reference_pose(
            spec, name, t_eval, dropout_az_deg=dropout_az_deg, t_drop_actual=t_drop_actual, drop_obs_az=drop_obs_az
        )
        nxt, _ = reference_pose(
            spec, name, t_eval + eps, dropout_az_deg=dropout_az_deg, t_drop_actual=t_drop_actual, drop_obs_az=drop_obs_az
        )
        prv, _ = reference_pose(
            spec, name, max(0.0, t_eval - eps), dropout_az_deg=dropout_az_deg, t_drop_actual=t_drop_actual, drop_obs_az=drop_obs_az
        )
        denom = (t_eval + eps) - max(0.0, t_eval - eps)
        feedforward = (nxt - prv) / denom
        pos = np.array(state["position_world_ned_m"], dtype=float)
        if name == DROPOUT_AGENT and t_drop_actual is not None and t >= t_drop_actual:
            velocity = 0.88 * feedforward + 2.00 * (target - pos)
        else:
            velocity = 0.96 * feedforward + 2.80 * (target - pos)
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


def prepare_lighting(client: air.MultirotorClient) -> None:
    """Configure deterministic Coast daylight and disable motion blur/DOF."""
    apply_collection_lighting(client, {"scene_id": "coast", "capture": {}})
    for cmd in ("r.MotionBlurQuality 0", "r.DepthOfFieldQuality 0", "r.LensFlareQuality 0"):
        client.simRunConsoleCommand(cmd)


def _draw_arc_segments(canvas, to_px, t2d, radius_m, intervals, color, thickness=3):
    for a0, a1 in intervals:
        n_pts = max(2, int(math.ceil((a1 - a0) / 4.0)) + 1)
        pts = []
        for k in range(n_pts):
            ang = math.radians(a0 + (a1 - a0) * k / (n_pts - 1))
            pts.append(to_px(t2d[0] + radius_m * math.cos(ang), t2d[1] + radius_m * math.sin(ang)))
        cv2.polylines(canvas, [np.array(pts, dtype=np.int32)], False, color, thickness, cv2.LINE_AA)


def _draw_minimap(
    canvas,
    spec: dict,
    agents: dict,
    trails_xy: dict,
    pre_intervals: list,
    post_intervals: list,
    dropout_event: dict | None,
    x0: int,
    y0: int,
    w: int,
    h: int,
) -> None:
    """Draw top-down circular coverage mini-map showing pre-dropout, breakpoint, safe-park, and resumed arcs."""
    cv2.rectangle(canvas, (x0, y0), (x0 + w, y0 + h), (22, 27, 35), -1)
    cv2.rectangle(canvas, (x0, y0), (x0 + w, y0 + h), (52, 62, 78), 1)
    font = cv2.FONT_HERSHEY_SIMPLEX
    cv2.putText(canvas, "TOP-DOWN 360d COVERAGE & BREAKPOINT (+N UP, +E RIGHT)", (x0 + 10, y0 + 18), font, 0.39, (176, 188, 204), 1, cv2.LINE_AA)

    t2d = spec["target"]["target_2d_ned_m"]
    r_orb = float(spec["orbit"]["radius_m"])
    r_park = float(spec["dropout"]["safe_park"]["radius_m"])
    # Frame +/-26m around lighthouse
    pad_l, pad_r, pad_t, pad_b = 14, 14, 26, 10
    scale = min((w - pad_l - pad_r) / 56.0, (h - pad_t - pad_b) / 52.0)
    cx = x0 + w * 0.5
    cy = y0 + pad_t + (h - pad_t - pad_b) * 0.5

    def to_px(wx: float, wy: float) -> tuple[int, int]:
        return int(round(cx + (wy - t2d[1]) * scale)), int(round(cy - (wx - t2d[0]) * scale))

    lh_px = to_px(t2d[0], t2d[1])
    cv2.circle(canvas, lh_px, int(round(r_park * scale)), (52, 60, 74), 1, cv2.LINE_AA)
    cv2.circle(canvas, lh_px, int(round(r_orb * scale)), (74, 92, 118), 2, cv2.LINE_AA)

    # Pre-dropout covered arc (amber/cyan) and post-dropout resumed arc (emerald)
    _draw_arc_segments(canvas, to_px, t2d, r_orb, pre_intervals, (87, 222, 255), thickness=4)
    _draw_arc_segments(canvas, to_px, t2d, r_orb, post_intervals, (52, 211, 153), thickness=4)

    if dropout_event is not None:
        bp_rad = math.radians(float(dropout_event["dropout_azimuth_deg"]))
        bp_px = to_px(t2d[0] + r_orb * math.cos(bp_rad), t2d[1] + r_orb * math.sin(bp_rad))
        cv2.circle(canvas, bp_px, 6, (255, 209, 102), 2, cv2.LINE_AA)
        cv2.putText(canvas, "BP", (bp_px[0] - 24, bp_px[1] + 4), font, 0.36, (255, 209, 102), 1, cv2.LINE_AA)

    cv2.circle(canvas, lh_px, 5, (239, 68, 68), -1, cv2.LINE_AA)

    for n in spec["names"]:
        pts_list = trails_xy.get(n, [])
        if len(pts_list) >= 2:
            pts = np.array([to_px(px, py) for px, py in pts_list], dtype=np.int32)
            cv2.polylines(canvas, [pts], False, DRONE_COLORS_RGB[n], 1, cv2.LINE_AA)
        pt = to_px(*agents[n]["position_world_ned_m"][:2])
        cv2.circle(canvas, pt, 5, DRONE_COLORS_RGB[n], -1, cv2.LINE_AA)
        cv2.putText(canvas, n[-1], (pt[0] + 6, pt[1] + 10), font, 0.36, DRONE_COLORS_RGB[n], 1, cv2.LINE_AA)


def _banner_status(t: float, dropout_event: dict | None, rebalance_t_s: float | None, hold_s: float, hold_target: float, done: bool):
    if done and hold_s > 0.0:
        return f"5. FULL 360d HOLD {hold_s:04.2f}s / {hold_target:.1f}s", (52, 211, 153), "full_coverage_and_hold"
    if t <= T_INIT_HOLD:
        return "1. INITIAL 3-DRONE ORBIT FORMATION", (255, 209, 102), "initial_orbit_formation"
    if dropout_event is None:
        return "2. PRE-DROPOUT 3-DRONE CW ORBIT (24d)", (87, 222, 255), "pre_dropout_orbit"
    if rebalance_t_s is None:
        return "3. DRONE3 DROPOUT EXIT & 2-DRONE REBALANCE", (248, 113, 113), "dropout_and_safe_exit"
    return "4. RESUME FROM BREAKPOINT (32d FORMATION)", (52, 211, 153), "rebalance_at_breakpoint"


def render_demo_frame(
    images: dict,
    spec: dict,
    agents: dict,
    elapsed: float,
    reached_phases: dict,
    *,
    fm: dict,
    covered_deg: float,
    uncovered_gap_deg: float,
    pre_intervals: list,
    post_intervals: list,
    dropout_event: dict | None,
    rebalance_t_s: float | None,
    rebalance_latency_s: float | None,
    breakpoint_gap_deg: float | None,
    hold_s: float,
    trails_xy: dict,
) -> np.ndarray:
    """Compose 1920x1080 multi-view RGB HUD for CoFly-S L2-15."""
    canvas = np.full((1080, 1920, 3), [18, 22, 28], np.uint8)
    font = cv2.FONT_HERSHEY_SIMPLEX
    c = spec["criteria"]
    phase_order = spec["phase_order"]
    all_done = len(reached_phases) == len(phase_order)
    status_text, status_color, active_ms = _banner_status(
        elapsed, dropout_event, rebalance_t_s, hold_s, float(c["min_hold_duration_s"]), all_done
    )

    # Top header bar (0..44)
    cv2.rectangle(canvas, (0, 0), (1920, 44), (26, 32, 42), -1)
    cv2.putText(canvas, "COFLY-S  |  L2-15 DROPOUT & BREAKPOINT RESUME ORBIT (COAST LIGHTHOUSE)", (20, 30), font, 0.64, (242, 245, 248), 2, cv2.LINE_AA)
    cv2.putText(canvas, status_text, (1080, 30), font, 0.56, status_color, 2, cv2.LINE_AA)
    cv2.putText(canvas, f"t = {elapsed:05.2f} s", (1745, 30), font, 0.66, (226, 232, 240), 2, cv2.LINE_AA)

    # Main overview (0..1280, 44..764)
    overview_img = images["overview"]
    if overview_img.shape[:2] != (720, 1280):
        overview_img = cv2.resize(overview_img, (1280, 720), interpolation=cv2.INTER_AREA)
    canvas[44:764, 0:1280] = overview_img
    cv2.rectangle(canvas, (14, 56), (630, 88), (18, 22, 28), -1)
    cv2.putText(canvas, "OVERVIEW  /  COAST LIGHTHOUSE (54, -7)  R=16m  360d RESUME", (24, 79), font, 0.48, (235, 240, 245), 1, cv2.LINE_AA)

    # Right column: 3 onboard FPVs (384x216) + telemetry strips
    cv2.line(canvas, (1280, 44), (1280, 1080), (48, 58, 72), 2)
    role_tags = {
        "Drone1": "ACTIVE TRAIL",
        "Drone2": "TAKEOVER LEAD",
        "Drone3": "DROPOUT PARKED" if dropout_event is not None else "PRE-DROP LEAD",
    }
    for idx, name in enumerate(spec["names"]):
        y0 = 44 + idx * 280
        accent = DRONE_COLORS_RGB[name]
        cv2.rectangle(canvas, (1280, y0), (1920, y0 + 28), (26, 32, 42), -1)
        cv2.rectangle(canvas, (1280, y0), (1286, y0 + 28), accent, -1)
        cv2.putText(canvas, f"{name}  /  {role_tags[name]} (FPV -4d)", (1296, y0 + 20), font, 0.48, accent, 1, cv2.LINE_AA)
        fpv = cv2.resize(images[name], (384, 216), interpolation=cv2.INTER_AREA)
        canvas[y0 + 34:y0 + 250, 1286:1670] = fpv
        cv2.rectangle(canvas, (1676, y0 + 34), (1914, y0 + 250), (22, 27, 35), -1)

        r_m = fm["radii_m"][name]
        az_d = fm["azimuths_deg"][name]
        yaw_err = fm["heading_errors_deg"][name]
        spd = fm["speeds_mps"][name]
        col_flag = agents[name]["collision"]
        if name == DROPOUT_AGENT and dropout_event is not None:
            r_col = (52, 211, 153) if r_m >= c["dropout_exit_min_radius_m"] else (255, 209, 102)
            r_lbl = f"Park R:   {r_m:5.2f}m"
        else:
            r_err = fm["radial_errors_m"][name]
            r_col = (52, 211, 153) if r_err <= c["max_orbit_radius_error_m"] else (248, 113, 113)
            r_lbl = f"R Err:    {r_err:5.3f}m"
        strip = [
            (f"Azimuth:  {az_d:5.1f}d", accent),
            (r_lbl, r_col),
            (f"Yaw Err:  {yaw_err:5.2f}d", (52, 211, 153) if yaw_err <= c["max_heading_error_deg"] else (255, 209, 102)),
            (f"Speed:    {spd:4.2f}m/s", (203, 213, 225)),
            (f"Col:      {'YES' if col_flag else '0'}", (248, 113, 113) if col_flag else (52, 211, 153)),
        ]
        for r_idx, (txt, col) in enumerate(strip):
            cv2.putText(canvas, txt, (1684, y0 + 68 + r_idx * 38), font, 0.45, col, 1, cv2.LINE_AA)

    # Bottom-left milestone pills
    cv2.line(canvas, (0, 764), (1280, 764), (48, 58, 72), 2)
    pill_specs = (
        ("initial_orbit_formation", "1. 3-DRONE INIT"),
        ("pre_dropout_orbit", "2. PRE-DROP ORBIT"),
        ("dropout_and_safe_exit", "3. D3 EXIT PARK"),
        ("rebalance_at_breakpoint", "4. BP REBALANCE"),
        ("full_coverage_and_hold", "5. 360d & HOLD"),
    )
    pill_w = 238
    for idx, (key, title) in enumerate(pill_specs):
        px = 18 + idx * (pill_w + 13)
        py = 776
        done = key in reached_phases
        active = (not done) and (active_ms == key)
        bg = (24, 62, 50) if done else ((58, 48, 24) if active else (26, 32, 42))
        border = (52, 211, 153) if done else ((255, 209, 102) if active else (56, 66, 82))
        cv2.rectangle(canvas, (px, py), (px + pill_w, py + 48), bg, -1)
        cv2.rectangle(canvas, (px, py), (px + pill_w, py + 48), border, 2)
        tag = f"OK {reached_phases[key]['t_s']:.1f}s" if done else ("ACTIVE" if active else "WAIT")
        cv2.putText(canvas, title, (px + 9, py + 21), font, 0.42, (240, 244, 248), 1, cv2.LINE_AA)
        cv2.putText(canvas, tag, (px + 9, py + 40), font, 0.38, border, 1, cv2.LINE_AA)

    _draw_minimap(canvas, spec, agents, trails_xy, pre_intervals, post_intervals, dropout_event, 18, 836, 460, 230)

    # Telemetry card (494..1264, 836..1066)
    cv2.rectangle(canvas, (494, 836), (1264, 1066), (26, 32, 42), -1)
    cv2.rectangle(canvas, (494, 836), (1264, 840), (87, 222, 255), -1)
    bp_str = "PENDING" if dropout_event is None else f"D3@{dropout_event['dropout_azimuth_deg']:.1f}d"
    if breakpoint_gap_deg is not None:
        bp_str += f" -> D2 Gap {breakpoint_gap_deg:.2f}d (lim <=3d)"
    rebal_str = "N/A" if rebalance_latency_s is None else f"{rebalance_latency_s:.2f}s (<=5.0s)"
    air_col = any(agents[n]["collision"] for n in spec["names"])
    info_lines = [
        ("DROPOUT-RESUME & 360d COVERAGE TELEMETRY", (87, 222, 255), 0.52, 2),
        (f"Coverage: {covered_deg:5.1f} / 360.0d   |   Uncovered Gap: {uncovered_gap_deg:5.2f}d", (226, 232, 240), 0.44, 1),
        (f"Breakpoint: {bp_str}   |   Rebal: {rebal_str}", (226, 232, 240), 0.44, 1),
        (f"Active Spacing: {fm['active_spacing_deg']:4.1f}d   |   Max Active R Err: {fm['max_active_radial_error_m']:.3f}m", (203, 213, 225), 0.44, 1),
        (f"D3 Radius: {fm['radii_m']['Drone3']:.2f}m   |   Min Sep: {fm['min_pair_m']:.2f}m   |   Col: {'YES' if air_col else '0'}",
         (52, 211, 153) if (fm["min_pair_m"] >= c["min_separation_m"] and not air_col) else (248, 113, 113), 0.44, 1),
    ]
    for idx, (text, col, scale, thick) in enumerate(info_lines):
        cv2.putText(canvas, text, (510, 872 + idx * 41), font, scale, col, thick, cv2.LINE_AA)

    # Bottom-right summary card
    cv2.line(canvas, (1280, 892), (1920, 892), (48, 58, 72), 2)
    cv2.rectangle(canvas, (1296, 906), (1904, 1066), (26, 32, 42), -1)
    cv2.rectangle(canvas, (1296, 906), (1904, 910), (52, 211, 153), -1)
    summary = [
        (f"TASK: L2-15 ({len(reached_phases)}/{len(phase_order)} MILESTONES PASSED)", (52, 211, 153), 0.50, 2),
        ("Scene: Coast.umap (UE 5.8.3)   |   3 -> 2 Formation Orbit", (203, 213, 225), 0.43, 1),
        (f"Target: Lighthouse (54, -7)   |   R={spec['orbit']['radius_m']:.1f}m  Park={spec['dropout']['safe_park']['radius_m']:.1f}m", (203, 213, 225), 0.43, 1),
        (f"Terminal Hold: {hold_s:.2f}s / {c['min_hold_duration_s']:.1f}s   |   Clockwise 360d", status_color, 0.44, 1),
    ]
    for idx, (text, col, scale, thick) in enumerate(summary):
        cv2.putText(canvas, text, (1310, 942 + idx * 34), font, scale, col, thick, cv2.LINE_AA)
    return canvas


def _ffmpeg_writer(mp4_path: Path, width: int, height: int, fps: int) -> subprocess.Popen:
    cmd = [
        "ffmpeg", "-y",
        "-f", "rawvideo", "-pix_fmt", "rgb24",
        "-s", f"{width}x{height}", "-r", str(fps), "-i", "-",
        "-c:v", "libx264", "-crf", "21", "-preset", "medium",
        "-pix_fmt", "yuv420p", "-movflags", "+faststart",
        str(mp4_path),
    ]
    return subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)


def capture_episode(
    client: air.MultirotorClient,
    spec: dict,
    work: Path,
    spawn_origins: dict,
    out_dir: Path,
) -> dict:
    """Run synchronized closed-loop recording, log dropout event, evaluate, and export deliverables."""
    client.simPause(True)
    client.reset()
    client.simPause(True)
    prepare_lighting(client)

    for n in spec["names"]:
        client.enableApiControl(True, vehicle_name=n)
        if not client.armDisarm(True, vehicle_name=n):
            raise RuntimeError(f"Failed to arm {n}")

    capture, overview = setup_cameras(client, spec, spawn_origins)
    for step in range(20):
        stamp, agents = read_observations(client, spec, spawn_origins)
        command_fleet(client, spec, agents, 0.0)
        if step in (0, 10, 19):
            read_images(capture, spec, spawn_origins, agents, stamp)
        client.simContinueForTime(STEP)

    c = spec["criteria"]
    phase_order = list(spec["phase_order"])
    direction_sign = 1.0 if spec["orbit"]["direction"] == "clockwise" else -1.0
    frames: list[dict] = []
    events: list[dict] = []
    reached_phases: dict[str, dict] = {}
    phase_idx = 0

    prev_az: dict[str, float] = {}
    cum_arc = dict.fromkeys(NAMES, 0.0)
    swept_intervals: list[tuple[float, float]] = []
    pre_intervals: list[tuple[float, float]] = []
    post_intervals: list[tuple[float, float]] = []

    dropout_event: dict | None = None
    dropout_t_s: float | None = None
    dropout_az_obs: float | None = None
    drop_obs_az: dict[str, float] | None = None
    dropout_exited = False
    rebalance_t_s: float | None = None
    rebalance_latency_s: float | None = None
    breakpoint_gap_deg: float | None = None
    hold_since_ns: int | None = None
    trails_xy = {n: [] for n in NAMES}
    max_frames = int((TOTAL_MOTION_S + 4.5) * HZ)

    tmp_mp4 = work / "demo_raw.mp4"
    proc = _ffmpeg_writer(tmp_mp4, 1920, 1080, fps=HZ)
    try:
        for idx in range(max_frames):
            stamp, agents = read_observations(client, spec, spawn_origins)
            if not frames:
                zero = stamp
            t = (stamp - zero) / 1e9
            images = read_images(capture, spec, spawn_origins, agents, stamp)
            fm = frame_metrics(spec, agents)

            for n in NAMES:
                trails_xy[n].append(agents[n]["position_world_ned_m"][:2])
                agl = float(c["default_ground_z_ned_m"]) - agents[n]["position_world_ned_m"][2]
                if agents[n]["collision"] and agl > c["ground_contact_margin_m"]:
                    raise RuntimeError(f"Airborne collision for {n} at t={t:.2f}s: {agents[n]}")

            # Explicit logical dropout trigger at T_DROP_S
            frame_events: list[dict] = []
            if dropout_event is None and t >= T_DROP_S - 1e-6:
                dropout_t_s = t
                dropout_az_obs = fm["azimuths_deg"][DROPOUT_AGENT]
                drop_obs_az = {n: fm["azimuths_deg"][n] for n in NAMES}
                dropout_event = {
                    "event_type": "logical_node_dropout",
                    "agent": DROPOUT_AGENT,
                    "takeover_lead": TAKEOVER_LEAD,
                    "dropout_azimuth_deg": round(dropout_az_obs, 4),
                    "uncompleted_arc_deg": [round(dropout_az_obs, 4), round(float(spec["orbit"]["initial_azimuths_deg"]["Drone1"]) + 360.0, 4)],
                    "t_s": t,
                    "timestamp_ns": stamp,
                    "frame": idx,
                }
                events.append(dropout_event)
                frame_events.append(dropout_event)
                print(f"Logged logical_node_dropout at frame {idx} (t={t:.2f}s, az={dropout_az_obs:.2f}d)", flush=True)

            is_pre = dropout_event is None
            is_drop_frame = dropout_event is not None and dropout_event["frame"] == idx
            tracked = NAMES if (is_pre or is_drop_frame) else ACTIVE_NAMES

            if idx == 0:
                for n in NAMES:
                    prev_az[n] = fm["azimuths_deg"][n]
                init_span = wrap(fm["azimuths_deg"]["Drone3"] - fm["azimuths_deg"]["Drone1"])
                if init_span > 0.0:
                    add_arc_interval(swept_intervals, fm["azimuths_deg"]["Drone1"], init_span)
                    add_arc_interval(pre_intervals, fm["azimuths_deg"]["Drone1"], init_span)
                reached_phases["initial_orbit_formation"] = {"frame": idx, "t_s": t}
                phase_idx = 1
            else:
                for n in NAMES:
                    az_p = prev_az[n]
                    az_c = fm["azimuths_deg"][n]
                    d_az = wrap(az_c - az_p)
                    prev_az[n] = az_c
                    if n not in tracked:
                        continue
                    step_signed = direction_sign * d_az
                    if abs(d_az) <= c["max_step_az_deg"]:
                        cum_arc[n] += step_signed
                        if (
                            step_signed > 0.0
                            and fm["radial_errors_m"][n] <= c["max_orbit_radius_error_m"]
                            and fm["z_errors_m"][n] <= c["max_altitude_error_m"]
                        ):
                            add_arc_interval(swept_intervals, az_p, d_az)
                            if is_pre or is_drop_frame:
                                add_arc_interval(pre_intervals, az_p, d_az)
                            else:
                                add_arc_interval(post_intervals, az_p, d_az)

            if phase_idx == 1 and (is_pre or is_drop_frame) and min(cum_arc.values()) >= c["pre_drop_min_arc_deg"] - 1e-6:
                reached_phases["pre_dropout_orbit"] = {"frame": idx, "t_s": t}
                phase_idx = 2

            if dropout_event is not None:
                d3_r = fm["radii_m"][DROPOUT_AGENT]
                d3_spd = fm["speeds_mps"][DROPOUT_AGENT]
                if d3_r >= c["dropout_exit_min_radius_m"]:
                    dropout_exited = True
                if phase_idx == 2 and dropout_exited:
                    reached_phases["dropout_and_safe_exit"] = {"frame": idx, "t_s": t}
                    phase_idx = 3

                active_geom_ok = (
                    fm["max_active_radial_error_m"] <= c["rebalance_radius_tol_m"]
                    and fm["max_active_z_error_m"] <= c["max_altitude_error_m"]
                    and fm["max_active_heading_error_deg"] <= c["max_heading_error_deg"]
                )
                spacing_err = abs(fm["active_spacing_deg"] - c["rebalance_spacing_deg"])
                lead_offset = wrap(fm["azimuths_deg"][TAKEOVER_LEAD] - dropout_az_obs)
                if (
                    rebalance_t_s is None
                    and idx > dropout_event["frame"]
                    and active_geom_ok
                    and spacing_err <= c["rebalance_spacing_tol_deg"]
                    and lead_offset >= -c["breakpoint_behind_max_deg"]
                ):
                    rebalance_t_s = t
                    rebalance_latency_s = t - dropout_t_s
                    breakpoint_gap_deg = max(0.0, lead_offset)
                    print(
                        f"Rebalanced at frame {idx} (t={t:.2f}s, latency={rebalance_latency_s:.2f}s, "
                        f"bp_offset={lead_offset:+.2f}d)",
                        flush=True,
                    )
                if phase_idx == 3 and rebalance_t_s is not None:
                    reached_phases["rebalance_at_breakpoint"] = {"frame": idx, "t_s": t}
                    phase_idx = 4

            _, covered_now, _, gap_now = merge_circle_intervals(swept_intervals)
            hold_s = 0.0
            if dropout_event is not None and rebalance_t_s is not None:
                terminal_ok = (
                    gap_now <= c["max_uncovered_gap_deg"]
                    and covered_now >= c["min_target_coverage_deg"]
                    and fm["max_active_radial_error_m"] <= c["max_orbit_radius_error_m"]
                    and fm["max_active_z_error_m"] <= c["max_altitude_error_m"]
                    and fm["max_active_heading_error_deg"] <= c["max_heading_error_deg"]
                    and fm["max_active_speed_mps"] <= c["max_hold_speed_mps"]
                    and fm["radii_m"][DROPOUT_AGENT] >= c["dropout_exit_min_radius_m"]
                    and fm["speeds_mps"][DROPOUT_AGENT] <= c["dropout_park_max_speed_mps"]
                )
                if phase_idx == 4 and terminal_ok:
                    reached_phases["full_coverage_and_hold"] = {"frame": idx, "t_s": t}
                    phase_idx = 5
                if phase_idx == len(phase_order) and terminal_ok:
                    if hold_since_ns is None:
                        hold_since_ns = stamp
                    hold_s = (stamp - hold_since_ns) / 1e9
                else:
                    hold_since_ns = None

            hud = render_demo_frame(
                images, spec, agents, t, reached_phases,
                fm=fm, covered_deg=covered_now, uncovered_gap_deg=gap_now,
                pre_intervals=pre_intervals, post_intervals=post_intervals,
                dropout_event=dropout_event, rebalance_t_s=rebalance_t_s,
                rebalance_latency_s=rebalance_latency_s, breakpoint_gap_deg=breakpoint_gap_deg,
                hold_s=hold_s, trails_xy=trails_xy,
            )
            proc.stdin.write(hud.tobytes())

            command_fleet(
                client, spec, agents, t,
                dropout_az_deg=dropout_az_obs, t_drop_actual=dropout_t_s, drop_obs_az=drop_obs_az,
            )
            rec = {"frame": idx, "simulation_timestamp_ns": stamp, "t_s": t, "agents": agents}
            if dropout_event is not None and dropout_event["frame"] == idx:
                rec["dropout_event"] = dropout_event
                rec["events"] = frame_events
            frames.append(rec)

            if idx % 40 == 0:
                print(
                    f"Frame {idx:3d}  t={t:5.2f}s  cov={covered_now:5.1f}d  gap={gap_now:5.2f}d  "
                    f"r_err={fm['max_active_radial_error_m']:.3f}m  d3_r={fm['radii_m']['Drone3']:.2f}m",
                    flush=True,
                )

            if phase_idx == len(phase_order) and hold_since_ns is not None and hold_s >= c["min_hold_duration_s"] + 0.35:
                break
            client.simContinueForTime(STEP)
    finally:
        if proc.stdin:
            proc.stdin.close()
        rc = proc.wait()
        if rc != 0:
            err = proc.stderr.read().decode("utf-8", errors="replace") if proc.stderr else ""
            raise RuntimeError(f"ffmpeg failed ({rc}): {err}")

    traj_payload = {
        "schema": "cofly-trajectory-v1",
        "task_id": spec["task_id"],
        "task_slug": spec["task_slug"],
        "scene": spec["scene"],
        "target": spec["target"],
        "names": spec["names"],
        "hz": HZ,
        "overview_camera": overview,
        "events": events,
        "frames": frames,
    }
    metrics = evaluate(spec, traj_payload)
    if not metrics["success"]:
        write_json(out_dir / "failed_metrics.json", metrics)
        raise RuntimeError(f"Episode failed evaluation: checks={json.dumps(metrics['checks'])}")

    out_dir.mkdir(parents=True, exist_ok=True)
    write_json(out_dir / "metrics.json", metrics)
    write_json(out_dir / "trajectory.json", traj_payload)
    shutil.move(str(tmp_mp4), str(out_dir / "demo_video.mp4"))
    return metrics
