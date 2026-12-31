"""Privileged SimpleFlight controller, synchronized 4-drone sensors, and 6-stream episode writer for L1-3."""
from contextlib import ExitStack
import json
import math
import shutil

import cosysairsim as air
import cv2
import numpy as np

from task import (
    CAMERA_HFOV_DEG,
    CAMERA_PITCH_DEG,
    NAMES,
    ORBIT_RADIUS_M,
    ORBIT_Z_NED_M,
    PHASE_ORDER,
    RING_START_AZ_DEG,
    STAGING_POLAR,
    evaluate,
    frame_geometry,
    inward_yaw_deg,
    ring_point_ned,
    write_json,
)
from image_capture import ImageCapture
from landmark_framing import quaternion, wrap, xyz
from runtime import CameraRig, VideoSink, apply_collection_lighting

HZ = 20
STEP = 1.0 / HZ
MAX_SPEED_MPS = 5.0

T_INIT_HOLD = 0.50
T_DEPLOY = 10.00
T_ENTRY_HOLD = 1.50
T_ORBIT = 24.00
T_ORBIT_RAMP = 3.50
T_FINAL_HOLD = 3.00
TARGET_COMMAND_ANGLE_DEG = 361.5

DEPLOY_END_S = T_INIT_HOLD + T_DEPLOY
ORBIT_START_S = DEPLOY_END_S + T_ENTRY_HOLD
ORBIT_END_S = ORBIT_START_S + T_ORBIT
TOTAL_MOTION_S = ORBIT_END_S + T_FINAL_HOLD

STREAM_SIZES = {
    "Drone1": (1280, 720),
    "Drone2": (1280, 720),
    "Drone3": (1280, 720),
    "Drone4": (1280, 720),
    "overview": (1280, 720),
    "demo": (1920, 1080),
}

# Overview camera positioned in the open West glade framing the full 12m tower and 360-deg orbit ring.
OVERVIEW_EYE_NED_M = [23.5, 1.5, -18.5]
OVERVIEW_LOOK_NED_M = [46.0, 14.0, -7.8]
OVERVIEW_HFOV_DEG = 72.0


def _min_jerk(u):
    u = min(1.0, max(0.0, u))
    return u * u * u * (10.0 - 15.0 * u + 6.0 * u * u)


def _min_jerk_integral(u):
    """Exact antiderivative of _min_jerk(u) on [0, 1], with value 0.5 at u=1."""
    u = min(1.0, max(0.0, u))
    return u * u * u * u * (2.5 - 3.0 * u + u * u)


def _orbit_angle_at(s):
    """C2 smooth angular trajectory from 0 to TARGET_COMMAND_ANGLE_DEG over [0, T_ORBIT]."""
    if s <= 0.0:
        return 0.0
    if s >= T_ORBIT:
        return TARGET_COMMAND_ANGLE_DEG
    t_const = T_ORBIT - 2.0 * T_ORBIT_RAMP
    omega_0 = TARGET_COMMAND_ANGLE_DEG / (t_const + T_ORBIT_RAMP)
    if s < T_ORBIT_RAMP:
        return omega_0 * T_ORBIT_RAMP * _min_jerk_integral(s / T_ORBIT_RAMP)
    if s <= T_ORBIT_RAMP + t_const:
        return omega_0 * (0.5 * T_ORBIT_RAMP + (s - T_ORBIT_RAMP))
    rem = T_ORBIT - s
    return TARGET_COMMAND_ANGLE_DEG - omega_0 * T_ORBIT_RAMP * _min_jerk_integral(rem / T_ORBIT_RAMP)


def trajectory_state_at(t):
    """Return (phase_tag, orbit_angle_deg, segment_label, active_milestone) at simulation time t."""
    if t <= T_INIT_HOLD:
        return "staging", 0.0, "1. INITIAL GLADE STAGING", "initial_staging"
    if t <= DEPLOY_END_S:
        return "deploy", 0.0, "2. RING DEPLOYMENT (90 DEG)", "ring_deployment"
    if t <= ORBIT_START_S:
        return "entry_hold", 0.0, "2. STABILIZE ON RING", "ring_deployment"
    if t <= ORBIT_END_S:
        ang = _orbit_angle_at(t - ORBIT_START_S)
        if ang < 90.0:
            ms = "orbit_90deg"
        elif ang < 180.0:
            ms = "orbit_180deg"
        elif ang < 270.0:
            ms = "orbit_270deg"
        else:
            ms = "orbit_360deg_hold"
        return "orbit", ang, f"3. CCW RING ORBIT ({ang:05.1f} deg)", ms
    return "hold", TARGET_COMMAND_ANGLE_DEG, "4. 360 DEG TERMINAL HOLD", "orbit_360deg_hold"


def reference_pose(task, name, t):
    """Smooth 3D NED reference position and inward yaw (deg) for drone `name` at time `t`."""
    target_2d = task["target"]["target_2d_ned_m"]
    z_ned = task["parameters"]["orbit_z_ned_m"]
    r_orb = task["parameters"]["orbit_radius_m"]
    r0, az0 = STAGING_POLAR[name]
    az_ring = RING_START_AZ_DEG[name]

    if t <= T_INIT_HOLD:
        r, az = r0, az0
    elif t <= DEPLOY_END_S:
        s = (t - T_INIT_HOLD) / T_DEPLOY
        # Pull Drone1/2/3 onto the clear R=8.0m ring early (avoiding outer oaks at +120..+150 deg)
        # while keeping Drone4 outside until Drone3 sweeps ahead, ensuring wide separation.
        r_frac = 0.70 if name == "Drone4" else 0.35
        u_r = _min_jerk(min(1.0, s / r_frac))
        u_az = _min_jerk(s)
        r = r0 + u_r * (r_orb - r0)
        d_az = az_ring - az0
        if name == "Drone3":
            # Route Drone3 counterclockwise (-158 -> -90 -> 0) outside the tower core.
            d_az = (az_ring - az0) % 360.0
        az = wrap(az0 + u_az * d_az)
    elif t <= ORBIT_START_S:
        r, az = r_orb, az_ring
    elif t <= ORBIT_END_S:
        ang = _orbit_angle_at(t - ORBIT_START_S)
        r, az = r_orb, wrap(az_ring - ang)
    else:
        r, az = r_orb, wrap(az_ring - TARGET_COMMAND_ANGLE_DEG)

    pos = ring_point_ned(target_2d, r, az, z_ned)
    yaw_deg = wrap(inward_yaw_deg(target_2d, pos[:2]))
    return np.array(pos, dtype=float), yaw_deg


def observations(client, spawn_origins):
    agents = {}
    stamps = []
    for name in NAMES:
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
        raise RuntimeError(f"Unsynchronized 4-drone state: {stamps}")
    return stamps[0], agents


def command(client, task, agents, t):
    eps = 0.005
    for name, state in agents.items():
        target, yaw = reference_pose(task, name, t)
        nxt, _ = reference_pose(task, name, t + eps)
        prv, _ = reference_pose(task, name, max(0.0, t - eps))
        denom = (t + eps) - max(0.0, t - eps)
        feedforward = (nxt - prv) / denom
        pos = np.array(state["position_world_ned_m"], dtype=float)
        vel = np.array(state["velocity_world_ned_mps"], dtype=float)
        delta = target - pos
        velocity = feedforward + 3.20 * delta - 0.45 * (vel - feedforward)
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


def overview_camera_spec():
    eye = list(OVERVIEW_EYE_NED_M)
    look = list(OVERVIEW_LOOK_NED_M)
    dx, dy, dz = (v - p for p, v in zip(eye, look))
    pitch = -math.atan2(dz, math.hypot(dx, dy))
    yaw = math.atan2(dy, dx)
    cy, sy = math.cos(yaw / 2.0), math.sin(yaw / 2.0)
    cp, sp = math.cos(pitch / 2.0), math.sin(pitch / 2.0)
    return {
        "position_world_ned_m": eye,
        "quaternion_xyzw": [-sy * sp, cy * sp, sy * cp, cy * cp],
        "hfov_deg": OVERVIEW_HFOV_DEG,
        "size_px": [1280, 720],
    }


def cameras(client, spawn_origins):
    pitch = math.radians(CAMERA_PITCH_DEG)
    for n in NAMES:
        client.simSetCameraPose(
            "0",
            air.Pose(air.Vector3r(), air.Quaternionr(0.0, math.sin(pitch / 2.0), 0.0, math.cos(pitch / 2.0))),
            vehicle_name=n,
        )
        client.simSetCameraFov("0", CAMERA_HFOV_DEG, vehicle_name=n)
    rig = CameraRig(client, spawn_origins)
    eye = list(OVERVIEW_EYE_NED_M)
    look = list(OVERVIEW_LOOK_NED_M)
    dx, dy, dz = (v - p for p, v in zip(eye, look))
    rot = air.euler_to_quaternion(0.0, -math.atan2(dz, math.hypot(dx, dy)), math.atan2(dy, dx))
    client.simSetCameraPose(
        "overview",
        air.Pose(air.Vector3r(*(np.array(eye) - np.array(rig.offset))), rot),
        vehicle_name="Drone1",
    )
    client.simSetCameraFov("overview", OVERVIEW_HFOV_DEG, vehicle_name="Drone1")
    readback = client.simGetCameraInfo("overview", vehicle_name="Drone1")
    overview = {
        "position_world_ned_m": [h + p for h, p in zip(spawn_origins["Drone1"], xyz(readback.pose.position))],
        "quaternion_xyzw": quaternion(readback.pose.orientation),
        "hfov_deg": float(readback.fov),
        "size_px": [1280, 720],
    }
    for n in NAMES:
        if abs(client.simGetCameraInfo("0", vehicle_name=n).fov - CAMERA_HFOV_DEG) > 0.05:
            raise RuntimeError(f"{n} forward camera does not have configured FOV {CAMERA_HFOV_DEG}")
    return ImageCapture(client, NAMES, mode="batch"), overview


def read_images(capture, spawn_origins, agents, stamp):
    _, channels, responses, _, _ = next(capture.groups())
    images = {}
    for (name, _), response in zip(channels, responses):
        if response.time_stamp != stamp:
            raise RuntimeError(f"{name} state/image stamp mismatch: {stamp} vs. {response.time_stamp}")
        buf = response.image_data_uint8
        images[name] = np.frombuffer(buf, np.uint8).reshape((response.height, response.width, 3))
        if name in agents:
            home = spawn_origins[name]
            agents[name]["camera"] = {
                "position_world_ned_m": [h + p for h, p in zip(home, xyz(response.camera_position))],
                "quaternion_xyzw": quaternion(response.camera_orientation),
                "hfov_deg": CAMERA_HFOV_DEG,
                "size_px": [response.width, response.height],
                "simulation_timestamp_ns": response.time_stamp,
            }
    return images


DRONE_COLORS_RGB = {
    "Drone1": (87, 222, 255),
    "Drone2": (52, 211, 153),
    "Drone3": (255, 209, 102),
    "Drone4": (244, 114, 182),
}


def _draw_orbit_minimap(canvas, task, agents, trails_xy, x0, y0, w, h):
    """Draw live top-down XY circular ring orbit mini-map centered on the tower."""
    cv2.rectangle(canvas, (x0, y0), (x0 + w, y0 + h), (22, 27, 35), -1)
    cv2.rectangle(canvas, (x0, y0), (x0 + w, y0 + h), (52, 62, 78), 1)
    font = cv2.FONT_HERSHEY_SIMPLEX
    cv2.putText(canvas, "TOP-DOWN XY RING (+N UP, +E RIGHT)", (x0 + 10, y0 + 19), font, 0.42,
                (176, 188, 204), 1, cv2.LINE_AA)

    t2d = task["target"]["target_2d_ned_m"]
    r_orb = task["parameters"]["orbit_radius_m"]
    pad_l, pad_r, pad_t, pad_b = 18, 18, 28, 12
    # dN in [-17.5, +11.0], dE in [-11.5, +11.5]
    scale = min((w - pad_l - pad_r) / 23.5, (h - pad_t - pad_b) / 28.5)
    cx = x0 + pad_l + 0.5 * (w - pad_l - pad_r)
    cy = y0 + pad_t + 11.0 * scale

    def to_px(wx, wy):
        dn = wx - t2d[0]
        de = wy - t2d[1]
        return int(round(cx + de * scale)), int(round(cy - dn * scale))

    tc_px = to_px(t2d[0], t2d[1])
    cv2.circle(canvas, tc_px, max(1, int(round(r_orb * scale))), (58, 72, 92), 1, cv2.LINE_AA)
    cv2.line(canvas, (tc_px[0] - int(round(10 * scale)), tc_px[1]),
             (tc_px[0] + int(round(10 * scale)), tc_px[1]), (36, 44, 56), 1)
    cv2.line(canvas, (tc_px[0], tc_px[1] - int(round(10 * scale))),
             (tc_px[0], tc_px[1] + int(round(16 * scale))), (36, 44, 56), 1)

    # Tower 8m x 8m deck footprint
    half_deck = int(round(4.0 * scale))
    cv2.rectangle(canvas, (tc_px[0] - half_deck, tc_px[1] - half_deck),
                  (tc_px[0] + half_deck, tc_px[1] + half_deck), (239, 68, 68), 1)
    cv2.circle(canvas, tc_px, 4, (239, 68, 68), -1, cv2.LINE_AA)
    cv2.putText(canvas, "TOWER", (tc_px[0] + 7, tc_px[1] + 4), font, 0.34, (252, 165, 165), 1, cv2.LINE_AA)

    for n in NAMES:
        pts_list = trails_xy.get(n, [])
        if len(pts_list) >= 2:
            pts = np.array([to_px(px, py) for px, py in pts_list], dtype=np.int32)
            cv2.polylines(canvas, [pts], False, DRONE_COLORS_RGB[n], 1, cv2.LINE_AA)

    live_pts = [to_px(*agents[n]["position_world_ned_m"][:2]) for n in NAMES]
    cv2.polylines(canvas, [np.array(live_pts, dtype=np.int32)], True, (148, 163, 184), 1, cv2.LINE_AA)
    for n, pt in zip(NAMES, live_pts):
        cv2.circle(canvas, pt, 5, DRONE_COLORS_RGB[n], -1, cv2.LINE_AA)
        cv2.putText(canvas, n[-1], (pt[0] + 7, pt[1] + 4), font, 0.38, DRONE_COLORS_RGB[n], 1, cv2.LINE_AA)


def demo_view(images, task, agents, elapsed, reached_phases, *,
              mean_orbit_deg=0.0, min_orbit_deg=0.0, hold_s=0.0, trails_xy=None, active_milestone=""):
    """5-view 1920x1080 RGB composite: native 720p overview + 4x 352x198 FPVs + live L1-3 HUD."""
    canvas = np.full((1080, 1920, 3), [18, 22, 28], np.uint8)
    font = cv2.FONT_HERSHEY_SIMPLEX
    _, _, seg_label, traj_ms = trajectory_state_at(elapsed)
    banner_ms = active_milestone or traj_ms
    hold_target = task["criteria"]["joint_hold_s"]
    all_done = len(reached_phases) == len(PHASE_ORDER)
    if traj_ms in ("orbit_90deg", "orbit_180deg", "orbit_270deg", "orbit_360deg_hold") and not (all_done and hold_s > 0.0):
        seg_label = f"3. CCW RING ORBIT ({mean_orbit_deg:05.1f} deg)"
    status_text = (
        f"360 ORBIT HOLD  {hold_s:04.2f}s / {hold_target:.1f}s"
        if (all_done and hold_s > 0.0) else seg_label
    )
    status_color = (52, 211, 153) if (all_done and hold_s > 0.0) else (255, 209, 102)

    # Top header bar (0..44)
    cv2.rectangle(canvas, (0, 0), (1920, 44), (26, 32, 42), -1)
    cv2.putText(canvas, "COFLY-S  |  L1-3 TOWER 360 RING ORBIT INSPECTION",
                (20, 30), font, 0.68, (242, 245, 248), 2, cv2.LINE_AA)
    cv2.putText(canvas, status_text, (1120, 30), font, 0.62, status_color, 2, cv2.LINE_AA)
    cv2.putText(canvas, f"t = {elapsed:05.2f} s", (1745, 30), font, 0.68, (226, 232, 240), 2, cv2.LINE_AA)

    # Left main panel: native 1280x720 overview (x=0..1280, y=44..764)
    overview_img = images["overview"]
    if overview_img.shape[:2] != (720, 1280):
        overview_img = cv2.resize(overview_img, (1280, 720), interpolation=cv2.INTER_AREA)
    canvas[44:764, 0:1280] = overview_img
    cv2.rectangle(canvas, (14, 56), (510, 88), (18, 22, 28), -1)
    cv2.putText(canvas, "OVERVIEW  /  FOREST TOWER (46, 14) 4-DRONE RING", (24, 79), font, 0.52,
                (235, 240, 245), 1, cv2.LINE_AA)

    # Right column: 4 stacked 352x198 FPVs + 288x198 telemetry strips (y=44..948)
    cv2.line(canvas, (1280, 44), (1280, 1080), (48, 58, 72), 2)
    geom = frame_geometry(task, agents)
    drone_rows = (
        ("Drone1", "RING SLOT 1", 44, DRONE_COLORS_RGB["Drone1"]),
        ("Drone2", "RING SLOT 2", 270, DRONE_COLORS_RGB["Drone2"]),
        ("Drone3", "RING SLOT 3", 496, DRONE_COLORS_RGB["Drone3"]),
        ("Drone4", "RING SLOT 4", 722, DRONE_COLORS_RGB["Drone4"]),
    )
    for name, role, y0, accent in drone_rows:
        cv2.rectangle(canvas, (1280, y0), (1920, y0 + 24), (26, 32, 42), -1)
        cv2.rectangle(canvas, (1280, y0), (1286, y0 + 24), accent, -1)
        cv2.putText(canvas, f"{name}  /  {role} (FPV -6d)", (1296, y0 + 17), font, 0.48, accent, 1, cv2.LINE_AA)
        fpv = cv2.resize(images[name], (352, 198), interpolation=cv2.INTER_AREA)
        canvas[y0 + 24:y0 + 222, 1280:1632] = fpv

        cv2.rectangle(canvas, (1632, y0 + 24), (1920, y0 + 222), (22, 27, 35), -1)
        r_d = geom["radii_m"][name]
        r_err = geom["radius_errors_m"][name]
        az = geom["azimuths_ned_deg"][name]
        spd = geom["speeds_mps"][name]
        yerr = geom["heading_errors_deg"][name]
        seen = geom["target_in_frame"][name]
        agl = geom["agls_m"][name]
        col_flag = agents[name]["collision"] and agl > task["criteria"]["ground_contact_margin_m"]
        strip = [
            (f"R: {r_d:5.2f}m (e={r_err:.2f}m)", (52, 211, 153) if r_err <= 0.60 else (255, 209, 102)),
            (f"Az: {az:+6.1f}d  Spd: {spd:4.2f}m/s", (203, 213, 225)),
            (f"Z: {agents[name]['position_world_ned_m'][2]:6.2f}m  AGL: {agl:4.1f}m", accent),
            (f"YawE: {yerr:4.1f}d  View: {'IN' if seen else 'OUT'}",
             (52, 211, 153) if (yerr <= 15.0 and seen) else (255, 209, 102)),
            (f"Collision: {'YES' if col_flag else '0'}",
             (248, 113, 113) if col_flag else (52, 211, 153)),
        ]
        for idx, (txt, col) in enumerate(strip):
            cv2.putText(canvas, txt, (1642, y0 + 54 + idx * 36), font, 0.45, col, 1, cv2.LINE_AA)

    # Bottom-left panel (x=0..1280, y=764..1080)
    cv2.line(canvas, (0, 764), (1280, 764), (48, 58, 72), 2)
    pill_specs = (
        ("initial_staging", "1. STAGING"),
        ("ring_deployment", "2. RING DEPLOY"),
        ("orbit_90deg", "3. 90 DEG"),
        ("orbit_180deg", "4. 180 DEG"),
        ("orbit_270deg", "5. 270 DEG"),
        ("orbit_360deg_hold", "6. 360+HOLD"),
    )
    pill_w = 198
    for idx, (key, title) in enumerate(pill_specs):
        px = 18 + idx * (pill_w + 11)
        py = 776
        done = key in reached_phases
        active = (not done) and (banner_ms == key)
        bg = (24, 62, 50) if done else ((58, 48, 24) if active else (26, 32, 42))
        border = (52, 211, 153) if done else ((255, 209, 102) if active else (56, 66, 82))
        cv2.rectangle(canvas, (px, py), (px + pill_w, py + 48), bg, -1)
        cv2.rectangle(canvas, (px, py), (px + pill_w, py + 48), border, 2)
        tag = f"OK {reached_phases[key]['t_s']:.1f}s" if done else ("ACTIVE" if active else "WAIT")
        cv2.putText(canvas, title, (px + 10, py + 21), font, 0.45, (240, 244, 248), 1, cv2.LINE_AA)
        cv2.putText(canvas, tag, (px + 10, py + 40), font, 0.40, border, 1, cv2.LINE_AA)

    _draw_orbit_minimap(canvas, task, agents, trails_xy or {}, 18, 836, 460, 230)

    # Ring Orbit Telemetry Card (x=494..1264, y=836..1066)
    cv2.rectangle(canvas, (494, 836), (1264, 1066), (26, 32, 42), -1)
    cv2.rectangle(canvas, (494, 836), (1264, 840), (87, 222, 255), -1)
    airborne_col = any(
        agents[n]["collision"] and geom["agls_m"][n] > task["criteria"]["ground_contact_margin_m"]
        for n in NAMES
    )
    gaps_txt = ", ".join(f"{g:.1f}" for g in geom["adjacent_gaps_deg"])
    info_lines = [
        ("RING ORBIT & ANGULAR SPACING TELEMETRY", (87, 222, 255), 0.54, 2),
        (f"CCW Orbit: mean {mean_orbit_deg:5.1f}d  min {min_orbit_deg:5.1f}d / 360.0d   |   Max R Err: {geom['max_radius_error_m']:.2f}m (lim 0.60m)",
         (226, 232, 240), 0.45, 1),
        (f"Adj Gaps: [{gaps_txt}] deg   |   Max Spacing Err: {geom['max_angular_spacing_error_deg']:.1f}d (lim 10.0d)",
         (226, 232, 240), 0.45, 1),
        (f"Max Z Err: {geom['max_z_error_m']:.2f}m   |   Max Yaw Err: {geom['max_heading_error_deg']:.1f}d   |   Tower in 4 FPVs: {'YES' if geom['all_target_in_frame'] else 'NO'}",
         (203, 213, 225), 0.45, 1),
        (f"Min Sep: {geom['min_pair_m']:.2f} m (lim >= 2.5m)   |   Airborne Collisions: {'YES' if airborne_col else '0'}",
         (52, 211, 153) if (geom["min_pair_m"] >= task["criteria"]["min_separation_m"] and not airborne_col)
         else (248, 113, 113), 0.46, 1),
    ]
    for idx, (text, col, scale, thick) in enumerate(info_lines):
        cv2.putText(canvas, text, (510, 872 + idx * 41), font, scale, col, thick, cv2.LINE_AA)

    # Bottom-right summary card (x=1280..1920, y=948..1080)
    cv2.line(canvas, (1280, 948), (1920, 948), (48, 58, 72), 2)
    cv2.rectangle(canvas, (1296, 956), (1904, 1068), (26, 32, 42), -1)
    cv2.rectangle(canvas, (1296, 956), (1904, 960), (52, 211, 153), -1)
    t2d = task["target"]["target_2d_ned_m"]
    summary = [
        (f"TASK: {task['id']} ({task['level']})  |  {len(reached_phases)}/{len(PHASE_ORDER)} MILESTONES PASSED",
         (52, 211, 153), 0.50, 2),
        (f"Target: Forest Tower ({t2d[0]:.1f}, {t2d[1]:.1f})  |  R={ORBIT_RADIUS_M:.1f}m  Z={ORBIT_Z_NED_M:.1f}m",
         (203, 213, 225), 0.42, 1),
        (f"Terminal Hold: {hold_s:.2f}s / {hold_target:.1f}s   |   4-Drone Ring Orbit  |  UE 5.8.3",
         status_color, 0.43, 1),
    ]
    for idx, (text, col, scale, thick) in enumerate(summary):
        cv2.putText(canvas, text, (1310, 986 + idx * 33), font, scale, col, thick, cv2.LINE_AA)
    return canvas


def capture(client, task, work, spawn_origins):
    episode = work / "episode"
    episode.mkdir()
    write_json(episode / "task.json", task)
    client.simPause(True)
    client.reset()
    client.simPause(True)
    apply_collection_lighting(client, {"scene_id": "forest", "capture": {}})
    for setting in ("r.MotionBlurQuality 0", "r.DepthOfFieldQuality 0", "r.LensFlareQuality 0"):
        client.simRunConsoleCommand(setting)

    for name in NAMES:
        client.enableApiControl(True, vehicle_name=name)
        if not client.armDisarm(True, vehicle_name=name):
            raise RuntimeError(f"Failed to arm {name}")

    sensor, overview = cameras(client, spawn_origins)
    write_json(episode / "overview-camera.json", overview)
    for step in range(20):
        stamp, agents = observations(client, spawn_origins)
        command(client, task, agents, 0.0)
        if step in (0, 10, 19):
            read_images(sensor, spawn_origins, agents, stamp)
        client.simContinueForTime(STEP)

    frames = []
    reached_phases = {}
    phase_idx = 0
    arrived = False
    prev_az = {}
    cum_deg = dict.fromkeys(NAMES, 0.0)
    hold_since = None
    trails_xy = {n: [] for n in NAMES}
    c = task["criteria"]
    max_frames = int((TOTAL_MOTION_S + 2.5) * HZ)

    with ExitStack() as stack:
        trajectory = stack.enter_context((episode / "trajectory.jsonl").open("w", buffering=1, encoding="utf-8"))
        sinks = {}
        for name, size in STREAM_SIZES.items():
            sinks[name] = VideoSink(episode / "video" / name, *size, nominal_hz=HZ)
            stack.callback(sinks[name].close)

        for index in range(max_frames):
            stamp, agents = observations(client, spawn_origins)
            if not frames:
                zero = stamp
            t = (stamp - zero) / 1e9
            images = read_images(sensor, spawn_origins, agents, stamp)

            geom = frame_geometry(task, agents)
            for n in NAMES:
                trails_xy[n].append(agents[n]["position_world_ned_m"][:2])
                if agents[n]["collision"] and geom["agls_m"][n] > c["ground_contact_margin_m"]:
                    raise RuntimeError(f"Airborne collision for {n} at t={t:.2f}s: {agents[n]}")

            z_ok = geom["max_z_error_m"] <= c["altitude_error_m"]
            heading_ok = geom["max_heading_error_deg"] <= c["heading_error_deg"]

            if index == 0:
                start_pos_err = max(
                    math.dist(agents[n]["position_world_ned_m"], task["milestones"]["initial_staging"][n]["world_ned_m"])
                    for n in NAMES
                )
                if not (
                    start_pos_err <= c["start_pos_error_m"]
                    and geom["max_speed_mps"] <= c["start_speed_mps"]
                    and z_ok
                    and heading_ok
                ):
                    raise RuntimeError(f"Initial staging rejected (err={start_pos_err:.3f}m): {geom}")
                reached_phases["initial_staging"] = {"frame": index, "t_s": t}
                phase_idx = 1
                print(f"Reached initial_staging at frame {index} (t={t:.2f}s)", flush=True)

            if not arrived and phase_idx == 1:
                if (
                    geom["max_radius_error_m"] <= c["entry_radius_error_m"]
                    and geom["max_angular_spacing_error_deg"] <= c["entry_spacing_error_deg"]
                    and geom["max_speed_mps"] <= c["entry_speed_mps"]
                    and z_ok
                    and heading_ok
                ):
                    arrived = True
                    prev_az = dict(geom["azimuths_ned_deg"])
                    reached_phases["ring_deployment"] = {"frame": index, "t_s": t}
                    phase_idx = 2
                    print(f"Reached ring_deployment at frame {index} (t={t:.2f}s)", flush=True)

            hold_s = 0.0
            if arrived:
                for name in NAMES:
                    d_az = wrap(geom["azimuths_ned_deg"][name] - prev_az[name])
                    prev_az[name] = geom["azimuths_ned_deg"][name]
                    cum_deg[name] += -d_az
                min_orb = min(cum_deg.values())
                mean_orb = sum(cum_deg.values()) / len(NAMES)
                orbit_geom_ok = (
                    geom["max_radius_error_m"] <= c["orbit_radius_error_m"]
                    and geom["max_angular_spacing_error_deg"] <= c["orbit_spacing_error_deg"]
                    and z_ok
                    and heading_ok
                )
                for ms, thresh in (("orbit_90deg", 90.0), ("orbit_180deg", 180.0), ("orbit_270deg", 270.0)):
                    if phase_idx < len(PHASE_ORDER) and PHASE_ORDER[phase_idx] == ms:
                        if min_orb >= thresh - 1e-6 and orbit_geom_ok:
                            reached_phases[ms] = {"frame": index, "t_s": t}
                            phase_idx += 1
                            print(f"Reached {ms} at frame {index} (t={t:.2f}s, min_ang={min_orb:.1f}deg)", flush=True)

                terminal_ok = (
                    all((c["min_orbit_angle_deg"] - 1e-6) <= v <= c["max_orbit_angle_deg"] for v in cum_deg.values())
                    and geom["max_radius_error_m"] <= c["entry_radius_error_m"]
                    and geom["max_angular_spacing_error_deg"] <= c["orbit_spacing_error_deg"]
                    and z_ok
                    and heading_ok
                    and geom["max_speed_mps"] <= c["max_hold_speed_mps"]
                )
                if phase_idx == 5 and terminal_ok:
                    reached_phases["orbit_360deg_hold"] = {"frame": index, "t_s": t}
                    phase_idx = 6
                    print(f"Reached orbit_360deg_hold at frame {index} (t={t:.2f}s, min_ang={min_orb:.1f}deg)", flush=True)
                hold_since = (hold_since if hold_since is not None else t) if (phase_idx == 6 and terminal_ok) else None
                hold_s = (t - hold_since) if hold_since is not None else 0.0
            else:
                min_orb = 0.0
                mean_orb = 0.0

            active_ms = PHASE_ORDER[phase_idx] if phase_idx < len(PHASE_ORDER) else "orbit_360deg_hold"
            images["demo"] = demo_view(
                images, task, agents, t, reached_phases,
                mean_orbit_deg=mean_orb, min_orbit_deg=min_orb, hold_s=hold_s,
                trails_xy=trails_xy, active_milestone=active_ms,
            )
            for name, image in images.items():
                sinks[name].add(image.tobytes(), stamp, zero, raw_rgb=True)

            command(client, task, agents, t)
            frame = {"frame": index, "simulation_timestamp_ns": stamp, "t_s": t, "agents": agents}
            trajectory.write(json.dumps(frame, allow_nan=False, separators=(",", ":")) + "\n")
            frames.append(frame)

            if index % 40 == 0:
                print(
                    f"Frame {index:3}  sim {t:5.2f} s  ang {mean_orb:5.1f} deg  "
                    f"r_err {geom['max_radius_error_m']:4.2f} m  sp_err {geom['max_angular_spacing_error_deg']:4.1f} deg  "
                    f"hold {hold_s:4.2f} s",
                    flush=True,
                )
            if phase_idx == len(PHASE_ORDER) and hold_since is not None and hold_s >= c["joint_hold_s"] + 0.25:
                break
            client.simContinueForTime(STEP)

    result = evaluate(task, frames)
    write_json(episode / "success.json", result)
    if not result["success"]:
        raise RuntimeError(f"Episode failed. See {episode / 'success.json'}")
    shutil.copy(work / "airsim-settings.json", episode)
    print(
        f"L1-3 PASS: {len(frames)} frames, duration {result['duration_s']:.2f} s, "
        f"min orbit {result['min_orbit_angle_deg']:.2f} deg, "
        f"max r_err {result['max_orbit_radius_error_m']:.3f} m, "
        f"max spacing err {result['max_angular_spacing_error_deg']:.2f} deg, "
        f"min sep {result['min_separation_m']:.2f} m",
        flush=True,
    )
