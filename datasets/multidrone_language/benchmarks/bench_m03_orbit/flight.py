"""Privileged SimpleFlight controller, synchronized 3-drone sensors, and 5-stream episode writer for M03."""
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
    ENTRY_AZIMUTH_NED_DEG,
    NAMES,
    ORBIT_ALTITUDE_AGL_M,
    ORBIT_RADIUS_M,
    PHASE_ORDER,
    START_RADIUS_M,
    body_slot_to_ned,
    evaluate,
    frame_geometry,
    inward_yaw_deg,
    orbit_center_ned,
    write_json,
)
from image_capture import ImageCapture
from landmark_framing import quaternion, wrap, xyz
from runtime import CameraRig, VideoSink

HZ = 20
STEP = 1.0 / HZ
MAX_SPEED_MPS = 3.6

T_INIT_HOLD = 0.50
T_APPROACH = 5.60
T_ENTRY_HOLD = 1.40
T_ORBIT = 28.00
T_ORBIT_RAMP = 3.20
T_FINAL_HOLD = 1.80
TARGET_COMMAND_ANGLE_DEG = 360.6

TOTAL_MOTION_S = T_INIT_HOLD + T_APPROACH + T_ENTRY_HOLD + T_ORBIT + T_FINAL_HOLD
ORBIT_START_S = T_INIT_HOLD + T_APPROACH + T_ENTRY_HOLD
ORBIT_END_S = ORBIT_START_S + T_ORBIT

STREAM_SIZES = {
    "Drone1": (1280, 720),
    "Drone2": (1280, 720),
    "Drone3": (1280, 720),
    "overview": (1280, 720),
    "demo": (1920, 1080),
}

# Overview camera relative to target 2D center (x_T, y_T, ground_z), verified to frame entire start+orbit.
OVERVIEW_EYE_REL_TARGET_M = [-23.0, -12.0, 23.0]
OVERVIEW_LOOK_REL_TARGET_M = [-2.5, 0.0, 2.0]
OVERVIEW_HFOV_DEG = 78.0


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
    """Return (radius_m, orbit_angle_deg, segment_label, active_milestone) at simulation time t."""
    if t <= T_INIT_HOLD:
        return START_RADIUS_M, 0.0, "1. INITIAL LINE ABREAST", "initial_formation"
    t1 = T_INIT_HOLD + T_APPROACH
    if t <= t1:
        blend = _min_jerk((t - T_INIT_HOLD) / T_APPROACH)
        r = START_RADIUS_M + blend * (ORBIT_RADIUS_M - START_RADIUS_M)
        return r, 0.0, "2. APPROACH ORBIT ENTRY", "approach_orbit_entry"
    if t <= ORBIT_START_S:
        return ORBIT_RADIUS_M, 0.0, "2. STABILIZE AT ENTRY", "approach_orbit_entry"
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
        return ORBIT_RADIUS_M, ang, f"3. CCW RIGID ORBIT ({ang:05.1f} deg)", ms
    return ORBIT_RADIUS_M, TARGET_COMMAND_ANGLE_DEG, "4. 360 DEG TERMINAL HOLD", "orbit_360deg_hold"


def reference_pose(task, name, t):
    """Smooth 3D NED reference position and inward yaw (deg) for drone `name` at time `t`."""
    r, ang, _, _ = trajectory_state_at(t)
    target_2d = task["target"]["target_2d_ned_m"]
    ground_z = task["site"]["ground_z_ned_m"]
    center = orbit_center_ned(
        target_2d,
        ground_z,
        r,
        ang,
        entry_az_ned_deg=task["site"]["entry_azimuth_ned_deg"],
        agl_m=task["parameters"]["orbit_altitude_agl_m"],
    )
    yaw_deg = wrap(inward_yaw_deg(target_2d, center[:2]))
    pos = body_slot_to_ned(center, yaw_deg, task["formation"]["slots_body_m"][name])
    return np.array(pos, dtype=float), yaw_deg


def reference(task, name, t):
    pos, _ = reference_pose(task, name, t)
    return pos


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
        raise RuntimeError(f"Unsynchronized 3-drone state: {stamps}")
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
        velocity = feedforward + 2.20 * delta - 0.45 * (vel - feedforward)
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


def _rel_target_to_ned(task, rel):
    t2d = task["target"]["target_2d_ned_m"]
    gz = task["site"]["ground_z_ned_m"]
    return [t2d[0] + rel[0], t2d[1] + rel[1], gz - rel[2]]


def overview_camera_spec(task):
    eye = _rel_target_to_ned(task, OVERVIEW_EYE_REL_TARGET_M)
    look = _rel_target_to_ned(task, OVERVIEW_LOOK_REL_TARGET_M)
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
        "eye_rel_target_m": list(OVERVIEW_EYE_REL_TARGET_M),
        "look_rel_target_m": list(OVERVIEW_LOOK_REL_TARGET_M),
    }


def cameras(client, task, spawn_origins):
    pitch = math.radians(CAMERA_PITCH_DEG)
    for n in NAMES:
        client.simSetCameraPose(
            "0",
            air.Pose(air.Vector3r(), air.Quaternionr(0.0, math.sin(pitch / 2.0), 0.0, math.cos(pitch / 2.0))),
            vehicle_name=n,
        )
        client.simSetCameraFov("0", CAMERA_HFOV_DEG, vehicle_name=n)
    rig = CameraRig(client, spawn_origins)
    eye = _rel_target_to_ned(task, OVERVIEW_EYE_REL_TARGET_M)
    look = _rel_target_to_ned(task, OVERVIEW_LOOK_REL_TARGET_M)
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


def _draw_orbit_minimap(canvas, task, agents, trail_xy, x0, y0, w, h):
    """Draw live top-down XY orbit mini-map centered on target 2D coordinates."""
    cv2.rectangle(canvas, (x0, y0), (x0 + w, y0 + h), (22, 27, 35), -1)
    cv2.rectangle(canvas, (x0, y0), (x0 + w, y0 + h), (52, 62, 78), 1)
    font = cv2.FONT_HERSHEY_SIMPLEX
    cv2.putText(canvas, "TOP-DOWN XY ORBIT (+N UP, +E RIGHT)", (x0 + 10, y0 + 19), font, 0.42,
                (176, 188, 204), 1, cv2.LINE_AA)

    # Map relative to target_2d: dN in [-17.5, +11.5], dE in [-12.0, +12.0]
    t2d = task["target"]["target_2d_ned_m"]
    r_orb = task["parameters"]["orbit_radius_m"]
    pad_l, pad_r, pad_t, pad_b = 18, 18, 28, 14
    # In screen coords: x -> East (dE), y -> -North (-dN) so North is UP and CCW is visually CCW!
    scale = min((w - pad_l - pad_r) / 24.0, (h - pad_t - pad_b) / 28.5)
    cx = x0 + pad_l + 0.5 * (w - pad_l - pad_r)
    cy = y0 + pad_t + 11.2 * scale

    def to_px(wx, wy):
        dn = wx - t2d[0]
        de = wy - t2d[1]
        return int(round(cx + de * scale)), int(round(cy - dn * scale))

    tc_px = to_px(t2d[0], t2d[1])
    # Orbit reference ring R=7.5m
    cv2.circle(canvas, tc_px, max(1, int(round(r_orb * scale))), (58, 72, 92), 1, cv2.LINE_AA)
    cv2.line(canvas, (tc_px[0] - int(round(10 * scale)), tc_px[1]),
             (tc_px[0] + int(round(10 * scale)), tc_px[1]), (36, 44, 56), 1)
    cv2.line(canvas, (tc_px[0], tc_px[1] - int(round(10 * scale))),
             (tc_px[0], tc_px[1] + int(round(15 * scale))), (36, 44, 56), 1)

    # Target marker (Red Sedan)
    cv2.circle(canvas, tc_px, 6, (239, 68, 68), -1, cv2.LINE_AA)
    cv2.circle(canvas, tc_px, 8, (254, 202, 202), 1, cv2.LINE_AA)
    cv2.putText(canvas, "TARGET", (tc_px[0] + 10, tc_px[1] + 4), font, 0.36, (252, 165, 165), 1, cv2.LINE_AA)

    # Centroid trail
    if len(trail_xy) >= 2:
        pts = np.array([to_px(px, py) for px, py in trail_xy], dtype=np.int32)
        cv2.polylines(canvas, [pts], False, (56, 189, 248), 2, cv2.LINE_AA)

    # Live formation line & drone markers
    colors = {"Drone1": (87, 222, 255), "Drone2": (52, 211, 153), "Drone3": (255, 209, 102)}
    live_pts = [to_px(*agents[n]["position_world_ned_m"][:2]) for n in NAMES]
    cv2.polylines(canvas, [np.array(live_pts, dtype=np.int32)], False, (203, 213, 225), 2, cv2.LINE_AA)
    for n, pt in zip(NAMES, live_pts):
        cv2.circle(canvas, pt, 5, colors[n], -1, cv2.LINE_AA)
        cv2.putText(canvas, n[-1], (pt[0] + 7, pt[1] + 4), font, 0.39, colors[n], 1, cv2.LINE_AA)


def demo_view(images, task, agents, elapsed, reached_phases, *,
              cum_orbit_deg=0.0, hold_s=0.0, trail_xy=(), active_milestone=""):
    """4-panel 1920x1080 RGB composite: native 720p overview + 3x 480x270 FPVs + live M03 orbit HUD."""
    canvas = np.full((1080, 1920, 3), [18, 22, 28], np.uint8)
    font = cv2.FONT_HERSHEY_SIMPLEX
    _, _, seg_label, traj_ms = trajectory_state_at(elapsed)
    banner_ms = active_milestone or traj_ms
    hold_target = task["criteria"]["joint_hold_s"]
    all_done = len(reached_phases) == len(PHASE_ORDER)
    if traj_ms in ("orbit_90deg", "orbit_180deg", "orbit_270deg", "orbit_360deg_hold") and not (all_done and hold_s > 0.0):
        seg_label = f"3. CCW RIGID ORBIT ({cum_orbit_deg:05.1f} deg)"
    status_text = (
        f"360 ORBIT HOLD  {hold_s:04.2f}s / {hold_target:.1f}s"
        if (all_done and hold_s > 0.0) else seg_label
    )
    status_color = (52, 211, 153) if (all_done and hold_s > 0.0) else (255, 209, 102)

    # Top header bar (0..44)
    cv2.rectangle(canvas, (0, 0), (1920, 44), (26, 32, 42), -1)
    cv2.putText(canvas, "SWARM-FLOW  |  M03 3-DRONE FORMATION 2D ORBIT (PRIVILEGED DEMO)",
                (20, 30), font, 0.68, (242, 245, 248), 2, cv2.LINE_AA)
    cv2.putText(canvas, status_text, (1150, 30), font, 0.64, status_color, 2, cv2.LINE_AA)
    cv2.putText(canvas, f"t = {elapsed:05.2f} s", (1745, 30), font, 0.68, (226, 232, 240), 2, cv2.LINE_AA)

    # Left main panel: native 1280x720 overview (x=0..1280, y=44..764)
    overview_img = images["overview"]
    if overview_img.shape[:2] != (720, 1280):
        overview_img = cv2.resize(overview_img, (1280, 720), interpolation=cv2.INTER_AREA)
    canvas[44:764, 0:1280] = overview_img
    cv2.rectangle(canvas, (14, 56), (480, 88), (18, 22, 28), -1)
    cv2.putText(canvas, "OVERVIEW  /  JUNCTION_REDSEDAN 360 ORBIT", (24, 79), font, 0.54,
                (235, 240, 245), 1, cv2.LINE_AA)

    # Right column: 3 stacked 480x270 FPVs + 160x270 telemetry strips (y=44..932)
    cv2.line(canvas, (1280, 44), (1280, 1080), (48, 58, 72), 2)
    geom = frame_geometry(task, agents)
    drone_rows = (
        ("Drone1", "LEFT WING", 44, (87, 222, 255)),
        ("Drone2", "CENTER", 340, (52, 211, 153)),
        ("Drone3", "RIGHT WING", 636, (255, 209, 102)),
    )
    t2d = task["target"]["target_2d_ned_m"]
    for name, role, y0, accent in drone_rows:
        cv2.rectangle(canvas, (1280, y0), (1920, y0 + 26), (26, 32, 42), -1)
        cv2.rectangle(canvas, (1280, y0), (1286, y0 + 26), accent, -1)
        cv2.putText(canvas, f"{name}  /  {role} (FPV -22d)", (1296, y0 + 19), font, 0.50, accent, 1, cv2.LINE_AA)
        fpv = cv2.resize(images[name], (480, 270), interpolation=cv2.INTER_AREA)
        canvas[y0 + 26:y0 + 296, 1280:1760] = fpv

        cv2.rectangle(canvas, (1760, y0 + 26), (1920, y0 + 296), (22, 27, 35), -1)
        pos = agents[name]["position_world_ned_m"]
        r_d = math.hypot(pos[0] - t2d[0], pos[1] - t2d[1])
        agl = geom["agls_m"][name]
        serr = geom["slot_errors_m"][name]
        yerr = geom["heading_errors_deg"][name]
        spd = geom["speeds_mps"][name]
        seen = geom["target_in_frame"][name]
        col_flag = agents[name]["collision"] and agl > task["criteria"]["ground_contact_margin_m"]
        strip = [
            (f"R_t:{r_d:5.2f}m", (226, 232, 240)),
            (f"AGL:{agl:5.2f}m", accent),
            (f"Spd:{spd:4.2f}m/s", (203, 213, 225)),
            (f"Slot:{serr:4.2f}m", (52, 211, 153) if serr <= 0.60 else (255, 209, 102)),
            (f"YawE:{yerr:4.1f}d", (52, 211, 153) if yerr <= 15.0 else (255, 209, 102)),
            (f"View:{'IN' if seen else 'OUT'}", (52, 211, 153) if seen else (248, 113, 113)),
            (f"Col:{'YES' if col_flag else '0'}", (248, 113, 113) if col_flag else (52, 211, 153)),
        ]
        for idx, (txt, col) in enumerate(strip):
            cv2.putText(canvas, txt, (1768, y0 + 58 + idx * 34), font, 0.45, col, 1, cv2.LINE_AA)

    # Bottom-left panel (x=0..1280, y=764..1080): 6-milestone progress bar + XY mini-map + orbit telemetry card
    cv2.line(canvas, (0, 764), (1280, 764), (48, 58, 72), 2)
    pill_specs = (
        ("initial_formation", "1. INITIAL"),
        ("approach_orbit_entry", "2. ENTRY"),
        ("orbit_90deg", "3. 90 DEG"),
        ("orbit_180deg", "4. 180 DEG"),
        ("orbit_270deg", "5. 270 DEG"),
        ("orbit_360deg_hold", "6. 360+HOLD"),
    )
    pill_w = 198
    for idx, (key, title) in enumerate(pill_specs):
        px = 18 + idx * (pill_w + 11)
        py = 778
        done = key in reached_phases
        active = (not done) and (banner_ms == key)
        bg = (24, 62, 50) if done else ((58, 48, 24) if active else (26, 32, 42))
        border = (52, 211, 153) if done else ((255, 209, 102) if active else (56, 66, 82))
        cv2.rectangle(canvas, (px, py), (px + pill_w, py + 48), bg, -1)
        cv2.rectangle(canvas, (px, py), (px + pill_w, py + 48), border, 2)
        tag = f"OK {reached_phases[key]['t_s']:.1f}s" if done else ("ACTIVE" if active else "WAIT")
        cv2.putText(canvas, title, (px + 10, py + 21), font, 0.46, (240, 244, 248), 1, cv2.LINE_AA)
        cv2.putText(canvas, tag, (px + 10, py + 40), font, 0.41, border, 1, cv2.LINE_AA)

    _draw_orbit_minimap(canvas, task, agents, trail_xy, 18, 838, 460, 226)

    # Orbit & Rigidity telemetry card (x=494..1264, y=838..1064)
    cv2.rectangle(canvas, (494, 838), (1264, 1064), (26, 32, 42), -1)
    cv2.rectangle(canvas, (494, 838), (1264, 842), (87, 222, 255), -1)
    airborne_col = any(
        agents[n]["collision"] and geom["agls_m"][n] > task["criteria"]["ground_contact_margin_m"]
        for n in NAMES
    )
    info_lines = [
        ("ORBIT PROGRESS & RIGID FORMATION TELEMETRY", (87, 222, 255), 0.56, 2),
        (f"Orbit Angle (CCW): {cum_orbit_deg:6.1f} / 360.0 deg   |   Centroid Radius: {geom['centroid_radius_m']:5.2f} m (target 7.50 m)",
         (226, 232, 240), 0.46, 1),
        (f"Max Rigid Slot Err: {geom['max_slot_error_m']:4.2f} m (lim 0.60 m)   |   Max Yaw Err: {geom['max_heading_error_deg']:4.1f} deg   |   AGL: {geom['centroid_agl_m']:4.2f} m",
         (226, 232, 240), 0.45, 1),
        (f"Pairwise: D1-D2 {geom['pairwise_m']['Drone1-Drone2']:.2f}m  |  "
         f"D2-D3 {geom['pairwise_m']['Drone2-Drone3']:.2f}m  |  D1-D3 {geom['pairwise_m']['Drone1-Drone3']:.2f}m (line 2.5m)",
         (203, 213, 225), 0.45, 1),
        (f"Min Sep: {geom['min_pair_m']:.2f} m (min 2.0m)   |   Target in all 3 FPVs: {'YES' if geom['all_target_in_frame'] else 'NO'}   |   Collisions: {'YES' if airborne_col else '0'}",
         (52, 211, 153) if (geom["min_pair_m"] >= task["criteria"]["min_separation_m"] and not airborne_col)
         else (248, 113, 113), 0.46, 1),
    ]
    for idx, (text, col, scale, thick) in enumerate(info_lines):
        cv2.putText(canvas, text, (510, 874 + idx * 41), font, scale, col, thick, cv2.LINE_AA)

    # Bottom-right summary card (x=1280..1920, y=932..1080)
    cv2.line(canvas, (1280, 932), (1920, 932), (48, 58, 72), 2)
    cv2.rectangle(canvas, (1296, 944), (1904, 1066), (26, 32, 42), -1)
    cv2.rectangle(canvas, (1296, 944), (1904, 948), (52, 211, 153), -1)
    t2d = task["target"]["target_2d_ned_m"]
    summary = [
        (f"TASK: {task['id']} (L2)  |  {len(reached_phases)}/{len(PHASE_ORDER)} MILESTONES PASSED",
         (52, 211, 153), 0.52, 2),
        (f"Target: {task['target']['label']} ({t2d[0]:.2f}, {t2d[1]:.2f})  |  Gnd Z: {task['site']['ground_z_ned_m']:.2f}m",
         (203, 213, 225), 0.43, 1),
        (f"Terminal Hold: {hold_s:.2f}s / {hold_target:.1f}s   |   3 Drones Line Abreast  |  UE 5.8.3",
         status_color, 0.45, 1),
    ]
    for idx, (text, col, scale, thick) in enumerate(summary):
        cv2.putText(canvas, text, (1310, 976 + idx * 36), font, scale, col, thick, cv2.LINE_AA)
    return canvas


def capture(client, task, work, spawn_origins):
    episode = work / "episode"
    episode.mkdir()
    write_json(episode / "task.json", task)
    client.simPause(True)
    client.reset()
    client.simPause(True)
    client.simSetTimeOfDay(False, "", False, 0.0, 0.1, False)
    for setting in ("r.MotionBlurQuality 0", "r.DepthOfFieldQuality 0", "r.LensFlareQuality 0"):
        client.simRunConsoleCommand(setting)

    for name in NAMES:
        client.enableApiControl(True, vehicle_name=name)
        if not client.armDisarm(True, vehicle_name=name):
            raise RuntimeError(f"Failed to arm {name}")

    sensor, overview = cameras(client, task, spawn_origins)
    write_json(episode / "overview-camera.json", overview)
    # Actively hold starting airborne formation while velocity controller and sensors settle.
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
    prev_az_deg = None
    cum_orbit_deg = 0.0
    hold_since = None
    trail_xy = []
    c = task["criteria"]
    target_r = task["parameters"]["orbit_radius_m"]
    target_agl = task["parameters"]["orbit_altitude_agl_m"]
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
            trail_xy.append(geom["centroid_ned_m"][:2])
            for n in NAMES:
                if agents[n]["collision"] and geom["agls_m"][n] > c["ground_contact_margin_m"]:
                    raise RuntimeError(f"Airborne collision for {n} at t={t:.2f}s: {agents[n]}")

            agl_err = max(abs(a - target_agl) for a in geom["agls_m"].values())
            slot_ok = geom["max_slot_error_m"] <= c["orbit_slot_error_m"]
            spacing_ok = geom["max_spacing_error_m"] <= c["neighbor_spacing_error_m"]
            heading_ok = geom["max_heading_error_deg"] <= c["heading_error_deg"]
            alt_ok = agl_err <= c["altitude_error_m"]

            if index == 0:
                if not (
                    geom["centroid_radius_m"] >= c["start_min_radius_m"]
                    and geom["max_slot_error_m"] <= c["start_slot_error_m"]
                    and agl_err <= c["start_agl_error_m"]
                    and geom["max_speed_mps"] <= c["start_speed_mps"]
                    and heading_ok
                ):
                    raise RuntimeError(f"Initial airborne formation rejected: {geom}")
                reached_phases["initial_formation"] = {"frame": index, "t_s": t}
                phase_idx = 1
                print(f"Reached initial_formation at frame {index} (t={t:.2f}s)", flush=True)

            if not arrived and phase_idx == 1:
                if (
                    abs(geom["centroid_radius_m"] - target_r) <= c["entry_radius_error_m"]
                    and slot_ok and spacing_ok and heading_ok and alt_ok
                ):
                    arrived = True
                    prev_az_deg = geom["azimuth_ned_deg"]
                    reached_phases["approach_orbit_entry"] = {"frame": index, "t_s": t}
                    phase_idx = 2
                    print(f"Reached approach_orbit_entry at frame {index} (t={t:.2f}s)", flush=True)

            hold_s = 0.0
            if arrived:
                d_az = wrap(geom["azimuth_ned_deg"] - prev_az_deg)
                prev_az_deg = geom["azimuth_ned_deg"]
                cum_orbit_deg += -d_az
                orbit_geom_ok = (
                    abs(geom["centroid_radius_m"] - target_r) <= c["orbit_radius_error_m"]
                    and slot_ok and spacing_ok and heading_ok and alt_ok
                )
                for ms, thresh in (("orbit_90deg", 90.0), ("orbit_180deg", 180.0), ("orbit_270deg", 270.0)):
                    if phase_idx < len(PHASE_ORDER) and PHASE_ORDER[phase_idx] == ms:
                        if cum_orbit_deg >= thresh - 1e-6 and orbit_geom_ok:
                            reached_phases[ms] = {"frame": index, "t_s": t}
                            phase_idx += 1
                            print(f"Reached {ms} at frame {index} (t={t:.2f}s, ang={cum_orbit_deg:.1f}deg)", flush=True)

                terminal_ok = (
                    (c["min_orbit_angle_deg"] - 1e-6) <= cum_orbit_deg <= c["max_orbit_angle_deg"]
                    and abs(geom["centroid_radius_m"] - target_r) <= c["entry_radius_error_m"]
                    and slot_ok and spacing_ok and heading_ok and alt_ok
                    and geom["max_speed_mps"] <= c["max_hold_speed_mps"]
                )
                if phase_idx == 5 and terminal_ok:
                    reached_phases["orbit_360deg_hold"] = {"frame": index, "t_s": t}
                    phase_idx = 6
                    print(f"Reached orbit_360deg_hold at frame {index} (t={t:.2f}s, ang={cum_orbit_deg:.1f}deg)", flush=True)
                hold_since = (hold_since if hold_since is not None else t) if (phase_idx == 6 and terminal_ok) else None
                hold_s = (t - hold_since) if hold_since is not None else 0.0

            active_ms = PHASE_ORDER[phase_idx] if phase_idx < len(PHASE_ORDER) else "orbit_360deg_hold"
            images["demo"] = demo_view(
                images, task, agents, t, reached_phases,
                cum_orbit_deg=cum_orbit_deg, hold_s=hold_s,
                trail_xy=trail_xy, active_milestone=active_ms,
            )
            for name, image in images.items():
                sinks[name].add(image.tobytes(), stamp, zero, raw_rgb=True)

            command(client, task, agents, t)
            frame = {"frame": index, "simulation_timestamp_ns": stamp, "t_s": t, "agents": agents}
            trajectory.write(json.dumps(frame, allow_nan=False, separators=(",", ":")) + "\n")
            frames.append(frame)

            if index % 40 == 0:
                print(
                    f"Frame {index:3}  sim {t:5.2f} s  ang {cum_orbit_deg:5.1f} deg  "
                    f"r {geom['centroid_radius_m']:4.2f} m  slot_err {geom['max_slot_error_m']:4.2f} m  "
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
        f"M03 PASS: {len(frames)} frames, duration {result['duration_s']:.2f} s, "
        f"orbit angle {result['cumulative_orbit_angle_deg']:.2f} deg, "
        f"max slot err {result['max_slot_error_m']:.3f} m, min sep {result['min_separation_m']:.2f} m",
        flush=True,
    )
