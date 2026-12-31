"""SimpleFlight controller, synchronized 4-drone capture, and 1080p HUD writer for CoFly-S L2-6."""
import json
import math
from pathlib import Path
import subprocess
import sys

import cosysairsim as air
import cv2
import numpy as np

from evaluator import (
    CAMERA_HFOV_DEG,
    CAMERA_PITCH_DEG,
    DATA,
    FLIGHT_Z_NED_M,
    MOBILE_GROUP,
    NAMES,
    OVERWATCH_GROUP,
    OVERVIEW_CAMERA,
    PHASE_ORDER,
    body_slot_to_ned,
    evaluate,
    frame_geometry,
    inward_yaw_deg,
    ring_point_ned,
    wrap_360,
    write_json,
)

_SERVICE_DIR = DATA / "service"
if _SERVICE_DIR.is_dir() and str(_SERVICE_DIR) not in sys.path:
    sys.path.insert(0, str(_SERVICE_DIR))

from image_capture import ImageCapture  # noqa: E402
from landmark_framing import quaternion, wrap, xyz  # noqa: E402
from runtime import CameraRig  # noqa: E402

HZ = 20
STEP = 1.0 / HZ
MAX_SPEED_MPS = 6.2

T_INIT_HOLD = 0.60
T_DEPLOY = 8.00
T_ENTRY_HOLD = 2.00
T_ORBIT = 17.00
T_ORBIT_RAMP = 4.00
T_ORBIT_END_HOLD = 0.80
T_RETURN = 6.50
T_REJOIN_DESCEND = 2.50
T_FINAL_HOLD = 2.10

DEPLOY_END_S = T_INIT_HOLD + T_DEPLOY
ORBIT_START_S = DEPLOY_END_S + T_ENTRY_HOLD
ORBIT_END_S = ORBIT_START_S + T_ORBIT
RETURN_START_S = ORBIT_END_S + T_ORBIT_END_HOLD
RETURN_END_S = RETURN_START_S + T_RETURN
REJOIN_END_S = RETURN_END_S + T_REJOIN_DESCEND
TOTAL_MOTION_S = REJOIN_END_S + T_FINAL_HOLD

DRONE_COLORS_RGB = {
    "Drone1": (87, 222, 255),
    "Drone2": (52, 211, 153),
    "Drone3": (255, 209, 102),
    "Drone4": (244, 114, 182),
}

DEPLOY_CTRL_NED = {
    "Drone3": [138.0, -21.0, FLIGHT_Z_NED_M],
    "Drone4": [134.0, -26.5, FLIGHT_Z_NED_M],
}
RETURN_CTRL_NED = {
    "Drone3": [133.0, 5.0, FLIGHT_Z_NED_M],
    "Drone4": [139.0, -2.5, FLIGHT_Z_NED_M],
}


def _min_jerk(u):
    u = min(1.0, max(0.0, float(u)))
    return u * u * u * (10.0 - 15.0 * u + 6.0 * u * u)


def _min_jerk_integral(u):
    u = min(1.0, max(0.0, float(u)))
    return u * u * u * u * (2.5 - 3.0 * u + u * u)


def _sweep_angle_at(s, target_arc_deg):
    if s <= 0.0:
        return 0.0
    if s >= T_ORBIT:
        return float(target_arc_deg)
    t_const = T_ORBIT - 2.0 * T_ORBIT_RAMP
    omega = float(target_arc_deg) / (t_const + T_ORBIT_RAMP)
    if s < T_ORBIT_RAMP:
        return omega * T_ORBIT_RAMP * _min_jerk_integral(s / T_ORBIT_RAMP)
    if s <= T_ORBIT_RAMP + t_const:
        return omega * (0.5 * T_ORBIT_RAMP + (s - T_ORBIT_RAMP))
    rem = T_ORBIT - s
    return float(target_arc_deg) - omega * T_ORBIT_RAMP * _min_jerk_integral(rem / T_ORBIT_RAMP)


def _quad_bezier(p0, pc, p1, s):
    om = 1.0 - s
    return np.array(
        [om * om * p0[k] + 2.0 * om * s * pc[k] + s * s * p1[k] for k in range(3)],
        dtype=float,
    )


def _lerp_vec(p0, p1, s):
    return np.array([p0[k] + s * (p1[k] - p0[k]) for k in range(3)], dtype=float)


def _lerp_yaw(y0, y1, s):
    return wrap(y0 + s * wrap(y1 - y0))


def reference_pose(task, name, t):
    """Smooth 3D NED reference position and yaw (deg) for drone `name` at time `t`."""
    site = task["site"]
    orb = task["orbit"]
    p2d = orb["center_2d_ned_m"]
    r_orb = orb["radius_m"]
    z_orb = orb["orbit_z_ned_m"]
    heading_deg = float(site["heading_deg"])

    start_pos = body_slot_to_ned(site["start_center_ned_m"], heading_deg, task["formation"]["slots_body_m"][name])
    rally_pos = body_slot_to_ned(site["rally_center_ned_m"], heading_deg, task["formation"]["slots_body_m"][name])

    if name in OVERWATCH_GROUP:
        ow_pos = site["overlook_slots_ned_m"][name]
        ow_yaw = inward_yaw_deg(p2d, ow_pos[:2])
        if t <= T_INIT_HOLD:
            return np.array(start_pos, dtype=float), heading_deg
        if t <= DEPLOY_END_S:
            s = _min_jerk((t - T_INIT_HOLD) / T_DEPLOY)
            return _lerp_vec(start_pos, ow_pos, s), _lerp_yaw(heading_deg, ow_yaw, s)
        if t <= RETURN_END_S:
            return np.array(ow_pos, dtype=float), ow_yaw
        if t <= REJOIN_END_S:
            s = _min_jerk((t - RETURN_END_S) / T_REJOIN_DESCEND)
            return _lerp_vec(ow_pos, rally_pos, s), _lerp_yaw(ow_yaw, heading_deg, s)
        return np.array(rally_pos, dtype=float), heading_deg

    sec = orb["sectors"][name]
    az0 = sec["start_az_deg"]
    az1 = sec["end_az_deg"]
    arc = sec["target_arc_deg"]
    orbit_sign = 1.0 if orb["direction"] == "clockwise" else -1.0
    p_in = ring_point_ned(p2d, r_orb, az0, z_orb)
    yaw_in = inward_yaw_deg(p2d, p_in[:2])
    p_out = ring_point_ned(p2d, r_orb, az1, z_orb)
    yaw_out = inward_yaw_deg(p2d, p_out[:2])

    if t <= T_INIT_HOLD:
        return np.array(start_pos, dtype=float), heading_deg
    if t <= DEPLOY_END_S:
        s = _min_jerk((t - T_INIT_HOLD) / T_DEPLOY)
        return _quad_bezier(start_pos, DEPLOY_CTRL_NED[name], p_in, s), _lerp_yaw(heading_deg, yaw_in, s)
    if t <= ORBIT_START_S:
        return np.array(p_in, dtype=float), yaw_in
    if t <= ORBIT_END_S:
        ang = _sweep_angle_at(t - ORBIT_START_S, arc)
        az = wrap_360(az0 + orbit_sign * ang)
        pos = ring_point_ned(p2d, r_orb, az, z_orb)
        return np.array(pos, dtype=float), inward_yaw_deg(p2d, pos[:2])
    if t <= RETURN_START_S:
        return np.array(p_out, dtype=float), yaw_out
    if t <= RETURN_END_S:
        s = _min_jerk((t - RETURN_START_S) / T_RETURN)
        return _quad_bezier(p_out, RETURN_CTRL_NED[name], rally_pos, s), _lerp_yaw(yaw_out, heading_deg, s)
    return np.array(rally_pos, dtype=float), heading_deg


def overview_camera_spec(task=None):
    cam = OVERVIEW_CAMERA if task is None else task["overview_camera"]
    eye = list(cam["eye_ned_m"])
    look = list(cam["look_ned_m"])
    dx, dy, dz = (v - p for p, v in zip(eye, look))
    pitch = -math.atan2(dz, math.hypot(dx, dy))
    yaw = math.atan2(dy, dx)
    cy, sy = math.cos(yaw / 2.0), math.sin(yaw / 2.0)
    cp, sp = math.cos(pitch / 2.0), math.sin(pitch / 2.0)
    return {
        "position_world_ned_m": eye,
        "quaternion_xyzw": [-sy * sp, cy * sp, sy * cp, cy * cp],
        "hfov_deg": float(cam["hfov_deg"]),
        "size_px": list(cam["size_px"]),
    }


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


def _drive_to_targets(client, agents, targets, feedforwards, yaws):
    for name, state in agents.items():
        target = targets[name]
        ff = feedforwards[name]
        yaw_deg = float(yaws[name])
        pos = np.array(state["position_world_ned_m"], dtype=float)
        vel = np.array(state["velocity_world_ned_mps"], dtype=float)
        velocity = ff + 2.85 * (target - pos) - 0.60 * (vel - ff)
        speed = float(np.linalg.norm(velocity))
        if speed > MAX_SPEED_MPS:
            velocity *= MAX_SPEED_MPS / speed
        client.moveByVelocityAsync(
            *map(float, velocity),
            0.4,
            drivetrain=air.DrivetrainType.MaxDegreeOfFreedom,
            yaw_mode=air.YawMode(is_rate=False, yaw_or_rate=yaw_deg),
            vehicle_name=name,
        )
        state["reference_world_ned_m"] = target.tolist()
        state["command_velocity_world_ned_mps"] = velocity.tolist()
        state["command_yaw_deg"] = yaw_deg


def command(client, task, agents, t):
    eps = 0.005
    targets = {}
    feedforwards = {}
    yaws = {}
    for name in NAMES:
        target, yaw_deg = reference_pose(task, name, t)
        nxt, _ = reference_pose(task, name, t + eps)
        prv, _ = reference_pose(task, name, max(0.0, t - eps))
        denom = (t + eps) - max(0.0, t - eps)
        targets[name] = target
        feedforwards[name] = (nxt - prv) / denom
        yaws[name] = yaw_deg
    _drive_to_targets(client, agents, targets, feedforwards, yaws)


def cameras(client, task, spawn_origins):
    pitch = math.radians(float(task["camera_mount"]["pitch_deg"]))
    hfov = float(task["camera_mount"]["hfov_deg"])
    for n in NAMES:
        client.simSetCameraPose(
            "0",
            air.Pose(air.Vector3r(), air.Quaternionr(0.0, math.sin(pitch / 2.0), 0.0, math.cos(pitch / 2.0))),
            vehicle_name=n,
        )
        client.simSetCameraFov("0", hfov, vehicle_name=n)
    rig = CameraRig(client, spawn_origins)
    cam_cfg = task["overview_camera"]
    eye = list(cam_cfg["eye_ned_m"])
    look = list(cam_cfg["look_ned_m"])
    dx, dy, dz = (v - p for p, v in zip(eye, look))
    rot = air.euler_to_quaternion(0.0, -math.atan2(dz, math.hypot(dx, dy)), math.atan2(dy, dx))
    client.simSetCameraPose(
        "overview",
        air.Pose(air.Vector3r(*(np.array(eye) - np.array(rig.offset))), rot),
        vehicle_name="Drone1",
    )
    client.simSetCameraFov("overview", float(cam_cfg["hfov_deg"]), vehicle_name="Drone1")
    readback = client.simGetCameraInfo("overview", vehicle_name="Drone1")
    overview = {
        "position_world_ned_m": [h + p for h, p in zip(spawn_origins["Drone1"], xyz(readback.pose.position))],
        "quaternion_xyzw": quaternion(readback.pose.orientation),
        "hfov_deg": float(readback.fov),
        "size_px": list(cam_cfg["size_px"]),
    }
    for n in NAMES:
        if abs(client.simGetCameraInfo("0", vehicle_name=n).fov - hfov) > 0.05:
            raise RuntimeError(f"{n} forward camera FOV mismatch")
    return ImageCapture(client, NAMES, mode="batch"), overview


def read_images(capture_obj, spawn_origins, agents, stamp, hfov_deg):
    _, channels, responses, _, _ = next(capture_obj.groups())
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
                "hfov_deg": hfov_deg,
                "size_px": [response.width, response.height],
                "simulation_timestamp_ns": response.time_stamp,
            }
    return images


def _draw_minimap(canvas, task, agents, trails, per_drone_intervals, x0, y0, w, h):
    cv2.rectangle(canvas, (x0, y0), (x0 + w, y0 + h), (22, 27, 35), -1)
    cv2.rectangle(canvas, (x0, y0), (x0 + w, y0 + h), (52, 62, 78), 1)
    font = cv2.FONT_HERSHEY_SIMPLEX
    cv2.putText(canvas, "TOP-DOWN OVERWATCH & ORBIT (-X -> RIGHT, +Y UP)", (x0 + 10, y0 + 18),
                font, 0.36, (176, 188, 204), 1, cv2.LINE_AA)

    x_hi, x_lo = 152.0, 96.0
    y_lo, y_hi = -32.0, 8.0
    pad_l, pad_r, pad_t, pad_b = 14, 14, 24, 12
    scale = min((w - pad_l - pad_r) / (x_hi - x_lo), (h - pad_t - pad_b) / (y_hi - y_lo))
    ox = x0 + 0.5 * (w - (x_hi - x_lo) * scale)
    oy = y0 + pad_t + 0.5 * (h - pad_t - pad_b - (y_hi - y_lo) * scale)

    def to_px(wx, wy):
        return int(round(ox + (x_hi - wx) * scale)), int(round(oy + (y_hi - wy) * scale))

    p2d = task["orbit"]["center_2d_ned_m"]
    r_orb = task["orbit"]["radius_m"]
    pc = to_px(*p2d)
    cv2.circle(canvas, pc, max(1, int(round(r_orb * scale))), (58, 72, 92), 1, cv2.LINE_AA)

    for n in MOBILE_GROUP:
        col = DRONE_COLORS_RGB[n]
        for a, b in per_drone_intervals.get(n, []):
            pts = []
            steps = max(2, int(abs(b - a) / 5.0) + 1)
            for k in range(steps + 1):
                az = a + (b - a) * k / steps
                p = ring_point_ned(p2d, r_orb + 0.6, az, 0.0)
                pts.append(to_px(p[0], p[1]))
            if len(pts) >= 2:
                cv2.polylines(canvas, [np.array(pts, dtype=np.int32)], False, col, 3, cv2.LINE_AA)

    pier = task["site"]["pillar"]
    p1 = to_px(pier["bounds_x_ned_m"][1], pier["bounds_y_ned_m"][1])
    p2 = to_px(pier["bounds_x_ned_m"][0], pier["bounds_y_ned_m"][0])
    cv2.rectangle(canvas, p1, p2, (130, 52, 42), -1)
    cv2.rectangle(canvas, p1, p2, (248, 113, 113), 2)
    cv2.putText(canvas, "PILLAR", (pc[0] - 24, pc[1] + 4), font, 0.36, (254, 226, 226), 1, cv2.LINE_AA)

    rz = task["site"]["rally_zone"]
    rz1 = to_px(rz["x_max_ned_m"], rz["y_max_ned_m"])
    rz2 = to_px(rz["x_min_ned_m"], rz["y_min_ned_m"])
    cv2.rectangle(canvas, rz1, rz2, (22, 52, 46), 1)
    cv2.putText(canvas, "RALLY", (rz1[0] + 4, rz1[1] + 12), font, 0.32, (52, 211, 153), 1, cv2.LINE_AA)

    for n in NAMES:
        pts_list = trails.get(n, [])
        if len(pts_list) >= 2:
            arr = np.array([to_px(px, py) for px, py in pts_list], dtype=np.int32)
            cv2.polylines(canvas, [arr], False, DRONE_COLORS_RGB[n], 2, cv2.LINE_AA)
    for n in NAMES:
        pt = to_px(*agents[n]["position_world_ned_m"][:2])
        cv2.circle(canvas, pt, 5, DRONE_COLORS_RGB[n], -1, cv2.LINE_AA)
        cv2.putText(canvas, n[-1], (pt[0] + 6, pt[1] + 4), font, 0.36, DRONE_COLORS_RGB[n], 1, cv2.LINE_AA)


def demo_view(images, task, agents, elapsed, reached_phases, *,
              cum_deg=None, per_drone_intervals=None, hold_s=0.0,
              ow_stable_frac=1.0, trails=None, active_milestone=""):
    """4-drone 1920x1080 RGB composite: 720p overview + 4 FPVs + L2-6 HUD."""
    canvas = np.full((1080, 1920, 3), [18, 22, 28], np.uint8)
    font = cv2.FONT_HERSHEY_SIMPLEX
    cum_deg = cum_deg or {n: 0.0 for n in MOBILE_GROUP}
    per_drone_intervals = per_drone_intervals or {n: [] for n in MOBILE_GROUP}
    trails = trails or {}

    ms_labels = {
        "initial_united_formation": "1. INITIAL UNITED FORMATION",
        "overwatch_on_station_and_orbit_entry": "2. SPLIT: OVERWATCH STATION & ORBIT ENTRY",
        "simultaneous_orbit_mid": "3. OVERWATCH HOLD + MOBILE ORBIT (>=180 DEG)",
        "mobile_orbit_complete": "4. COMPLETING MOBILE ORBIT (>=180 DEG)",
        "return_and_rejoin_hold": "5. MOBILE RETURN & RALLY REJOIN",
    }
    seg_label = ms_labels.get(active_milestone, "COFLY-S L2-6 HOLD & ORBIT")
    hold_target = task["criteria"]["joint_hold_s"]
    all_done = len(reached_phases) == len(PHASE_ORDER)
    status_text = (
        f"REJOIN HOLD  {hold_s:04.2f}s / {hold_target:.1f}s"
        if (all_done and hold_s > 0.0) else seg_label
    )
    status_color = (52, 211, 153) if (all_done and hold_s > 0.0) else (255, 209, 102)

    cv2.rectangle(canvas, (0, 0), (1920, 44), (26, 32, 42), -1)
    cv2.putText(canvas, "SWARM-FLOW  |  COFLY-S L2-6 OVERWATCH & MOBILE ORBIT (CANYON)",
                (18, 30), font, 0.62, (242, 245, 248), 2, cv2.LINE_AA)
    cv2.putText(canvas, status_text, (1030, 30), font, 0.56, status_color, 2, cv2.LINE_AA)
    cv2.putText(canvas, f"t = {elapsed:05.2f} s", (1750, 30), font, 0.64, (226, 232, 240), 2, cv2.LINE_AA)

    ov = images["overview"]
    if ov.shape[:2] != (720, 1280):
        ov = cv2.resize(ov, (1280, 720), interpolation=cv2.INTER_AREA)
    canvas[44:764, 0:1280] = ov
    cv2.rectangle(canvas, (14, 56), (620, 88), (18, 22, 28), -1)
    cv2.putText(canvas, "OVERVIEW  /  CANYON ROCK PILLAR OVERWATCH + 210 DEG ORBIT",
                (24, 79), font, 0.46, (235, 240, 245), 1, cv2.LINE_AA)

    cv2.line(canvas, (1280, 44), (1280, 1080), (48, 58, 72), 2)
    geom = frame_geometry(task, agents)
    for idx, name in enumerate(NAMES):
        y0 = 44 + idx * 220
        grp = "OVERWATCH" if name in OVERWATCH_GROUP else "MOBILE ORBIT"
        accent = DRONE_COLORS_RGB[name]
        cv2.rectangle(canvas, (1280, y0), (1920, y0 + 22), (26, 32, 42), -1)
        cv2.rectangle(canvas, (1280, y0), (1286, y0 + 22), accent, -1)
        cv2.putText(canvas, f"{name}  |  {grp}", (1294, y0 + 16), font, 0.45, accent, 1, cv2.LINE_AA)
        fpv = cv2.resize(images[name], (352, 198), interpolation=cv2.INTER_AREA)
        canvas[y0 + 22:y0 + 220, 1280:1632] = fpv
        cv2.rectangle(canvas, (1632, y0 + 22), (1920, y0 + 220), (22, 27, 35), -1)
        pos = agents[name]["position_world_ned_m"]
        agl = geom["agls_m"][name]
        spd = geom["speeds_mps"][name]
        col_flag = agents[name]["collision"]
        if name in OVERWATCH_GROUP:
            role_line = f"Drift: {geom['overwatch_pos_errors_m'][name]:4.2f}m  YawE:{geom['overwatch_heading_errors_deg'][name]:4.1f}d"
        else:
            role_line = f"R:{geom['mobile_radii_m'][name]:5.2f}m  Arc:{cum_deg.get(name, 0.0):5.1f}d"
        strip = [
            (f"X:{pos[0]:6.2f}m  Y:{pos[1]:+6.2f}m", (226, 232, 240)),
            (f"AGL:{agl:5.2f}m  Spd:{spd:4.2f}m/s", accent),
            (role_line, (52, 211, 153)),
            (f"PillarInFOV:{'YES' if geom['target_in_frame'][name] else 'NO'}  Col:{'YES' if col_flag else '0'}",
             (248, 113, 113) if col_flag else (52, 211, 153)),
        ]
        for r_i, (txt, col) in enumerate(strip):
            cv2.putText(canvas, txt, (1642, y0 + 56 + r_i * 40), font, 0.41, col, 1, cv2.LINE_AA)

    cv2.line(canvas, (0, 764), (1280, 764), (48, 58, 72), 2)
    pill_defs = (
        ("initial_united_formation", "1. UNITED"),
        ("overwatch_on_station_and_orbit_entry", "2. STATION+ENTRY"),
        ("simultaneous_orbit_mid", "3. SIMUL ORBIT"),
        ("mobile_orbit_complete", "4. ARC >=180"),
        ("return_and_rejoin_hold", "5. REJOIN+HOLD"),
    )
    pill_w = 242
    for idx, (key, title) in enumerate(pill_defs):
        px = 16 + idx * (pill_w + 9)
        py = 776
        done = key in reached_phases
        active = (not done) and (active_milestone == key)
        bg = (24, 62, 50) if done else ((58, 48, 24) if active else (26, 32, 42))
        border = (52, 211, 153) if done else ((255, 209, 102) if active else (56, 66, 82))
        cv2.rectangle(canvas, (px, py), (px + pill_w, py + 44), bg, -1)
        cv2.rectangle(canvas, (px, py), (px + pill_w, py + 44), border, 2)
        tag = f"OK {reached_phases[key]['t_s']:.1f}s" if done else ("ACTIVE" if active else "WAIT")
        cv2.putText(canvas, title, (px + 10, py + 19), font, 0.43, (240, 244, 248), 1, cv2.LINE_AA)
        cv2.putText(canvas, tag, (px + 10, py + 37), font, 0.40, border, 1, cv2.LINE_AA)

    _draw_minimap(canvas, task, agents, trails, per_drone_intervals, 16, 832, 530, 234)

    cv2.rectangle(canvas, (560, 832), (1268, 1066), (26, 32, 42), -1)
    cv2.rectangle(canvas, (560, 832), (1268, 836), (87, 222, 255), -1)
    any_col = any(agents[n]["collision"] for n in NAMES)
    min_arc = min(cum_deg.values()) if cum_deg else 0.0
    info_lines = [
        ("OVERWATCH + MOBILE ORBIT TELEMETRY", (87, 222, 255), 0.50, 2),
        (f"Overwatch (D1,D2): Drift={geom['overwatch_max_pos_error_m']:.2f}m  HoldRate={ow_stable_frac * 100:.0f}%",
         (52, 211, 153), 0.42, 1),
        (f"Mobile (D3,D4): R={geom['mobile_radii_m']['Drone3']:.2f}/{geom['mobile_radii_m']['Drone4']:.2f}m  MinArc={min_arc:.1f}/180d",
         (52, 211, 153) if min_arc >= 180.0 else (255, 209, 102), 0.41, 1),
        (f"Rally Err: {geom['max_rally_slot_error_m']:.2f}m  |  Hold: {hold_s:.2f}/{hold_target:.1f}s",
         (52, 211, 153) if geom["all_in_rally_zone"] else (203, 213, 225), 0.42, 1),
        (f"Min 3D Sep: {geom['min_pair_m']:.2f}m (>=2.0)  |  AGL: {geom['min_agl_m']:.2f}..{geom['max_agl_m']:.2f}m  |  Col: {'YES' if any_col else '0'}",
         (52, 211, 153) if (geom["min_pair_m"] >= 2.0 and not any_col) else (248, 113, 113), 0.41, 1),
    ]
    for idx, (text, col, sc, th) in enumerate(info_lines):
        cv2.putText(canvas, text, (574, 868 + idx * 42), font, sc, col, th, cv2.LINE_AA)

    cv2.line(canvas, (1280, 924), (1920, 924), (48, 58, 72), 2)
    cv2.rectangle(canvas, (1294, 936), (1906, 1068), (26, 32, 42), -1)
    cv2.rectangle(canvas, (1294, 936), (1906, 940), (52, 211, 153), -1)
    summary = [
        (f"TASK: {task['id']} ({task['level']})  |  {len(reached_phases)}/{len(PHASE_ORDER)} MILESTONES",
         (52, 211, 153), 0.48, 2),
        (f"Map: Canyon (UE 5.8.3)  |  Pillar [119,-12]  |  4 Drones @ {HZ} Hz",
         (203, 213, 225), 0.41, 1),
        (f"Orbit R=16.0m CCW 210d  |  Rally Hold: {hold_s:.2f}s / {hold_target:.1f}s",
         status_color, 0.43, 1),
    ]
    for idx, (text, col, sc, th) in enumerate(summary):
        cv2.putText(canvas, text, (1308, 972 + idx * 38), font, sc, col, th, cv2.LINE_AA)
    return canvas


def _ffmpeg_writer(mp4_path, width=1920, height=1080, fps=HZ):
    cmd = [
        "ffmpeg", "-y", "-v", "error",
        "-f", "rawvideo", "-vcodec", "rawvideo",
        "-pix_fmt", "rgb24", "-s", f"{width}x{height}", "-r", str(fps),
        "-i", "-",
        "-an", "-c:v", "libx264", "-preset", "medium", "-crf", "24",
        "-pix_fmt", "yuv420p", "-movflags", "+faststart",
        str(mp4_path),
    ]
    return subprocess.Popen(cmd, stdin=subprocess.PIPE)


def _warmup_to_start(client, task, spawn_origins, sensor, hfov_deg):
    yaw = float(task["site"]["heading_deg"])
    yaws = {n: yaw for n in NAMES}
    start_targets = {
        n: np.array(task["milestones"]["initial_united_formation"][n]["world_ned_m"], dtype=float)
        for n in NAMES
    }
    zeros = {n: np.zeros(3, dtype=float) for n in NAMES}
    lift_targets = {
        n: np.array([spawn_origins[n][0], spawn_origins[n][1], FLIGHT_Z_NED_M], dtype=float)
        for n in NAMES
    }
    for step in range(55):
        stamp, agents = observations(client, spawn_origins)
        _drive_to_targets(client, agents, lift_targets, zeros, yaws)
        if step in (0, 27, 54):
            read_images(sensor, spawn_origins, agents, stamp, hfov_deg)
        client.simContinueForTime(STEP)

    for step in range(180):
        stamp, agents = observations(client, spawn_origins)
        _drive_to_targets(client, agents, start_targets, zeros, yaws)
        if step % 20 == 0:
            read_images(sensor, spawn_origins, agents, stamp, hfov_deg)
        geom = frame_geometry(task, agents)
        start_agl_err = max(abs(a - task["parameters"]["nominal_agl_m"]) for a in geom["agls_m"].values())
        ready = (
            step >= 40
            and geom["max_united_slot_error_m"] <= 0.22
            and start_agl_err <= 0.35
            and geom["max_speed_mps"] <= 0.14
            and geom["max_heading_error_deg"] <= 5.0
        )
        if ready:
            print(f"Warmup settled at step {step}: slot_err={geom['max_united_slot_error_m']:.3f}m", flush=True)
            return
        client.simContinueForTime(STEP)
    raise RuntimeError(f"Warmup failed to settle at start: {geom}")


def capture(client, task, out_dir, spawn_origins):
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    write_json(out_dir / "task_spec.json", task)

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

    hfov = float(task["camera_mount"]["hfov_deg"])
    sensor, overview = cameras(client, task, spawn_origins)
    _warmup_to_start(client, task, spawn_origins, sensor, hfov)

    frames = []
    reached_phases = {}
    phase_idx = 0
    entry_hold_since = None
    orbit_started = False
    orbit_completed = False
    orbit_ring_exited = False
    prev_az = {}
    cum_deg = dict.fromkeys(MOBILE_GROUP, 0.0)
    per_drone_intervals = {n: [] for n in MOBILE_GROUP}
    ow_frames = 0
    ow_stable_frames = 0
    hold_since = None
    trails = {n: [] for n in NAMES}

    c = task["criteria"]
    orb_sign = 1.0 if task["orbit"]["direction"] == "clockwise" else -1.0
    nominal_agl = task["parameters"]["nominal_agl_m"]
    max_frames = int((TOTAL_MOTION_S + 4.0) * HZ)

    tmp_mp4 = out_dir / ".tmp_demo_video.mp4"
    proc = _ffmpeg_writer(tmp_mp4, 1920, 1080, fps=HZ)
    try:
        for index in range(max_frames):
            stamp, agents = observations(client, spawn_origins)
            if not frames:
                zero = stamp
            t = (stamp - zero) / 1e9
            images = read_images(sensor, spawn_origins, agents, stamp, hfov)
            geom = frame_geometry(task, agents)
            for n in NAMES:
                trails[n].append(agents[n]["position_world_ned_m"][:2])
                if agents[n]["collision"]:
                    raise RuntimeError(f"Collision for {n} at t={t:.2f}s: {agents[n]}")

            agl_ok = c["min_agl_m"] <= geom["min_agl_m"] and geom["max_agl_m"] <= c["max_agl_m"]
            if index == 0:
                start_agl_err = max(abs(a - nominal_agl) for a in geom["agls_m"].values())
                if not (
                    geom["max_united_slot_error_m"] <= c["start_slot_error_m"]
                    and start_agl_err <= c["start_agl_error_m"]
                    and geom["max_speed_mps"] <= c["start_speed_mps"]
                    and geom["max_heading_error_deg"] <= c["start_heading_error_deg"]
                ):
                    raise RuntimeError(f"Initial united formation rejected: {geom}")
                reached_phases["initial_united_formation"] = {"frame": index, "t_s": t}
                phase_idx = 1

            if not orbit_started and phase_idx == 1:
                ow_ready = (
                    geom["overwatch_max_pos_error_m"] <= c["overwatch_arrival_pos_error_m"]
                    and geom["overwatch_max_speed_mps"] <= c["overwatch_hold_speed_mps"]
                    and geom["overwatch_max_heading_error_deg"] <= c["overwatch_heading_error_deg"]
                    and geom["overwatch_all_in_frame"]
                )
                mob_ready = (
                    geom["mobile_max_radius_error_m"] <= c["entry_radius_error_m"]
                    and geom["mobile_max_start_az_error_deg"] <= c["entry_az_error_deg"]
                    and geom["mobile_max_z_error_m"] <= c["entry_z_error_m"]
                    and geom["mobile_max_speed_mps"] <= c["entry_speed_mps"]
                    and geom["mobile_max_heading_error_deg"] <= c["orbit_heading_error_deg"]
                )
                if ow_ready and mob_ready and agl_ok:
                    if entry_hold_since is None:
                        entry_hold_since = stamp
                    if (stamp - entry_hold_since) / 1e9 >= c["entry_hold_s"] - 1e-6:
                        orbit_started = True
                        prev_az = dict(geom["mobile_azimuths_deg"])
                        reached_phases["overwatch_on_station_and_orbit_entry"] = {"frame": index, "t_s": t}
                        phase_idx = 2
                        print(f"Reached overwatch_on_station_and_orbit_entry at frame {index} (t={t:.2f}s)", flush=True)
                else:
                    entry_hold_since = None

            if orbit_started and not orbit_ring_exited:
                step_deltas = {}
                for n in MOBILE_GROUP:
                    az_prev = prev_az[n]
                    az_curr = geom["mobile_azimuths_deg"][n]
                    d_az = wrap(az_curr - az_prev)
                    step_signed = orb_sign * d_az
                    step_deltas[n] = (az_prev, az_curr, d_az, step_signed)

                if orbit_completed and (
                    geom["mobile_max_radius_error_m"] > c["orbit_radius_error_m"]
                    or any(sd[3] < -0.5 for sd in step_deltas.values())
                ):
                    orbit_ring_exited = True
                else:
                    ow_stable = (
                        geom["overwatch_max_pos_error_m"] <= c["overwatch_hold_pos_error_m"]
                        and geom["overwatch_max_speed_mps"] <= c["overwatch_hold_speed_mps"]
                        and geom["overwatch_max_heading_error_deg"] <= c["overwatch_heading_error_deg"]
                        and geom["overwatch_all_in_frame"]
                    )
                    if not orbit_completed:
                        ow_frames += 1
                        if ow_stable:
                            ow_stable_frames += 1
                    for n, (az_prev, az_curr, d_az, step_signed) in step_deltas.items():
                        prev_az[n] = az_curr
                        cum_deg[n] += step_signed
                        if (
                            step_signed > 0.0
                            and geom["mobile_radius_errors_m"][n] <= c["orbit_radius_error_m"]
                            and geom["mobile_z_errors_m"][n] <= c["orbit_z_error_m"]
                        ):
                            from evaluator import add_arc_interval
                            add_arc_interval(per_drone_intervals[n], az_prev, d_az)

                    orbit_geom_ok = (
                        geom["mobile_max_radius_error_m"] <= c["orbit_radius_error_m"]
                        and geom["mobile_max_z_error_m"] <= c["orbit_z_error_m"]
                        and geom["mobile_max_heading_error_deg"] <= c["orbit_heading_error_deg"]
                        and agl_ok
                    )
                    min_arc = min(cum_deg.values())
                    if phase_idx == 2 and min_arc >= 90.0 - 1e-6 and orbit_geom_ok and ow_stable:
                        reached_phases["simultaneous_orbit_mid"] = {"frame": index, "t_s": t}
                        phase_idx = 3
                        print(f"Reached simultaneous_orbit_mid at frame {index} (t={t:.2f}s)", flush=True)
                    if phase_idx == 3 and min_arc >= c["min_orbit_arc_deg"] - 1e-6 and orbit_geom_ok and ow_stable:
                        reached_phases["mobile_orbit_complete"] = {"frame": index, "t_s": t}
                        phase_idx = 4
                        orbit_completed = True
                        print(f"Reached mobile_orbit_complete at frame {index} (t={t:.2f}s)", flush=True)

            terminal_ok = (
                orbit_completed
                and geom["all_in_rally_zone"]
                and geom["max_rally_slot_error_m"] <= c["hold_slot_error_m"]
                and geom["max_heading_error_deg"] <= c["hold_heading_error_deg"]
                and geom["max_speed_mps"] <= c["max_hold_speed_mps"]
                and agl_ok
            )
            if phase_idx == 4 and terminal_ok:
                reached_phases["return_and_rejoin_hold"] = {"frame": index, "t_s": t}
                phase_idx = 5
                print(f"Reached return_and_rejoin_hold at frame {index} (t={t:.2f}s)", flush=True)

            hold_since = (hold_since if hold_since is not None else t) if (phase_idx == 5 and terminal_ok) else None
            hold_s = (t - hold_since) if hold_since is not None else 0.0
            active_ms = PHASE_ORDER[phase_idx] if phase_idx < len(PHASE_ORDER) else PHASE_ORDER[-1]
            ow_frac = (ow_stable_frames / ow_frames) if ow_frames else 1.0

            hud = demo_view(
                images, task, agents, t, reached_phases,
                cum_deg=cum_deg, per_drone_intervals=per_drone_intervals,
                hold_s=hold_s, ow_stable_frac=ow_frac, trails=trails, active_milestone=active_ms,
            )
            proc.stdin.write(hud.tobytes())

            command(client, task, agents, t)
            frames.append({"frame": index, "simulation_timestamp_ns": stamp, "t_s": t, "agents": agents})

            if index % 40 == 0:
                print(
                    f"Frame {index:3}  t={t:5.2f}s  ow_drift={geom['overwatch_max_pos_error_m']:.2f}m  "
                    f"min_arc={min(cum_deg.values()):5.1f}d  rally_err={geom['max_rally_slot_error_m']:.2f}m  "
                    f"hold={hold_s:.2f}s",
                    flush=True,
                )
            if phase_idx == len(PHASE_ORDER) and hold_since is not None and hold_s >= c["joint_hold_s"] + 0.60:
                break
            client.simContinueForTime(STEP)
    finally:
        if proc.stdin:
            proc.stdin.close()
        rc = proc.wait()
        if rc != 0:
            raise RuntimeError(f"ffmpeg exited with code {rc}")

    result = evaluate(task, frames)
    write_json(out_dir / "metrics.json", result)
    write_json(out_dir / "trajectory.json", {
        "schema": "cofly-trajectory-v1",
        "task_id": task["task_id"],
        "hz": HZ,
        "overview_camera": overview,
        "frames": frames,
    })
    tmp_mp4.replace(out_dir / "demo_video.mp4")
    if not result["success"]:
        raise RuntimeError(f"Episode failed evaluation: {json.dumps(result['checks'])}")
    print(
        f"L2-6 PASS: {len(frames)} frames, dur={result['duration_s']:.2f}s, "
        f"ow_drift={result['overwatch_max_drift_m']:.3f}m, "
        f"min_arc={result['min_mobile_orbit_arc_deg']:.2f}d, "
        f"hold={result['joint_terminal_hold_s']:.2f}s, sep={result['min_separation_m']:.2f}m",
        flush=True,
    )
    return result
