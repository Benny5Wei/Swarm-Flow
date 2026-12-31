"""Privileged SimpleFlight controller, real FOV marker tracker, and 1080p HUD composer for L2-11."""
import json
import math
from pathlib import Path
import shutil
import subprocess
import sys

try:
    import cosysairsim as air
except ImportError:  # Offline CPU environments without AirSim client installed
    air = None

try:
    import cv2
except ImportError:
    cv2 = None

import numpy as np

from evaluator import (
    NAMES,
    SCOUT_NAME,
    VERIFIER_NAME,
    add_arc_interval,
    derive_verify_station,
    evaluate,
    frame_geometry,
    inward_yaw_deg,
    marker_visibility,
    merge_circle_intervals,
    polar_from_target,
    ring_point_ned,
    wrap_deg,
    wrap_360,
    write_json,
)

SERVICE_DIR = Path(__file__).resolve().parents[2] / "service"
if str(SERVICE_DIR) not in sys.path:
    sys.path.insert(0, str(SERVICE_DIR))
try:
    from image_capture import ImageCapture  # noqa: E402
    from landmark_framing import quaternion, xyz  # noqa: E402
    from runtime import CameraRig, apply_collection_lighting  # noqa: E402
except ImportError:
    ImageCapture = None
    quaternion = None
    xyz = None
    CameraRig = None
    apply_collection_lighting = None

HZ = 20
STEP = 1.0 / HZ
MAX_SPEED_MPS = 5.2

T_INIT_HOLD = 0.60
T_DEPLOY = 4.50
T_ENTRY_HOLD = 1.60
T_ORBIT = 28.00
T_ORBIT_RAMP = 5.00
T_VERIFY_TRANSIT = 6.50
T_FINAL_HOLD = 2.40

DEPLOY_END_S = T_INIT_HOLD + T_DEPLOY
ORBIT_START_S = DEPLOY_END_S + T_ENTRY_HOLD
ORBIT_END_S = ORBIT_START_S + T_ORBIT
TOTAL_MOTION_S = ORBIT_END_S + T_FINAL_HOLD

DRONE_COLORS_RGB = {
    SCOUT_NAME: (87, 222, 255),
    VERIFIER_NAME: (52, 211, 153),
}


def _min_jerk(u):
    u = min(1.0, max(0.0, u))
    return u * u * u * (10.0 - 15.0 * u + 6.0 * u * u)


def _min_jerk_integral(u):
    u = min(1.0, max(0.0, u))
    return u * u * u * u * (2.5 - 3.0 * u + u * u)


def _sweep_angle_at(s, target_arc_deg):
    if s <= 0.0:
        return 0.0
    if s >= T_ORBIT:
        return target_arc_deg
    t_const = T_ORBIT - 2.0 * T_ORBIT_RAMP
    omega = target_arc_deg / (t_const + T_ORBIT_RAMP)
    if s < T_ORBIT_RAMP:
        return omega * T_ORBIT_RAMP * _min_jerk_integral(s / T_ORBIT_RAMP)
    if s <= T_ORBIT_RAMP + t_const:
        return omega * (0.5 * T_ORBIT_RAMP + (s - T_ORBIT_RAMP))
    rem = T_ORBIT - s
    return target_arc_deg - omega * T_ORBIT_RAMP * _min_jerk_integral(rem / T_ORBIT_RAMP)


def scout_reference_pose(task, t):
    """Smooth 3D NED reference position and inward yaw (deg) for orbit scout."""
    t2d = task["target"]["target_2d_ned_m"]
    r_orb = float(task["parameters"]["orbit_radius_m"])
    z_orb = float(task["parameters"]["orbit_z_ned_m"])
    orbit_sign = 1.0 if task["parameters"]["orbit_direction"] == "clockwise" else -1.0
    r0, az0 = task["roles"][SCOUT_NAME]["staging_polar"]
    az_start = float(task["parameters"]["orbit_start_az_deg"])
    target_arc = float(task["parameters"]["orbit_target_arc_deg"])

    if t <= T_INIT_HOLD:
        r, az = r0, az0
    elif t <= DEPLOY_END_S:
        u = _min_jerk((t - T_INIT_HOLD) / T_DEPLOY)
        r = r0 + u * (r_orb - r0)
        az = wrap_deg(az0 + u * wrap_deg(az_start - az0))
    elif t <= ORBIT_START_S:
        r, az = r_orb, az_start
    elif t <= ORBIT_END_S:
        ang = _sweep_angle_at(t - ORBIT_START_S, target_arc)
        r, az = r_orb, wrap_deg(az_start + orbit_sign * ang)
    else:
        r, az = r_orb, wrap_deg(az_start + orbit_sign * target_arc)

    pos = ring_point_ned(t2d, r, az, z_orb)
    yaw_deg = wrap_deg(inward_yaw_deg(t2d, pos[:2]))
    return np.array(pos, dtype=float), yaw_deg


def verifier_reference_pose(task, t, *, marker_info=None, t_cleared_s=None):
    """Causal 3D NED reference for verifier: holds standby until marker observed & sector cleared."""
    t2d = task["target"]["target_2d_ned_m"]
    standby = np.array(task["agents"][VERIFIER_NAME]["standby"]["world_ned_m"], dtype=float)
    if marker_info is None or t_cleared_s is None or t <= t_cleared_s:
        pos = standby
        yaw_deg = wrap_deg(inward_yaw_deg(t2d, pos[:2]))
        return pos, yaw_deg

    verify = derive_verify_station(task, marker_info)
    verify_pos = np.array(verify["world_ned_m"], dtype=float)
    r_sb, az_sb = polar_from_target(t2d, standby[:2])
    r_ver, az_ver = polar_from_target(t2d, verify_pos[:2])
    u = _min_jerk((t - t_cleared_s) / T_VERIFY_TRANSIT)
    # Sweep azimuth smoothly while staying on outer radius until the final inward approach
    u_r = u ** 1.6
    r = r_sb + u_r * (r_ver - r_sb)
    az = az_sb + u * wrap_deg(az_ver - az_sb)
    z = float(standby[2] + u * (verify_pos[2] - standby[2]))
    pos = np.array(ring_point_ned(t2d, r, az, z), dtype=float)
    mc = marker_info["center_world_ned_m"]
    yaw_deg = wrap_deg(math.degrees(math.atan2(mc[1] - pos[1], mc[0] - pos[0])))
    return pos, yaw_deg


def reference_pose(task, name, t, *, marker_info=None, t_cleared_s=None):
    if name == SCOUT_NAME:
        return scout_reference_pose(task, t)
    if name == VERIFIER_NAME:
        return verifier_reference_pose(task, t, marker_info=marker_info, t_cleared_s=t_cleared_s)
    raise KeyError(name)


def overview_camera_spec(task):
    ov = task["overview_camera"]
    eye = list(ov["position_world_ned_m"])
    look = list(ov["look_at_world_ned_m"])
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
        raise RuntimeError(f"Unsynchronized 2-drone state: {stamps}")
    return stamps[0], agents


def command(client, task, agents, t, *, marker_info=None, t_cleared_s=None):
    eps = 0.005
    for name, state in agents.items():
        target, yaw = reference_pose(
            task, name, t, marker_info=marker_info, t_cleared_s=t_cleared_s
        )
        nxt, _ = reference_pose(
            task, name, t + eps, marker_info=marker_info, t_cleared_s=t_cleared_s
        )
        prv, _ = reference_pose(
            task, name, max(0.0, t - eps), marker_info=marker_info, t_cleared_s=t_cleared_s
        )
        denom = (t + eps) - max(0.0, t - eps)
        feedforward = (nxt - prv) / denom
        pos = np.array(state["position_world_ned_m"], dtype=float)
        vel = np.array(state["velocity_world_ned_mps"], dtype=float)
        velocity = feedforward + 2.80 * (target - pos) - 0.20 * (vel - feedforward)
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


def cameras(client, task, spawn_origins):
    pitch = math.radians(task["camera_mount"]["pitch_deg"])
    hfov = float(task["camera_mount"]["hfov_deg"])
    for n in NAMES:
        client.simSetCameraPose(
            "0",
            air.Pose(air.Vector3r(), air.Quaternionr(0.0, math.sin(pitch / 2.0), 0.0, math.cos(pitch / 2.0))),
            vehicle_name=n,
        )
        client.simSetCameraFov("0", hfov, vehicle_name=n)
    rig = CameraRig(client, spawn_origins)
    ov = task["overview_camera"]
    eye = list(ov["position_world_ned_m"])
    look = list(ov["look_at_world_ned_m"])
    dx, dy, dz = (v - p for p, v in zip(eye, look))
    rot = air.euler_to_quaternion(0.0, -math.atan2(dz, math.hypot(dx, dy)), math.atan2(dy, dx))
    client.simSetCameraPose(
        "overview",
        air.Pose(air.Vector3r(*(np.array(eye) - np.array(rig.offset))), rot),
        vehicle_name=SCOUT_NAME,
    )
    client.simSetCameraFov("overview", float(ov["hfov_deg"]), vehicle_name=SCOUT_NAME)
    readback = client.simGetCameraInfo("overview", vehicle_name=SCOUT_NAME)
    overview = {
        "position_world_ned_m": [h + p for h, p in zip(spawn_origins[SCOUT_NAME], xyz(readback.pose.position))],
        "quaternion_xyzw": quaternion(readback.pose.orientation),
        "hfov_deg": float(readback.fov),
        "size_px": list(ov["size_px"]),
    }
    for n in NAMES:
        if abs(client.simGetCameraInfo("0", vehicle_name=n).fov - hfov) > 0.05:
            raise RuntimeError(f"{n} camera FOV mismatch")
    return ImageCapture(client, NAMES, mode="batch"), overview


def read_images(capture_dev, spawn_origins, agents, stamp, hfov_deg):
    _, channels, responses, _, _ = next(capture_dev.groups())
    images = {}
    for (name, _), response in zip(channels, responses):
        if response.time_stamp != stamp:
            raise RuntimeError(f"{name} timestamp mismatch: {stamp} vs {response.time_stamp}")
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


def _draw_locate_verify_minimap(
    canvas, task, agents, trails_xy, swept_intervals, marker_info, observed_info, cleared_info, x0, y0, w, h
):
    cv2.rectangle(canvas, (x0, y0), (x0 + w, y0 + h), (22, 27, 35), -1)
    cv2.rectangle(canvas, (x0, y0), (x0 + w, y0 + h), (52, 62, 78), 1)
    font = cv2.FONT_HERSHEY_SIMPLEX
    cv2.putText(
        canvas,
        "ORBIT & VERIFY MAP (+N UP, +E RIGHT)",
        (x0 + 10, y0 + 19),
        font,
        0.40,
        (176, 188, 204),
        1,
        cv2.LINE_AA,
    )

    t2d = task["target"]["target_2d_ned_m"]
    r_orb = float(task["parameters"]["orbit_radius_m"])
    vacate_r = float(task["criteria"]["vacate_radius_m"])
    pad_l, pad_r, pad_t, pad_b = 18, 18, 28, 12
    scale = min((w - pad_l - pad_r) / 28.0, (h - pad_t - pad_b) / 22.0)
    cx = x0 + pad_l + 0.56 * (w - pad_l - pad_r)
    cy = y0 + pad_t + 0.50 * (h - pad_t - pad_b)

    def to_px(wx, wy):
        dn = wx - t2d[0]
        de = wy - t2d[1]
        return int(round(cx + de * scale)), int(round(cy - dn * scale))

    tc_px = to_px(t2d[0], t2d[1])
    ring_px = max(1, int(round(r_orb * scale)))
    cv2.circle(canvas, tc_px, ring_px, (58, 72, 92), 1, cv2.LINE_AA)

    for a, b in swept_intervals:
        pts = []
        steps = max(2, int(abs(b - a) / 4.0) + 1)
        for k in range(steps + 1):
            az = a + (b - a) * k / steps
            p = ring_point_ned(t2d, r_orb + 0.5, az, 0.0)
            pts.append(to_px(p[0], p[1]))
        if len(pts) >= 2:
            cv2.polylines(canvas, [np.array(pts, dtype=np.int32)], False, DRONE_COLORS_RGB[SCOUT_NAME], 2, cv2.LINE_AA)

    half_deck = int(round(3.88 * scale))
    cv2.rectangle(
        canvas,
        (tc_px[0] - half_deck, tc_px[1] - half_deck),
        (tc_px[0] + half_deck, tc_px[1] + half_deck),
        (168, 130, 92),
        1,
    )

    # Physical 3D red marker + verify station
    mc = marker_info["center_world_ned_m"]
    mk_px = to_px(mc[0], mc[1])
    cv2.circle(canvas, mk_px, 6, (239, 68, 68), -1, cv2.LINE_AA)

    ver_pt = derive_verify_station(task, marker_info)["world_ned_m"]
    ver_px = to_px(ver_pt[0], ver_pt[1])
    vac_px = max(2, int(round(vacate_r * scale)))
    zone_col = (52, 211, 153) if cleared_info is not None else ((255, 209, 102) if observed_info else (100, 116, 139))
    cv2.circle(canvas, ver_px, vac_px, zone_col, 1, cv2.LINE_AA)
    cv2.line(canvas, mk_px, ver_px, (255, 209, 102), 1, cv2.LINE_AA)
    cv2.drawMarker(canvas, ver_px, (255, 209, 102), cv2.MARKER_DIAMOND, 8, 2, cv2.LINE_AA)

    standby_pt = task["agents"][VERIFIER_NAME]["standby"]["world_ned_m"]
    sb_px = to_px(standby_pt[0], standby_pt[1])
    cv2.drawMarker(canvas, sb_px, (148, 163, 184), cv2.MARKER_CROSS, 7, 1, cv2.LINE_AA)

    cv2.putText(canvas, "TOWER", (tc_px[0] - 18, tc_px[1] + 4), font, 0.34, (226, 232, 240), 1, cv2.LINE_AA)

    for n in NAMES:
        pts_list = trails_xy.get(n, [])
        if len(pts_list) >= 2:
            pts = np.array([to_px(px, py) for px, py in pts_list], dtype=np.int32)
            cv2.polylines(canvas, [pts], False, DRONE_COLORS_RGB[n], 1, cv2.LINE_AA)
        pt = to_px(*agents[n]["position_world_ned_m"][:2])
        cv2.circle(canvas, pt, 5, DRONE_COLORS_RGB[n], -1, cv2.LINE_AA)
        cv2.putText(canvas, n[-1], (pt[0] + 7, pt[1] + 4), font, 0.38, DRONE_COLORS_RGB[n], 1, cv2.LINE_AA)


def demo_view(
    images,
    task,
    agents,
    elapsed,
    reached_phases,
    *,
    geom,
    marker_info,
    cum_orbit_deg,
    swept_intervals,
    covered_deg,
    observed_info,
    cleared_info,
    dist_scout_to_verify,
    verify_hold_s,
    joint_hold_s,
    trails_xy,
    active_milestone,
):
    """Compose 1920x1080 RGB frame: 720p overview + 2x 448x252 FPVs + FOV marker telemetry HUD."""
    canvas = np.full((1080, 1920, 3), [18, 22, 28], np.uint8)
    font = cv2.FONT_HERSHEY_SIMPLEX
    c = task["criteria"]
    hold_target = c["joint_hold_s"]
    all_done = len(reached_phases) == len(task["phase_order"])

    if all_done and joint_hold_s > 0.0:
        status_text = f"4. VERIFIED & ORBIT COMPLETE ({joint_hold_s:04.2f}s / {hold_target:.1f}s)"
        status_color = (52, 211, 153)
    elif cleared_info is not None:
        status_text = (
            f"3. SECTOR CLEARED - VERIFIER APPROACHING MARKER"
            if verify_hold_s <= 0.0
            else f"4. VERIFYING 3D RED MARKER ({verify_hold_s:04.2f}s / {c['verify_hold_s']:.1f}s)"
        )
        status_color = (52, 211, 153)
    elif observed_info is not None:
        status_text = f"2. RED MARKER IN FOV @ {observed_info['scout_azimuth_deg']:.1f}d - CLEARING SECTOR"
        status_color = (255, 209, 102)
    else:
        status_text = f"1. SCOUT ORBITING ({abs(cum_orbit_deg):05.1f}/360d) | VERIFIER STANDBY"
        status_color = (87, 222, 255)

    cv2.rectangle(canvas, (0, 0), (1920, 44), (26, 32, 42), -1)
    cv2.putText(
        canvas,
        "COFLY-S  |  L2-11 TOWER RED MARKER SEARCH & CLOSE-UP VERIFY",
        (20, 30),
        font,
        0.62,
        (242, 245, 248),
        2,
        cv2.LINE_AA,
    )
    cv2.putText(canvas, status_text, (960, 30), font, 0.54, status_color, 2, cv2.LINE_AA)
    cv2.putText(canvas, f"t = {elapsed:05.2f} s", (1750, 30), font, 0.65, (226, 232, 240), 2, cv2.LINE_AA)

    ov_img = images["overview"]
    if ov_img.shape[:2] != (720, 1280):
        ov_img = cv2.resize(ov_img, (1280, 720), interpolation=cv2.INTER_AREA)
    canvas[44:764, 0:1280] = ov_img
    cv2.rectangle(canvas, (14, 56), (620, 88), (18, 22, 28), -1)
    cv2.putText(
        canvas,
        f"OVERVIEW  /  FOREST TOWER 3D RED MARKER ({marker_info['wall_face'].upper()} WALL)",
        (24, 79),
        font,
        0.48,
        (235, 240, 245),
        1,
        cv2.LINE_AA,
    )

    cv2.line(canvas, (1280, 44), (1280, 1080), (48, 58, 72), 2)
    for idx, name in enumerate(NAMES):
        y0 = 44 + idx * 286
        accent = DRONE_COLORS_RGB[name]
        role_title = (
            f"{name} [ORBIT SCOUT]  |  R=8.0m"
            if name == SCOUT_NAME
            else f"{name} [VERIFIER]  |  {'CLOSE-UP VERIFY' if cleared_info else 'STANDBY'}"
        )
        cv2.rectangle(canvas, (1280, y0), (1920, y0 + 28), (26, 32, 42), -1)
        cv2.rectangle(canvas, (1280, y0), (1286, y0 + 28), accent, -1)
        cv2.putText(canvas, role_title, (1296, y0 + 19), font, 0.47, accent, 1, cv2.LINE_AA)

        fpv = cv2.resize(images[name], (448, 252), interpolation=cv2.INTER_AREA)
        canvas[y0 + 28 : y0 + 280, 1280:1728] = fpv
        cv2.rectangle(canvas, (1728, y0 + 28), (1920, y0 + 280), (22, 27, 35), -1)

        r_d = geom["radii_m"][name]
        az = geom["azimuths_deg"][name]
        spd = geom["speeds_mps"][name]
        seen = geom["target_in_frame"][name]
        agl = geom["agls_m"][name]
        col_flag = agents[name]["collision"] and agl > c["ground_contact_margin_m"]
        m_vis = geom["marker_visibility"][name]
        uv_txt = (
            f"({m_vis['u']:.2f},{m_vis['v']:.2f})"
            if (m_vis and m_vis["in_frame"] and m_vis["front_cos"] > 0.1)
            else "OUT"
        )

        if name == SCOUT_NAME:
            extra_line = (f"Arc: {abs(cum_orbit_deg):5.1f}/360d", (52, 211, 153) if abs(cum_orbit_deg) >= 350.0 else accent)
            dist_line = (f"MrkD: {m_vis['dist_m']:4.2f} m", (52, 211, 153) if m_vis["in_frame"] else (203, 213, 225))
        else:
            extra_line = (
                f"Hold: {verify_hold_s:4.2f}/{c['verify_hold_s']:.1f}s",
                (52, 211, 153) if verify_hold_s >= c["verify_hold_s"] else (255, 209, 102),
            )
            dist_line = (
                f"MrkD: {m_vis['dist_m']:4.2f} m",
                (52, 211, 153) if (c["verify_min_dist_m"] <= m_vis["dist_m"] <= c["verify_max_dist_m"]) else (203, 213, 225),
            )

        strip = [
            extra_line,
            dist_line,
            (f"R: {r_d:5.2f} m", (226, 232, 240)),
            (f"Az: {az:5.1f} deg", (226, 232, 240)),
            (f"Spd: {spd:4.2f} m/s", (203, 213, 225)),
            (f"MrkUV:{uv_txt}", (52, 211, 153) if uv_txt != "OUT" else (203, 213, 225)),
            (f"Twr:{'IN' if seen else 'OUT'} Col:{'Y' if col_flag else '0'}", (248, 113, 113) if col_flag else (52, 211, 153)),
        ]
        for s_idx, (txt, col) in enumerate(strip):
            cv2.putText(canvas, txt, (1736, y0 + 54 + s_idx * 34), font, 0.39, col, 1, cv2.LINE_AA)

    # Right column Visual Gate card (y=620..928)
    cv2.rectangle(canvas, (1296, 620), (1904, 928), (24, 30, 40), -1)
    cv2.rectangle(canvas, (1296, 620), (1904, 624), (255, 209, 102), -1)
    cv2.putText(canvas, "VISUAL OBSERVATION & DECONFLICTION GATE", (1312, 650), font, 0.50, (255, 209, 102), 2, cv2.LINE_AA)

    obs_txt = (
        f"1. MARKER IN SCOUT FOV: YES @ t={observed_info['t_s']:.2f}s  cos={observed_info['front_cos']:.2f}"
        if observed_info is not None
        else "1. MARKER IN SCOUT FOV: SCANNING TOWER EXTERIOR"
    )
    obs_col = (52, 211, 153) if observed_info is not None else (203, 213, 225)

    if cleared_info is not None:
        clr_txt = f"2. SECTOR CLEARED: YES @ t={cleared_info['t_s']:.2f}s (dist={cleared_info['scout_dist_to_verify_zone_m']:.2f}m)"
        clr_col = (52, 211, 153)
    elif observed_info is not None:
        clr_txt = f"2. SECTOR CLEARED: FLYING PAST (dist={dist_scout_to_verify:.2f}m, req >={c['vacate_radius_m']:.1f}m)"
        clr_col = (255, 209, 102)
    else:
        clr_txt = "2. SECTOR CLEARED: WAIT MARKER OBSERVATION"
        clr_col = (148, 163, 184)

    v_vis = geom["marker_visibility"][VERIFIER_NAME]
    if verify_hold_s >= c["verify_hold_s"]:
        gate_txt = f"3. VERIFIER HOLD: CENTERED IN FOV ({verify_hold_s:.2f}s >= {c['verify_hold_s']:.1f}s)"
        gate_col = (52, 211, 153)
    elif cleared_info is not None:
        gate_txt = f"3. VERIFIER GATE: APPROACHING (dist={v_vis['dist_m']:.2f}m, cos={v_vis['front_cos']:.2f})"
        gate_col = (87, 222, 255)
    else:
        gate_txt = f"3. VERIFIER GATE: STANDBY OUTSIDE (err={geom['verifier_standby_error_m']:.2f}m)"
        gate_col = (255, 209, 102)

    gate_lines = [
        (obs_txt, obs_col),
        (clr_txt, clr_col),
        (gate_txt, gate_col),
        (
            f"4. JOINT HOLD: {joint_hold_s:.2f}s / {hold_target:.1f}s   |   Min Sep: {geom['min_pair_m']:.2f} m",
            (52, 211, 153) if joint_hold_s >= hold_target else (226, 232, 240),
        ),
        (
            f"5. COVERAGE: {covered_deg:5.1f} / 360.0 deg   |   Tower InFrame: {'YES' if geom['all_target_in_frame'] else 'NO'}",
            (203, 213, 225),
        ),
    ]
    for g_idx, (txt, col) in enumerate(gate_lines):
        cv2.putText(canvas, txt, (1312, 692 + g_idx * 46), font, 0.43, col, 1, cv2.LINE_AA)

    # Bottom-left 4 milestone pills (y=776..824)
    cv2.line(canvas, (0, 764), (1280, 764), (48, 58, 72), 2)
    pill_specs = (
        ("staging", "1. STAGING"),
        ("marker_observed", "2. MARKER SEEN"),
        ("sector_cleared", "3. SECTOR CLEAR"),
        ("verify_and_orbit_complete", "4. VERIFY+ORBIT"),
    )
    pill_w = 298
    for idx, (key, title) in enumerate(pill_specs):
        px = 16 + idx * (pill_w + 18)
        py = 776
        done = key in reached_phases
        active = (not done) and (active_milestone == key)
        bg = (24, 62, 50) if done else ((58, 48, 24) if active else (26, 32, 42))
        border = (52, 211, 153) if done else ((255, 209, 102) if active else (56, 66, 82))
        cv2.rectangle(canvas, (px, py), (px + pill_w, py + 48), bg, -1)
        cv2.rectangle(canvas, (px, py), (px + pill_w, py + 48), border, 2)
        tag = f"OK {reached_phases[key]['t_s']:.1f}s" if done else ("ACTIVE" if active else "WAIT")
        cv2.putText(canvas, title, (px + 12, py + 21), font, 0.46, (240, 244, 248), 1, cv2.LINE_AA)
        cv2.putText(canvas, tag, (px + 12, py + 40), font, 0.40, border, 1, cv2.LINE_AA)

    _draw_locate_verify_minimap(
        canvas, task, agents, trails_xy, swept_intervals, marker_info, observed_info, cleared_info, 18, 836, 460, 230
    )

    cv2.rectangle(canvas, (494, 836), (1264, 1066), (26, 32, 42), -1)
    cv2.rectangle(canvas, (494, 836), (1264, 840), (87, 222, 255), -1)
    airborne_col = any(
        agents[n]["collision"] and geom["agls_m"][n] > c["ground_contact_margin_m"]
        for n in NAMES
    )
    d1_slot_txt = f"{dist_scout_to_verify:.2f} m" if dist_scout_to_verify is not None else "N/A"
    info_lines = [
        ("OBSERVATION-DRIVEN ORBIT & VERIFY TELEMETRY", (87, 222, 255), 0.52, 2),
        (
            f"Scout Orbit Arc: {abs(cum_orbit_deg):5.1f} / 360.0 deg   |   R_scout: {geom['radii_m'][SCOUT_NAME]:.2f} m",
            (52, 211, 153) if abs(cum_orbit_deg) >= 350.0 else (226, 232, 240),
            0.46,
            1,
        ),
        (
            f"Verifier Dist->Marker: {v_vis['dist_m']:.2f} m  |  FrontCos: {v_vis['front_cos']:.2f}  |  Scout->Zone: {d1_slot_txt}",
            (226, 232, 240),
            0.44,
            1,
        ),
        (
            f"Scout Z: {agents[SCOUT_NAME]['position_world_ned_m'][2]:.2f}m  Verifier Z: {agents[VERIFIER_NAME]['position_world_ned_m'][2]:.2f}m  |  Tower in FPV: {'YES' if geom['all_target_in_frame'] else 'NO'}",
            (203, 213, 225),
            0.43,
            1,
        ),
        (
            f"Min Sep: {geom['min_pair_m']:.2f} m (lim >= {c['min_separation_m']:.1f}m)   |   Airborne Collisions: {'YES' if airborne_col else '0'}",
            (52, 211, 153) if (geom["min_pair_m"] >= c["min_separation_m"] and not airborne_col) else (248, 113, 113),
            0.46,
            1,
        ),
    ]
    for idx, (text, col, scale, thick) in enumerate(info_lines):
        cv2.putText(canvas, text, (510, 872 + idx * 41), font, scale, col, thick, cv2.LINE_AA)

    cv2.line(canvas, (1280, 938), (1920, 938), (48, 58, 72), 2)
    cv2.rectangle(canvas, (1296, 948), (1904, 1068), (26, 32, 42), -1)
    cv2.rectangle(canvas, (1296, 948), (1904, 952), (52, 211, 153), -1)
    t2d = task["target"]["target_2d_ned_m"]
    summary = [
        (
            f"TASK: {task['id']} ({task['level']})  |  {len(reached_phases)}/{len(task['phase_order'])} MILESTONES",
            (52, 211, 153),
            0.50,
            2,
        ),
        (
            f"Forest Tower ({t2d[0]:.1f}, {t2d[1]:.1f})  |  3D Marker Az={marker_info['azimuth_deg']:.1f}d ({marker_info['wall_face']})",
            (203, 213, 225),
            0.43,
            1,
        ),
        (
            f"Verify Hold: {verify_hold_s:.2f}s / {c['verify_hold_s']:.1f}s   |   Joint Hold: {joint_hold_s:.2f}s / {hold_target:.1f}s",
            status_color,
            0.44,
            1,
        ),
    ]
    for idx, (text, col, scale, thick) in enumerate(summary):
        cv2.putText(canvas, text, (1310, 982 + idx * 33), font, scale, col, thick, cv2.LINE_AA)
    return canvas


def _ffmpeg_writer(output_mp4, width, height, fps=HZ):
    tools_ffmpeg = Path(__file__).resolve().parents[3] / ".tools/bin/ffmpeg"
    ffmpeg_bin = shutil.which("ffmpeg") or (str(tools_ffmpeg) if tools_ffmpeg.exists() else "ffmpeg")
    cmd = [
        ffmpeg_bin, "-y", "-loglevel", "error",
        "-f", "rawvideo", "-vcodec", "rawvideo",
        "-s", f"{width}x{height}", "-pix_fmt", "rgb24",
        "-r", str(fps), "-i", "-",
        "-an", "-c:v", "libx264", "-pix_fmt", "yuv420p",
        "-crf", "18", "-preset", "medium", "-movflags", "+faststart",
        str(output_mp4),
    ]
    return subprocess.Popen(cmd, stdin=subprocess.PIPE)


def capture(client, task, work, spawn_origins, out_dir, *, spawn_marker_fn=None):
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    client.simPause(True)
    client.reset()
    client.simPause(True)
    apply_collection_lighting(client, {"scene_id": "forest", "capture": {}})
    for setting in ("r.MotionBlurQuality 0", "r.DepthOfFieldQuality 0", "r.LensFlareQuality 0"):
        client.simRunConsoleCommand(setting)

    if spawn_marker_fn is None:
        from run_benchmark import spawn_tower_red_marker
        spawn_marker_fn = spawn_tower_red_marker
    scene_objects = spawn_marker_fn(client, task, work)
    marker_info = scene_objects["red_anomaly_marker"]
    nominal_verify = derive_verify_station(task, marker_info)

    for name in NAMES:
        client.enableApiControl(True, vehicle_name=name)
        if not client.armDisarm(True, vehicle_name=name):
            raise RuntimeError(f"Failed to arm {name}")

    hfov = float(task["camera_mount"]["hfov_deg"])
    sensor, overview = cameras(client, task, spawn_origins)
    for step in range(20):
        stamp, agents = observations(client, spawn_origins)
        command(client, task, agents, 0.0)
        if step in (0, 10, 19):
            read_images(sensor, spawn_origins, agents, stamp, hfov)
        client.simContinueForTime(STEP)

    frames = []
    reached_phases = {}
    phase_idx = 0

    prev_orbit_az = None
    net_orbit_deg = 0.0
    swept_intervals = []

    obs_since_ns = None
    obs_streak = 0
    observed_info = None
    post_obs_arc_deg = 0.0
    cleared_info = None

    verify_hold_since = None
    best_verify_hold_s = 0.0
    joint_hold_since = None
    joint_hold_s = 0.0
    trails_xy = {n: [] for n in NAMES}

    c = task["criteria"]
    uv_margin = float(c["scout_marker_uv_margin"])
    marker_az = wrap_360(marker_info["azimuth_deg"])
    max_frames = int((TOTAL_MOTION_S + 14.0) * HZ)

    tmp_mp4 = out_dir / ".tmp_demo_video.mp4"
    proc = _ffmpeg_writer(tmp_mp4, 1920, 1080, fps=HZ)
    try:
        for index in range(max_frames):
            stamp, agents = observations(client, spawn_origins)
            if not frames:
                zero = stamp
            t = (stamp - zero) / 1e9
            images = read_images(sensor, spawn_origins, agents, stamp, hfov)

            geom = frame_geometry(task, agents, marker_info=marker_info)
            for n in NAMES:
                trails_xy[n].append(agents[n]["position_world_ned_m"][:2])
                if agents[n]["collision"] and geom["agls_m"][n] > c["ground_contact_margin_m"]:
                    raise RuntimeError(f"Airborne collision for {n} at t={t:.2f}s")

            scout_pos = geom["positions"][SCOUT_NAME]
            ver_pos = geom["positions"][VERIFIER_NAME]
            scout_r = geom["radii_m"][SCOUT_NAME]
            scout_az = geom["azimuths_deg"][SCOUT_NAME]
            scout_alt_ok = c["alt_min_ned_m"] <= scout_pos[2] <= c["alt_max_ned_m"]
            ver_alt_ok = c["alt_min_ned_m"] <= ver_pos[2] <= c["alt_max_ned_m"]

            if index == 0:
                min_stg_r = min(geom["radii_m"].values())
                if not (
                    min_stg_r >= c["min_staging_radius_m"]
                    and geom["max_speed_mps"] <= c["start_speed_mps"]
                    and scout_alt_ok
                    and ver_alt_ok
                ):
                    raise RuntimeError(f"Initial staging rejected: min_r={min_stg_r:.3f}m")
                reached_phases["staging"] = {"frame": 0, "t_s": t}
                phase_idx = 1

            in_orbit_band = (c["orbit_r_min_m"] <= scout_r <= c["orbit_r_max_m"]) and scout_alt_ok
            step_d_az = 0.0
            if in_orbit_band:
                if prev_orbit_az is not None:
                    step_d_az = wrap_deg(scout_az - prev_orbit_az)
                    net_orbit_deg += step_d_az
                    if geom["target_in_frame"][SCOUT_NAME]:
                        add_arc_interval(swept_intervals, prev_orbit_az, step_d_az)
                prev_orbit_az = scout_az
            else:
                prev_orbit_az = None

            _, covered_now, _, gap_now = merge_circle_intervals(swept_intervals)
            dist_scout_to_verify = math.dist(scout_pos, nominal_verify["world_ned_m"])

            s_vis = geom["marker_visibility"][SCOUT_NAME]
            if observed_info is None and s_vis is not None:
                sees_now = (
                    in_orbit_band
                    and s_vis["in_frame"]
                    and uv_margin <= s_vis["u"] <= (1.0 - uv_margin)
                    and uv_margin <= s_vis["v"] <= (1.0 - uv_margin)
                    and s_vis["front_cos"] >= c["scout_marker_min_front_cos"]
                    and s_vis["dist_m"] <= c["scout_marker_max_dist_m"]
                )
                if sees_now:
                    if obs_since_ns is None:
                        obs_since_ns = stamp
                        obs_streak = 1
                    else:
                        obs_streak += 1
                    if (stamp - obs_since_ns) / 1e9 >= c["scout_marker_min_obs_s"] - 1e-6 or obs_streak >= 3:
                        observed_info = {
                            "frame": index,
                            "t_s": t,
                            "scout_azimuth_deg": scout_az,
                            "marker_dist_m": s_vis["dist_m"],
                            "front_cos": s_vis["front_cos"],
                            "uv": [s_vis["u"], s_vis["v"]],
                        }
                        reached_phases["marker_observed"] = {"frame": index, "t_s": t}
                        phase_idx = 2
                        print(
                            f"Observed 3D red marker in Scout FPV at frame {index} (t={t:.2f}s, az={scout_az:.1f}d, cos={s_vis['front_cos']:.2f})",
                            flush=True,
                        )
                else:
                    obs_since_ns = None
                    obs_streak = 0

            if observed_info is not None and cleared_info is None and index > observed_info["frame"]:
                post_obs_arc_deg += step_d_az
                orbit_dir = 1.0 if post_obs_arc_deg >= 0.0 else -1.0
                signed_past = orbit_dir * wrap_deg(scout_az - marker_az)
                if (
                    abs(post_obs_arc_deg) >= 15.0
                    and signed_past >= c["vacate_sector_deg"]
                    and dist_scout_to_verify >= c["vacate_radius_m"]
                ):
                    cleared_info = {
                        "frame": index,
                        "t_s": t,
                        "scout_azimuth_deg": scout_az,
                        "sector_clearance_deg": signed_past,
                        "scout_dist_to_verify_zone_m": dist_scout_to_verify,
                    }
                    reached_phases["sector_cleared"] = {"frame": index, "t_s": t}
                    phase_idx = 3
                    print(
                        f"Sector cleared at frame {index} (t={t:.2f}s, dist={dist_scout_to_verify:.2f}m, past={signed_past:.1f}d)",
                        flush=True,
                    )

            v_vis = geom["marker_visibility"][VERIFIER_NAME]
            if cleared_info is not None and index > cleared_info["frame"] and v_vis is not None:
                at_verify = (
                    c["verify_min_dist_m"] <= v_vis["dist_m"] <= c["verify_max_dist_m"]
                    and v_vis["in_frame"]
                    and abs(v_vis["u"] - 0.5) <= c["verify_fov_center_u_tol"]
                    and abs(v_vis["v"] - 0.5) <= c["verify_fov_center_v_tol"]
                    and v_vis["front_cos"] >= c["verify_min_front_cos"]
                    and ver_alt_ok
                    and geom["speeds_mps"][VERIFIER_NAME] <= c["verify_hold_speed_mps"]
                )
                if at_verify:
                    if verify_hold_since is None:
                        verify_hold_since = stamp
                    best_verify_hold_s = max(best_verify_hold_s, (stamp - verify_hold_since) / 1e9)
                else:
                    verify_hold_since = None

                scout_done = (
                    abs(net_orbit_deg) >= c["min_orbit_arc_deg"] - 1e-6
                    and gap_now <= c["max_uncovered_gap_deg"]
                    and scout_alt_ok
                    and geom["speeds_mps"][SCOUT_NAME] <= c["max_hold_speed_mps"]
                    and dist_scout_to_verify >= c["scout_terminal_clear_m"]
                )
                if at_verify and scout_done:
                    if joint_hold_since is None:
                        joint_hold_since = stamp
                    joint_hold_s = (stamp - joint_hold_since) / 1e9
                    if (
                        phase_idx == 3
                        and best_verify_hold_s >= c["verify_hold_s"] - 1e-6
                        and joint_hold_s >= c["joint_hold_s"] - 1e-6
                    ):
                        reached_phases["verify_and_orbit_complete"] = {"frame": index, "t_s": t}
                        phase_idx = 4
                        print(f"Reached verify_and_orbit_complete at frame {index} (t={t:.2f}s)", flush=True)
                else:
                    joint_hold_since = None
                    joint_hold_s = 0.0

            active_ms = (
                task["phase_order"][phase_idx]
                if phase_idx < len(task["phase_order"])
                else task["phase_order"][-1]
            )
            hud_img = demo_view(
                images,
                task,
                agents,
                t,
                reached_phases,
                geom=geom,
                marker_info=marker_info,
                cum_orbit_deg=net_orbit_deg,
                swept_intervals=swept_intervals,
                covered_deg=covered_now,
                observed_info=observed_info,
                cleared_info=cleared_info,
                dist_scout_to_verify=dist_scout_to_verify,
                verify_hold_s=best_verify_hold_s,
                joint_hold_s=joint_hold_s,
                trails_xy=trails_xy,
                active_milestone=active_ms,
            )
            proc.stdin.write(hud_img.tobytes())

            t_clr = cleared_info["t_s"] if cleared_info is not None else None
            command(client, task, agents, t, marker_info=marker_info, t_cleared_s=t_clr)

            frames.append({
                "frame": index,
                "simulation_timestamp_ns": stamp,
                "t_s": t,
                "agents": agents,
            })

            if index % 40 == 0:
                print(
                    f"Frame {index:3}  t={t:5.2f}s  arc={abs(net_orbit_deg):5.1f}d  "
                    f"obs={'Y' if observed_info else 'N'}  clr={'Y' if cleared_info else 'N'}  "
                    f"v_hold={best_verify_hold_s:.2f}s  j_hold={joint_hold_s:.2f}s",
                    flush=True,
                )
            if (
                phase_idx == len(task["phase_order"])
                and joint_hold_since is not None
                and joint_hold_s >= c["joint_hold_s"] + 0.30
            ):
                break
            client.simContinueForTime(STEP)
    finally:
        if proc.stdin:
            proc.stdin.close()
        rc = proc.wait()
        if rc != 0:
            raise RuntimeError(f"ffmpeg failed with exit code {rc}")

    traj_payload = {
        "schema": "cofly-trajectory-v2",
        "task_id": task["task_id"],
        "hz": HZ,
        "overview_camera": overview,
        "scene_objects": scene_objects,
        "frames": frames,
    }
    result = evaluate(task, traj_payload)
    if not result["success"]:
        write_json(out_dir / "metrics.json", result)
        raise RuntimeError(f"Episode failed evaluation: {json.dumps(result['checks'])}")

    write_json(out_dir / "trajectory.json", traj_payload)
    write_json(out_dir / "metrics.json", result)
    tmp_mp4.replace(out_dir / "demo_video.mp4")
    print(
        f"L2-11 PASS: {len(frames)} frames, duration {result['duration_s']:.2f}s, "
        f"orbit={result['scout_orbit_arc_deg']:.2f}d, verify_hold={result['best_verify_hold_s']:.2f}s, "
        f"min_sep={result['min_separation_m']:.2f}m",
        flush=True,
    )
    return result
