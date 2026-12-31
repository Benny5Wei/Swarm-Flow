"""SimpleFlight controller, synchronized 4-drone sensors, and 6-stream episode writer for CoFly-S L2-4."""
from contextlib import ExitStack
import json
import math
import shutil
import subprocess

import cosysairsim as air
import cv2
import numpy as np

from evaluator import (
    CAMERA_HFOV_DEG,
    CAMERA_PITCH_DEG,
    FLIGHT_ALTITUDE_Z_NED_M,
    GOAL_CENTER_NED_M,
    GROUP_A,
    GROUP_B,
    NAMES,
    PHASE_ORDER,
    START_CENTER_NED_M,
    body_slot_to_ned,
    evaluate,
    frame_geometry,
    write_json,
)
from image_capture import ImageCapture
from landmark_framing import quaternion, xyz
from runtime import CameraRig, VideoSink

HZ = 20
STEP = 1.0 / HZ
MAX_SPEED_MPS = 5.5

T_INIT_HOLD = 0.60
T_SPLIT = 6.00
T_BYPASS = 9.00
T_REJOIN_1 = 4.00
T_REJOIN_2 = 6.00
T_FINAL_HOLD = 3.40
TOTAL_MOTION_S = T_INIT_HOLD + T_SPLIT + T_BYPASS + T_REJOIN_1 + T_REJOIN_2 + T_FINAL_HOLD

STREAM_SIZES = {
    "Drone1": (1280, 720),
    "Drone2": (1280, 720),
    "Drone3": (1280, 720),
    "Drone4": (1280, 720),
    "overview": (1280, 720),
    "demo": (1920, 1080),
}

# High-oblique upstream overview camera clearing Pillar (top z_ned ~ -31.7 m) and framing start -> split -> rejoin.
OVERVIEW_EYE_NED_M = [150.0, -8.0, -58.0]
OVERVIEW_LOOK_NED_M = [122.0, -10.5, -5.5]
OVERVIEW_HFOV_DEG = 84.0

DRONE_COLORS_RGB = {
    "Drone1": (87, 222, 255),
    "Drone2": (52, 211, 153),
    "Drone3": (255, 209, 102),
    "Drone4": (244, 114, 182),
}


def _min_jerk(u):
    u = min(1.0, max(0.0, u))
    return u * u * u * (10.0 - 15.0 * u + 6.0 * u * u)


def _waypoint_table(task):
    z = FLIGHT_ALTITUDE_Z_NED_M if task is None else task["parameters"]["flight_z_ned_m"]
    heading = 180.0 if task is None else task["site"]["heading_deg"]
    start_c = START_CENTER_NED_M if task is None else task["site"]["start_center_ned_m"]
    goal_c = GOAL_CENTER_NED_M if task is None else task["site"]["goal_center_ned_m"]
    slots = (
        {
            "Drone1": [0.0, -4.5, 0.0],
            "Drone2": [0.0, -1.5, 0.0],
            "Drone3": [0.0, 1.5, 0.0],
            "Drone4": [0.0, 4.5, 0.0],
        }
        if task is None else task["formation"]["slots_body_m"]
    )
    start_slots = {n: body_slot_to_ned(start_c, heading, slots[n]) for n in NAMES}
    goal_slots = {n: body_slot_to_ned(goal_c, heading, slots[n]) for n in NAMES}
    split_slots = {
        "Drone1": [137.5, 4.2, z],
        "Drone2": [135.0, 1.5, z],
        "Drone3": [137.5, -23.6, z],
        "Drone4": [135.0, -25.0, z],
    }
    exit_slots = {
        "Drone1": [106.0, 4.2, z],
        "Drone2": [103.0, 1.5, z],
        "Drone3": [106.0, -23.5, z],
        "Drone4": [102.6, -24.8, z],
    }
    bend_slots = {
        "Drone1": [99.2, 3.2, z],
        "Drone2": [99.2, 0.2, z],
        "Drone3": [99.8, -13.5, z],
        "Drone4": [98.2, -16.8, z],
    }
    return start_slots, split_slots, exit_slots, bend_slots, goal_slots


def trajectory_phase_at(t):
    t1 = T_INIT_HOLD
    t2 = t1 + T_SPLIT
    t3 = t2 + T_BYPASS
    t4 = t3 + T_REJOIN_1
    t5 = t4 + T_REJOIN_2
    if t <= t1:
        return "initial_united_formation", "1. UNITED FORMATION"
    if t <= t2:
        return "split_entry", "2. SPLIT LEFT (+Y) & RIGHT (-Y)"
    if t <= t3:
        return "opposite_side_bypass", "3. OPPOSITE-SIDE PILLAR BYPASS"
    if t <= t4:
        return "cross_finish_line", "4. CROSS FINISH LINE & CONVERGE"
    if t <= t5:
        return "rejoin_rally_hold", "5. REJOIN DOWNSTREAM RALLY ZONE"
    return "rejoin_rally_hold", "5. RALLY FORMATION HOLD"


def reference_pose(task, name, t):
    """Smooth 3D NED reference position and fixed departure yaw (deg) for drone `name` at time `t`."""
    start_slots, split_slots, exit_slots, bend_slots, goal_slots = _waypoint_table(task)
    yaw_deg = 180.0 if task is None else float(task["site"]["heading_deg"])
    t1 = T_INIT_HOLD
    t2 = t1 + T_SPLIT
    t3 = t2 + T_BYPASS
    t4 = t3 + T_REJOIN_1
    t5 = t4 + T_REJOIN_2

    def _lerp(a, b, u):
        s = _min_jerk(u)
        return np.array([a[k] + s * (b[k] - a[k]) for k in range(3)], dtype=float)

    if t <= t1:
        return np.array(start_slots[name], dtype=float), yaw_deg
    if t <= t2:
        return _lerp(start_slots[name], split_slots[name], (t - t1) / T_SPLIT), yaw_deg
    if t <= t3:
        return _lerp(split_slots[name], exit_slots[name], (t - t2) / T_BYPASS), yaw_deg
    if t <= t4:
        return _lerp(exit_slots[name], bend_slots[name], (t - t3) / T_REJOIN_1), yaw_deg
    if t <= t5:
        return _lerp(bend_slots[name], goal_slots[name], (t - t4) / T_REJOIN_2), yaw_deg
    return np.array(goal_slots[name], dtype=float), yaw_deg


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


def _drive_to_targets(client, agents, targets, feedforwards, yaw_deg):
    for name, state in agents.items():
        target = targets[name]
        ff = feedforwards[name]
        pos = np.array(state["position_world_ned_m"], dtype=float)
        vel = np.array(state["velocity_world_ned_mps"], dtype=float)
        velocity = ff + 2.40 * (target - pos) - 0.65 * (vel - ff)
        speed = float(np.linalg.norm(velocity))
        if speed > MAX_SPEED_MPS:
            velocity *= MAX_SPEED_MPS / speed
        client.moveByVelocityAsync(
            *map(float, velocity),
            0.4,
            drivetrain=air.DrivetrainType.MaxDegreeOfFreedom,
            yaw_mode=air.YawMode(is_rate=False, yaw_or_rate=float(yaw_deg)),
            vehicle_name=name,
        )
        state["reference_world_ned_m"] = target.tolist()
        state["command_velocity_world_ned_mps"] = velocity.tolist()
        state["command_yaw_deg"] = float(yaw_deg)


def command(client, task, agents, t):
    eps = 0.005
    targets = {}
    feedforwards = {}
    yaw = float(task["site"]["heading_deg"])
    for name in NAMES:
        target, yaw = reference_pose(task, name, t)
        nxt, _ = reference_pose(task, name, t + eps)
        prv, _ = reference_pose(task, name, max(0.0, t - eps))
        denom = (t + eps) - max(0.0, t - eps)
        targets[name] = target
        feedforwards[name] = (nxt - prv) / denom
    _drive_to_targets(client, agents, targets, feedforwards, yaw)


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


def _draw_split_minimap(canvas, task, agents, trails, x0, y0, w, h):
    """Draw top-down XY canyon bifurcation map (heading -X -> right, left +Y -> up)."""
    cv2.rectangle(canvas, (x0, y0), (x0 + w, y0 + h), (22, 27, 35), -1)
    cv2.rectangle(canvas, (x0, y0), (x0 + w, y0 + h), (52, 62, 78), 1)
    font = cv2.FONT_HERSHEY_SIMPLEX
    cv2.putText(canvas, "TOP-DOWN RIVER BIFURCATION (-X -> RIGHT, +Y LEFT UP)", (x0 + 10, y0 + 18),
                font, 0.37, (176, 188, 204), 1, cv2.LINE_AA)

    x_hi, x_lo = 150.0, 84.0
    y_lo, y_hi = -29.5, 8.5
    pad_l, pad_r, pad_t, pad_b = 14, 14, 24, 14
    scale = min((w - pad_l - pad_r) / (x_hi - x_lo), (h - pad_t - pad_b) / (y_hi - y_lo))
    ox = x0 + 0.5 * (w - (x_hi - x_lo) * scale)
    oy = y0 + pad_t + 0.5 * (h - pad_t - pad_b - (y_hi - y_lo) * scale)

    def to_px(wx, wy):
        return int(round(ox + (x_hi - wx) * scale)), int(round(oy + (y_hi - wy) * scale))

    # Left (+Y) and Right (-Y) channel shading
    cv2.rectangle(canvas, to_px(136, 7.0), to_px(104, -1.0), (20, 44, 38), -1)
    cv2.rectangle(canvas, to_px(136, -22.5), to_px(104, -27.0), (48, 40, 22), -1)
    cv2.putText(canvas, "GrpA LEFT (+Y)", to_px(135, 6.2), font, 0.32, (52, 211, 153), 1, cv2.LINE_AA)
    cv2.putText(canvas, "GrpB RIGHT (-Y)", to_px(135, -28.0), font, 0.32, (255, 209, 102), 1, cv2.LINE_AA)

    # Rally zone rectangle
    rz = task["site"]["rally_zone"]
    rz1 = to_px(rz["x_max_ned_m"], rz["y_max_ned_m"])
    rz2 = to_px(rz["x_min_ned_m"], rz["y_min_ned_m"])
    cv2.rectangle(canvas, rz1, rz2, (22, 52, 46), -1)
    cv2.rectangle(canvas, rz1, rz2, (52, 211, 153), 1)
    cv2.putText(canvas, "RALLY", (rz1[0] + 4, rz1[1] + 13), font, 0.33, (52, 211, 153), 1, cv2.LINE_AA)

    # Pillar bounding box
    pier = task["site"]["pier"]
    p1 = to_px(pier["bounds_x_ned_m"][1], pier["bounds_y_ned_m"][1])
    p2 = to_px(pier["bounds_x_ned_m"][0], pier["bounds_y_ned_m"][0])
    cv2.rectangle(canvas, p1, p2, (130, 52, 42), -1)
    cv2.rectangle(canvas, p1, p2, (248, 113, 113), 2)
    pc = to_px(*pier["center_ned_m"])
    cv2.putText(canvas, "PILLAR", (pc[0] - 24, pc[1] + 4), font, 0.38, (254, 226, 226), 1, cv2.LINE_AA)

    # Finish line
    fin_x = task["site"]["finish_line_x_ned_m"]
    ft, fb = to_px(fin_x, 7.5), to_px(fin_x, -26.5)
    for sy in range(ft[1], fb[1], 10):
        cv2.line(canvas, (ft[0], sy), (ft[0], min(fb[1], sy + 5)), (52, 211, 153), 2)
    cv2.putText(canvas, "FIN", (ft[0] - 24, ft[1] + 12), font, 0.32, (52, 211, 153), 1, cv2.LINE_AA)

    for n in NAMES:
        pts_list = trails.get(n, [])
        if len(pts_list) >= 2:
            arr = np.array([to_px(px, py) for px, py in pts_list], dtype=np.int32)
            cv2.polylines(canvas, [arr], False, DRONE_COLORS_RGB[n], 2, cv2.LINE_AA)

    for n in NAMES:
        pt = to_px(*agents[n]["position_world_ned_m"][:2])
        cv2.circle(canvas, pt, 5, DRONE_COLORS_RGB[n], -1, cv2.LINE_AA)
        cv2.putText(canvas, n[-1], (pt[0] + 6, pt[1] + 4), font, 0.36, DRONE_COLORS_RGB[n], 1, cv2.LINE_AA)


def demo_view(images, task, agents, elapsed, reached_phases, *, hold_s=0.0, trails=None, active_milestone=""):
    """4-drone 1920x1080 RGB composite: 720p overview + 4 FPVs + split/bypass/rejoin HUD."""
    canvas = np.full((1080, 1920, 3), [18, 22, 28], np.uint8)
    font = cv2.FONT_HERSHEY_SIMPLEX
    traj_ms, seg_label = trajectory_phase_at(elapsed)
    banner_ms = active_milestone or traj_ms
    ms_labels = {
        "initial_united_formation": "1. INITIAL UNITED FORMATION",
        "split_entry": "2. SPLIT LEFT (+Y) & RIGHT (-Y)",
        "opposite_side_bypass": "3. OPPOSITE-SIDE PILLAR BYPASS",
        "cross_finish_line": "4. CROSS FINISH LINE & CONVERGE",
        "rejoin_rally_hold": "5. DOWNSTREAM RALLY REJOIN & HOLD",
    }
    seg_label = ms_labels.get(banner_ms, seg_label)
    hold_target = task["criteria"]["joint_hold_s"]
    all_done = len(reached_phases) == len(PHASE_ORDER)
    status_text = (
        f"RALLY REJOIN HOLD  {hold_s:04.2f}s / {hold_target:.1f}s"
        if (all_done and hold_s > 0.0) else seg_label
    )
    status_color = (52, 211, 153) if (all_done and hold_s > 0.0) else (255, 209, 102)

    # Header bar (0..44)
    cv2.rectangle(canvas, (0, 0), (1920, 44), (26, 32, 42), -1)
    cv2.putText(canvas, "SWARM-FLOW  |  COFLY-S L2-4 SPLIT BYPASS & REJOIN (CANYON)",
                (18, 30), font, 0.64, (242, 245, 248), 2, cv2.LINE_AA)
    cv2.putText(canvas, status_text, (1040, 30), font, 0.58, status_color, 2, cv2.LINE_AA)
    cv2.putText(canvas, f"t = {elapsed:05.2f} s", (1750, 30), font, 0.64, (226, 232, 240), 2, cv2.LINE_AA)

    # Top-left 1280x720 overview (x=0..1280, y=44..764)
    ov = images["overview"]
    if ov.shape[:2] != (720, 1280):
        ov = cv2.resize(ov, (1280, 720), interpolation=cv2.INTER_AREA)
    canvas[44:764, 0:1280] = ov
    cv2.rectangle(canvas, (14, 56), (565, 88), (18, 22, 28), -1)
    cv2.putText(canvas, "OVERVIEW  /  CANYON PILLAR (119,-12) SPLIT & REJOIN",
                (24, 79), font, 0.48, (235, 240, 245), 1, cv2.LINE_AA)

    # Right column: 4 stacked 352x198 FPVs + 288px telemetry strips (y=44..924, 220px each)
    cv2.line(canvas, (1280, 44), (1280, 1080), (48, 58, 72), 2)
    geom = frame_geometry(task, agents)
    for idx, name in enumerate(NAMES):
        y0 = 44 + idx * 220
        grp = "GrpA LEFT(+Y)" if name in GROUP_A else "GrpB RIGHT(-Y)"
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
        clr = geom["left_clearances_m"][name] if name in GROUP_A else geom["right_clearances_m"][name]
        col_flag = agents[name]["collision"]
        strip = [
            (f"X:{pos[0]:6.2f}m  Y:{pos[1]:+6.2f}m", (226, 232, 240)),
            (f"AGL:{agl:5.2f}m  Spd:{spd:4.2f}m/s", accent),
            (f"{'ClrL' if name in GROUP_A else 'ClrR'}: {clr:+5.2f} m",
             (52, 211, 153) if clr >= 1.2 else (255, 209, 102)),
            (f"Fin:{'CROSSED' if geom['past_finish'][name] else 'RUN'}  Col:{'YES' if col_flag else '0'}",
             (248, 113, 113) if col_flag else (52, 211, 153)),
        ]
        for r_i, (txt, col) in enumerate(strip):
            cv2.putText(canvas, txt, (1642, y0 + 56 + r_i * 40), font, 0.43, col, 1, cv2.LINE_AA)

    # Bottom-left (x=0..1280, y=764..1080): 5 milestone pills + minimap + telemetry card
    cv2.line(canvas, (0, 764), (1280, 764), (48, 58, 72), 2)
    pill_defs = (
        ("initial_united_formation", "1. UNITED"),
        ("split_entry", "2. SPLIT L/R"),
        ("opposite_side_bypass", "3. OPPOSITE"),
        ("cross_finish_line", "4. FINISH"),
        ("rejoin_rally_hold", "5. REJOIN+HOLD"),
    )
    pill_w = 242
    for idx, (key, title) in enumerate(pill_defs):
        px = 16 + idx * (pill_w + 9)
        py = 776
        done = key in reached_phases
        active = (not done) and (banner_ms == key)
        bg = (24, 62, 50) if done else ((58, 48, 24) if active else (26, 32, 42))
        border = (52, 211, 153) if done else ((255, 209, 102) if active else (56, 66, 82))
        cv2.rectangle(canvas, (px, py), (px + pill_w, py + 44), bg, -1)
        cv2.rectangle(canvas, (px, py), (px + pill_w, py + 44), border, 2)
        tag = f"OK {reached_phases[key]['t_s']:.1f}s" if done else ("ACTIVE" if active else "WAIT")
        cv2.putText(canvas, title, (px + 10, py + 19), font, 0.44, (240, 244, 248), 1, cv2.LINE_AA)
        cv2.putText(canvas, tag, (px + 10, py + 37), font, 0.40, border, 1, cv2.LINE_AA)

    _draw_split_minimap(canvas, task, agents, trails or {}, 16, 832, 530, 234)

    cv2.rectangle(canvas, (560, 832), (1268, 1066), (26, 32, 42), -1)
    cv2.rectangle(canvas, (560, 832), (1268, 836), (87, 222, 255), -1)
    any_col = any(agents[n]["collision"] for n in NAMES)
    opp_ok = geom["opposite_sides_ok"]
    info_lines = [
        ("SPLIT BYPASS & REJOIN TELEMETRY", (87, 222, 255), 0.50, 2),
        (f"Roster: GrpA(D1,D2)->LEFT(+Y) | GrpB(D3,D4)->RIGHT(-Y)  {'OK' if opp_ok else 'TRANSIT'}",
         (52, 211, 153) if opp_ok else (226, 232, 240), 0.41, 1),
        (f"Left Clr: {geom['min_group_a_left_clr_m']:+5.2f}m (>=2.5)  |  Right Clr: {geom['min_group_b_right_clr_m']:+5.2f}m (>=1.2)",
         (52, 211, 153) if opp_ok else (203, 213, 225), 0.42, 1),
        (f"Finish(X<=102): {geom['finish_crossed_count']}/4  |  Rally Err: {geom['max_goal_slot_error_m']:4.2f}m  Hold: {hold_s:4.2f}/{hold_target:.1f}s",
         (52, 211, 153) if geom["all_in_rally_zone"] else (255, 209, 102), 0.41, 1),
        (f"Min 3D Sep: {geom['min_pair_m']:.2f}m (>=2.0)  |  AGL: {geom['min_agl_m']:.2f}..{geom['max_agl_m']:.2f}m  |  Col: {'YES' if any_col else '0'}",
         (52, 211, 153) if (geom["min_pair_m"] >= 2.0 and not any_col) else (248, 113, 113), 0.42, 1),
    ]
    for idx, (text, col, sc, th) in enumerate(info_lines):
        cv2.putText(canvas, text, (574, 868 + idx * 42), font, sc, col, th, cv2.LINE_AA)

    # Bottom-right summary card (x=1280..1920, y=924..1080)
    cv2.line(canvas, (1280, 924), (1920, 924), (48, 58, 72), 2)
    cv2.rectangle(canvas, (1294, 936), (1906, 1068), (26, 32, 42), -1)
    cv2.rectangle(canvas, (1294, 936), (1906, 940), (52, 211, 153), -1)
    summary = [
        (f"TASK: {task['id']} ({task['level']})  |  {len(reached_phases)}/{len(PHASE_ORDER)} MILESTONES",
         (52, 211, 153), 0.48, 2),
        (f"Map: Canyon (UE 5.8.3)  |  Pillar [119,-12]  |  4 Drones @ {HZ} Hz",
         (203, 213, 225), 0.41, 1),
        (f"Inter-Grp Span: {geom['inter_group_lateral_span_m']:.2f}m  |  Rally Hold: {hold_s:.2f}s / {hold_target:.1f}s",
         status_color, 0.43, 1),
    ]
    for idx, (text, col, sc, th) in enumerate(summary):
        cv2.putText(canvas, text, (1308, 972 + idx * 38), font, sc, col, th, cv2.LINE_AA)
    return canvas


def _remux_faststart(src_mp4, dst_mp4):
    tmp = dst_mp4.with_suffix(".tmp.mp4")
    subprocess.run(
        ["ffmpeg", "-y", "-v", "error", "-i", str(src_mp4), "-c", "copy", "-movflags", "+faststart", str(tmp)],
        check=True,
    )
    tmp.replace(dst_mp4)


def _warmup_to_start(client, task, spawn_origins, sensor):
    yaw = float(task["site"]["heading_deg"])
    start_targets = {
        n: np.array(task["milestones"]["initial_united_formation"][n]["world_ned_m"], dtype=float)
        for n in NAMES
    }
    zeros = {n: np.zeros(3, dtype=float) for n in NAMES}

    lift_targets = {
        n: np.array([spawn_origins[n][0], spawn_origins[n][1], FLIGHT_ALTITUDE_Z_NED_M], dtype=float)
        for n in NAMES
    }
    for step in range(50):
        stamp, agents = observations(client, spawn_origins)
        _drive_to_targets(client, agents, lift_targets, zeros, yaw)
        if step in (0, 25, 49):
            read_images(sensor, spawn_origins, agents, stamp)
        client.simContinueForTime(STEP)

    for step in range(180):
        stamp, agents = observations(client, spawn_origins)
        _drive_to_targets(client, agents, start_targets, zeros, yaw)
        if step % 20 == 0:
            read_images(sensor, spawn_origins, agents, stamp)
        geom = frame_geometry(task, agents)
        start_agl_err = max(abs(a - task["parameters"]["nominal_agl_m"]) for a in geom["agls_m"].values())
        ready = (
            step >= 40
            and geom["max_united_slot_error_m"] <= 0.22
            and start_agl_err <= 0.30
            and geom["max_speed_mps"] <= 0.14
            and geom["max_heading_error_deg"] <= 5.0
        )
        if ready:
            print(f"Warmup settled at step {step}: slot_err={geom['max_united_slot_error_m']:.3f}m, spd={geom['max_speed_mps']:.3f}m/s", flush=True)
            return
        client.simContinueForTime(STEP)

    raise RuntimeError(f"Warmup failed to stabilize at initial_united_formation: {geom}")


def capture(client, task, work, spawn_origins):
    episode = work / "episode"
    episode.mkdir()
    write_json(episode / "task.json", task)
    write_json(episode / "task_spec.json", task)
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

    sensor, overview = cameras(client, spawn_origins)
    write_json(episode / "overview-camera.json", overview)
    _warmup_to_start(client, task, spawn_origins, sensor)

    frames = []
    reached_phases = {}
    phase_idx = 0
    hold_since = None
    trails = {n: [] for n in NAMES}
    c = task["criteria"]
    site = task["site"]
    pier_x_max = site["pier"]["bounds_x_ned_m"][1]
    pier_cx = site["pier"]["center_ned_m"][0]
    nominal_agl = task["parameters"]["nominal_agl_m"]
    max_frames = int((TOTAL_MOTION_S + 5.0) * HZ)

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
                trails[n].append(agents[n]["position_world_ned_m"][:2])
                if agents[n]["collision"]:
                    raise RuntimeError(f"Collision for {n} at t={t:.2f}s: {agents[n]}")

            agl_ok = c["min_agl_m"] <= geom["min_agl_m"] and geom["max_agl_m"] <= c["max_agl_m"]
            intra_ok = max(geom["group_a_intra_dist_m"], geom["group_b_intra_dist_m"]) <= c["max_intra_group_dist_m"]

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
                print(f"Reached initial_united_formation at frame {index} (t={t:.2f}s)", flush=True)

            cx = geom["centroid_ned_m"][0]
            if phase_idx == 1 and cx <= pier_x_max + 2.0 and geom["opposite_sides_ok"] and intra_ok and agl_ok:
                reached_phases["split_entry"] = {"frame": index, "t_s": t}
                phase_idx = 2
                print(f"Reached split_entry at frame {index} (t={t:.2f}s, span={geom['inter_group_lateral_span_m']:.2f}m)", flush=True)

            if phase_idx == 2 and cx <= pier_cx and geom["opposite_sides_ok"] and intra_ok and agl_ok:
                reached_phases["opposite_side_bypass"] = {"frame": index, "t_s": t}
                phase_idx = 3
                print(
                    f"Reached opposite_side_bypass at frame {index} (t={t:.2f}s, "
                    f"clrL={geom['min_group_a_left_clr_m']:.2f}m, clrR={geom['min_group_b_right_clr_m']:.2f}m)",
                    flush=True,
                )

            if phase_idx == 3 and geom["all_past_pier"] and geom["all_past_finish"] and agl_ok:
                reached_phases["cross_finish_line"] = {"frame": index, "t_s": t}
                phase_idx = 4
                print(f"Reached cross_finish_line at frame {index} (t={t:.2f}s)", flush=True)

            terminal_ok = (
                geom["all_past_finish"]
                and geom["all_in_rally_zone"]
                and geom["max_goal_slot_error_m"] <= c["hold_slot_error_m"]
                and geom["max_heading_error_deg"] <= c["hold_heading_error_deg"]
                and geom["max_speed_mps"] <= c["max_hold_speed_mps"]
                and agl_ok
            )
            if phase_idx == 4 and terminal_ok:
                reached_phases["rejoin_rally_hold"] = {"frame": index, "t_s": t}
                phase_idx = 5
                print(f"Reached rejoin_rally_hold at frame {index} (t={t:.2f}s)", flush=True)

            hold_since = (hold_since if hold_since is not None else t) if (phase_idx == 5 and terminal_ok) else None
            hold_s = (t - hold_since) if hold_since is not None else 0.0

            active_ms = PHASE_ORDER[phase_idx] if phase_idx < len(PHASE_ORDER) else "rejoin_rally_hold"
            images["demo"] = demo_view(
                images, task, agents, t, reached_phases,
                hold_s=hold_s, trails=trails, active_milestone=active_ms,
            )
            for name, image in images.items():
                sinks[name].add(image.tobytes(), stamp, zero, raw_rgb=True)

            command(client, task, agents, t)
            frame = {"frame": index, "simulation_timestamp_ns": stamp, "t_s": t, "agents": agents}
            trajectory.write(json.dumps(frame, allow_nan=False, separators=(",", ":")) + "\n")
            frames.append(frame)

            if index % 40 == 0:
                print(
                    f"Frame {index:3}  sim {t:5.2f} s  cx {cx:6.2f} m  "
                    f"clrL {geom['min_group_a_left_clr_m']:+5.2f} m  clrR {geom['min_group_b_right_clr_m']:+5.2f} m  "
                    f"fin {geom['finish_crossed_count']}/4  hold {hold_s:4.2f} s",
                    flush=True,
                )
            if phase_idx == len(PHASE_ORDER) and hold_since is not None and hold_s >= c["joint_hold_s"] + 0.30:
                break
            client.simContinueForTime(STEP)

    _remux_faststart(episode / "video" / "demo" / "video.mp4", episode / "video" / "demo" / "video.mp4")
    shutil.copy2(episode / "video" / "demo" / "video.mp4", episode / "demo_video.mp4")
    write_json(episode / "trajectory.json", frames)

    result = evaluate(task, frames)
    write_json(episode / "success.json", result)
    write_json(episode / "metrics.json", result)
    if not result["success"]:
        raise RuntimeError(f"Episode failed. See {episode / 'metrics.json'}")
    shutil.copy(work / "airsim-settings.json", episode)
    print(
        f"L2-4 PASS: {len(frames)} frames, duration {result['duration_s']:.2f} s, "
        f"clrL={result['min_left_channel_clearance_m']:.2f} m, clrR={result['min_right_channel_clearance_m']:.2f} m, "
        f"min sep={result['min_separation_m']:.2f} m",
        flush=True,
    )
