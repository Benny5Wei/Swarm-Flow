"""Closed-loop SimpleFlight controller, multi-drone sensor capture, and 1080p multi-view HUD for CoFly-S L1-5."""
from contextlib import ExitStack
import math
from pathlib import Path
import shutil
import subprocess
import sys

try:
    import cosysairsim as air
except ImportError:  # Offline environments without AirSim client installed
    air = None

import cv2
import numpy as np

from evaluator import (
    BENCH_DIR,
    DATA,
    roster,
    PHASE_ORDER,
    body_slot_to_ned,
    evaluate,
    formation_matches,
    frame_geometry,
    load_task_spec,
    heading_axes,
    projection,
    world_to_route,
    write_json,
)

_SERVICE_DIR = DATA / "service"
if _SERVICE_DIR.is_dir() and str(_SERVICE_DIR) not in sys.path:
    sys.path.insert(0, str(_SERVICE_DIR))

try:
    from image_capture import ImageCapture  # noqa: E402
    from landmark_framing import quaternion, xyz  # noqa: E402
    from runtime import CameraRig, VideoSink  # noqa: E402
except ImportError:
    ImageCapture = None
    quaternion = None
    xyz = None
    CameraRig = None
    VideoSink = None

HZ = 20
STEP = 1.0 / HZ
MAX_SPEED_MPS = 7.5

T_INIT_HOLD = 0.40
V_CRUISE_MPS = 3.60

STREAM_SIZES = {
    "overview": (1280, 720),
    "demo": (1920, 1080),
}

DRONE_COLORS_RGB = {
    "Drone1": (87, 222, 255),
    "Drone2": (52, 211, 153),
    "Drone3": (255, 209, 102),
    "Drone4": (248, 113, 113),
}


def _min_jerk(u):
    u = min(1.0, max(0.0, float(u)))
    return u * u * u * (10.0 - 15.0 * u + 6.0 * u * u)


def motion_duration(task):
    distance = task["site"]["end_forward_m"]
    ramp = task["parameters"]["launch_ramp_s"]
    return T_INIT_HOLD + 0.5 * ramp + distance / V_CRUISE_MPS


def center_forward_at(task, t):
    """Advance the centroid along the corridor with a smooth launch."""
    if t <= T_INIT_HOLD:
        return 0.0
    dt = t - T_INIT_HOLD
    ramp = task["parameters"]["launch_ramp_s"]
    if dt < ramp:
        distance = 0.5 * V_CRUISE_MPS * (dt - (ramp / math.pi) * math.sin(math.pi * dt / ramp))
    else:
        distance = V_CRUISE_MPS * (dt - 0.5 * ramp)
    return min(task["site"]["end_forward_m"], distance)


def morph_blends(site, forward):
    """Start lateral expansion before closing the longitudinal gaps."""
    start = site["morph_start_forward_m"]
    end = site["morph_done_forward_m"]
    u_lat = _min_jerk((forward - start) / (0.85 * (end - start)))
    lon_start = start + 1.0
    lon_fraction = min(1.0, max(0.0, (forward - lon_start) / (end - lon_start)))
    u_lon = 0.5 * (1.0 - math.cos(math.pi * lon_fraction))
    return u_lon, u_lat


def trajectory_phase_at(t, task):
    """Return the maneuver phase at the given reference time."""
    site = task["site"]
    forward = center_forward_at(task, t)
    tail = min(slot[0] for slot in task["formations"]["column"]["slots_body_m"].values())
    exit_progress = site["passage"]["forward_range_m"][1] - tail + task["criteria"]["passage_zone_pad_m"]
    if t <= T_INIT_HOLD:
        return "initial_column_formation", "1. SINGLE-FILE COLUMN UPSTREAM"
    if forward < exit_progress:
        return "column_through_passage", "2. COLUMN CRUISE THROUGH ALLEY"
    if forward < site["morph_start_forward_m"] + 2.0:
        return "post_passage_morph_started", "3. PASSAGE CLEARED -> START EXPANSION"
    if forward < site["morph_done_forward_m"]:
        u_lon, _ = morph_blends(site, forward)
        return "abreast_line_formed", f"4. IN-FLIGHT EXPANSION ({u_lon * 100:3.0f}%)"
    return "continued_abreast_forward_cruise", "5. WIDE ABREAST DOWNSTREAM CRUISE"


def reference_pose(task, name, t):
    """Compute the drone position in the fixed-altitude, alley-aligned route."""
    site = task["site"]
    heading = site["heading_deg"]
    forward = center_forward_at(task, t)
    u_lon, u_lat = morph_blends(site, forward)
    col_slot = task["formations"]["column"]["slots_body_m"][name]
    abr_slot = task["formations"]["abreast"]["slots_body_m"][name]
    slot = [forward + (1.0 - u_lon) * col_slot[0], u_lat * abr_slot[1], 0.0]
    return np.array(body_slot_to_ned(site["origin_ned_m"], heading, slot), dtype=float), heading


def overview_camera_spec(task=None):
    spec = load_task_spec() if task is None else task
    cam = spec["overview_camera"]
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
    names = tuple(spawn_origins)
    agents = {}
    stamps = []
    for name in names:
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
        raise RuntimeError(f"Unsynchronized fleet state: {stamps}")
    return stamps[0], agents


def _drive_to_targets(client,agents,targets,feedforwards,yaw_deg,altitude_origins=None, cruise_forward=False):
    forward_axis = np.asarray(heading_axes(yaw_deg)[0])
    for name, state in agents.items():
        target = targets[name]
        ff = feedforwards[name]
        pos = np.array(state["position_world_ned_m"], dtype=float)
        vel = np.array(state["velocity_world_ned_mps"], dtype=float)
        velocity = ff + 2.40 * (target - pos) - 0.50 * (vel - ff)
        if cruise_forward:
            # Limit only the command component along the alley.
            along = ff[:2] + 1.45 * (target[:2] - pos[:2]) - 0.35 * (vel[:2] - ff[:2])
            forward_speed = min(5.2, max(1.7, along @ forward_axis))
            velocity[:2] += (forward_speed - velocity[:2] @ forward_axis) * forward_axis
        speed = float(np.linalg.norm(velocity))
        if speed > MAX_SPEED_MPS:
            velocity *= MAX_SPEED_MPS / speed
        drive = {
            "drivetrain":air.DrivetrainType.MaxDegreeOfFreedom,
            "yaw_mode":air.YawMode(is_rate=False,yaw_or_rate=float(yaw_deg)),
            "vehicle_name":name,
        }
        if altitude_origins is None:
            client.moveByVelocityAsync(*map(float,velocity),0.4,**drive)
            state["command_velocity_world_ned_mps"] = velocity.tolist()
        else:
            local_z = float(target[2]-altitude_origins[name][2])
            client.moveByVelocityZAsync(float(velocity[0]),float(velocity[1]),local_z,0.4,**drive)
            state["command_horizontal_velocity_world_ned_mps"] = velocity[:2].tolist()
            state["command_altitude_world_ned_m"] = float(target[2])
        state["reference_world_ned_m"] = target.tolist()
        state["command_yaw_deg"] = float(yaw_deg)


def command(client, task, agents, t, spawn_origins):
    names = roster(task)
    eps = 0.005
    targets, feedforwards = {}, {}
    yaw = float(task["site"]["heading_deg"])
    for name in names:
        target, yaw = reference_pose(task, name, t)
        nxt, _ = reference_pose(task, name, t + eps)
        prv, _ = reference_pose(task, name, max(0.0, t - eps))
        targets[name] = target
        feedforwards[name] = (nxt - prv) / ((t + eps) - max(0.0, t - eps))
    site = task["site"]
    forward = center_forward_at(task, t)
    morph_or_cruise = site["morph_start_forward_m"] <= forward < site["end_forward_m"] - 1.0
    _drive_to_targets(client, agents, targets, feedforwards, yaw, spawn_origins, morph_or_cruise)


def cameras(client, task, spawn_origins):
    names = roster(task)
    cam_cfg = task["camera_mount"]
    pitch = math.radians(float(cam_cfg["pitch_deg"]))
    hfov = float(cam_cfg["hfov_deg"])
    for n in names:
        client.simSetCameraPose(
            "0",
            air.Pose(air.Vector3r(), air.Quaternionr(0.0, math.sin(pitch / 2.0), 0.0, math.cos(pitch / 2.0))),
            vehicle_name=n,
        )
        client.simSetCameraFov("0", hfov, vehicle_name=n)
    rig = CameraRig(client, spawn_origins)
    ov_cfg = task["overview_camera"]
    eye, look = list(ov_cfg["eye_ned_m"]), list(ov_cfg["look_ned_m"])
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
    for n in names:
        if abs(client.simGetCameraInfo("0", vehicle_name=n).fov - hfov) > 0.05:
            raise RuntimeError(f"{n} forward camera FOV mismatch")
    return ImageCapture(client, names, mode="batch"), overview


def read_images(capture_dev, task, spawn_origins, agents, stamp):
    hfov = float(task["camera_mount"]["hfov_deg"])
    _, channels, responses, _, _ = next(capture_dev.groups())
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


def _draw_passage_corridor_minimap(canvas, task, agents, trails, x0, y0, w, h):
    """Draw the alley in route-relative coordinates."""
    names = roster(task)
    cv2.rectangle(canvas, (x0, y0), (x0 + w, y0 + h), (22, 27, 35), -1)
    cv2.rectangle(canvas, (x0, y0), (x0 + w, y0 + h), (52, 62, 78), 1)
    font = cv2.FONT_HERSHEY_SIMPLEX
    cv2.putText(canvas, "TOP-DOWN CITY CORRIDOR (FORWARD TO THE RIGHT)", (x0 + 10, y0 + 18),
                font, 0.37, (176, 188, 204), 1, cv2.LINE_AA)

    site = task["site"]
    x_lo, x_hi = -8.0, site["end_forward_m"] + 2.0
    y_lo, y_hi = -12.5, 12.5
    pad_l, pad_r, pad_t, pad_b = 14, 14, 24, 12
    scale = min((w - pad_l - pad_r) / (x_hi - x_lo), (h - pad_t - pad_b) / (y_hi - y_lo))
    ox = x0 + 0.5 * (w - (x_hi - x_lo) * scale)
    oy = y0 + pad_t + 0.5 * (h - pad_t - pad_b - (y_hi - y_lo) * scale)

    def to_px(forward, right):
        return int(round(ox + (forward - x_lo) * scale)), int(round(oy + (right - y_lo) * scale))

    passage = task["site"]["passage"]
    ax_min, ax_max = passage["forward_range_m"]
    ay_min, ay_max = passage["right_range_m"]
    # Outline the two sides of the narrow corridor.
    for py_lo, py_hi in ((y_lo, ay_min), (ay_max, y_hi)):
        p1, p2 = to_px(ax_max, py_hi), to_px(ax_min, py_lo)
        cv2.rectangle(canvas, p1, p2, (98, 56, 42), -1)
        cv2.rectangle(canvas, p1, p2, (234, 148, 96), 1)
    o1, o2 = to_px(ax_max, ay_max), to_px(ax_min, ay_min)
    cv2.rectangle(canvas, o1, o2, (253, 186, 116), 1)
    ac = to_px((ax_min + ax_max) / 2.0, ay_max + 1.6)
    cv2.putText(canvas, "ALLEY", (ac[0] - 32, ac[1] + 2), font, 0.32, (253, 186, 116), 1, cv2.LINE_AA)

    # Post-passage morph corridor band
    m0 = float(site["morph_start_forward_m"])
    m1 = float(site["morph_done_forward_m"])
    mb1, mb2 = to_px(m0, 7.5), to_px(m1, -7.5)
    cv2.rectangle(canvas, mb1, mb2, (22, 46, 44), -1)
    cv2.rectangle(canvas, mb1, mb2, (52, 211, 153), 1)
    mc = to_px(0.5 * (m0 + m1), 8.5)
    cv2.putText(canvas, "MORPH", (mc[0] - 20, mc[1] + 6), font, 0.31, (52, 211, 153), 1, cv2.LINE_AA)

    for n in names:
        pts_list = trails.get(n, [])
        if len(pts_list) >= 2:
            arr = np.array([to_px(*world_to_route(site, [px, py, 0.0])[:2]) for px, py in pts_list], dtype=np.int32)
            cv2.polylines(canvas, [arr], False, DRONE_COLORS_RGB[n], 2, cv2.LINE_AA)

    for n in names:
        pt = to_px(*world_to_route(site, agents[n]["position_world_ned_m"])[:2])
        cv2.circle(canvas, pt, 5, DRONE_COLORS_RGB[n], -1, cv2.LINE_AA)
        cv2.putText(canvas, n[-1], (pt[0] + 6, pt[1] + 4), font, 0.36, DRONE_COLORS_RGB[n], 1, cv2.LINE_AA)


def demo_view(images, task, agents, elapsed, reached_phases, *, trails=None, active_milestone="", post_cruise_dist_m=0.0):
    """Combine the overview, all FPVs and live telemetry in a 1080p frame."""
    names = roster(task)
    canvas = np.full((1080, 1920, 3), [18, 22, 28], np.uint8)
    font = cv2.FONT_HERSHEY_SIMPLEX
    traj_ms, seg_label = trajectory_phase_at(elapsed, task)
    banner_ms = active_milestone or traj_ms
    ms_labels = {
        "initial_column_formation": "1. SINGLE-FILE COLUMN UPSTREAM",
        "column_through_passage": "2. COLUMN CRUISE THROUGH ALLEY",
        "post_passage_morph_started": "3. POST-PASSAGE EXPANSION STARTED",
        "abreast_line_formed": "4. WIDE ABREAST LINE FORMED IN FLIGHT",
        "continued_abreast_forward_cruise": "5. WIDE ABREAST DOWNSTREAM CRUISE",
    }
    seg_label = ms_labels.get(banner_ms, seg_label)
    all_done = len(reached_phases) == len(PHASE_ORDER)
    status_color = (52, 211, 153) if all_done else (255, 209, 102)

    # Top header (0..44)
    cv2.rectangle(canvas, (0, 0), (1920, 44), (26, 32, 42), -1)
    cv2.putText(canvas, "SWARM-FLOW  |  COFLY-S L1-5 IN-FLIGHT MORPH THROUGH ALLEY (CITY)",
                (18, 30), font, 0.62, (242, 245, 248), 2, cv2.LINE_AA)
    cv2.putText(canvas, seg_label, (1090, 30), font, 0.56, status_color, 2, cv2.LINE_AA)
    cv2.putText(canvas, f"t = {elapsed:05.2f} s", (1750, 30), font, 0.64, (226, 232, 240), 2, cv2.LINE_AA)

    # Top-left 1280x720 overview
    ov = images["overview"]
    if ov.shape[:2] != (720, 1280):
        ov = cv2.resize(ov, (1280, 720), interpolation=cv2.INTER_AREA)
    canvas[44:764, 0:1280] = ov
    cv2.rectangle(canvas, (14, 56), (620, 88), (18, 22, 28), -1)
    cv2.putText(canvas, "OVERVIEW  /  CITY ALLEY -> DOWNSTREAM ABREAST EXPANSION",
                (24, 79), font, 0.45, (235, 240, 245), 1, cv2.LINE_AA)

    # Share the right column among the active cameras.
    cv2.line(canvas, (1280, 44), (1280, 1080), (48, 58, 72), 2)
    geom = frame_geometry(task, agents)
    row_height = 880 // len(names)
    for idx, name in enumerate(names):
        y0 = 44 + idx * row_height
        accent = DRONE_COLORS_RGB[name]
        cv2.rectangle(canvas, (1280, y0), (1920, y0 + 22), (26, 32, 42), -1)
        cv2.rectangle(canvas, (1280, y0), (1286, y0 + 22), accent, -1)
        cv2.putText(canvas, f"{name}  |  FPV (-12 deg)", (1294, y0 + 16), font, 0.43, accent, 1, cv2.LINE_AA)
        fpv = cv2.resize(images[name], (352, 198), interpolation=cv2.INTER_AREA)
        cv2.rectangle(canvas, (1280, y0 + 22), (1920, y0 + row_height), (22, 27, 35), -1)
        top = y0 + 22 + (row_height - 22 - fpv.shape[0]) // 2
        canvas[top:top + fpv.shape[0], 1280:1632] = fpv
        pos = agents[name]["position_world_ned_m"]
        agl = geom["agls_m"][name]
        vfwd = geom["fwd_speeds_mps"][name]
        col_flag = agents[name]["collision"]
        strip = [
            (f"X:{pos[0]:6.2f}m  Y:{pos[1]:+5.2f}m", (226, 232, 240)),
            (f"AGL:{agl:5.2f}m", accent),
            (f"FwdV:{vfwd:5.2f} m/s", (52, 211, 153) if vfwd >= 1.2 else (255, 209, 102)),
            (f"Col:{'YES' if col_flag else '0'}  PassageClr:{'OK' if geom['all_passage_clear'] else 'ERR'}",
             (248, 113, 113) if col_flag else (52, 211, 153)),
        ]
        for r_i, (txt, col) in enumerate(strip):
            cv2.putText(canvas, txt, (1642, top + 34 + r_i * 40), font, 0.42, col, 1, cv2.LINE_AA)

    # Bottom-left (x=0..1280, y=764..1080): 5 milestone pills + minimap + telemetry card
    cv2.line(canvas, (0, 764), (1280, 764), (48, 58, 72), 2)
    pill_defs = (
        ("initial_column_formation", "1. COLUMN INIT"),
        ("column_through_passage", "2. THROUGH PASSAGE"),
        ("post_passage_morph_started", "3. EXPAND START"),
        ("abreast_line_formed", "4. ABREAST LINE"),
        ("continued_abreast_forward_cruise", "5. FWD CRUISE"),
    )
    pill_w = 240
    for idx, (key, title) in enumerate(pill_defs):
        px = 16 + idx * (pill_w + 12)
        py = 776
        done = key in reached_phases
        active = (not done) and (banner_ms == key)
        bg = (24, 62, 50) if done else ((58, 48, 24) if active else (26, 32, 42))
        border = (52, 211, 153) if done else ((255, 209, 102) if active else (56, 66, 82))
        cv2.rectangle(canvas, (px, py), (px + pill_w, py + 44), bg, -1)
        cv2.rectangle(canvas, (px, py), (px + pill_w, py + 44), border, 2)
        tag = f"OK {reached_phases[key]['t_s']:.1f}s" if done else ("ACTIVE" if active else "WAIT")
        cv2.putText(canvas, title, (px + 10, py + 19), font, 0.43, (240, 244, 248), 1, cv2.LINE_AA)
        cv2.putText(canvas, tag, (px + 10, py + 37), font, 0.39, border, 1, cv2.LINE_AA)

    _draw_passage_corridor_minimap(canvas, task, agents, trails or {}, 16, 832, 520, 234)

    cv2.rectangle(canvas, (550, 832), (1268, 1066), (26, 32, 42), -1)
    cv2.rectangle(canvas, (550, 832), (1268, 836), (87, 222, 255), -1)
    any_col = any(agents[n]["collision"] for n in names)
    info_lines = [
        ("ALLEY PASSAGE & IN-FLIGHT MORPH TELEMETRY", (87, 222, 255), 0.49, 2),
        (f"Centroid X: {geom['centroid_ned_m'][0]:6.2f}m  |  LatSpan: {geom['lateral_span_m']:5.2f}m  |  LonSpan: {geom['longitudinal_span_m']:5.2f}m",
         (226, 232, 240), 0.41, 1),
        (f"Center FwdV: {geom['centroid_fwd_speed_mps']:4.2f}m/s  |  Min Agent FwdV: {geom['min_agent_fwd_speed_mps']:4.2f}m/s (>=1.2)",
         (52, 211, 153) if geom["min_agent_fwd_speed_mps"] >= 1.2 else (255, 209, 102), 0.41, 1),
        (f"Post-Morph Abreast Cruise: {post_cruise_dist_m:5.2f}m / {task['criteria']['min_post_morph_cruise_dist_m']:.1f}m  |  Z Spread: {geom['z_spread_m']:4.2f}m",
         (226, 232, 240), 0.41, 1),
        (f"Min 3D Sep: {geom['min_pair_m']:.2f}m (>=2.0)  |  AGL: {geom['min_agl_m']:.2f}..{geom['max_agl_m']:.2f}m  |  Col: {'YES' if any_col else '0'}",
         (52, 211, 153) if (geom["min_pair_m"] >= 2.0 and not any_col) else (248, 113, 113), 0.41, 1),
    ]
    for idx, (text, col, sc, th) in enumerate(info_lines):
        cv2.putText(canvas, text, (564, 868 + idx * 42), font, sc, col, th, cv2.LINE_AA)

    # Bottom-right summary card (x=1280..1920, y=924..1080)
    cv2.line(canvas, (1280, 924), (1920, 924), (48, 58, 72), 2)
    cv2.rectangle(canvas, (1294, 936), (1906, 1068), (26, 32, 42), -1)
    cv2.rectangle(canvas, (1294, 936), (1906, 940), (52, 211, 153), -1)
    summary = [
        (f"TASK: {task['id']} ({task['level']})  |  {len(reached_phases)}/{len(PHASE_ORDER)} MILESTONES",
         (52, 211, 153), 0.48, 2),
        (f"Map: City Sample alley  |  Column -> Abreast (Non-Stop) @ {HZ} Hz",
         (203, 213, 225), 0.40, 1),
        (f"Post-Morph Cruise: {post_cruise_dist_m:.2f}m  |  UE 5.8.3 Live",
         status_color, 0.42, 1),
    ]
    for idx, (text, col, sc, th) in enumerate(summary):
        cv2.putText(canvas, text, (1308, 972 + idx * 38), font, sc, col, th, cv2.LINE_AA)
    return canvas


def _resolve_ffmpeg():
    found = shutil.which("ffmpeg")
    if found:
        return found
    candidate = DATA.parents[1] / ".tools" / "bin" / "ffmpeg"
    if candidate.is_file():
        return str(candidate)
    raise FileNotFoundError("ffmpeg executable not found in PATH or .tools/bin/ffmpeg")


def _encode_demo_under_limit(src_mp4, dst_mp4, max_bytes=24 * 1024 * 1024):
    """Copy-remux with +faststart, or re-encode slightly higher CRF if exceeding max_bytes."""
    ffmpeg_bin = _resolve_ffmpeg()
    tmp = dst_mp4.with_suffix(".faststart.tmp.mp4")
    subprocess.run(
        [ffmpeg_bin, "-y", "-hide_banner", "-loglevel", "error", "-i", str(src_mp4),
         "-c", "copy", "-movflags", "+faststart", str(tmp)],
        check=True,
    )
    if tmp.stat().st_size <= max_bytes:
        tmp.replace(dst_mp4)
        return
    tmp.unlink(missing_ok=True)
    for crf in ("18", "20", "22"):
        subprocess.run(
            [ffmpeg_bin, "-y", "-hide_banner", "-loglevel", "error", "-i", str(src_mp4),
             "-c:v", "libx264", "-preset", "slow", "-crf", crf, "-pix_fmt", "yuv420p",
             "-movflags", "+faststart", str(tmp)],
            check=True,
        )
        if tmp.stat().st_size <= max_bytes:
            tmp.replace(dst_mp4)
            return
    tmp.replace(dst_mp4)


def _warmup_to_start(client, task, spawn_origins, sensor):
    names = roster(task)
    yaw = float(task["site"]["heading_deg"])
    target_z = float(task["parameters"]["flight_z_ned_m"])
    start_targets = {
        n: reference_pose(task, n, 0.0)[0]
        for n in names
    }
    zeros = {n: np.zeros(3, dtype=float) for n in names}

    lift_targets = {
        n: np.array([spawn_origins[n][0], spawn_origins[n][1], target_z], dtype=float)
        for n in names
    }
    for step in range(180):
        stamp, agents = observations(client, spawn_origins)
        if any(agent["collision"] for agent in agents.values()):
            raise RuntimeError(f"Collision lifting to the surveyed staging altitude: {agents}")
        _drive_to_targets(client, agents, lift_targets, zeros, yaw)
        if step % 25 == 0:
            read_images(sensor, task, spawn_origins, agents, stamp)
        if step >= 40 and all(
            math.dist(agents[n]["position_world_ned_m"], lift_targets[n]) <= 0.14
            and math.hypot(*agents[n]["velocity_world_ned_mps"]) <= 0.14
            for n in names
        ):
            break
        client.simContinueForTime(STEP)
    else:
        raise RuntimeError(f"Warmup failed to settle before the surveyed staging transit: {agents}")

    for step in range(180):
        stamp, agents = observations(client, spawn_origins)
        if any(agent["collision"] for agent in agents.values()):
            raise RuntimeError(f"Collision moving to the surveyed start: {agents}")
        _drive_to_targets(client, agents, start_targets, zeros, yaw)
        if step % 20 == 0:
            read_images(sensor, task, spawn_origins, agents, stamp)
        geom = frame_geometry(task, agents)
        start_agl_err = max(abs(a - task["parameters"]["nominal_agl_m"]) for a in geom["agls_m"].values())
        ready = (
            step >= 40
            and geom["max_column_slot_error_m"] <= 0.22
            and all(math.dist(agents[n]["position_world_ned_m"], start_targets[n]) <= 0.08 for n in names)
            and geom["lateral_span_m"] <= 0.45
            and start_agl_err <= 0.35
            and geom["max_speed_mps"] <= 0.14
            and geom["max_heading_error_deg"] <= 5.0
            and geom["all_upstream_of_passage"]
        )
        if ready:
            print(
                f"Warmup settled at step {step}: col_err={geom['max_column_slot_error_m']:.3f}m, "
                f"spd={geom['max_speed_mps']:.3f}m/s",
                flush=True,
            )
            return
        client.simContinueForTime(STEP)

    raise RuntimeError(f"Warmup failed to stabilize at initial_column_formation: {geom}")


def save_first_views(task, agents, images, out_dir):
    """Record the actual first views and verify both surveyed alley walls are framed."""
    anchors = task["site"]["passage"]["first_fpv_native_anchors_ned_m"]
    for name, image in images.items():
        if not cv2.imwrite(str(out_dir / f"first_{name}.png"), cv2.cvtColor(image, cv2.COLOR_RGB2BGR)):
            raise OSError(f"Cannot write first frame for {name}")
    for name, state in agents.items():
        camera = state["camera"]
        width, height = camera["size_px"]
        exposed = sum(projection(point, camera["position_world_ned_m"], camera["quaternion_xyzw"],
                                 camera["hfov_deg"], width / height)["in_frame"] for point in anchors[name])
        if exposed != len(anchors[name]):
            raise RuntimeError(f"{name} first camera does not frame both walls of the alley entrance")


def capture(client, task, work, spawn_origins, *, out_dir=BENCH_DIR):
    """Execute live UE 5.8.3 recording, evaluate trajectory, and publish deliverables."""
    names = roster(task)
    episode = work / "episode"
    episode.mkdir(parents=True, exist_ok=True)
    write_json(episode / "task_spec.json", task)

    client.simPause(True)
    client.reset()
    client.simPause(True)
    client.simSetTimeOfDay(False, "", False, 0.0, 0.1, False)
    for setting in ("r.MotionBlurQuality 0", "r.DepthOfFieldQuality 0", "r.LensFlareQuality 0"):
        client.simRunConsoleCommand(setting)

    for name in names:
        client.enableApiControl(True, vehicle_name=name)
        if not client.armDisarm(True, vehicle_name=name):
            raise RuntimeError(f"Failed to arm {name}")

    sensor, overview = cameras(client, task, spawn_origins)
    write_json(episode / "overview-camera.json", overview)
    _warmup_to_start(client, task, spawn_origins, sensor)

    frames = []
    reached_phases = {}
    phase_idx = 0
    trails = {n: [] for n in names}
    c = task["criteria"]
    nominal_agl = float(task["parameters"]["nominal_agl_m"])
    max_frames = math.ceil((motion_duration(task)+2.0)*HZ)

    passage_entered = False
    post_prev_forward = None
    post_dist_m = 0.0

    with ExitStack() as stack:
        stack.callback(write_json,out_dir/"trajectory.json",{"task_id":task["id"],"map":task["map"],"frames":frames})
        sinks = {}
        sizes = {**dict.fromkeys(names, (1280, 720)), **STREAM_SIZES}
        for name, size in sizes.items():
            sinks[name] = VideoSink(episode / "video" / name, *size, nominal_hz=HZ)
            stack.callback(sinks[name].close)

        for index in range(max_frames):
            stamp, agents = observations(client, spawn_origins)
            if not frames:
                zero = stamp
            t = (stamp - zero) / 1e9
            images = read_images(sensor, task, spawn_origins, agents, stamp)
            frames.append({"frame":index,"simulation_timestamp_ns":stamp,"t_s":t,"agents":agents})
            if index == 0:
                save_first_views(task, agents, images, out_dir)
            geom = frame_geometry(task, agents)

            for n in names:
                trails[n].append(agents[n]["position_world_ned_m"][:2])
                if agents[n]["collision"]:
                    raise RuntimeError(f"Collision for {n} at t={t:.2f}s: {agents[n]}")

            column_ok, abreast_ok = formation_matches(geom, c)
            passage_entered |= geom["any_in_passage"]

            if index == 0:
                start_agl_err = max(abs(a - nominal_agl) for a in geom["agls_m"].values())
                if not (
                    geom["all_upstream_of_passage"]
                    and column_ok
                    and geom["lateral_span_m"] <= c["start_max_lateral_span_m"]
                    and start_agl_err <= c["start_agl_error_m"]
                    and geom["max_speed_mps"] <= c["start_speed_mps"]
                    and geom["max_heading_error_deg"] <= c["start_heading_error_deg"]
                ):
                    raise RuntimeError(f"Initial column formation rejected: {geom}")
                reached_phases["initial_column_formation"] = {"frame": index, "t_s": t}
                phase_idx = 1

            if (
                phase_idx == 1
                and passage_entered
                and geom["all_passage_clear"]
                and geom["all_past_passage_exit"]
                and column_ok
                and geom["centroid_fwd_speed_mps"] >= c["min_morph_center_speed_mps"]
                and geom["min_agent_fwd_speed_mps"] >= c["min_morph_agent_speed_mps"]
            ):
                reached_phases["column_through_passage"] = {"frame": index, "t_s": t}
                phase_idx = 2

            if (
                phase_idx == 2
                and geom["all_past_passage_exit"]
                and geom["lateral_span_m"] >= c["morph_trigger_lateral_span_m"]
            ):
                reached_phases["post_passage_morph_started"] = {"frame": index, "t_s": t}
                phase_idx = 3

            if (
                phase_idx == 3
                and geom["all_past_passage_exit"]
                and abreast_ok
                and geom["centroid_fwd_speed_mps"] >= c["min_morph_center_speed_mps"]
                and geom["min_agent_fwd_speed_mps"] >= c["min_morph_agent_speed_mps"]
            ):
                reached_phases["abreast_line_formed"] = {"frame": index, "t_s": t}
                post_prev_forward = geom["centroid_forward_m"]
                phase_idx = 4
            elif phase_idx >= 4:
                if post_prev_forward is not None:
                    post_dist_m += geom["centroid_forward_m"] - post_prev_forward
                post_prev_forward = geom["centroid_forward_m"]
                if phase_idx == 4 and post_dist_m >= c["min_post_morph_cruise_dist_m"]:
                    reached_phases["continued_abreast_forward_cruise"] = {"frame": index, "t_s": t}
                    phase_idx = 5

            active_ms = PHASE_ORDER[phase_idx] if phase_idx < len(PHASE_ORDER) else "continued_abreast_forward_cruise"
            images["demo"] = demo_view(
                images, task, agents, t, reached_phases,
                trails=trails, active_milestone=active_ms, post_cruise_dist_m=post_dist_m,
            )
            for name, image in images.items():
                sinks[name].add(image.tobytes(), stamp, zero, raw_rgb=True)

            command(client,task,agents,t,spawn_origins)

            if index % 40 == 0:
                print(
                    f"Frame {index:3}  t={t:5.2f}s  fwd={geom['centroid_forward_m']:6.2f}m  "
                    f"lat={geom['lateral_span_m']:5.2f}m  lon={geom['longitudinal_span_m']:5.2f}m  "
                    f"minFwd={geom['min_agent_fwd_speed_mps']:4.2f}m/s  sep={geom['min_pair_m']:.2f}m",
                    flush=True,
                )
            end_error = task["site"]["end_forward_m"] - geom["centroid_forward_m"]
            if phase_idx == len(PHASE_ORDER) and end_error <= 1.0:
                break
            client.simContinueForTime(STEP)

    return write_capture(task, frames, overview, episode, out_dir)


def write_capture(task, frames, overview, episode, out_dir):
    """Score the telemetry and write the completed capture artifacts."""
    shutil.copytree(episode / "video", out_dir / "video")
    write_json(out_dir / "overview-camera.json", overview)
    result = evaluate(task, frames)
    if not result["success"]:
        write_json(out_dir / "failed_metrics.json", result)
        raise RuntimeError(f"Episode failed evaluation: {result['checks']}")

    out_dir.mkdir(parents=True, exist_ok=True)
    write_json(out_dir / "task_spec.json", task)
    write_json(out_dir / "metrics.json", result)
    _encode_demo_under_limit(episode / "video" / "demo" / "video.mp4", out_dir / "demo_video.mp4")
    print(
        f"L1-5 PASS: {len(frames)} frames, dur={result['duration_s']:.2f}s, "
        f"min_morph_fwd={result['morph']['min_agent_fwd_speed_mps']:.2f}m/s, "
        f"post_cruise={result['post_morph_cruise']['distance_m']:.2f}m, "
        f"min_sep={result['min_separation_m']:.2f}m",
        flush=True,
    )
    return result
