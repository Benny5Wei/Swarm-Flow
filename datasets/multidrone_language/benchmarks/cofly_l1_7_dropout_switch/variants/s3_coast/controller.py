"""Closed-loop SimpleFlight controller, 4-drone sensor capture, and 1080p HUD for CoFly-S L1-7 S3 (Coast)."""
from contextlib import ExitStack
import math
from pathlib import Path
import shutil
import subprocess
import sys

try:
    import cosysairsim as air
except ImportError:
    air = None

import cv2
import numpy as np

from evaluator import (
    BENCH_DIR,
    DATA,
    MILESTONE_ORDER,
    NAMES,
    _derive_initial_diamond_ref,
    _diamond_rigidity_metrics,
    evaluate,
    load_task_spec,
    local_to_ned,
    ned_to_local,
    triangle_geometry_metrics,
    write_json,
)

_SERVICE_DIR = DATA / "service"
if _SERVICE_DIR.is_dir() and str(_SERVICE_DIR) not in sys.path:
    sys.path.insert(0, str(_SERVICE_DIR))

try:
    from image_capture import ImageCapture  # noqa: E402
    from landmark_framing import quaternion, xyz  # noqa: E402
    from runtime import CameraRig, VideoSink, apply_collection_lighting  # noqa: E402
except ImportError:
    ImageCapture = None
    CameraRig = None
    VideoSink = None
    apply_collection_lighting = None
    quaternion = xyz = None

HZ = 20
STEP = 1.0 / HZ
MAX_SPEED_MPS = 7.5

T_INITIAL_HOLD_S = 0.50
T_CRUISE_END_S = 4.50
T_DROP_S = 5.00
T_REACT_DELAY_S = 0.40
T_DESCENT_DUR_S = 3.50
T_RECONFIG_DUR_S = 5.60
T_HOLD_END_S = 16.00

STREAM_SIZES = {
    "Drone1": (1280, 720),
    "Drone2": (1280, 720),
    "Drone3": (1280, 720),
    "Drone4": (1280, 720),
    "overview": (1280, 720),
    "demo": (1920, 1080),
}

DRONE_COLORS_RGB = {
    "Drone1": (87, 222, 255),
    "Drone2": (248, 113, 113),
    "Drone3": (52, 211, 153),
    "Drone4": (255, 209, 102),
}


def _min_jerk(u):
    u = min(1.0, max(0.0, float(u)))
    return u * u * u * (10.0 - 15.0 * u + 6.0 * u * u)


def total_motion_s(task):
    t_drop = float(task["dropout"]["t_drop_s"])
    return max(T_HOLD_END_S, t_drop + T_REACT_DELAY_S + T_RECONFIG_DUR_S + task["criteria"]["joint_hold_s"] + 1.5)


def agent_status(task, name, t_s):
    drop_agent = task["dropout"]["agent"]
    t_drop = float(task["dropout"]["t_drop_s"])
    if t_s < t_drop:
        return "ACTIVE (DIAMOND)"
    if name == drop_agent:
        return "FAILED / EXITING" if t_s < t_drop + T_DESCENT_DUR_S else "FAILED / EXITED"
    if t_s < t_drop + T_REACT_DELAY_S:
        return "ACTIVE (HOLD)"
    if t_s < t_drop + T_REACT_DELAY_S + T_RECONFIG_DUR_S:
        return "SWITCHING -> TRI"
    return "ACTIVE (TRIANGLE)"


def reference_local(task, name, t_s):
    drop_agent = task["dropout"]["agent"]
    t_drop = float(task["dropout"]["t_drop_s"])
    advance_m = float(task["formations"]["pre_fault_advance_m"])
    p0 = np.array(task["formations"]["diamond_offsets_local_m"][name], dtype=float)
    p1 = np.array([p0[0] + advance_m, p0[1], p0[2]], dtype=float)

    if t_s <= T_INITIAL_HOLD_S:
        return p0
    if t_s <= T_CRUISE_END_S:
        u = _min_jerk((t_s - T_INITIAL_HOLD_S) / (T_CRUISE_END_S - T_INITIAL_HOLD_S))
        return p0 + u * (p1 - p0)
    if t_s < t_drop:
        return p1

    if name == drop_agent:
        u = _min_jerk((t_s - t_drop) / T_DESCENT_DUR_S)
        park = np.array([p1[0], p1[1], float(task["site"]["dropout_park_alt_m"])], dtype=float)
        return p1 + u * (park - p1)

    t_react = t_drop + T_REACT_DELAY_S
    if t_s <= t_react:
        return p1

    p2 = np.array(task["formations"]["triangle_slots_local_m"][name], dtype=float)
    u = _min_jerk((t_s - t_react) / T_RECONFIG_DUR_S)
    return p1 + u * (p2 - p1)


def reference_pose(task, name, t_s):
    loc = reference_local(task, name, t_s)
    ned = local_to_ned(task["site"], loc.tolist())
    return np.array(ned, dtype=float), float(task["site"]["heading_deg"])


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
        velocity = ff + 2.40 * (target - pos) - 0.50 * (vel - ff)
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


def command(client, task, agents, t):
    eps = 0.005
    targets, feedforwards = {}, {}
    yaw = float(task["site"]["heading_deg"])
    t_prv = max(0.0, t - eps)
    t_nxt = t + eps
    for name in NAMES:
        target, yaw = reference_pose(task, name, t)
        nxt, _ = reference_pose(task, name, t_nxt)
        prv, _ = reference_pose(task, name, t_prv)
        targets[name] = target
        feedforwards[name] = (nxt - prv) / (t_nxt - t_prv)
    _drive_to_targets(client, agents, targets, feedforwards, yaw)


def cameras(client, task, spawn_origins):
    cam_cfg = task["camera_mount"]
    pitch = math.radians(float(cam_cfg["pitch_deg"]))
    hfov = float(cam_cfg["hfov_deg"])
    for n in NAMES:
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
    return ImageCapture(client, NAMES, mode="batch"), overview


def read_images(capture_dev, task, spawn_origins, agents, stamp):
    hfov = float(task["camera_mount"]["hfov_deg"])
    _, channels, responses, _, _ = next(capture_dev.groups())
    images = {}
    for (name, _), response in zip(channels, responses):
        if response.time_stamp != stamp:
            raise RuntimeError(f"{name} stamp mismatch: {stamp} vs {response.time_stamp}")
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


def _draw_minimap(canvas, task, agents, trails, t_s, x0, y0, w, h):
    cv2.rectangle(canvas, (x0, y0), (x0 + w, y0 + h), (22, 27, 35), -1)
    cv2.rectangle(canvas, (x0, y0), (x0 + w, y0 + h), (52, 62, 78), 1)
    font = cv2.FONT_HERSHEY_SIMPLEX
    cv2.putText(canvas, "LOCAL FORMATION PLAN VIEW (+FWD -> UP)", (x0 + 10, y0 + 18),
                font, 0.37, (176, 188, 204), 1, cv2.LINE_AA)

    fwd_lo, fwd_hi = -6.0, 12.0
    lat_lo, lat_hi = -7.0, 7.0
    pad_l, pad_r, pad_t, pad_b = 14, 14, 24, 12
    scale = min((w - pad_l - pad_r) / (lat_hi - lat_lo), (h - pad_t - pad_b) / (fwd_hi - fwd_lo))
    ox = x0 + 0.5 * (w - (lat_hi - lat_lo) * scale)
    oy = y0 + pad_t + 0.5 * (h - pad_t - pad_b - (fwd_hi - fwd_lo) * scale)

    def to_px(fwd_m, right_m):
        return int(round(ox + (right_m - lat_lo) * scale)), int(round(oy + (fwd_hi - fwd_m) * scale))

    site = task["site"]
    drop_agent = task["dropout"]["agent"]
    t_drop = float(task["dropout"]["t_drop_s"])
    locs = {n: ned_to_local(site, agents[n]["position_world_ned_m"]) for n in NAMES}

    active = [n for n in NAMES if not (t_s >= t_drop and n == drop_agent)]
    for i, a in enumerate(active):
        for b in active[i + 1:]:
            cv2.line(canvas, to_px(locs[a][0], locs[a][1]), to_px(locs[b][0], locs[b][1]), (72, 92, 112), 1, cv2.LINE_AA)

    for n in NAMES:
        pts_list = trails.get(n, [])
        if len(pts_list) >= 2:
            arr = np.array([to_px(p[0], p[1]) for p in pts_list], dtype=np.int32)
            cv2.polylines(canvas, [arr], False, DRONE_COLORS_RGB[n], 2, cv2.LINE_AA)

    for n in NAMES:
        pt = to_px(locs[n][0], locs[n][1])
        col = (140, 90, 90) if (t_s >= t_drop and n == drop_agent) else DRONE_COLORS_RGB[n]
        cv2.circle(canvas, pt, 5, col, -1, cv2.LINE_AA)
        cv2.putText(canvas, n[-1], (pt[0] + 6, pt[1] + 4), font, 0.36, col, 1, cv2.LINE_AA)


def demo_view(images, task, agents, elapsed, milestones, *, trails=None, tri_metrics=None, hold_s=0.0):
    canvas = np.full((1080, 1920, 3), [18, 22, 28], np.uint8)
    font = cv2.FONT_HERSHEY_SIMPLEX
    t_drop = float(task["dropout"]["t_drop_s"])
    drop_agent = task["dropout"]["agent"]

    if len(milestones) == len(MILESTONE_ORDER):
        seg_label = "5. TRIANGLE STEADY HOLD COMPLETE"
    elif "triangle_reconfig_converged" in milestones:
        seg_label = "5. HOLDING SYMMETRIC TRIANGLE"
    elif elapsed >= t_drop:
        seg_label = "4. RECONFIGURING DIAMOND -> TRIANGLE"
    elif "initial_diamond_formation" in milestones:
        seg_label = "2. PRE-FAULT DIAMOND CRUISE"
    else:
        seg_label = "1. INITIAL DIAMOND FORMATION"

    all_done = len(milestones) == len(MILESTONE_ORDER)
    status_color = (52, 211, 153) if all_done else (255, 209, 102)

    cv2.rectangle(canvas, (0, 0), (1920, 44), (26, 32, 42), -1)
    cv2.putText(canvas, "SWARM-FLOW  |  COFLY-S L1-7 S3: COAST LIGHTHOUSE DROPOUT -> TRIANGLE",
                (18, 30), font, 0.62, (242, 245, 248), 2, cv2.LINE_AA)
    cv2.putText(canvas, seg_label, (1120, 30), font, 0.56, status_color, 2, cv2.LINE_AA)
    cv2.putText(canvas, f"t = {elapsed:05.2f} s", (1750, 30), font, 0.64, (226, 232, 240), 2, cv2.LINE_AA)

    ov = images["overview"]
    if ov.shape[:2] != (720, 1280):
        ov = cv2.resize(ov, (1280, 720), interpolation=cv2.INTER_AREA)
    canvas[44:764, 0:1280] = ov
    cv2.rectangle(canvas, (14, 56), (620, 88), (18, 22, 28), -1)
    cv2.putText(canvas, "OVERVIEW  /  COAST RED-WHITE LIGHTHOUSE (54, -7) APPROACH",
                (24, 79), font, 0.45, (235, 240, 245), 1, cv2.LINE_AA)

    site = task["site"]
    cv2.line(canvas, (1280, 44), (1280, 1080), (48, 58, 72), 2)
    for idx, name in enumerate(NAMES):
        y0 = 44 + idx * 220
        accent = DRONE_COLORS_RGB[name]
        cv2.rectangle(canvas, (1280, y0), (1920, y0 + 22), (26, 32, 42), -1)
        cv2.rectangle(canvas, (1280, y0), (1286, y0 + 22), accent, -1)
        cv2.putText(canvas, f"{name}  |  FPV ({task['camera_mount']['pitch_deg']:.0f} deg)", (1294, y0 + 16), font, 0.43, accent, 1, cv2.LINE_AA)
        fpv = cv2.resize(images[name], (352, 198), interpolation=cv2.INTER_AREA)
        canvas[y0 + 22:y0 + 220, 1280:1632] = fpv
        cv2.rectangle(canvas, (1632, y0 + 22), (1920, y0 + 220), (22, 27, 35), -1)
        loc = ned_to_local(site, agents[name]["position_world_ned_m"])
        spd = math.hypot(*agents[name]["velocity_world_ned_mps"])
        st_lbl = agent_status(task, name, elapsed)
        st_col = (248, 113, 113) if (elapsed >= t_drop and name == drop_agent) else (52, 211, 153)
        col_flag = agents[name]["collision"]
        strip = [
            (f"Fwd:{loc[0]:+5.2f}m  Lat:{loc[1]:+5.2f}m", (226, 232, 240)),
            (f"AGL:{loc[2]:5.2f}m  Spd:{spd:4.2f}m/s", accent),
            (st_lbl, st_col),
            (f"Col:{'YES' if col_flag else '0'}", (248, 113, 113) if col_flag else (176, 188, 204)),
        ]
        for r_i, (txt, col) in enumerate(strip):
            cv2.putText(canvas, txt, (1642, y0 + 56 + r_i * 40), font, 0.40, col, 1, cv2.LINE_AA)

    cv2.line(canvas, (0, 764), (1280, 764), (48, 58, 72), 2)
    pill_defs = (
        ("initial_diamond_formation", "1. DIAMOND INIT"),
        ("pre_fault_diamond_cruise", "2. DIAMOND CRUISE"),
        ("dropout_triggered", "3. FAULT EXIT"),
        ("triangle_reconfig_converged", "4. TRIANGLE RECONF"),
        ("triangle_steady_hold", "5. STEADY HOLD"),
    )
    pill_w = 240
    for idx, (key, title) in enumerate(pill_defs):
        px = 16 + idx * (pill_w + 12)
        py = 776
        done = key in milestones
        active = (not done) and (idx == len(milestones))
        bg = (24, 62, 50) if done else ((58, 48, 24) if active else (26, 32, 42))
        border = (52, 211, 153) if done else ((255, 209, 102) if active else (56, 66, 82))
        cv2.rectangle(canvas, (px, py), (px + pill_w, py + 44), bg, -1)
        cv2.rectangle(canvas, (px, py), (px + pill_w, py + 44), border, 2)
        tag = f"OK {milestones[key]['t_s']:.1f}s" if done else ("ACTIVE" if active else "WAIT")
        cv2.putText(canvas, title, (px + 10, py + 19), font, 0.43, (240, 244, 248), 1, cv2.LINE_AA)
        cv2.putText(canvas, tag, (px + 10, py + 37), font, 0.39, border, 1, cv2.LINE_AA)

    _draw_minimap(canvas, task, agents, trails or {}, elapsed, 16, 832, 520, 234)

    min_pair = min(
        math.dist(agents[a]["position_world_ned_m"], agents[b]["position_world_ned_m"])
        for i, a in enumerate(NAMES) for b in NAMES[i + 1:]
    )
    any_col = any(agents[n]["collision"] for n in NAMES)
    edge_ratio_str = f"{tri_metrics['edge_ratio']:.2f}" if tri_metrics else "--"
    area_str = f"{tri_metrics['area_m2']:.1f}m2" if tri_metrics else "--"

    cv2.rectangle(canvas, (550, 832), (1268, 1066), (26, 32, 42), -1)
    cv2.rectangle(canvas, (550, 832), (1268, 836), (87, 222, 255), -1)
    info_lines = [
        ("DROPOUT FAULT TOLERANCE & TRIANGLE SWITCH HUD", (87, 222, 255), 0.48, 2),
        (f"Fault Event: t={t_drop:.1f}s  |  Mode: {'FAULTED -> PARK' if elapsed >= t_drop else '4-DRONE NOMINAL'}",
         (248, 113, 113) if elapsed >= t_drop else (52, 211, 153), 0.41, 1),
        (f"Triangle Edge Ratio: {edge_ratio_str} (<=1.40)  |  Area: {area_str} (>=4.5)",
         (226, 232, 240), 0.41, 1),
        (f"Triangle Hold: {hold_s:.2f}s / {task['criteria']['joint_hold_s']:.1f}s  |  Active Alt: {site['aerial_shoot_alt_m']:.1f}m",
         (52, 211, 153) if hold_s >= task["criteria"]["joint_hold_s"] else (226, 232, 240), 0.41, 1),
        (f"Min 3D Sep: {min_pair:.2f}m (>=2.0)  |  Collisions: {'YES' if any_col else '0'}",
         (52, 211, 153) if (min_pair >= 2.0 and not any_col) else (248, 113, 113), 0.41, 1),
    ]
    for idx, (text, col, sc, th) in enumerate(info_lines):
        cv2.putText(canvas, text, (564, 868 + idx * 42), font, sc, col, th, cv2.LINE_AA)

    cv2.line(canvas, (1280, 924), (1920, 924), (48, 58, 72), 2)
    cv2.rectangle(canvas, (1294, 936), (1906, 1068), (26, 32, 42), -1)
    cv2.rectangle(canvas, (1294, 936), (1906, 940), (52, 211, 153), -1)
    summary = [
        (f"TASK: {task['id']} S3 ({task['scene_id']})  |  {len(milestones)}/{len(MILESTONE_ORDER)} MILESTONES",
         (52, 211, 153), 0.46, 2),
        (f"Map: Coast Lighthouse (UE 5.8.3)  |  Diamond -> 3-Triangle @ {HZ}Hz",
         (203, 213, 225), 0.39, 1),
        (f"Triangle Hold: {hold_s:.2f}s  |  AirSim Live",
         status_color, 0.41, 1),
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
    raise FileNotFoundError("ffmpeg not found")


def _encode_demo_under_limit(src_mp4, dst_mp4, max_bytes=24 * 1024 * 1024):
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
             "-fps_mode", "passthrough", "-c:v", "libx264", "-preset", "slow", "-crf", crf, "-pix_fmt", "yuv420p",
             "-movflags", "+faststart", str(tmp)],
            check=True,
        )
        if tmp.stat().st_size <= max_bytes:
            tmp.replace(dst_mp4)
            return
    tmp.replace(dst_mp4)


def _warmup_to_start(client, task, spawn_origins):
    start_targets = {n: np.array(task["agents"][n]["start"]["world_ned_m"], dtype=float) for n in NAMES}
    zeros = {n: np.zeros(3, dtype=float) for n in NAMES}
    yaw = float(task["site"]["heading_deg"])

    for step in range(40):
        _, agents = observations(client, spawn_origins)
        _drive_to_targets(client, agents, start_targets, zeros, yaw)
        client.simContinueForTime(STEP)

    for _ in range(45):
        _, agents = observations(client, spawn_origins)
        _drive_to_targets(client, agents, start_targets, zeros, yaw)
        err = max(math.dist(agents[n]["position_world_ned_m"], start_targets[n]) for n in NAMES)
        spd = max(math.hypot(*agents[n]["velocity_world_ned_mps"]) for n in NAMES)
        if err <= 0.25 and spd <= 0.15:
            break
        client.simContinueForTime(STEP)


def capture(client, task, work, spawn_origins, *, out_dir=BENCH_DIR, keyframe_dir=None):
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    if keyframe_dir is not None:
        Path(keyframe_dir).mkdir(parents=True, exist_ok=True)
    client.simPause(True)
    if apply_collection_lighting is not None:
        apply_collection_lighting(client, {"scene_id": task["scene_id"]})

    for n in NAMES:
        client.enableApiControl(True, n)
        client.armDisarm(True, n)
        client.simSetTraceLine([0, 0, 0, 0], 0.0, n)

    _warmup_to_start(client, task, spawn_origins)
    sensor, overview = cameras(client, task, spawn_origins)
    dur_s = total_motion_s(task)
    steps = int(round(dur_s * HZ)) + 1

    c = task["criteria"]
    site = task["site"]
    drop_agent = task["dropout"]["agent"]
    active_names = tuple(n for n in NAMES if n != drop_agent)
    t_drop = float(task["dropout"]["t_drop_s"])

    frames = []
    milestones = {}
    trails = {n: [] for n in NAMES}
    ref0 = None
    fault_centroid_xy = [0.0, 0.0]
    hold_since_s = None

    rec_dir = work / "recordings"
    with ExitStack() as stack:
        sinks = {}
        for k in STREAM_SIZES:
            sinks[k] = VideoSink(rec_dir / k, *STREAM_SIZES[k], nominal_hz=HZ)
            stack.callback(sinks[k].close)
        zero = None
        for index in range(steps):
            stamp, agents = observations(client, spawn_origins)
            images = read_images(sensor, task, spawn_origins, agents, stamp)
            if zero is None:
                zero = stamp
            t_s = (stamp - zero) / 1e9

            for n in NAMES:
                if agents[n]["collision"]:
                    raise RuntimeError(f"Collision for {n} at t={t_s:.2f}s")
                trails[n].append(ned_to_local(site, agents[n]["position_world_ned_m"])[:2])

            if index == 0:
                ref0 = _derive_initial_diamond_ref(site, agents)
                milestones["initial_diamond_formation"] = {"t_s": 0.0}
            elif t_s < t_drop:
                locs = {n: ned_to_local(site, agents[n]["position_world_ned_m"]) for n in NAMES}
                fault_centroid_xy = [sum(locs[n][0] for n in NAMES) / 4.0, sum(locs[n][1] for n in NAMES) / 4.0]
                if "pre_fault_diamond_cruise" not in milestones:
                    m1 = _diamond_rigidity_metrics(
                        task, agents, ref0["offsets_local_m"], ref0["active_agl_m"],
                        slot_tol=c["pre_fault_slot_error_m"], heading_tol=c["start_heading_error_deg"], speed_tol=2.5,
                    )
                    if m1["pass"] and (fault_centroid_xy[0] - ref0["start_fwd_m"]) >= c["pre_fault_min_forward_m"]:
                        milestones["pre_fault_diamond_cruise"] = {"t_s": t_s}

            tri_m = None
            hold_s = 0.0
            if t_s >= t_drop:
                d_loc = ned_to_local(site, agents[drop_agent]["position_world_ned_m"])
                vert_exit = ref0["active_agl_m"] - d_loc[2]
                if "dropout_triggered" not in milestones and vert_exit >= 0.5:
                    milestones["dropout_triggered"] = {"t_s": t_drop}
                tri_m = triangle_geometry_metrics(
                    task, agents, active_names,
                    active_agl_m=ref0["active_agl_m"],
                    fault_centroid_xy_local=fault_centroid_xy,
                    start_fwd_m=ref0["start_fwd_m"],
                )
                if "dropout_triggered" in milestones and "triangle_reconfig_converged" not in milestones:
                    if tri_m["pass"] and vert_exit >= c["dropout_min_vertical_exit_m"]:
                        milestones["triangle_reconfig_converged"] = {"t_s": t_s}
                if "triangle_reconfig_converged" in milestones and tri_m["pass"]:
                    if hold_since_s is None:
                        hold_since_s = t_s
                    hold_s = t_s - hold_since_s
                    if hold_s >= c["joint_hold_s"] and "triangle_steady_hold" not in milestones:
                        milestones["triangle_steady_hold"] = {"t_s": hold_since_s}
                else:
                    hold_since_s = None

            demo_rgb = demo_view(images, task, agents, t_s, milestones, trails=trails, tri_metrics=tri_m, hold_s=hold_s)
            if keyframe_dir is not None and index in (0, 80, 130, 220, steps - 1):
                cv2.imwrite(str(Path(keyframe_dir) / f"kf_{index:03d}.png"), cv2.cvtColor(demo_rgb, cv2.COLOR_RGB2BGR))

            for k in ("Drone1", "Drone2", "Drone3", "Drone4", "overview"):
                sinks[k].add(images[k].tobytes(), stamp, zero, raw_rgb=True)
            sinks["demo"].add(demo_rgb.tobytes(), stamp, zero, raw_rgb=True)

            frames.append({
                "frame": index,
                "simulation_timestamp_ns": stamp,
                "t_s": t_s,
                "agents": agents,
                "overview_camera": overview,
            })

            if index < steps - 1:
                command(client, task, agents, t_s)
                client.simContinueForTime(STEP)

    traj = {
        "task_id": task["task_id"],
        "map": task["map"],
        "scene_id": task["scene_id"],
        "hz": HZ,
        "frames": frames,
    }
    write_json(out_dir / "trajectory.json", traj)
    metrics = evaluate(task, traj)
    write_json(out_dir / "metrics.json", metrics)
    if not metrics["success"]:
        raise RuntimeError(f"Live evaluation failed: {metrics}")
    _encode_demo_under_limit(rec_dir / "demo" / "video.mp4", out_dir / "demo_video.mp4")
    print(f"L1-7 S3 PASS: {len(frames)} frames, reconfig={metrics['reconfig_latency_s']:.2f}s", flush=True)
    return metrics
