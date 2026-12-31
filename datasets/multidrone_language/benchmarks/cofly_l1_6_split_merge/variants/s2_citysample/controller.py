"""Closed-loop SimpleFlight controller, multi-drone sensor capture, and 1080p HUD for CoFly-S L1-6 S2 (CitySample)."""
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
    ALL_MILESTONES,
    BENCH_DIR,
    DATA,
    _abreast_metrics,
    euler_to_quat_xyzw,
    evaluate,
    load_task_spec,
    ned_to_local,
    projection,
    split_merge_metrics,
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

T_INIT_HOLD_S = 0.60
T_SPLIT_DONE_S = 8.00
T_FLANK_END_S = 17.00
T_REJOIN_DONE_S = 24.00
T_RALLY_ARRIVE_S = 27.00
T_TOTAL_S = 33.00

DRONE_COLORS_RGB = {
    "Drone1": (87, 222, 255),
    "Drone2": (52, 211, 153),
    "Drone3": (255, 209, 102),
    "Drone4": (244, 114, 182),
    "Drone5": (103, 168, 209),
    "Drone6": (241, 240, 185),
}


def _min_jerk(u):
    u = min(1.0, max(0.0, float(u)))
    return u * u * u * (10.0 - 15.0 * u + 6.0 * u * u)


def reference_pose(task, name, t_s):
    fms = task["formations"]
    p_init = np.array(fms["initial_united_formation"][name]["world_ned_m"], dtype=float)
    p_split = np.array(fms["split_flank_entry"][name]["world_ned_m"], dtype=float)
    p_end = np.array(fms["split_flank_cruise_end"][name]["world_ned_m"], dtype=float)
    p_rejoin = np.array(fms["rally_zone_rejoin"][name]["world_ned_m"], dtype=float)
    p_rally = np.array(fms["rally_hold"][name]["world_ned_m"], dtype=float)
    yaw = float(task["site"]["heading_deg"])

    if t_s <= T_INIT_HOLD_S:
        return p_init, yaw
    if t_s <= T_SPLIT_DONE_S:
        u = _min_jerk((t_s - T_INIT_HOLD_S) / (T_SPLIT_DONE_S - T_INIT_HOLD_S))
        return p_init + u * (p_split - p_init), yaw
    if t_s <= T_FLANK_END_S:
        u = _min_jerk((t_s - T_SPLIT_DONE_S) / (T_FLANK_END_S - T_SPLIT_DONE_S))
        return p_split + u * (p_end - p_split), yaw
    if t_s <= T_REJOIN_DONE_S:
        u = _min_jerk((t_s - T_FLANK_END_S) / (T_REJOIN_DONE_S - T_FLANK_END_S))
        return p_end + u * (p_rejoin - p_end), yaw
    if t_s <= T_RALLY_ARRIVE_S:
        u = _min_jerk((t_s - T_REJOIN_DONE_S) / (T_RALLY_ARRIVE_S - T_REJOIN_DONE_S))
        return p_rejoin + u * (p_rally - p_rejoin), yaw
    return p_rally, yaw


def overview_camera_spec(task=None):
    spec = load_task_spec() if task is None else task
    cam = spec["overview_camera"]
    eye = list(cam["eye_ned_m"])
    look = list(cam["look_ned_m"])
    dx, dy, dz = (v - p for p, v in zip(eye, look))
    pitch_deg = -math.degrees(math.atan2(dz, math.hypot(dx, dy)))
    yaw_deg = math.degrees(math.atan2(dy, dx))
    return {
        "position_world_ned_m": eye,
        "quaternion_xyzw": euler_to_quat_xyzw(0.0, pitch_deg, yaw_deg),
        "hfov_deg": float(cam["hfov_deg"]),
        "size_px": list(cam["size_px"]),
    }


def observations(client, spawn_origins):
    agents = {}
    stamps = []
    for name in spawn_origins:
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


def _drive_to_targets(client, agents, targets, feedforwards, yaw_deg):
    for name, state in agents.items():
        target = targets[name]
        ff = feedforwards[name]
        pos = np.array(state["position_world_ned_m"], dtype=float)
        vel = np.array(state["velocity_world_ned_mps"], dtype=float)
        if float(np.linalg.norm(ff)) < 1e-6 and float(np.linalg.norm(target - pos)) < 0.35 and float(np.linalg.norm(vel)) < 0.25:
            velocity = 1.20 * (target - pos) - 0.60 * vel
        else:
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
    for name in task["agents"]:
        target, yaw = reference_pose(task, name, t)
        nxt, _ = reference_pose(task, name, t_nxt)
        prv, _ = reference_pose(task, name, t_prv)
        targets[name] = target
        feedforwards[name] = (nxt - prv) / (t_nxt - t_prv)
    _drive_to_targets(client, agents, targets, feedforwards, yaw)


def cameras(client, task, spawn_origins):
    cam_cfg = task["camera_config"]
    pitch = math.radians(float(cam_cfg["pitch_deg"]))
    hfov = float(cam_cfg["hfov_deg"])
    for n in task["agents"]:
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
        vehicle_name=next(iter(spawn_origins)),
    )
    client.simSetCameraFov("overview", float(ov_cfg["hfov_deg"]), vehicle_name=next(iter(spawn_origins)))
    readback = client.simGetCameraInfo("overview", vehicle_name=next(iter(spawn_origins)))
    overview = {
        "position_world_ned_m": [h + p for h, p in zip(next(iter(spawn_origins.values())), xyz(readback.pose.position))],
        "quaternion_xyzw": quaternion(readback.pose.orientation),
        "hfov_deg": float(readback.fov),
        "size_px": list(ov_cfg["size_px"]),
    }
    return ImageCapture(client, tuple(task["agents"]), mode="batch"), overview


def read_images(capture_dev, task, spawn_origins, agents, stamp):
    hfov = float(task["camera_config"]["hfov_deg"])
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


def _draw_minimap(canvas, task, agents, trails, x0, y0, w, h):
    cv2.rectangle(canvas, (x0, y0), (x0 + w, y0 + h), (22, 27, 35), -1)
    cv2.rectangle(canvas, (x0, y0), (x0 + w, y0 + h), (52, 62, 78), 1)
    font = cv2.FONT_HERSHEY_SIMPLEX
    cv2.putText(canvas, "STONE TOWER PLAN VIEW (+FWD -> UP)", (x0 + 10, y0 + 18),
                font, 0.36, (176, 188, 204), 1, cv2.LINE_AA)

    tc = task["track_corridor"]
    fwd_lo, fwd_hi = -2.0, tc["rally_zone_max_forward_m"] + 1.0
    lat_lo = tc["left_corridor_right_m"] - 3.0
    lat_hi = tc["right_corridor_right_m"] + 3.0
    pad_l, pad_r, pad_t, pad_b = 14, 14, 24, 12
    scale = min((w - pad_l - pad_r) / (lat_hi - lat_lo), (h - pad_t - pad_b) / (fwd_hi - fwd_lo))
    ox = x0 + 0.5 * (w - (lat_hi - lat_lo) * scale)
    oy = y0 + pad_t + 0.5 * (h - pad_t - pad_b - (fwd_hi - fwd_lo) * scale)

    def to_px(fwd_m, right_m):
        return int(round(ox + (right_m - lat_lo) * scale)), int(round(oy + (fwd_hi - fwd_m) * scale))

    landmark = task["scene_cues"]
    tower_entry, tower_exit = landmark["tower_forward_range_m"]
    tower_left, tower_right = landmark["tower_right_range_m"]
    p1, p2 = to_px(tower_exit, tower_left), to_px(tower_entry, tower_right)
    cv2.rectangle(canvas, p1, p2, (42, 98, 52), -1)
    cv2.rectangle(canvas, p1, p2, (96, 234, 148), 1)
    pc = to_px((tower_entry + tower_exit) / 2.0, 0.0)
    cv2.putText(canvas, "TOWER", (pc[0] - 17, pc[1] + 4), font, 0.27, (220, 245, 220), 1, cv2.LINE_AA)

    r1, r2 = to_px(tc["rally_zone_max_forward_m"], -tc["rally_zone_half_width_m"]), to_px(tc["rally_zone_min_forward_m"], tc["rally_zone_half_width_m"])
    cv2.rectangle(canvas, r1, r2, (22, 46, 44), -1)
    cv2.rectangle(canvas, r1, r2, (52, 211, 153), 1)

    site = task["site"]
    for n in task["agents"]:
        pts_list = trails.get(n, [])
        if len(pts_list) >= 2:
            arr = np.array([to_px(p[0], p[1]) for p in pts_list], dtype=np.int32)
            cv2.polylines(canvas, [arr], False, DRONE_COLORS_RGB[n], 2, cv2.LINE_AA)

    for n in task["agents"]:
        loc = ned_to_local(site, agents[n]["position_world_ned_m"])
        pt = to_px(loc[0], loc[1])
        cv2.circle(canvas, pt, 5, DRONE_COLORS_RGB[n], -1, cv2.LINE_AA)
        cv2.putText(canvas, n[-1], (pt[0] + 6, pt[1] + 4), font, 0.36, DRONE_COLORS_RGB[n], 1, cv2.LINE_AA)


def demo_view(images, task, agents, elapsed, milestones, *, trails=None, hold_s=0.0):
    canvas = np.full((1080, 1920, 3), [18, 22, 28], np.uint8)
    font = cv2.FONT_HERSHEY_SIMPLEX
    geom = split_merge_metrics(task, agents)

    if len(milestones) == len(ALL_MILESTONES):
        seg_label = "5. RALLY ABREAST HOLD COMPLETE"
    elif "rally_zone_rejoin" in milestones:
        seg_label = "4. REJOINING ABREAST BEHIND THE TOWER"
    elif "split_flank_entry" in milestones:
        seg_label = "3. SUBGROUPS FLANKING THE STONE TOWER"
    else:
        seg_label = "1. UNITED ABREAST BEFORE THE TOWER"

    all_done = len(milestones) == len(ALL_MILESTONES)
    status_color = (52, 211, 153) if all_done else (255, 209, 102)

    cv2.rectangle(canvas, (0, 0), (1920, 44), (26, 32, 42), -1)
    cv2.putText(canvas, "SWARM-FLOW  |  COFLY-S L1-6 S2: CITYSAMPLE PLAZA SPLIT & MERGE",
                (18, 30), font, 0.62, (242, 245, 248), 2, cv2.LINE_AA)
    cv2.putText(canvas, seg_label, (1100, 30), font, 0.56, status_color, 2, cv2.LINE_AA)
    cv2.putText(canvas, f"t = {elapsed:05.2f} s", (1750, 30), font, 0.64, (226, 232, 240), 2, cv2.LINE_AA)

    ov = images["overview"]
    if ov.shape[:2] != (720, 1280):
        ov = cv2.resize(ov, (1280, 720), interpolation=cv2.INTER_AREA)
    canvas[44:764, 0:1280] = ov
    cv2.rectangle(canvas, (14, 56), (620, 88), (18, 22, 28), -1)
    cv2.putText(canvas, "OVERVIEW  /  STONE TOWER AND FLANK CORRIDORS",
                (24, 79), font, 0.45, (235, 240, 245), 1, cv2.LINE_AA)

    cv2.line(canvas, (1280, 44), (1280, 1080), (48, 58, 72), 2)
    loc = geom["local_by_drone"]
    row_height = min(220, 880 // len(task["agents"]))
    fpv_width = min(352, (row_height - 22) // 9 * 16)
    fpv_height = fpv_width // 16 * 9
    details_x = 1280 + fpv_width
    for idx, name in enumerate(task["agents"]):
        y0 = 44 + idx * row_height
        accent = DRONE_COLORS_RGB[name]
        grp = "LEFT" if name in geom["left_pair"] else "RIGHT"
        cv2.rectangle(canvas, (1280, y0), (1920, y0 + 22), (26, 32, 42), -1)
        cv2.rectangle(canvas, (1280, y0), (1286, y0 + 22), accent, -1)
        cv2.putText(canvas, f"{name} ({grp}) | FPV", (1294, y0 + 16), font, 0.42, accent, 1, cv2.LINE_AA)
        fpv = cv2.resize(images[name], (fpv_width, fpv_height), interpolation=cv2.INTER_AREA)
        canvas[y0 + 22:y0 + 22 + fpv_height, 1280:details_x] = fpv
        cv2.rectangle(canvas, (details_x, y0 + 22), (1920, y0 + row_height), (22, 27, 35), -1)
        spd = math.hypot(*agents[name]["velocity_world_ned_mps"])
        col_flag = agents[name]["collision"]
        strip = [
            (f"Fwd:{loc[name][0]:+5.2f}m  Lat:{loc[name][1]:+5.2f}m", (226, 232, 240)),
            (f"AGL:{loc[name][2]:5.2f}m", accent),
            (f"Spd:{spd:5.2f} m/s", (52, 211, 153)),
            (f"Col:{'YES' if col_flag else '0'}", (248, 113, 113) if col_flag else (176, 188, 204)),
        ]
        for r_i, (txt, col) in enumerate(strip):
            cv2.putText(canvas, txt, (details_x + 10, y0 + 40 + r_i * ((row_height - 32) // 4)), font, 0.41, col, 1, cv2.LINE_AA)

    cv2.line(canvas, (0, 764), (1280, 764), (48, 58, 72), 2)
    pill_defs = (
        ("initial_united_formation", "1. UNITED INIT"),
        ("split_flank_entry", "2. SPLIT FLANK"),
        ("split_flank_cruise_end", "3. FLANK CRUISE"),
        ("rally_zone_rejoin", "4. RALLY REJOIN"),
        ("rally_hold", "5. RALLY HOLD"),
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

    _draw_minimap(canvas, task, agents, trails or {}, 16, 832, 520, 234)

    cv2.rectangle(canvas, (550, 832), (1268, 1066), (26, 32, 42), -1)
    cv2.rectangle(canvas, (550, 832), (1268, 836), (87, 222, 255), -1)
    any_col = any(agents[n]["collision"] for n in task["agents"])
    info_lines = [
        ("SUBGROUP SPLIT & ABREAST REJOIN TELEMETRY", (87, 222, 255), 0.48, 2),
        (f"Left Group: {','.join(geom['left_pair'])}  |  Right Group: {','.join(geom['right_pair'])}",
         (226, 232, 240), 0.40, 1),
        (f"Inter-Group Gap: {geom['inter_group_min_lateral_gap_m']:5.2f}m  |  Mean Fwd: {geom['mean_forward_m']:5.2f}m",
         (52, 211, 153) if geom["inter_group_min_lateral_gap_m"] >= task["criteria"]["min_inter_group_lateral_sep_m"] else (255, 209, 102), 0.41, 1),
        (f"Rally Zone: {'IN' if geom['all_in_rally_zone'] else 'OUT'}  |  Hold: {hold_s:.2f}s / {task['criteria']['joint_hold_s']:.1f}s",
         (52, 211, 153) if hold_s >= task["criteria"]["joint_hold_s"] else (226, 232, 240), 0.41, 1),
        (f"Min 3D Sep: {geom['min_pair_m']:.2f}m (>=2.0)  |  DW Viol: {geom['downwash_violations']}  |  Col: {'YES' if any_col else '0'}",
         (52, 211, 153) if (geom["min_pair_m"] >= 2.0 and not any_col) else (248, 113, 113), 0.40, 1),
    ]
    for idx, (text, col, sc, th) in enumerate(info_lines):
        cv2.putText(canvas, text, (564, 868 + idx * 42), font, sc, col, th, cv2.LINE_AA)

    cv2.line(canvas, (1280, 924), (1920, 924), (48, 58, 72), 2)
    cv2.rectangle(canvas, (1294, 936), (1906, 1068), (26, 32, 42), -1)
    cv2.rectangle(canvas, (1294, 936), (1906, 940), (52, 211, 153), -1)
    summary = [
        (f"TASK: {task['id']} S2 ({task['scene_id']})  |  {len(milestones)}/{len(ALL_MILESTONES)} MILESTONES",
         (52, 211, 153), 0.46, 2),
        (f"Map: Big_City_LVL (UE 5.8.3)  |  Split -> {len(task['agents'])}-Abreast @ {HZ}Hz",
         (203, 213, 225), 0.39, 1),
        (f"Rally Hold: {hold_s:.2f}s  |  AirSim Live",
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
             "-vsync", "0", "-c:v", "libx264", "-preset", "slow", "-crf", crf, "-pix_fmt", "yuv420p",
             "-movflags", "+faststart", str(tmp)],
            check=True,
        )
        if tmp.stat().st_size <= max_bytes:
            tmp.replace(dst_mp4)
            return
    tmp.replace(dst_mp4)


def _warmup_to_start(client, task, spawn_origins):
    start_targets = {n: np.array(task["agents"][n]["start"]["world_ned_m"], dtype=float) for n in task["agents"]}
    zeros = {n: np.zeros(3, dtype=float) for n in task["agents"]}
    yaw = float(task["site"]["heading_deg"])

    for _ in range(40):
        _, agents = observations(client, spawn_origins)
        _drive_to_targets(client, agents, start_targets, zeros, yaw)
        client.simContinueForTime(STEP)

    for _ in range(45):
        _, agents = observations(client, spawn_origins)
        _drive_to_targets(client, agents, start_targets, zeros, yaw)
        err = max(math.dist(agents[n]["position_world_ned_m"], start_targets[n]) for n in task["agents"])
        spd = max(math.hypot(*agents[n]["velocity_world_ned_mps"]) for n in task["agents"])
        if err <= 0.25 and spd <= 0.15:
            break
        client.simContinueForTime(STEP)
    else:
        raise RuntimeError(f"Fleet failed to settle at the surveyed start: error={err:.2f}m, speed={spd:.2f}m/s")


def capture(client, task, work, spawn_origins, *, out_dir=BENCH_DIR, keyframe_dir=None, first_view_anchors):
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    if keyframe_dir is not None:
        Path(keyframe_dir).mkdir(parents=True, exist_ok=True)
    client.simPause(True)
    client.reset()
    client.simPause(True)
    if apply_collection_lighting is not None:
        apply_collection_lighting(client, {"scene_id": task["scene_id"]})

    for n in task["agents"]:
        client.enableApiControl(True, n)
        if not client.armDisarm(True, n):
            raise RuntimeError(f"Failed to arm {n}")
        client.simSetTraceLine([0, 0, 0, 0], 0.0, n)

    _warmup_to_start(client, task, spawn_origins)
    sensor, overview = cameras(client, task, spawn_origins)
    steps = int(round(T_TOTAL_S * HZ)) + 1

    c = task["criteria"]
    tc = task["track_corridor"]
    frames = []
    milestones = {}
    trails = {n: [] for n in task["agents"]}
    hold_since_s = None
    flank_start_s = None
    flank_start_fwd = None
    flank_part = None
    max_flank_hold = 0.0
    max_flank_adv = 0.0

    rec_dir = work / "recordings"
    with ExitStack() as stack:
        sinks = {}
        stream_sizes = dict.fromkeys(task["agents"], task["camera_config"]["size_px"])
        stream_sizes.update(overview=task["overview_camera"]["size_px"], demo=(1920, 1080))
        for k, size in stream_sizes.items():
            sinks[k] = VideoSink(rec_dir / k, *size, nominal_hz=HZ)
            stack.callback(sinks[k].close)
        zero = None
        for index in range(steps):
            stamp, agents = observations(client, spawn_origins)
            images = read_images(sensor, task, spawn_origins, agents, stamp)
            if zero is None:
                zero = stamp
                for name, image in images.items():
                    path = str(out_dir / f"first_{name}.png")
                    if not cv2.imwrite(path, cv2.cvtColor(image, cv2.COLOR_RGB2BGR)):
                        raise OSError(f"Cannot write first frame for {name}")
                for name, state in agents.items():
                    cam = state["camera"]
                    visible = sum(projection(point, cam["position_world_ned_m"], cam["quaternion_xyzw"],
                                             cam["hfov_deg"], cam["size_px"][0] / cam["size_px"][1])["in_frame"]
                                  for point in first_view_anchors)
                    if visible < 2:
                        raise RuntimeError(f"{name} first camera does not frame the stone-tower facade")
            t_s = (stamp - zero) / 1e9

            for n in task["agents"]:
                if agents[n]["collision"]:
                    raise RuntimeError(f"Collision for {n} at t={t_s:.2f}s")
                trails[n].append(ned_to_local(task["site"], agents[n]["position_world_ned_m"])[:2])

            geom = split_merge_metrics(task, agents)
            loc = geom["local_by_drone"]
            if index == 0:
                milestones["initial_united_formation"] = {"t_s": 0.0}
            flank_now = (
                geom["roster_sides_ok"]
                and geom["inter_group_min_lateral_gap_m"] >= c["min_inter_group_lateral_sep_m"]
                and geom["group_a_intra_dist_m"] <= c["max_intra_group_dist_m"]
                and geom["group_b_intra_dist_m"] <= c["max_intra_group_dist_m"]
            )
            if flank_now:
                part = (geom["left_pair"], geom["right_pair"])
                if flank_start_s is None or flank_part != part:
                    flank_start_s = t_s
                    flank_start_fwd = geom["mean_forward_m"]
                    flank_part = part
                max_flank_hold = max(max_flank_hold, t_s - flank_start_s)
                max_flank_adv = max(max_flank_adv, geom["mean_forward_m"] - flank_start_fwd)
                if "split_flank_entry" not in milestones and geom["mean_forward_m"] >= 4.0:
                    milestones["split_flank_entry"] = {"t_s": t_s}
                if (
                    "split_flank_entry" in milestones
                    and "split_flank_cruise_end" not in milestones
                    and max_flank_hold >= c["min_flank_hold_s"]
                    and max_flank_adv >= c["min_flank_advance_m"]
                    and geom["mean_forward_m"] >= tc["center_circle_forward_m"] + 1.0
                ):
                    milestones["split_flank_cruise_end"] = {"t_s": t_s}
            else:
                flank_start_s = None
                flank_part = None

            if "split_flank_cruise_end" in milestones and "rally_zone_rejoin" not in milestones:
                if geom["all_in_rally_zone"] and _abreast_metrics(task, agents, loc)["pass"]:
                    milestones["rally_zone_rejoin"] = {"t_s": t_s}

            hold_s = 0.0
            if "rally_zone_rejoin" in milestones and geom["all_in_rally_zone"] and _abreast_metrics(task, agents, loc, check_speed_limit=c["max_hold_speed_mps"])["pass"]:
                if hold_since_s is None:
                    hold_since_s = t_s
                hold_s = t_s - hold_since_s
                if hold_s >= c["joint_hold_s"] and "rally_hold" not in milestones:
                    milestones["rally_hold"] = {"t_s": hold_since_s}
            else:
                hold_since_s = None

            demo_rgb = demo_view(images, task, agents, t_s, milestones, trails=trails, hold_s=hold_s)
            if keyframe_dir is not None and index in (0, 100, 180, 300, 380, steps - 1):
                cv2.imwrite(str(Path(keyframe_dir) / f"kf_{index:03d}.png"), cv2.cvtColor(demo_rgb, cv2.COLOR_RGB2BGR))

            for k in images:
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
    print(f"L1-6 S2 PASS: {len(frames)} frames, hold={metrics['joint_terminal_hold_s']:.2f}s", flush=True)
    return metrics
