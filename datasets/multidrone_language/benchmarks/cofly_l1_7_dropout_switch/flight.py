"""UnrealZoo Pyramid closed-loop controller, 4-drone sensors, and 6-stream recorder for L1-7."""
from contextlib import ExitStack
import csv
from fractions import Fraction
import hashlib
import json
import math
import os
from pathlib import Path
import time

import av
import cv2
import numpy as np

from task import (
    ACTIVE_NAMES,
    CAMERA_HFOV_DEG,
    CAMERA_MOUNT_PITCH_DEG,
    DIAMOND_OFFSETS_LOCAL_M,
    DROPOUT_AGENT,
    DROPOUT_PARK_ALT_M,
    MILESTONE_ORDER,
    NAMES,
    PRE_FAULT_ADVANCE_M,
    TRIANGLE_SLOTS_LOCAL_M,
    euler_zyx_to_quat,
    evaluate,
    formation_metrics,
    local_to_ned,
    local_to_ue_cm,
    ned_to_local,
    ue_cm_to_ned_m,
    wrap,
    write_json,
)

HZ = 10
STEP = 1.0 / HZ
STEP_TICKS = 3  # UE 30 Hz fixed tick -> 3 ticks = 0.10 s exact
STREAM_W = 1280
STREAM_H = 720
DRONE_FOV_DEG = CAMERA_HFOV_DEG
DRONE_ASSET_PATH = "/Game/Drone_Pack/Drone_Bp/BP_Drone_customized.BP_Drone_customized"

STREAM_SIZES = {
    "Drone1": (STREAM_W, STREAM_H),
    "Drone2": (STREAM_W, STREAM_H),
    "Drone3": (STREAM_W, STREAM_H),
    "Drone4": (STREAM_W, STREAM_H),
    "overview": (STREAM_W, STREAM_H),
    "demo": (1920, 1080),
}

# Elevated unobstructed Pyramid overview camera framing all 4 drones + Twin Obelisks + Temple Pylon + Great Pyramid.
OVERVIEW_EYE_UE_CM = [6350.0, -10450.0, 3450.0]
OVERVIEW_LOOK_UE_CM = [7000.0, -5500.0, 2700.0]
OVERVIEW_HFOV_DEG = 78.0

# Flight timeline (seconds)
T_INITIAL_HOLD_S = 0.50
T_CRUISE_END_S = 4.50
T_DROP_S = 5.00
T_REACT_DELAY_S = 0.40
T_DESCENT_DUR_S = 3.50
T_RECONFIG_DUR_S = 5.60
T_HOLD_END_S = 16.00

DRONE_COLORS_BGR = {
    "Drone1": (255, 222, 87),   # Cyan-Blue
    "Drone2": (113, 113, 248),  # Coral-Red (fault drone)
    "Drone3": (153, 211, 52),   # Emerald
    "Drone4": (102, 209, 255),  # Amber
}


class VideoSink:
    """Encode each video stream once with source simulation PTS and exact timestamps.csv."""

    def __init__(self, directory, width, height, *, nominal_hz=HZ):
        directory.mkdir(parents=True, exist_ok=True)
        self.path = directory / "video.mp4"
        self.container = av.open(str(self.path), mode="w")
        self.nominal_hz = nominal_hz
        self.stream = self.container.add_stream("libx264", rate=nominal_hz)
        self.stream.width = width
        self.stream.height = height
        self.stream.pix_fmt = "yuv420p"
        self.stream.time_base = Fraction(1, 1_000_000)
        self.stream.codec_context.time_base = Fraction(1, 1_000_000)
        self.stream.options = {"crf": "15", "preset": "fast", "threads": "2", "bf": "0"}
        self.rows_file = (directory / "timestamps.csv").open("w", newline="", encoding="utf-8")
        self.rows = csv.writer(self.rows_file)
        self.rows.writerow(["frame", "simulation_timestamp_ns", "simulation_elapsed_s", "wall_timestamp_ns", "image_sha256"])
        self.width = width
        self.height = height
        self.times = []
        self.count = 0
        self.closed = False

    def add(self, data, stamp, zero):
        if self.times and stamp <= self.times[-1]:
            raise RuntimeError("Simulation timestamp repeated or went backward")
        arr = np.frombuffer(data, dtype=np.uint8).reshape((self.height, self.width, 3))
        frame = av.VideoFrame.from_ndarray(arr, format="rgb24")
        frame.pts = round((stamp - zero) / 1000)
        frame.time_base = Fraction(1, 1_000_000)
        for packet in self.stream.encode(frame):
            self.container.mux(packet)
        digest = hashlib.sha256(data).hexdigest()
        self.times.append(stamp)
        self.rows.writerow([self.count, stamp, (stamp - zero) / 1e9, time.time_ns(), digest])
        self.count += 1

    def close(self):
        if self.closed:
            return
        self.closed = True
        try:
            for packet in self.stream.encode():
                self.container.mux(packet)
        finally:
            self.container.close()
            if self.path.is_file():
                with self.path.open("rb") as handle:
                    os.fsync(handle.fileno())
            self.rows_file.flush()
            os.fsync(self.rows_file.fileno())
            self.rows_file.close()


def _min_jerk(u):
    u = min(1.0, max(0.0, float(u)))
    return u * u * u * (10.0 - 15.0 * u + 6.0 * u * u)


def total_motion_s(task):
    t_drop = float(task["dropout"]["t_drop_s"])
    return max(T_HOLD_END_S, t_drop + T_REACT_DELAY_S + T_RECONFIG_DUR_S + task["criteria"]["joint_hold_s"] + 1.5)


def agent_status(task, name, t_s):
    t_drop = float(task["dropout"]["t_drop_s"])
    if t_s < t_drop:
        return "ACTIVE (DIAMOND)"
    if name == DROPOUT_AGENT:
        return "FAILED / EXITING" if t_s < t_drop + T_DESCENT_DUR_S else "FAILED / EXITED"
    if t_s < t_drop + T_REACT_DELAY_S:
        return "ACTIVE (HOLD)"
    if t_s < t_drop + T_REACT_DELAY_S + T_RECONFIG_DUR_S:
        return "SWITCHING -> TRI"
    return "ACTIVE (TRIANGLE)"


def reference_local(task, name, t_s):
    """Causal piecewise minimum-jerk 3D local reference (forward_m, right_m, agl_m)."""
    t_drop = float(task["dropout"]["t_drop_s"])
    p0 = np.array(DIAMOND_OFFSETS_LOCAL_M[name], dtype=float)
    p1 = np.array([p0[0] + PRE_FAULT_ADVANCE_M, p0[1], p0[2]], dtype=float)

    if t_s <= T_INITIAL_HOLD_S:
        return p0
    if t_s <= T_CRUISE_END_S:
        u = _min_jerk((t_s - T_INITIAL_HOLD_S) / (T_CRUISE_END_S - T_INITIAL_HOLD_S))
        return p0 + u * (p1 - p0)
    if t_s < t_drop:
        return p1

    if name == DROPOUT_AGENT:
        u = _min_jerk((t_s - t_drop) / T_DESCENT_DUR_S)
        park = np.array([p1[0], p1[1], float(task["site"]["dropout_park_alt_m"])], dtype=float)
        return p1 + u * (park - p1)

    t_react = t_drop + T_REACT_DELAY_S
    if t_s <= t_react:
        return p1

    p2 = np.array(TRIANGLE_SLOTS_LOCAL_M[name], dtype=float)
    u = _min_jerk((t_s - t_react) / T_RECONFIG_DUR_S)
    return p1 + u * (p2 - p1)


def reference_ue_cm(task, name, t_s):
    return np.array(local_to_ue_cm(task["site"], reference_local(task, name, t_s).tolist()), dtype=float)


def overview_camera_spec():
    dx, dy, dz = [b - a for a, b in zip(OVERVIEW_EYE_UE_CM, OVERVIEW_LOOK_UE_CM)]
    yaw_deg = math.degrees(math.atan2(dy, dx))
    pitch_deg = math.degrees(math.atan2(dz, math.hypot(dx, dy)))
    return {
        "position_ue_cm": list(OVERVIEW_EYE_UE_CM),
        "look_at_ue_cm": list(OVERVIEW_LOOK_UE_CM),
        "rotation_pyr_deg": [pitch_deg, yaw_deg, 0.0],
        "position_world_ned_m": ue_cm_to_ned_m(OVERVIEW_EYE_UE_CM),
        "quaternion_xyzw": euler_zyx_to_quat(0.0, pitch_deg, yaw_deg),
        "hfov_deg": OVERVIEW_HFOV_DEG,
        "size_px": [STREAM_W, STREAM_H],
    }


def step_wait(client, ticks=STEP_TICKS, timeout_s=10.0):
    res_q = client.request(f"vset /action/game/step_ticks {int(ticks)}")
    if "error" in str(res_q).lower():
        raise RuntimeError(f"step_ticks failed: {res_q}")
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        res = client.request("vget /action/game/is_paused")
        if str(res).strip().lower() == "true":
            return
        time.sleep(0.003)
    raise RuntimeError("Timed out waiting for UnrealZoo step_ticks auto-pause")


def _parse_floats(text, expected=3):
    parts = str(text).strip().split()
    if len(parts) < expected:
        raise RuntimeError(f"Unexpected numeric response: {text!r}")
    return [float(parts[i]) for i in range(expected)]


def _parse_hit(text):
    data = json.loads(str(text))
    return bool(int(data.get("Hit", 0)))


def decode_bmp_rgb(raw):
    arr = np.frombuffer(raw, dtype=np.uint8)
    bgr = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    if bgr is None:
        raise RuntimeError(f"Failed to decode BMP payload of {len(raw)} bytes")
    return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)


def setup_scene(client, task):
    """Pause Pyramid, spawn 4 scaled drones, distinguish Drone2 appearance, configure cameras."""
    client.request("vset /action/game/pause")
    for cvar in ("r.BloomQuality 0", "r.MotionBlurQuality 0", "r.DepthOfFieldQuality 0", "r.LensFlareQuality 0"):
        client.request(f"vrun {cvar}")

    spawn_origins_ue = {}
    for name in NAMES:
        ue_cm = list(task["agents"][name]["start"]["ue_cm"])
        spawn_origins_ue[name] = ue_cm
        res = client.request(f"vset /objects/spawn_from_path {DRONE_ASSET_PATH} {name}")
        if "error" in str(res).lower():
            raise RuntimeError(f"Failed spawning {name}: {res}")
        client.request(f"vset /object/{name}/scale 0.1 0.1 0.1")
        client.request(f"vset /object/{name}/location {ue_cm[0]} {ue_cm[1]} {ue_cm[2]}")
        # BP_Drone_customized set_rotation expects negated UE yaw (-90 -> +90 deg = +Y).
        client.request(f"vbp {name} set_rotation {-task['site']['heading_deg']:.2f}")
        client.request(f"vbp {name} set_phy 1")
        col_res = json.loads(client.request(f"vbp {name} nav_update_collision", timeout=30))
        if float(col_res.get("ReturnValue", -1)) <= 0:
            raise RuntimeError(f"Invalid collision radius for {name}: {col_res}")
        client.request(f"vbp {name} set_move 0 0 0 0")

    # Distinct visual appearance: Drone2 = baba orange/dark (4), active drones = police blue/white (2).
    for name in NAMES:
        app_id = 4 if name == DROPOUT_AGENT else 2
        client.request(f"vbp {name} set_app {app_id}")

    for _ in range(10):
        step_wait(client, 3)

    for name in NAMES:
        ue_cm = spawn_origins_ue[name]
        client.request(f"vset /object/{name}/location {ue_cm[0]} {ue_cm[1]} {ue_cm[2]}")
        client.request(f"vbp {name} set_cam 0 30 -10 0 {CAMERA_MOUNT_PITCH_DEG:.1f} {task['site']['heading_deg']:.1f}")
        if _parse_hit(client.request(f"vbp {name} get_hit")):
            raise RuntimeError(f"{name} hit obstacle during spawn settle")

    ov = overview_camera_spec()
    ex, ey, ez = ov["position_ue_cm"]
    p, y, r = ov["rotation_pyr_deg"]
    client.request(f"vset /camera/0/location {ex} {ey} {ez}")
    client.request(f"vset /camera/0/rotation {p} {y} {r}")
    client.request(f"vset /camera/0/fov {ov['hfov_deg']}")

    cam_tokens = str(client.request("vget /cameras")).strip().split()
    cam_ids = {"overview": 0}
    for name in NAMES:
        matched = [idx for idx, tok in enumerate(cam_tokens) if f"CID-{name}-" in tok]
        if not matched:
            raise RuntimeError(f"Camera not found for {name} in {cam_tokens}")
        cam_ids[name] = matched[0]
        client.request(f"vset /camera/{cam_ids[name]}/fov {DRONE_FOV_DEG}")

    # Flush 1-frame CaptureFast render buffer so frame 0 reflects exact initial poses.
    for cid in cam_ids.values():
        client.request(f"vget /camera/{cid}/lit bmp", timeout=30)
    step_wait(client, 3)
    for name in NAMES:
        ue_cm = spawn_origins_ue[name]
        client.request(f"vset /object/{name}/location {ue_cm[0]} {ue_cm[1]} {ue_cm[2]}")
        client.request(f"vbp {name} set_move 0 0 0 0")
    step_wait(client, 3)
    return cam_ids, ov


def read_observations(client, cam_ids, stamp_ns, prev_pos_ned, dt_s):
    agents = {}
    for name in NAMES:
        loc_ue = _parse_floats(client.request(f"vget /object/{name}/location"), 3)
        rot_pyr = _parse_floats(client.request(f"vget /object/{name}/rotation"), 3)
        hit = _parse_hit(client.request(f"vbp {name} get_hit"))
        cid = cam_ids[name]
        cam_loc_ue = _parse_floats(client.request(f"vget /camera/{cid}/location"), 3)
        cam_rot_pyr = _parse_floats(client.request(f"vget /camera/{cid}/rotation"), 3)

        pos_ned = ue_cm_to_ned_m(loc_ue)
        if prev_pos_ned and name in prev_pos_ned and dt_s > 0:
            vel_ned = [(pos_ned[k] - prev_pos_ned[name][k]) / dt_s for k in range(3)]
        else:
            vel_ned = [0.0, 0.0, 0.0]

        agents[name] = {
            "position_world_ned_m": pos_ned,
            "position_ue_cm": loc_ue,
            "velocity_world_ned_mps": vel_ned,
            "quaternion_xyzw": euler_zyx_to_quat(rot_pyr[2], rot_pyr[0], rot_pyr[1]),
            "yaw_deg": rot_pyr[1],
            "collision": hit,
            "camera": {
                "position_world_ned_m": ue_cm_to_ned_m(cam_loc_ue),
                "quaternion_xyzw": euler_zyx_to_quat(cam_rot_pyr[2], cam_rot_pyr[0], cam_rot_pyr[1]),
                "hfov_deg": DRONE_FOV_DEG,
                "size_px": [STREAM_W, STREAM_H],
                "pitch_deg": cam_rot_pyr[0],
                "simulation_timestamp_ns": stamp_ns,
            },
        }
    return agents


def read_images(client, cam_ids):
    images = {}
    for key in ("overview", *NAMES):
        cid = cam_ids[key]
        raw = client.request(f"vget /camera/{cid}/lit bmp", timeout=30)
        img = decode_bmp_rgb(raw)
        if img.shape[0] != STREAM_H or img.shape[1] != STREAM_W:
            img = cv2.resize(img, (STREAM_W, STREAM_H), interpolation=cv2.INTER_AREA)
        images[key] = np.ascontiguousarray(img)
    return images


def command_drones(client, task, agents, t_s):
    """Closed-loop feedforward + PD tracker driving UnrealZoo BP_Drone_customized."""
    desired_yaw = float(task["site"]["heading_deg"])
    for name in NAMES:
        pos_ue = np.array(agents[name]["position_ue_cm"], dtype=float)
        vel_ned = agents[name]["velocity_world_ned_mps"]
        vel_ue = np.array([vel_ned[0] * 100.0, vel_ned[1] * 100.0, -vel_ned[2] * 100.0], dtype=float)

        tgt_now = reference_ue_cm(task, name, t_s)
        tgt_next = reference_ue_cm(task, name, t_s + STEP)
        ff_ue = (tgt_next - tgt_now) / STEP
        err_ue = tgt_now - pos_ue
        v_cmd_ue = ff_ue + np.array([1.8, 1.8, 1.8]) * err_ue - np.array([0.30, 0.30, 0.45]) * vel_ue

        yaw_rad = math.radians(float(agents[name]["yaw_deg"]))
        fx, fy = math.cos(yaw_rad), math.sin(yaw_rad)
        rx, ry = -math.sin(yaw_rad), math.cos(yaw_rad)
        v_fwd = v_cmd_ue[0] * fx + v_cmd_ue[1] * fy
        v_lat = v_cmd_ue[0] * rx + v_cmd_ue[1] * ry
        v_z = v_cmd_ue[2]

        norm_fwd = float(np.clip(v_fwd / 850.0, -1.0, 1.0))
        norm_lat = float(np.clip(v_lat / 850.0, -1.0, 1.0))
        norm_z = float(np.clip(v_z / 300.0, -1.0, 1.0))
        yaw_err = wrap(desired_yaw - float(agents[name]["yaw_deg"]))
        norm_yaw = float(np.clip(yaw_err / 32.0, -0.5, 0.5))
        client.request(f"vbp {name} set_move {norm_fwd:.4f} {norm_lat:.4f} {norm_z:.4f} {norm_yaw:.4f}")


def _draw_minimap(canvas, task, agents, t_s, x0, y0, w, h):
    """Draw top-down XY formation switch mini-map (4-drone Diamond -> 3-drone Triangle)."""
    cv2.rectangle(canvas, (x0, y0), (x0 + w, y0 + h), (22, 27, 35), -1)
    cv2.rectangle(canvas, (x0, y0), (x0 + w, y0 + h), (52, 62, 78), 1)
    font = cv2.FONT_HERSHEY_SIMPLEX
    cv2.putText(canvas, "XY FORMATION SWITCH (UP = TOWARD PYRAMID)", (x0 + 10, y0 + 20),
                font, 0.41, (186, 198, 214), 1, cv2.LINE_AA)

    # Local right_m in [-5.5, +5.5] -> X, forward_m in [-5.0, +9.5] -> Y (top=+9.5)
    pad_l, pad_r, pad_t, pad_b = 20, 20, 30, 16

    def to_px(fwd_m, right_m):
        u = (5.5 - right_m) / 11.0  # -right_m is +X_ue (East/Right)
        v = (9.5 - fwd_m) / 14.5
        return int(round(x0 + pad_l + u * (w - pad_l - pad_r))), int(round(y0 + pad_t + v * (h - pad_t - pad_b)))

    t_drop = float(task["dropout"]["t_drop_s"])
    # Draw Triangle target outline after t_drop, or Diamond outline before t_drop
    if t_s < t_drop:
        ring = ["Drone2", "Drone3", "Drone4", "Drone1"]
        pts = [to_px(DIAMOND_OFFSETS_LOCAL_M[n][0] + PRE_FAULT_ADVANCE_M, DIAMOND_OFFSETS_LOCAL_M[n][1]) for n in ring]
        for a, b in zip(pts, pts[1:] + [pts[0]]):
            cv2.line(canvas, a, b, (68, 92, 118), 1, cv2.LINE_AA)
    else:
        ring = ["Drone4", "Drone3", "Drone1"]
        pts = [to_px(TRIANGLE_SLOTS_LOCAL_M[n][0], TRIANGLE_SLOTS_LOCAL_M[n][1]) for n in ring]
        for a, b in zip(pts, pts[1:] + [pts[0]]):
            cv2.line(canvas, a, b, (52, 211, 153), 1, cv2.LINE_AA)
        for p in pts:
            cv2.circle(canvas, p, 5, (52, 211, 153), 1, cv2.LINE_AA)

    site = task["site"]
    for n in NAMES:
        loc = ned_to_local(site, agents[n]["position_world_ned_m"])
        pt = to_px(loc[0], loc[1])
        col = DRONE_COLORS_BGR[n]
        if n == DROPOUT_AGENT and t_s >= t_drop:
            cv2.drawMarker(canvas, pt, (113, 113, 248), cv2.MARKER_TILTED_CROSS, 12, 2, cv2.LINE_AA)
            cv2.putText(canvas, f"D2(Z={loc[2]:.1f}m)", (pt[0] + 8, pt[1] + 4), font, 0.35, (113, 113, 248), 1, cv2.LINE_AA)
        else:
            cv2.circle(canvas, pt, 6, col, -1, cv2.LINE_AA)
            cv2.circle(canvas, pt, 7, (18, 22, 28), 1, cv2.LINE_AA)
            cv2.putText(canvas, f"D{n[-1]}", (pt[0] + 8, pt[1] + 4), font, 0.38, col, 1, cv2.LINE_AA)


def demo_view(images, task, agents, elapsed, reached, *, hold_s=0.0):
    """Compose 1920x1080 demo frame with Pyramid overview, 4 FPVs, milestones, and XY mini-map."""
    canvas = np.full((1080, 1920, 3), [18, 22, 28], np.uint8)
    font = cv2.FONT_HERSHEY_SIMPLEX
    t_drop = float(task["dropout"]["t_drop_s"])
    deadline_s = float(task["criteria"]["reconfig_deadline_s"])
    hold_target = float(task["criteria"]["joint_hold_s"])
    site = task["site"]

    if elapsed < t_drop:
        phase_banner = "PHASE 1: 4-DRONE DIAMOND SHOOT"
        banner_col = (255, 222, 87)
    elif "triangle_reconfig_converged" not in reached:
        phase_banner = f"PHASE 2: DRONE2 FAULT! RECONFIG {elapsed - t_drop:4.1f}s / {deadline_s:.1f}s"
        banner_col = (255, 209, 102)
    elif "triangle_steady_hold" not in reached:
        phase_banner = f"PHASE 3: 3-DRONE TRIANGLE HOLD {hold_s:4.1f}s / {hold_target:.1f}s"
        banner_col = (87, 222, 255)
    else:
        phase_banner = "PHASE 4: RECONFIG & STEADY HOLD PASSED"
        banner_col = (52, 211, 153)

    # Top header bar (0..44)
    cv2.rectangle(canvas, (0, 0), (1920, 44), (26, 32, 42), -1)
    cv2.putText(canvas, "COFLY-S  |  L1-7 DROPOUT FORMATION SWITCH — PYRAMID AERIAL SHOOT",
                (18, 30), font, 0.63, (242, 245, 248), 2, cv2.LINE_AA)
    cv2.putText(canvas, phase_banner, (1090, 30), font, 0.56, banner_col, 2, cv2.LINE_AA)
    cv2.putText(canvas, f"t = {elapsed:05.2f} s", (1755, 30), font, 0.63, (226, 232, 240), 2, cv2.LINE_AA)

    # Left main overview (0..1280, 44..764)
    ov = images["overview"]
    if ov.shape[:2] != (720, 1280):
        ov = cv2.resize(ov, (1280, 720), interpolation=cv2.INTER_AREA)
    canvas[44:764, 0:1280] = cv2.cvtColor(ov, cv2.COLOR_RGB2BGR)
    cv2.rectangle(canvas, (14, 56), (485, 88), (18, 22, 28), -1)
    cv2.putText(canvas, "OVERVIEW  /  UNREALZOO PYRAMID TEMPLE", (24, 79), font, 0.51, (235, 240, 245), 1, cv2.LINE_AA)

    # Right column: 4 FPVs + telemetry strips (1280..1920, 44..924)
    cv2.line(canvas, (1280, 44), (1280, 1080), (48, 58, 72), 2)
    tri_m = formation_metrics(task, agents, "triangle_3_drone", names=ACTIVE_NAMES)
    dia_m = formation_metrics(task, agents, "pre_fault_diamond_cruise", names=NAMES)

    for idx, name in enumerate(NAMES):
        y0 = 44 + idx * 220
        accent = DRONE_COLORS_BGR[name]
        st_lbl = agent_status(task, name, elapsed)
        is_failed = (name == DROPOUT_AGENT and elapsed >= t_drop)
        cv2.rectangle(canvas, (1280, y0), (1920, y0 + 22), (26, 32, 42), -1)
        cv2.rectangle(canvas, (1280, y0), (1286, y0 + 22), accent, -1)
        cv2.putText(canvas, f"{name}  |  {st_lbl}", (1294, y0 + 16), font, 0.44, accent, 1, cv2.LINE_AA)

        fpv = cv2.resize(cv2.cvtColor(images[name], cv2.COLOR_RGB2BGR), (352, 198), interpolation=cv2.INTER_AREA)
        if is_failed:
            overlay = np.full_like(fpv, (20, 20, 110))
            fpv = cv2.addWeighted(fpv, 0.55, overlay, 0.45, 0)
            cv2.rectangle(fpv, (2, 2), (349, 195), (113, 113, 248), 3)
            cv2.putText(fpv, "FAULT / EXITING PLANE", (52, 106), font, 0.60, (220, 220, 255), 2, cv2.LINE_AA)
        canvas[y0 + 22:y0 + 220, 1280:1632] = fpv

        cv2.rectangle(canvas, (1632, y0 + 22), (1920, y0 + 220), (22, 27, 35), -1)
        pos = agents[name]["position_world_ned_m"]
        loc = ned_to_local(site, pos)
        spd = math.hypot(*agents[name]["velocity_world_ned_mps"])
        min_other = min(math.dist(pos, agents[o]["position_world_ned_m"]) for o in NAMES if o != name)
        slot_err = (
            abs(loc[2] - site["dropout_park_alt_m"]) if is_failed
            else (dia_m["per_agent"][name]["position_error_m"] if elapsed < t_drop else tri_m["per_agent"][name]["position_error_m"])
        )
        err_lbl = f"Exit Z Err: {slot_err:4.2f} m" if is_failed else f"Slot Err: {slot_err:4.2f} m"
        strip = [
            (f"State: {st_lbl[:14]}", (113, 113, 248) if is_failed else accent),
            (f"Fwd S: {loc[0]:+6.2f} m", (226, 232, 240)),
            (f"Lat R: {loc[1]:+6.2f} m", (226, 232, 240)),
            (f"AGL Z: {loc[2]:5.2f} m  V:{spd:4.2f}", (203, 213, 225)),
            (err_lbl, (52, 211, 153) if slot_err <= 0.55 else (255, 209, 102)),
            (f"MinSep: {min_other:4.2f} m  Hit:{int(agents[name]['collision'])}",
             (52, 211, 153) if min_other >= 2.0 else (113, 113, 248)),
        ]
        for row_i, (txt, col) in enumerate(strip):
            cv2.putText(canvas, txt, (1642, y0 + 48 + row_i * 28), font, 0.42, col, 1, cv2.LINE_AA)

    # Bottom-left panel (0..1280, 764..1080)
    cv2.line(canvas, (0, 764), (1280, 764), (48, 58, 72), 2)
    pill_defs = (
        ("initial_diamond_formation", "0. DIAMOND INIT"),
        ("pre_fault_diamond_cruise", "1. SHOOT CRUISE"),
        ("dropout_triggered", "2. DRONE2 FAULT"),
        ("triangle_reconfig_converged", "3. TRIANGLE LOCK"),
        ("triangle_steady_hold", "4. STEADY HOLD"),
    )
    pill_w = 242
    for idx, (key, title) in enumerate(pill_defs):
        px = 16 + idx * (pill_w + 9)
        py = 776
        done = key in reached
        active = (not done) and (len(reached) == idx)
        bg = (24, 62, 50) if done else ((58, 48, 24) if active else (26, 32, 42))
        border = (52, 211, 153) if done else ((255, 209, 102) if active else (56, 66, 82))
        cv2.rectangle(canvas, (px, py), (px + pill_w, py + 44), bg, -1)
        cv2.rectangle(canvas, (px, py), (px + pill_w, py + 44), border, 2)
        tag = f"OK {reached[key]['t_s']:.1f}s" if done else ("ACTIVE" if active else "WAIT")
        cv2.putText(canvas, title, (px + 10, py + 19), font, 0.43, (240, 244, 248), 1, cv2.LINE_AA)
        cv2.putText(canvas, tag, (px + 10, py + 37), font, 0.39, border, 1, cv2.LINE_AA)

    _draw_minimap(canvas, task, agents, elapsed, 16, 832, 540, 234)

    # Bottom-middle reconfiguration & safety card (570..1268, 832..1066)
    cv2.rectangle(canvas, (570, 832), (1268, 1066), (26, 32, 42), -1)
    cv2.rectangle(canvas, (570, 832), (1268, 836), (87, 222, 255), -1)

    c = task["criteria"]
    closest = math.inf
    closest_failed = math.inf
    for i, a in enumerate(NAMES):
        for b in NAMES[i + 1:]:
            d3d = math.dist(agents[a]["position_world_ned_m"], agents[b]["position_world_ned_m"])
            closest = min(closest, d3d)
            if elapsed >= t_drop and DROPOUT_AGENT in (a, b):
                closest_failed = min(closest_failed, d3d)

    lat_txt = (
        f"{reached['triangle_reconfig_converged']['reconfig_latency_s']:.2f} s (<= {deadline_s:.1f}s)"
        if "triangle_reconfig_converged" in reached
        else (f"{elapsed - t_drop:.2f} s / {deadline_s:.1f}s" if elapsed >= t_drop else f"Pre-fault (t_drop={t_drop:.1f}s)")
    )
    sep_fail_txt = f"{closest_failed:.2f} m" if closest_failed < math.inf else "N/A"
    any_col = any(agents[n]["collision"] for n in NAMES)
    info_lines = [
        ("DROPOUT RECONFIGURATION & SAFETY", (87, 222, 255), 0.50, 2),
        (f"Fault: {DROPOUT_AGENT} @ t={t_drop:.1f}s  |  Reconfig Timer: {lat_txt}",
         (255, 209, 102) if elapsed >= t_drop else (226, 232, 240), 0.42, 1),
        (f"3-Drone Triangle Max Err: {tri_m['max_slot_error_m']:.2f} m   Hold: {hold_s:.2f}s / {hold_target:.1f}s",
         (52, 211, 153) if tri_m["pass"] else (203, 213, 225), 0.43, 1),
        (f"Min 3D Sep (All): {closest:.2f} m (>= {c['min_separation_m']:.1f}m)   From Failed: {sep_fail_txt}",
         (52, 211, 153) if closest >= c["min_separation_m"] else (113, 113, 248), 0.43, 1),
        (f"Active Plane: {site['aerial_shoot_alt_m']:.1f}m  Failed Exit: {ned_to_local(site, agents[DROPOUT_AGENT]['position_world_ned_m'])[2]:.1f}m  Col: {'YES' if any_col else '0'}",
         (52, 211, 153) if not any_col else (113, 113, 248), 0.42, 1),
    ]
    for idx, (text, col, sc, th) in enumerate(info_lines):
        cv2.putText(canvas, text, (584, 868 + idx * 42), font, sc, col, th, cv2.LINE_AA)

    # Bottom-right summary card (1280..1920, 924..1080)
    cv2.line(canvas, (1280, 924), (1920, 924), (48, 58, 72), 2)
    cv2.rectangle(canvas, (1294, 936), (1906, 1068), (26, 32, 42), -1)
    cv2.rectangle(canvas, (1294, 936), (1906, 940), banner_col, -1)
    summary = [
        (f"TASK: {task['id']} ({task['level']})  |  {len(reached)}/{len(MILESTONE_ORDER)} MILESTONES", banner_col, 0.48, 2),
        (f"Scene: UnrealZoo {task['map']}  |  4-Diamond -> 3-Triangle", (203, 213, 225), 0.42, 1),
        (f"Active: {list(ACTIVE_NAMES)}  |  Dropout: {DROPOUT_AGENT}", (226, 232, 240), 0.42, 1),
    ]
    for idx, (text, col, sc, th) in enumerate(summary):
        cv2.putText(canvas, text, (1308, 972 + idx * 38), font, sc, col, th, cv2.LINE_AA)
    return cv2.cvtColor(canvas, cv2.COLOR_BGR2RGB)


def capture(client, task, work):
    """Execute synchronized 4-drone L1-7 dropout switch in UnrealZoo Pyramid and encode 6 video streams."""
    episode = work / "episode"
    episode.mkdir(parents=True, exist_ok=True)
    write_json(episode / "task.json", task)

    cam_ids, ov_meta = setup_scene(client, task)
    write_json(episode / "overview-camera.json", ov_meta)

    c = task["criteria"]
    t_drop = float(task["dropout"]["t_drop_s"])
    max_frames = int(round((total_motion_s(task) + 2.0) * HZ))
    zero_ns = 1_000_000_000
    step_ns = round(STEP * 1e9)
    prev_pos_ned = {}
    frames = []
    reached = {}
    hold_since_s = None
    dropout_exited_plane = False

    with ExitStack() as stack:
        trajectory = stack.enter_context((episode / "trajectory.jsonl").open("w", buffering=1, encoding="utf-8"))
        sinks = {}
        for name, size in STREAM_SIZES.items():
            sinks[name] = VideoSink(episode / "video" / name, *size, nominal_hz=HZ)
            stack.callback(sinks[name].close)

        for index in range(max_frames):
            stamp = zero_ns + index * step_ns
            t = index * STEP
            agents = read_observations(client, cam_ids, stamp, prev_pos_ned, STEP)
            prev_pos_ned = {n: agents[n]["position_world_ned_m"] for n in NAMES}

            for n in NAMES:
                if agents[n]["collision"]:
                    raise RuntimeError(f"Collision detected for {n} at frame {index}, t={t:.2f}s")

            if index == 0:
                m0 = formation_metrics(
                    task, agents, "initial_diamond_formation",
                    names=NAMES,
                    slot_tol=c["start_slot_error_m"],
                    heading_tol=c["start_heading_error_deg"],
                    speed_tol=c["start_max_speed_mps"],
                )
                if not m0["pass"]:
                    raise RuntimeError(f"Initial diamond formation rejected: {m0}")
                reached["initial_diamond_formation"] = {"frame": 0, "t_s": 0.0}

            if t < t_drop and "initial_diamond_formation" in reached and "pre_fault_diamond_cruise" not in reached:
                avg_fwd = sum(ned_to_local(task["site"], agents[n]["position_world_ned_m"])[0] for n in NAMES) / len(NAMES)
                m1 = formation_metrics(
                    task, agents, "pre_fault_diamond_cruise",
                    names=NAMES,
                    slot_tol=c["pre_fault_slot_error_m"],
                    heading_tol=c["start_heading_error_deg"],
                    speed_tol=2.0,
                )
                if m1["pass"] and avg_fwd >= c["pre_fault_min_forward_m"]:
                    reached["pre_fault_diamond_cruise"] = {"frame": index, "t_s": t}
                    print(f"Reached milestone pre_fault_diamond_cruise at frame {index} (t={t:.2f}s)", flush=True)

            if t >= t_drop:
                d_local = ned_to_local(task["site"], agents[DROPOUT_AGENT]["position_world_ned_m"])
                if "pre_fault_diamond_cruise" in reached and "dropout_triggered" not in reached:
                    if d_local[2] < task["site"]["aerial_shoot_alt_m"] - 0.5:
                        reached["dropout_triggered"] = {"frame": index, "t_s": t_drop}
                        print(f"Reached milestone dropout_triggered at frame {index} (t={t:.2f}s)", flush=True)
                if d_local[2] <= c["dropout_exit_max_agl_m"]:
                    dropout_exited_plane = True

                tri = formation_metrics(
                    task, agents, "triangle_3_drone",
                    names=ACTIVE_NAMES,
                    slot_tol=c["triangle_slot_error_m"],
                    heading_tol=c["triangle_heading_error_deg"],
                    speed_tol=c["triangle_max_speed_mps"],
                )
                if "dropout_triggered" in reached and "triangle_reconfig_converged" not in reached:
                    if tri["pass"] and dropout_exited_plane:
                        reached["triangle_reconfig_converged"] = {
                            "frame": index,
                            "t_s": t,
                            "reconfig_latency_s": t - t_drop,
                        }
                        print(f"Reached milestone triangle_reconfig_converged at frame {index} (lat={t - t_drop:.2f}s)", flush=True)

                if "triangle_reconfig_converged" in reached and tri["pass"] and dropout_exited_plane:
                    if hold_since_s is None:
                        hold_since_s = t
                    hold_s = t - hold_since_s
                    if hold_s >= c["joint_hold_s"] and "triangle_steady_hold" not in reached:
                        reached["triangle_steady_hold"] = {"frame": index, "t_s": hold_since_s}
                        print(f"Reached milestone triangle_steady_hold at frame {index} (t={t:.2f}s)", flush=True)
                else:
                    hold_since_s = None
                    hold_s = 0.0
            else:
                hold_s = 0.0

            images = read_images(client, cam_ids)
            images["demo"] = demo_view(images, task, agents, t, reached, hold_s=hold_s)
            for name, image in images.items():
                sinks[name].add(image.tobytes(), stamp, zero_ns)

            frame = {"frame": index, "simulation_timestamp_ns": stamp, "t_s": t, "agents": agents}
            trajectory.write(json.dumps(frame, allow_nan=False, separators=(",", ":")) + "\n")
            frames.append(frame)

            if index % 20 == 0:
                print(
                    f"Frame {index:3d}  t={t:5.2f}s  milestones={len(reached)}/{len(MILESTONE_ORDER)}  "
                    f"hold={hold_s:4.2f}s",
                    flush=True,
                )

            if "triangle_steady_hold" in reached and hold_s >= c["joint_hold_s"] + 0.5:
                break

            command_drones(client, task, agents, t)
            step_wait(client, STEP_TICKS)

    result = evaluate(task, frames)
    write_json(episode / "success.json", result)
    if not result["success"]:
        raise RuntimeError(f"Episode failed. See {episode / 'success.json'}: {json.dumps(result['checks'])}")
    print(
        f"L1-7 PASS: {len(frames)} frames, dur={result['duration_s']:.2f}s, "
        f"reconfig_lat={result['reconfig_latency_s']:.2f}s, hold={result['joint_hold_s']:.2f}s, "
        f"min_sep={result['min_separation_m']:.2f}m",
        flush=True,
    )
    return episode
