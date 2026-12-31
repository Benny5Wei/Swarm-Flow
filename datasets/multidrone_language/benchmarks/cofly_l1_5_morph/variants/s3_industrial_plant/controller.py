"""Closed-loop controller, UnrealZoo 5-camera capture, and 1080p HUD for CoFly-S L1-5 S3 (Map_ChemicalPlant_1)."""
from fractions import Fraction
import math
from pathlib import Path
import time

import av
import cv2
import numpy as np

from evaluator import (
    NAMES,
    PHASE_ORDER,
    body_slot_to_ned,
    frame_geometry,
    load_task_spec,
    ned_m_to_ue_cm,
    wrap,
)

HZ = 10
STEP = 1.0 / HZ
STEP_TICKS = 6  # FixedFrameRate=60.0 -> 6 ticks = 0.10 s = 10 Hz
STREAM_W = 1280
STREAM_H = 720
DEMO_W = 1920
DEMO_H = 1080

T_INIT_HOLD = 0.40
T_ACCEL_RAMP = 1.60
V_CRUISE_MPS = 3.70
TOTAL_MOTION_S = 17.80

DRONE_COLORS_BGR = {
    "Drone1": (255, 222, 87),   # Cyan-Blue
    "Drone2": (153, 211, 52),   # Emerald
    "Drone3": (102, 209, 255),  # Amber
    "Drone4": (113, 113, 248),  # Coral-Red
}


class DemoVideoWriter:
    """Encode 1920x1080 H.264 MP4 with +faststart and monotonic simulation PTS."""

    def __init__(self, path, *, width=DEMO_W, height=DEMO_H, nominal_hz=HZ):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.container = av.open(str(self.path), mode="w", options={"movflags": "faststart"})
        self.stream = self.container.add_stream("libx264", rate=nominal_hz)
        self.stream.width = width
        self.stream.height = height
        self.stream.pix_fmt = "yuv420p"
        self.stream.time_base = Fraction(1, 1_000_000)
        self.stream.codec_context.time_base = Fraction(1, 1_000_000)
        self.stream.options = {"crf": "20", "preset": "fast", "threads": "2", "bf": "0"}
        self.width = width
        self.height = height
        self.last_pts = None
        self.count = 0
        self.closed = False

    def add_bgr(self, bgr_img, stamp_ns, zero_ns):
        rgb = cv2.cvtColor(bgr_img, cv2.COLOR_BGR2RGB)
        pts = round((stamp_ns - zero_ns) / 1000)
        if self.last_pts is not None and pts <= self.last_pts:
            raise RuntimeError("Simulation timestamp repeated or went backward")
        frame = av.VideoFrame.from_ndarray(rgb, format="rgb24")
        frame.pts = pts
        frame.time_base = Fraction(1, 1_000_000)
        for pkt in self.stream.encode(frame):
            self.container.mux(pkt)
        self.last_pts = pts
        self.count += 1

    def close(self):
        if self.closed:
            return
        self.closed = True
        try:
            for pkt in self.stream.encode():
                self.container.mux(pkt)
        finally:
            self.container.close()


def step_wait(client, ticks=STEP_TICKS, timeout_s=15.0):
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
    import json
    return bool(int(json.loads(str(text)).get("Hit", 0)))


def _min_jerk(u):
    u = min(1.0, max(0.0, float(u)))
    return u * u * u * (10.0 - 15.0 * u + 6.0 * u * u)


def center_x_at(task, t):
    """Smooth C1 centroid X (NED m, flying +X East) with cosine acceleration ramp from rest."""
    site = task["site"]
    x_start = float(site["start_center_ned_m"][0])
    x_end = float(site["end_center_ned_m"][0])
    if t <= T_INIT_HOLD:
        return x_start
    dt = t - T_INIT_HOLD
    if dt < T_ACCEL_RAMP:
        dx = 0.5 * V_CRUISE_MPS * (dt - (T_ACCEL_RAMP / math.pi) * math.sin(math.pi * dt / T_ACCEL_RAMP))
    else:
        dx = 0.5 * V_CRUISE_MPS * T_ACCEL_RAMP + V_CRUISE_MPS * (dt - T_ACCEL_RAMP)
    return min(x_end, x_start + dx)


def morph_blends(task, cx):
    """Return staggered (u_lon, u_lat) downstream of ElevatedPipeBridge."""
    site = task["site"]
    x_m0 = float(site["morph_start_center_ned_m"][0])
    x_m1 = float(site["morph_done_center_ned_m"][0])
    lat_span = max(1.0, (x_m1 - x_m0) * 0.85)
    lon_start = x_m0 + 1.0
    lon_span = max(1.0, x_m1 - lon_start)
    u_lat = _min_jerk((cx - x_m0) / lat_span)
    u_lon = _min_jerk((cx - lon_start) / lon_span)
    return u_lon, u_lat


def trajectory_phase_at(t, task):
    cx = center_x_at(task, t)
    arch_exit_cx = float(task["site"]["arch"]["throat_x_range_ned_m"][1]) + 4.8
    x_m0 = float(task["site"]["morph_start_center_ned_m"][0])
    x_m1 = float(task["site"]["morph_done_center_ned_m"][0])
    if t <= T_INIT_HOLD:
        return "initial_column_formation", "1. SINGLE-FILE COLUMN ON WEST ROAD"
    if cx < arch_exit_cx:
        return "column_through_arch", "2. COLUMN CRUISE UNDER PIPE BRIDGE"
    if cx < x_m0 + 2.0:
        return "post_arch_morph_started", "3. BRIDGE CLEARED -> START EXPANSION"
    if cx < x_m1:
        u_lon, _ = morph_blends(task, cx)
        return "abreast_line_formed", f"4. IN-FLIGHT EXPANSION ({u_lon * 100:3.0f}%)"
    return "continued_abreast_forward_cruise", "5. WIDE ABREAST EAST ROAD CRUISE"


def reference_pose(task, name, t):
    site = task["site"]
    heading = float(site["heading_deg"])
    cy = float(site["centerline_y_ned_m"])
    cz = float(task["parameters"]["flight_z_ned_m"])
    cx = center_x_at(task, t)
    u_lon, u_lat = morph_blends(task, cx)
    col_slot = task["formations"]["column"]["slots_body_m"][name]
    abr_slot = task["formations"]["abreast"]["slots_body_m"][name]
    slot_body = [
        (1.0 - u_lon) * float(col_slot[0]),
        u_lat * float(abr_slot[1]),
        0.0,
    ]
    pos = body_slot_to_ned([cx, cy, cz], heading, slot_body)
    return np.array(pos, dtype=float), heading


def overview_camera_spec(task=None):
    spec = load_task_spec() if task is None else task
    cam = spec["overview_camera"]
    eye = list(cam["eye_ned_m"])
    look = list(cam["look_ned_m"])
    dx, dy, dz = (v - p for p, v in zip(eye, look))
    pitch_rad = -math.atan2(dz, math.hypot(dx, dy))
    yaw_rad = math.atan2(dy, dx)
    cy, sy = math.cos(yaw_rad / 2.0), math.sin(yaw_rad / 2.0)
    cp, sp = math.cos(pitch_rad / 2.0), math.sin(pitch_rad / 2.0)
    return {
        "position_world_ned_m": eye,
        "ue_cm": list(cam["ue_cm"]),
        "rotation_pyr_deg": [math.degrees(pitch_rad), math.degrees(yaw_rad), 0.0],
        "quaternion_xyzw": [-sy * sp, cy * sp, sy * cp, cy * cp],
        "hfov_deg": float(cam["hfov_deg"]),
        "size_px": list(cam["size_px"]),
    }


def command_drones(client, task, agents, t_s):
    eps = 0.005
    t_prv = max(0.0, t_s - eps)
    t_nxt = t_s + eps
    for name in NAMES:
        tgt_pos, desired_yaw = reference_pose(task, name, t_s)
        nxt_pos, _ = reference_pose(task, name, t_nxt)
        prv_pos, _ = reference_pose(task, name, t_prv)
        ff_ned = (nxt_pos - prv_pos) / (t_nxt - t_prv)

        pos_ue = np.array(agents[name]["position_ue_cm"], dtype=float)
        vel_ned = agents[name]["velocity_world_ned_mps"]
        vel_ue = np.array([vel_ned[0] * 100.0, vel_ned[1] * 100.0, -vel_ned[2] * 100.0], dtype=float)
        tgt_ue = np.array(ned_m_to_ue_cm(tgt_pos), dtype=float)
        ff_ue = np.array([ff_ned[0] * 100.0, ff_ned[1] * 100.0, -ff_ned[2] * 100.0], dtype=float)

        v_cmd_ue = ff_ue + 2.0 * (tgt_ue - pos_ue) - 0.24 * vel_ue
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
        if abs(yaw_err) > 0.4:
            client.request(f"vbp {name} set_rotation {desired_yaw - 180.0:.2f}")
        client.request(f"vbp {name} set_move {norm_fwd:.4f} {norm_lat:.4f} {norm_z:.4f} 0.0000")


def _draw_minimap(canvas, task, agents, trails, x0, y0, w, h):
    cv2.rectangle(canvas, (x0, y0), (x0 + w, y0 + h), (22, 27, 35), -1)
    cv2.rectangle(canvas, (x0, y0), (x0 + w, y0 + h), (52, 62, 78), 1)
    font = cv2.FONT_HERSHEY_SIMPLEX
    cv2.putText(canvas, "TOP-DOWN PLANT ROAD (+X -> RIGHT, +Y UP)", (x0 + 10, y0 + 18),
                font, 0.37, (176, 188, 204), 1, cv2.LINE_AA)

    x_lo, x_hi = 34.0, 106.0
    y_lo, y_hi = -25.0, -3.0
    pad_l, pad_r, pad_t, pad_b = 14, 14, 24, 12
    scale = min((w - pad_l - pad_r) / (x_hi - x_lo), (h - pad_t - pad_b) / (y_hi - y_lo))
    ox = x0 + 0.5 * (w - (x_hi - x_lo) * scale)
    oy = y0 + pad_t + 0.5 * (h - pad_t - pad_b - (y_hi - y_lo) * scale)

    def to_px(wx, wy):
        return int(round(ox + (wx - x_lo) * scale)), int(round(oy + (y_hi - wy) * scale))

    arch = task["site"]["arch"]
    ax_min, ax_max = arch["throat_x_range_ned_m"]
    ay_min, ay_max = arch["open_y_range_ned_m"]
    for py_lo, py_hi in ((y_lo, ay_min), (ay_max, y_hi)):
        p1, p2 = to_px(ax_min, py_hi), to_px(ax_max, py_lo)
        cv2.rectangle(canvas, p1, p2, (98, 56, 42), -1)
        cv2.rectangle(canvas, p1, p2, (234, 148, 96), 1)
    o1, o2 = to_px(ax_min, ay_max), to_px(ax_max, ay_min)
    cv2.rectangle(canvas, o1, o2, (116, 186, 253), 1)
    ac = to_px(arch["center_ned_m"][0], ay_max + 1.4)
    cv2.putText(canvas, "PIPE BRIDGE", (ac[0] - 32, ac[1] + 2), font, 0.31, (116, 186, 253), 1, cv2.LINE_AA)

    m0 = float(task["site"]["morph_start_center_ned_m"][0])
    m1 = float(task["site"]["morph_done_center_ned_m"][0])
    mb1, mb2 = to_px(m0, -7.5), to_px(m1, -20.5)
    cv2.rectangle(canvas, mb1, mb2, (22, 46, 44), -1)
    cv2.rectangle(canvas, mb1, mb2, (52, 211, 153), 1)
    mc = to_px(0.5 * (m0 + m1), -21.5)
    cv2.putText(canvas, "MORPH", (mc[0] - 18, mc[1] + 6), font, 0.31, (52, 211, 153), 1, cv2.LINE_AA)

    for n in NAMES:
        pts_list = trails.get(n, [])
        if len(pts_list) >= 2:
            arr = np.array([to_px(px, py) for px, py in pts_list], dtype=np.int32)
            cv2.polylines(canvas, [arr], False, DRONE_COLORS_BGR[n], 2, cv2.LINE_AA)

    for n in NAMES:
        pt = to_px(*agents[n]["position_world_ned_m"][:2])
        cv2.circle(canvas, pt, 5, DRONE_COLORS_BGR[n], -1, cv2.LINE_AA)
        cv2.putText(canvas, n[-1], (pt[0] + 6, pt[1] + 4), font, 0.36, DRONE_COLORS_BGR[n], 1, cv2.LINE_AA)


def render_demo_frame(images_bgr, task, agents, elapsed, reached_phases, *, trails=None, active_milestone="", post_cruise_dist_m=0.0):
    canvas = np.full((DEMO_H, DEMO_W, 3), [18, 22, 28], np.uint8)
    font = cv2.FONT_HERSHEY_SIMPLEX
    traj_ms, seg_label = trajectory_phase_at(elapsed, task)
    banner_ms = active_milestone or traj_ms
    ms_labels = {
        "initial_column_formation": "1. SINGLE-FILE COLUMN ON WEST ROAD",
        "column_through_arch": "2. COLUMN CRUISE UNDER PIPE BRIDGE",
        "post_arch_morph_started": "3. BRIDGE CLEARED -> EXPANSION STARTED",
        "abreast_line_formed": "4. WIDE ABREAST LINE FORMED IN FLIGHT",
        "continued_abreast_forward_cruise": "5. WIDE ABREAST EAST ROAD CRUISE",
    }
    seg_label = ms_labels.get(banner_ms, seg_label)
    all_done = len(reached_phases) == len(PHASE_ORDER)
    status_color = (52, 211, 153) if all_done else (102, 209, 255)

    cv2.rectangle(canvas, (0, 0), (1920, 44), (26, 32, 42), -1)
    cv2.putText(canvas, "SWARM-FLOW  |  COFLY-S L1-5 S3: CHEMICAL PLANT PIPE BRIDGE MORPH",
                (18, 30), font, 0.62, (242, 245, 248), 2, cv2.LINE_AA)
    cv2.putText(canvas, seg_label, (1080, 30), font, 0.56, status_color, 2, cv2.LINE_AA)
    cv2.putText(canvas, f"t = {elapsed:05.2f} s", (1750, 30), font, 0.64, (226, 232, 240), 2, cv2.LINE_AA)

    ov = images_bgr["overview"]
    if ov.shape[:2] != (720, 1280):
        ov = cv2.resize(ov, (1280, 720), interpolation=cv2.INTER_AREA)
    canvas[44:764, 0:1280] = ov
    cv2.rectangle(canvas, (14, 56), (620, 88), (18, 22, 28), -1)
    cv2.putText(canvas, "OVERVIEW  /  CROSS-ROAD PIPE BRIDGE (64.5, -14.0) -> EAST ROAD EXPANSION",
                (24, 79), font, 0.45, (235, 240, 245), 1, cv2.LINE_AA)

    cv2.line(canvas, (1280, 44), (1280, 1080), (48, 58, 72), 2)
    geom = frame_geometry(task, agents)
    for idx, name in enumerate(NAMES):
        y0 = 44 + idx * 220
        accent = DRONE_COLORS_BGR[name]
        cv2.rectangle(canvas, (1280, y0), (1920, y0 + 22), (26, 32, 42), -1)
        cv2.rectangle(canvas, (1280, y0), (1286, y0 + 22), accent, -1)
        cv2.putText(canvas, f"{name}  |  FPV (-10 deg)", (1294, y0 + 16), font, 0.43, accent, 1, cv2.LINE_AA)
        fpv = cv2.resize(images_bgr[name], (352, 198), interpolation=cv2.INTER_AREA)
        canvas[y0 + 22:y0 + 220, 1280:1632] = fpv
        cv2.rectangle(canvas, (1632, y0 + 22), (1920, y0 + 220), (22, 27, 35), -1)
        pos = agents[name]["position_world_ned_m"]
        agl = geom["agls_m"][name]
        vfwd = geom["fwd_speeds_mps"][name]
        col_flag = agents[name]["collision"]
        strip = [
            (f"X:{pos[0]:6.2f}m  Y:{pos[1]:+5.2f}m", (226, 232, 240)),
            (f"AGL:{agl:5.2f}m", accent),
            (f"FwdV:{vfwd:5.2f} m/s", (52, 211, 153) if vfwd >= 1.2 else (102, 209, 255)),
            (f"Col:{'YES' if col_flag else '0'}  BridgeClr:{'OK' if geom['all_arch_clear'] else 'ERR'}",
             (113, 113, 248) if col_flag else (52, 211, 153)),
        ]
        for r_i, (txt, col) in enumerate(strip):
            cv2.putText(canvas, txt, (1642, y0 + 56 + r_i * 40), font, 0.42, col, 1, cv2.LINE_AA)

    cv2.line(canvas, (0, 764), (1280, 764), (48, 58, 72), 2)
    pill_defs = (
        ("initial_column_formation", "1. COLUMN INIT"),
        ("column_through_arch", "2. UNDER BRIDGE"),
        ("post_arch_morph_started", "3. EXPAND START"),
        ("abreast_line_formed", "4. ABREAST LINE"),
        ("continued_abreast_forward_cruise", "5. FWD CRUISE"),
    )
    pill_w = 240
    for idx, (key, title) in enumerate(pill_defs):
        px = 16 + idx * (pill_w + 12)
        py = 776
        done = key in reached_phases
        active = (not done) and (banner_ms == key)
        bg = (24, 62, 50) if done else ((24, 48, 58) if active else (26, 32, 42))
        border = (52, 211, 153) if done else ((102, 209, 255) if active else (56, 66, 82))
        cv2.rectangle(canvas, (px, py), (px + pill_w, py + 44), bg, -1)
        cv2.rectangle(canvas, (px, py), (px + pill_w, py + 44), border, 2)
        tag = f"OK {reached_phases[key]['t_s']:.1f}s" if done else ("ACTIVE" if active else "WAIT")
        cv2.putText(canvas, title, (px + 10, py + 19), font, 0.43, (240, 244, 248), 1, cv2.LINE_AA)
        cv2.putText(canvas, tag, (px + 10, py + 37), font, 0.39, border, 1, cv2.LINE_AA)

    _draw_minimap(canvas, task, agents, trails or {}, 16, 832, 520, 234)

    cv2.rectangle(canvas, (550, 832), (1268, 1066), (26, 32, 42), -1)
    cv2.rectangle(canvas, (550, 832), (1268, 836), (255, 222, 87), -1)
    any_col = any(agents[n]["collision"] for n in NAMES)
    info_lines = [
        ("ELEVATED PIPE BRIDGE & IN-FLIGHT MORPH TELEMETRY", (255, 222, 87), 0.49, 2),
        (f"Centroid X: {geom['centroid_ned_m'][0]:6.2f}m  |  LatSpan: {geom['lateral_span_m']:5.2f}m  |  LonSpan: {geom['longitudinal_span_m']:5.2f}m",
         (226, 232, 240), 0.41, 1),
        (f"Center FwdV: {geom['centroid_fwd_speed_mps']:4.2f}m/s  |  Min Agent FwdV: {geom['min_agent_fwd_speed_mps']:4.2f}m/s (>=1.2)",
         (52, 211, 153) if geom["min_agent_fwd_speed_mps"] >= 1.2 else (102, 209, 255), 0.41, 1),
        (f"Post-Morph Cruise: {post_cruise_dist_m:5.2f}m / {task['criteria']['min_post_morph_cruise_dist_m']:.1f}m  |  Z Spread: {geom['z_spread_m']:4.2f}m",
         (226, 232, 240), 0.41, 1),
        (f"Min 3D Sep: {geom['min_pair_m']:.2f}m (>=2.0)  |  AGL: {geom['min_agl_m']:.2f}..{geom['max_agl_m']:.2f}m  |  Col: {'YES' if any_col else '0'}",
         (52, 211, 153) if (geom["min_pair_m"] >= 2.0 and not any_col) else (113, 113, 248), 0.41, 1),
    ]
    for idx, (text, col, sc, th) in enumerate(info_lines):
        cv2.putText(canvas, text, (564, 868 + idx * 42), font, sc, col, th, cv2.LINE_AA)

    cv2.line(canvas, (1280, 924), (1920, 924), (48, 58, 72), 2)
    cv2.rectangle(canvas, (1294, 936), (1906, 1068), (26, 32, 42), -1)
    cv2.rectangle(canvas, (1294, 936), (1906, 940), (52, 211, 153), -1)
    summary = [
        (f"TASK: {task['id']} S3 ({task['scene_id']})  |  {len(reached_phases)}/{len(PHASE_ORDER)} MILESTONES",
         (52, 211, 153), 0.46, 2),
        (f"Map: Map_ChemicalPlant_1 (UE 5.7)  |  Column -> Abreast @ {HZ}Hz",
         (203, 213, 225), 0.39, 1),
        (f"Post-Morph Cruise: {post_cruise_dist_m:.2f}m  |  UnrealZoo Live",
         status_color, 0.41, 1),
    ]
    for idx, (text, col, sc, th) in enumerate(summary):
        cv2.putText(canvas, text, (1308, 972 + idx * 38), font, sc, col, th, cv2.LINE_AA)
    return canvas
