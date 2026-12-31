"""Closed-loop controller, UnrealZoo 5-camera capture, and 1080p HUD for CoFly-S L1-7 S2 (AncientRuins)."""
from fractions import Fraction
import json
import math
from pathlib import Path
import time

import av
import cv2
import numpy as np

from evaluator import (
    MILESTONE_ORDER,
    NAMES,
    load_task_spec,
    local_to_ned,
    ned_m_to_ue_cm,
    ned_to_local,
    wrap,
)

HZ = 10
STEP = 1.0 / HZ
STEP_TICKS = 6  # FixedFrameRate=60.0 -> 6 ticks = 0.10 s = 10 Hz
STREAM_W = 1280
STREAM_H = 720
DEMO_W = 1920
DEMO_H = 1080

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


class DemoVideoWriter:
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
    return bool(int(json.loads(str(text)).get("Hit", 0)))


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

        if t_s >= T_DROP_S + T_REACT_DELAY_S + T_RECONFIG_DUR_S:
            err_cm = float(np.linalg.norm(tgt_ue - pos_ue))
            spd_cm = float(np.linalg.norm(vel_ue))
            if err_cm < 15.0 and spd_cm < 18.0:
                v_cmd_ue = np.zeros(3, dtype=float)
            else:
                v_cmd_ue = 0.9 * (tgt_ue - pos_ue) - 0.35 * vel_ue
        else:
            v_cmd_ue = 0.80 * ff_ue + 1.40 * (tgt_ue - pos_ue) - 0.25 * vel_ue
        yaw_rad = math.radians(float(agents[name]["yaw_deg"]))
        fx, fy = math.cos(yaw_rad), math.sin(yaw_rad)
        rx, ry = -math.sin(yaw_rad), math.cos(yaw_rad)
        v_fwd = v_cmd_ue[0] * fx + v_cmd_ue[1] * fy
        v_lat = v_cmd_ue[0] * rx + v_cmd_ue[1] * ry
        v_z = v_cmd_ue[2]

        norm_fwd = float(np.clip(v_fwd / 1150.0, -1.0, 1.0))
        norm_lat = float(np.clip(v_lat / 1150.0, -1.0, 1.0))
        norm_z = float(np.clip(v_z / 300.0, -1.0, 1.0))

        yaw_err = wrap(desired_yaw - float(agents[name]["yaw_deg"]))
        if abs(yaw_err) > 0.4:
            client.request(f"vbp {name} set_rotation {desired_yaw - 180.0:.2f}")
        client.request(f"vbp {name} set_move {norm_fwd:.4f} {norm_lat:.4f} {norm_z:.4f} 0.0000")


def _draw_minimap(canvas, task, agents, trails, t_s, x0, y0, w, h):
    cv2.rectangle(canvas, (x0, y0), (x0 + w, y0 + h), (22, 27, 35), -1)
    cv2.rectangle(canvas, (x0, y0), (x0 + w, y0 + h), (52, 62, 78), 1)
    font = cv2.FONT_HERSHEY_SIMPLEX
    cv2.putText(canvas, "LOCAL FORMATION PLAN VIEW (+FWD -> UP)", (x0 + 10, y0 + 18),
                font, 0.37, (176, 188, 204), 1, cv2.LINE_AA)

    fwd_lo, fwd_hi = -6.0, 10.0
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

    # Draw triangle/diamond link edges
    active = [n for n in NAMES if not (t_s >= t_drop and n == drop_agent)]
    for i, a in enumerate(active):
        for b in active[i + 1:]:
            cv2.line(canvas, to_px(locs[a][0], locs[a][1]), to_px(locs[b][0], locs[b][1]), (72, 92, 112), 1, cv2.LINE_AA)

    for n in NAMES:
        pts_list = trails.get(n, [])
        if len(pts_list) >= 2:
            arr = np.array([to_px(p[0], p[1]) for p in pts_list], dtype=np.int32)
            cv2.polylines(canvas, [arr], False, DRONE_COLORS_BGR[n], 2, cv2.LINE_AA)

    for n in NAMES:
        pt = to_px(locs[n][0], locs[n][1])
        col = (90, 90, 140) if (t_s >= t_drop and n == drop_agent) else DRONE_COLORS_BGR[n]
        cv2.circle(canvas, pt, 5, col, -1, cv2.LINE_AA)
        cv2.putText(canvas, n[-1], (pt[0] + 6, pt[1] + 4), font, 0.36, col, 1, cv2.LINE_AA)


def render_demo_frame(images_bgr, task, agents, elapsed, milestones, *, trails=None, tri_metrics=None, hold_s=0.0):
    canvas = np.full((DEMO_H, DEMO_W, 3), [18, 22, 28], np.uint8)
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
    status_color = (52, 211, 153) if all_done else (102, 209, 255)

    cv2.rectangle(canvas, (0, 0), (1920, 44), (26, 32, 42), -1)
    cv2.putText(canvas, "SWARM-FLOW  |  COFLY-S L1-7 S2: ANCIENT RUINS DROPOUT -> TRIANGLE",
                (18, 30), font, 0.62, (242, 245, 248), 2, cv2.LINE_AA)
    cv2.putText(canvas, seg_label, (1120, 30), font, 0.56, status_color, 2, cv2.LINE_AA)
    cv2.putText(canvas, f"t = {elapsed:05.2f} s", (1750, 30), font, 0.64, (226, 232, 240), 2, cv2.LINE_AA)

    ov = images_bgr["overview"]
    if ov.shape[:2] != (720, 1280):
        ov = cv2.resize(ov, (1280, 720), interpolation=cv2.INTER_AREA)
    canvas[44:764, 0:1280] = ov
    cv2.rectangle(canvas, (14, 56), (620, 88), (18, 22, 28), -1)
    cv2.putText(canvas, "OVERVIEW  /  ANCIENT RUINS RIDGE -> HILLTOP STONE ARCH",
                (24, 79), font, 0.45, (235, 240, 245), 1, cv2.LINE_AA)

    site = task["site"]
    cv2.line(canvas, (1280, 44), (1280, 1080), (48, 58, 72), 2)
    for idx, name in enumerate(NAMES):
        y0 = 44 + idx * 220
        accent = DRONE_COLORS_BGR[name]
        cv2.rectangle(canvas, (1280, y0), (1920, y0 + 22), (26, 32, 42), -1)
        cv2.rectangle(canvas, (1280, y0), (1286, y0 + 22), accent, -1)
        cv2.putText(canvas, f"{name}  |  FPV ({task['camera_mount']['pitch_deg']:.0f} deg)", (1294, y0 + 16), font, 0.43, accent, 1, cv2.LINE_AA)
        fpv = cv2.resize(images_bgr[name], (352, 198), interpolation=cv2.INTER_AREA)
        canvas[y0 + 22:y0 + 220, 1280:1632] = fpv
        cv2.rectangle(canvas, (1632, y0 + 22), (1920, y0 + 220), (22, 27, 35), -1)
        loc = ned_to_local(site, agents[name]["position_world_ned_m"])
        spd = math.hypot(*agents[name]["velocity_world_ned_mps"])
        st_lbl = agent_status(task, name, elapsed)
        st_col = (113, 113, 248) if (elapsed >= t_drop and name == drop_agent) else (52, 211, 153)
        col_flag = agents[name]["collision"]
        strip = [
            (f"Fwd:{loc[0]:+5.2f}m  Lat:{loc[1]:+5.2f}m", (226, 232, 240)),
            (f"AGL:{loc[2]:5.2f}m  Spd:{spd:4.2f}m/s", accent),
            (st_lbl, st_col),
            (f"Col:{'YES' if col_flag else '0'}", (113, 113, 248) if col_flag else (176, 188, 204)),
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
        bg = (24, 62, 50) if done else ((24, 48, 58) if active else (26, 32, 42))
        border = (52, 211, 153) if done else ((102, 209, 255) if active else (56, 66, 82))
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
    cv2.rectangle(canvas, (550, 832), (1268, 836), (255, 222, 87), -1)
    info_lines = [
        ("DROPOUT FAULT TOLERANCE & TRIANGLE SWITCH HUD", (255, 222, 87), 0.48, 2),
        (f"Fault Event: t={t_drop:.1f}s  |  Mode: {'FAULTED -> PARK' if elapsed >= t_drop else '4-DRONE NOMINAL'}",
         (113, 113, 248) if elapsed >= t_drop else (52, 211, 153), 0.41, 1),
        (f"Triangle Edge Ratio: {edge_ratio_str} (<=1.40)  |  Area: {area_str} (>=4.5)",
         (226, 232, 240), 0.41, 1),
        (f"Triangle Hold: {hold_s:.2f}s / {task['criteria']['joint_hold_s']:.1f}s  |  Active Alt: {site['aerial_shoot_alt_m']:.1f}m",
         (52, 211, 153) if hold_s >= task["criteria"]["joint_hold_s"] else (226, 232, 240), 0.41, 1),
        (f"Min 3D Sep: {min_pair:.2f}m (>=2.0)  |  Collisions: {'YES' if any_col else '0'}",
         (52, 211, 153) if (min_pair >= 2.0 and not any_col) else (113, 113, 248), 0.41, 1),
    ]
    for idx, (text, col, sc, th) in enumerate(info_lines):
        cv2.putText(canvas, text, (564, 868 + idx * 42), font, sc, col, th, cv2.LINE_AA)

    cv2.line(canvas, (1280, 924), (1920, 924), (48, 58, 72), 2)
    cv2.rectangle(canvas, (1294, 936), (1906, 1068), (26, 32, 42), -1)
    cv2.rectangle(canvas, (1294, 936), (1906, 940), (52, 211, 153), -1)
    summary = [
        (f"TASK: {task['id']} S2 ({task['scene_id']})  |  {len(milestones)}/{len(MILESTONE_ORDER)} MILESTONES",
         (52, 211, 153), 0.46, 2),
        (f"Map: AncientRuins (UE 5.7)  |  Diamond -> 3-Triangle @ {HZ}Hz",
         (203, 213, 225), 0.39, 1),
        (f"Triangle Hold: {hold_s:.2f}s  |  UnrealZoo Live",
         status_color, 0.41, 1),
    ]
    for idx, (text, col, sc, th) in enumerate(summary):
        cv2.putText(canvas, text, (1308, 972 + idx * 38), font, sc, col, th, cv2.LINE_AA)
    return canvas
