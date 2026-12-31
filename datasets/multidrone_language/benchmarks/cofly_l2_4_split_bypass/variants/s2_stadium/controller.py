"""Closed-loop UnrealZoo controller and 1920x1080 HUD writer for CoFly-S L2-4 S2 (Stadium)."""
from fractions import Fraction
import json
import math
from pathlib import Path
import sys
import time

_HERE = Path(__file__).resolve().parent
if str(_HERE) not in sys.path:
    sys.path.insert(0, str(_HERE))

import av
import cv2
import numpy as np

from evaluator import (
    GROUP_A,
    NAMES,
    PHASE_ORDER,
    body_slot_to_ned,
    euler_zyx_to_quat,
    frame_geometry,
    ned_m_to_ue_cm,
)
from landmark_framing import wrap

HZ = 10
STEP = 1.0 / HZ
STEP_TICKS = 6  # FixedFrameRate=60.0 -> 6 ticks = 0.10 s = 10 Hz
DEMO_W = 1920
DEMO_H = 1080

T_INIT_HOLD = 0.60
T_SPLIT = 5.00
T_BYPASS = 5.00
T_REJOIN_1 = 4.00
T_REJOIN_2 = 5.00
T_FINAL_HOLD = 2.80
TOTAL_MOTION_S = T_INIT_HOLD + T_SPLIT + T_BYPASS + T_REJOIN_1 + T_REJOIN_2 + T_FINAL_HOLD

DRONE_COLORS_BGR = {
    "Drone1": (255, 222, 87),   # Cyan-Blue
    "Drone2": (153, 211, 52),   # Emerald
    "Drone3": (102, 209, 255),  # Amber
    "Drone4": (182, 114, 244),  # Pink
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
        self.stream.options = {"crf": "23", "preset": "fast", "threads": "2", "bf": "0"}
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


def _min_jerk(u):
    u = min(1.0, max(0.0, float(u)))
    return u * u * u * (10.0 - 15.0 * u + 6.0 * u * u)


def _waypoint_table(task):
    z = float(task["parameters"]["flight_z_ned_m"])
    heading = float(task["site"]["heading_deg"])
    start_c = task["site"]["start_center_ned_m"]
    goal_c = task["site"]["goal_center_ned_m"]
    slots = task["formation"]["slots_body_m"]
    start_slots = {n: body_slot_to_ned(start_c, heading, slots[n]) for n in NAMES}
    goal_slots = {n: body_slot_to_ned(goal_c, heading, slots[n]) for n in NAMES}
    goal_y = task["site"]["pier"]["center_ned_m"][1]
    lateral = (10.0, 7.1, -7.1, -10.0)
    split_slots = {n: [x, goal_y - 10.0, z] for n, x in zip(NAMES, lateral)}
    exit_slots = {n: [x, goal_y + 5.5, z] for n, x in zip(NAMES, lateral)}
    bend_slots = {n: [x, goal_y + 8.8, z] for n, x in zip(NAMES, (6.2, 3.0, -3.0, -6.2))}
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
        return "split_entry", "2. SPLIT LEFT (+X) & RIGHT (-X)"
    if t <= t3:
        return "opposite_side_bypass", "3. OPPOSITE-SIDE GOAL BYPASS"
    if t <= t4:
        return "cross_finish_line", "4. CROSS FINISH LINE & CONVERGE"
    if t <= t5:
        return "rejoin_rally_hold", "5. REJOIN OPPOSITE HALF RALLY"
    return "rejoin_rally_hold", "5. RALLY FORMATION HOLD"


def reference_pose(task, name, t):
    start_slots, split_slots, exit_slots, bend_slots, goal_slots = _waypoint_table(task)
    yaw_deg = float(task["site"]["heading_deg"])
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


def overview_camera_spec(task):
    cam = task["overview_camera"]
    eye = list(cam["eye_ned_m"])
    look = list(cam["look_ned_m"])
    dx, dy, dz = (v - p for p, v in zip(eye, look))
    pitch_deg = -math.degrees(math.atan2(dz, math.hypot(dx, dy)))
    yaw_deg = math.degrees(math.atan2(dy, dx))
    return {
        "position_world_ned_m": eye,
        "ue_world_cm": ned_m_to_ue_cm(eye),
        "ue_rotation_pyr_deg": [pitch_deg, yaw_deg, 0.0],
        "quaternion_xyzw": euler_zyx_to_quat(0.0, pitch_deg, yaw_deg),
        "hfov_deg": float(cam["hfov_deg"]),
        "size_px": list(cam["size_px"]),
    }


def step_wait(client, ticks=STEP_TICKS, timeout_s=15.0):
    res_q = client.request(f"vset /action/game/step_ticks {int(ticks)}")
    if "error" in str(res_q).lower():
        raise RuntimeError(f"step_ticks failed: {res_q}")
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        if str(client.request("vget /action/game/is_paused")).strip().lower() == "true":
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


def command_drones(client, task, agents, t_s):
    eps = 0.01
    for name in NAMES:
        pos_ue = np.array(agents[name]["position_ue_cm"], dtype=float)
        vel_ned = agents[name]["velocity_world_ned_mps"]
        vel_ue = np.array([vel_ned[0] * 100.0, vel_ned[1] * 100.0, -vel_ned[2] * 100.0], dtype=float)

        tgt_now, desired_yaw = reference_pose(task, name, t_s)
        tgt_nxt, _ = reference_pose(task, name, t_s + eps)
        tgt_prv, _ = reference_pose(task, name, max(0.0, t_s - eps))
        denom = (t_s + eps) - max(0.0, t_s - eps)

        p_now_ue = np.array(ned_m_to_ue_cm(tgt_now), dtype=float)
        ff_ue = np.array(ned_m_to_ue_cm((tgt_nxt - tgt_prv) / denom), dtype=float)
        v_cmd_ue = ff_ue + 2.3 * (p_now_ue - pos_ue) - 0.16 * vel_ue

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


def _draw_split_minimap(canvas, task, agents, trails, x0, y0, w, h):
    cv2.rectangle(canvas, (x0, y0), (x0 + w, y0 + h), (22, 27, 35), -1)
    cv2.rectangle(canvas, (x0, y0), (x0 + w, y0 + h), (52, 62, 78), 1)
    font = cv2.FONT_HERSHEY_SIMPLEX
    cv2.putText(canvas, "STADIUM XY (+Y NORTH ->, +X LEFT UP)", (x0 + 10, y0 + 18),
                font, 0.37, (176, 188, 204), 1, cv2.LINE_AA)

    y_lo, y_hi = -28.0, 32.0
    x_lo, x_hi = -15.0, 15.0
    pad_l, pad_r, pad_t, pad_b = 14, 14, 24, 14
    scale = min((w - pad_l - pad_r) / (y_hi - y_lo), (h - pad_t - pad_b) / (x_hi - x_lo))
    ox = x0 + 0.5 * (w - (y_hi - y_lo) * scale)
    oy = y0 + pad_t + 0.5 * (h - pad_t - pad_b - (x_hi - x_lo) * scale)

    def to_px(wx, wy):
        return int(round(ox + (wy - y_lo) * scale)), int(round(oy + (x_hi - wx) * scale))

    # Center circle
    pc = to_px(0.0, 0.0)
    cv2.circle(canvas, pc, max(3, int(round(9.15 * scale))), (66, 98, 82), 1, cv2.LINE_AA)

    # Rally zone
    rz = task["site"]["rally_zone"]
    rz1 = to_px(rz["lateral_max_m"], rz["along_min_m"])
    rz2 = to_px(rz["lateral_min_m"], rz["along_max_m"])
    cv2.rectangle(canvas, rz1, rz2, (22, 52, 46), -1)
    cv2.rectangle(canvas, rz1, rz2, (52, 211, 153), 1)
    cv2.putText(canvas, "RALLY", (rz1[0] + 4, rz1[1] + 13), font, 0.32, (52, 211, 153), 1, cv2.LINE_AA)

    # CenterStage obstacle box
    pier = task["site"]["pier"]
    ha, hl = pier["half_along_m"], pier["half_lateral_m"]
    p1 = to_px(hl, -ha)
    p2 = to_px(-hl, ha)
    cv2.rectangle(canvas, p1, p2, (130, 52, 42), -1)
    cv2.rectangle(canvas, p1, p2, (248, 113, 113), 2)
    cv2.putText(canvas, "STAGE", (pc[0] - 20, pc[1] + 4), font, 0.34, (254, 226, 226), 1, cv2.LINE_AA)

    for n in NAMES:
        pts_list = trails.get(n, [])
        if len(pts_list) >= 2:
            arr = np.array([to_px(px, py) for px, py in pts_list], dtype=np.int32)
            cv2.polylines(canvas, [arr], False, DRONE_COLORS_BGR[n], 2, cv2.LINE_AA)
    for n in NAMES:
        pt = to_px(*agents[n]["position_world_ned_m"][:2])
        cv2.circle(canvas, pt, 5, DRONE_COLORS_BGR[n], -1, cv2.LINE_AA)
        cv2.putText(canvas, n[-1], (pt[0] + 6, pt[1] + 4), font, 0.36, DRONE_COLORS_BGR[n], 1, cv2.LINE_AA)


def demo_view(images_bgr, task, agents, elapsed, reached_phases, *, hold_s=0.0, trails=None, active_milestone=""):
    """4-drone 1920x1080 BGR composite: 720p overview + 4 FPVs + L2-4 S2 Stadium HUD."""
    canvas = np.full((DEMO_H, DEMO_W, 3), [18, 22, 28], np.uint8)
    font = cv2.FONT_HERSHEY_SIMPLEX
    traj_ms, seg_label = trajectory_phase_at(elapsed)
    banner_ms = active_milestone or traj_ms
    hold_target = task["criteria"]["joint_hold_s"]
    all_done = len(reached_phases) == len(PHASE_ORDER)
    status_text = f"RALLY REJOIN HOLD  {hold_s:04.2f}s / {hold_target:.1f}s" if (all_done and hold_s > 0.0) else seg_label
    status_color = (52, 211, 153) if (all_done and hold_s > 0.0) else (255, 209, 102)

    cv2.rectangle(canvas, (0, 0), (1920, 44), (26, 32, 42), -1)
    cv2.putText(canvas, "SWARM-FLOW  |  COFLY-S L2-4 (S2 STADIUM) SPLIT BYPASS & REJOIN",
                (18, 30), font, 0.62, (242, 245, 248), 2, cv2.LINE_AA)
    cv2.putText(canvas, status_text, (1040, 30), font, 0.56, status_color, 2, cv2.LINE_AA)
    cv2.putText(canvas, f"t = {elapsed:05.2f} s", (1750, 30), font, 0.64, (226, 232, 240), 2, cv2.LINE_AA)

    ov = images_bgr["overview"]
    if ov.shape[:2] != (720, 1280):
        ov = cv2.resize(ov, (1280, 720), interpolation=cv2.INTER_AREA)
    canvas[44:764, 0:1280] = ov
    cv2.rectangle(canvas, (14, 56), (595, 88), (18, 22, 28), -1)
    cv2.putText(canvas, "OVERVIEW  /  STADIUM WHITE GOAL SPLIT BYPASS & REJOIN",
                (24, 79), font, 0.46, (235, 240, 245), 1, cv2.LINE_AA)

    cv2.line(canvas, (1280, 44), (1280, 1080), (48, 58, 72), 2)
    geom = frame_geometry(task, agents)
    for idx, name in enumerate(NAMES):
        y0 = 44 + idx * 220
        grp = "GrpA LEFT(+X)" if name in GROUP_A else "GrpB RIGHT(-X)"
        accent = DRONE_COLORS_BGR[name]
        cv2.rectangle(canvas, (1280, y0), (1920, y0 + 22), (26, 32, 42), -1)
        cv2.rectangle(canvas, (1280, y0), (1286, y0 + 22), accent, -1)
        cv2.putText(canvas, f"{name}  |  {grp}", (1294, y0 + 16), font, 0.45, accent, 1, cv2.LINE_AA)
        fpv = cv2.resize(images_bgr[name], (352, 198), interpolation=cv2.INTER_AREA)
        canvas[y0 + 22:y0 + 220, 1280:1632] = fpv
        cv2.rectangle(canvas, (1632, y0 + 22), (1920, y0 + 220), (22, 27, 35), -1)
        pos = agents[name]["position_world_ned_m"]
        agl = geom["agls_m"][name]
        spd = geom["speeds_mps"][name]
        clr = geom["all_left_clearances_m"][name] if name in GROUP_A else geom["all_right_clearances_m"][name]
        col_flag = agents[name]["collision"]
        strip = [
            (f"X:{pos[0]:+6.2f}m  Y:{pos[1]:+6.2f}m", (226, 232, 240)),
            (f"AGL:{agl:5.2f}m  Spd:{spd:4.2f}m/s", accent),
            (f"{'ClrL' if name in GROUP_A else 'ClrR'}: {clr:+5.2f} m",
             (52, 211, 153) if clr >= 2.0 else (255, 209, 102)),
            (f"Fin:{'CROSSED' if geom['past_finish'][name] else 'RUN'}  Col:{'YES' if col_flag else '0'}",
             (248, 113, 113) if col_flag else (52, 211, 153)),
        ]
        for r_i, (txt, col) in enumerate(strip):
            cv2.putText(canvas, txt, (1642, y0 + 56 + r_i * 40), font, 0.42, col, 1, cv2.LINE_AA)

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
        ("SPLIT BYPASS & REJOIN TELEMETRY (STADIUM)", (87, 222, 255), 0.49, 2),
        (f"Roster: GrpA(D1,D2)->LEFT(+X) | GrpB(D3,D4)->RIGHT(-X)  {'OK' if opp_ok else 'TRANSIT'}",
         (52, 211, 153) if opp_ok else (226, 232, 240), 0.40, 1),
        (f"Left Clr: {geom['min_group_a_left_clr_m']:+5.2f}m (>=2.0)  |  Right Clr: {geom['min_group_b_right_clr_m']:+5.2f}m (>=2.0)",
         (52, 211, 153) if opp_ok else (203, 213, 225), 0.41, 1),
        (f"Finish: {geom['finish_crossed_count']}/4  |  Rally Err: {geom['max_goal_slot_error_m']:4.2f}m  Hold: {hold_s:4.2f}/{hold_target:.1f}s",
         (52, 211, 153) if geom["all_in_rally_zone"] else (255, 209, 102), 0.41, 1),
        (f"Min 3D Sep: {geom['min_pair_m']:.2f}m (>=2.0)  |  AGL: {geom['min_agl_m']:.2f}..{geom['max_agl_m']:.2f}m  |  Col: {'YES' if any_col else '0'}",
         (52, 211, 153) if (geom["min_pair_m"] >= 2.0 and not any_col) else (248, 113, 113), 0.41, 1),
    ]
    for idx, (text, col, sc, th) in enumerate(info_lines):
        cv2.putText(canvas, text, (574, 868 + idx * 42), font, sc, col, th, cv2.LINE_AA)

    cv2.line(canvas, (1280, 924), (1920, 924), (48, 58, 72), 2)
    cv2.rectangle(canvas, (1294, 936), (1906, 1068), (26, 32, 42), -1)
    cv2.rectangle(canvas, (1294, 936), (1906, 940), (52, 211, 153), -1)
    summary = [
        (f"TASK: {task['task_id']}  |  {len(reached_phases)}/{len(PHASE_ORDER)} MILESTONES",
         (52, 211, 153), 0.47, 2),
        (f"Map: Stadium (UZ UE 5.7)  |  White goal  |  4 Drones @ {HZ}Hz",
         (203, 213, 225), 0.40, 1),
        (f"Inter-Grp Span: {geom['inter_group_lateral_span_m']:.2f}m  |  Rally Hold: {hold_s:.2f}s / {hold_target:.1f}s",
         status_color, 0.42, 1),
    ]
    for idx, (text, col, sc, th) in enumerate(summary):
        cv2.putText(canvas, text, (1308, 972 + idx * 38), font, sc, col, th, cv2.LINE_AA)
    return canvas
