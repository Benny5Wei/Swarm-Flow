"""Closed-loop controller, deconflicted spline planner, and 1920x1080 HUD renderer for CoFly-S L2-1."""
from fractions import Fraction
import math
from pathlib import Path
import time

import av
import cv2
import numpy as np

from evaluator import (
    GROUP_A,
    GROUP_B,
    NAMES,
    euler_zyx_to_quat,
    frame_metrics,
    ned_m_to_ue_cm,
    ue_cm_to_ned_m,
    wrap,
)

HZ = 10
STEP = 1.0 / HZ
STEP_TICKS = 6  # FixedFrameRate=60.0 -> 6 ticks = 0.10 s = 10 Hz
STREAM_W = 1280
STREAM_H = 720
DEMO_W = 1920
DEMO_H = 1080

# Segment schedule (total 35.5 s = 355 frames @ 10 Hz)
T_STAGING_S = 0.50
T_R1_TRANSIT_S = 14.00
T_R1_HOLD_S = 2.50
T_SWAP_S = 26.00
T_R2_HOLD_S = 2.50
T_RALLY_TRANSIT_S = 14.00
T_RALLY_HOLD_S = 3.00

SEGMENTS = (
    ("staging", "staging", T_STAGING_S, "0. STAGING HOLD", None),
    ("staging", "round1", T_R1_TRANSIT_S, "1. ROUND 1 TRANSIT", None),
    ("round1", "round1", T_R1_HOLD_S, "1. ROUND 1 INSPECTION", None),
    ("round1", "round2", T_SWAP_S, "2. DECONFLICTED SWAP", "swap"),
    ("round2", "round2", T_R2_HOLD_S, "3. ROUND 2 INSPECTION", None),
    ("round2", "rally", T_RALLY_TRANSIT_S, "4. RALLY CONVERGENCE", "rally"),
    ("rally", "rally", T_RALLY_HOLD_S, "4. RALLY HOLD", None),
)
TOTAL_MOTION_S = sum(seg[2] for seg in SEGMENTS)

# BGR colors for OpenCV HUD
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
        self.stream.options = {"crf": "16", "preset": "fast", "threads": "2", "bf": "0"}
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


def segment_info(t_s):
    elapsed = 0.0
    for src, dst, dur, label, arc_mode in SEGMENTS:
        if t_s <= elapsed + dur:
            u = (t_s - elapsed) / dur if dur > 0 else 1.0
            return src, dst, _min_jerk(u), label, arc_mode
        elapsed += dur
    return "rally", "rally", 1.0, "4. RALLY HOLD", None


def _swap_midpoint_ned(task, name):
    sc = task["swap_corridor"]
    if "GroupA_cruise_ue_cm" in sc:
        pts = sc["GroupA_cruise_ue_cm"] if name in GROUP_A else sc["GroupB_cruise_ue_cm"]
        idx = 0 if name in ("Drone1", "Drone3") else 1
        return np.array(ue_cm_to_ned_m(pts[idx]), dtype=float)
    if name in GROUP_A:
        x_m = float(sc["GroupA_cruise_x_ue_cm"]) / 100.0
        z_m = -float(sc["GroupA_cruise_z_ue_cm"]) / 100.0
        y_m = -8.0 if name == "Drone1" else -2.0
    else:
        x_m = float(sc["GroupB_cruise_x_ue_cm"]) / 100.0
        z_m = -float(sc["GroupB_cruise_z_ue_cm"]) / 100.0
        y_m = -8.0 if name == "Drone3" else -2.0
    return np.array([x_m, y_m, z_m], dtype=float)


def _rally_midpoint_ned(p0, p1, name, task=None):
    mid = 0.5 * (p0 + p1)
    rc = (task or {}).get("rally_corridor", {})
    dz_a = float(rc.get("GroupA_cruise_z_offset_m", -2.5))
    dz_b = float(rc.get("GroupB_cruise_z_offset_m", 2.0))
    mid[2] += dz_a if name in GROUP_A else dz_b
    return mid


def reference_ned(task, name, t_s):
    src, dst, blend, _, arc_mode = segment_info(t_s)
    p0 = np.array(task["phases"][src][name]["world_ned_m"], dtype=float)
    p1 = np.array(task["phases"][dst][name]["world_ned_m"], dtype=float)
    if arc_mode is None:
        return p0 + blend * (p1 - p0)
    p_mid = _swap_midpoint_ned(task, name) if arc_mode == "swap" else _rally_midpoint_ned(p0, p1, name, task)
    p_ctrl = 2.0 * p_mid - 0.5 * (p0 + p1)
    om = 1.0 - blend
    return (om * om) * p0 + (2.0 * om * blend) * p_ctrl + (blend * blend) * p1


def reference_yaw_deg(task, name, t_s):
    src, dst, blend, _, _ = segment_info(t_s)
    y0 = float(task["phases"][src][name]["yaw_deg"])
    y1 = float(task["phases"][dst][name]["yaw_deg"])
    return wrap(y0 + blend * wrap(y1 - y0))


def reference_ue_cm(task, name, t_s):
    return np.array(ned_m_to_ue_cm(reference_ned(task, name, t_s)), dtype=float)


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


def command_drones(client, task, agents, t_s):
    """Closed-loop feedforward + PD velocity & yaw tracker driving UnrealZoo BP_Drone_customized."""
    for name in NAMES:
        desired_yaw = reference_yaw_deg(task, name, t_s)
        pos_ue = np.array(agents[name]["position_ue_cm"], dtype=float)
        vel_ned = agents[name]["velocity_world_ned_mps"]
        vel_ue = np.array([vel_ned[0] * 100.0, vel_ned[1] * 100.0, -vel_ned[2] * 100.0], dtype=float)

        tgt_now = reference_ue_cm(task, name, t_s)
        tgt_next = reference_ue_cm(task, name, t_s + STEP)
        ff_ue = (tgt_next - tgt_now) / STEP
        err_ue = tgt_now - pos_ue
        v_cmd_ue = ff_ue + 2.2 * err_ue - 0.16 * vel_ue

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


def _draw_minimap(canvas, task, agents, x0, y0, w, h):
    """Top-down XY mini-map framing both targets, rally zone, and live 4-drone positions."""
    cv2.rectangle(canvas, (x0, y0), (x0 + w, y0 + h), (22, 27, 35), -1)
    cv2.rectangle(canvas, (x0, y0), (x0 + w, y0 + h), (52, 62, 78), 1)
    font = cv2.FONT_HERSHEY_SIMPLEX
    cv2.putText(canvas, f"{task['scene_id'].upper()} XY MINI-MAP", (x0 + 10, y0 + 20),
                font, 0.40, (176, 188, 204), 1, cv2.LINE_AA)
    t1 = task["targets"]["Target1"]["center_world_ned_m"]
    t2 = task["targets"]["Target2"]["center_world_ned_m"]
    rz = task["rally_zone"]
    xs = [t1[0], t2[0], rz["x_ned_m_range"][0], rz["x_ned_m_range"][1]]
    ys = [t1[1], t2[1], rz["y_ned_m_range"][0], rz["y_ned_m_range"][1]]
    for n in NAMES:
        p = agents[n]["position_world_ned_m"]
        xs.append(p[0]); ys.append(p[1])
    xmin, xmax = min(xs) - 12.0, max(xs) + 12.0
    ymin, ymax = min(ys) - 12.0, max(ys) + 12.0
    pad_l, pad_r, pad_t, pad_b = 14, 14, 28, 12

    def to_px(xm, ym):
        u = (xm - xmin) / max(1e-6, xmax - xmin)
        v = (ymax - ym) / max(1e-6, ymax - ymin)
        return int(round(x0 + pad_l + u * (w - pad_l - pad_r))), int(round(y0 + pad_t + v * (h - pad_t - pad_b)))

    ra = to_px(rz["x_ned_m_range"][0], rz["y_ned_m_range"][1])
    rb = to_px(rz["x_ned_m_range"][1], rz["y_ned_m_range"][0])
    cv2.rectangle(canvas, ra, rb, (24, 58, 48), -1)
    cv2.rectangle(canvas, ra, rb, (52, 211, 153), 1)
    cv2.putText(canvas, "RALLY", (ra[0] + 4, ra[1] + 13), font, 0.34, (52, 211, 153), 1, cv2.LINE_AA)
    p1 = to_px(t1[0], t1[1])
    p2 = to_px(t2[0], t2[1])
    cv2.circle(canvas, p1, 6, (110, 130, 255), -1)
    cv2.putText(canvas, "T1", (p1[0] + 8, p1[1] + 4), font, 0.36, (110, 130, 255), 1, cv2.LINE_AA)
    cv2.circle(canvas, p2, 6, (255, 209, 102), -1)
    cv2.putText(canvas, "T2", (p2[0] + 8, p2[1] + 4), font, 0.36, (255, 209, 102), 1, cv2.LINE_AA)
    for n in NAMES:
        px, py, _ = agents[n]["position_world_ned_m"]
        pt = to_px(px, py)
        col = DRONE_COLORS_BGR[n]
        cv2.circle(canvas, pt, 5, col, -1, cv2.LINE_AA)
        cv2.putText(canvas, n[-1], (pt[0] + 7, pt[1] + 4), font, 0.38, col, 1, cv2.LINE_AA)


def render_demo_frame(
    images_bgr,
    task,
    agents,
    elapsed_s,
    milestones,
    *,
    fm=None,
    r1_hold_s=0.0,
    r2_hold_s=0.0,
    rally_hold_s=0.0,
    target_visitors=None,
):
    """Compose crisp 1920x1080 BGR composite frame: overview + 4 FPVs + clean HUD."""
    if fm is None:
        fm = frame_metrics(task, agents)
    if target_visitors is None:
        target_visitors = {"Target1": set(), "Target2": set()}

    canvas = np.full((DEMO_H, DEMO_W, 3), [18, 22, 28], np.uint8)
    font = cv2.FONT_HERSHEY_SIMPLEX
    _, _, _, seg_label, _ = segment_info(elapsed_s)

    if "rally_rejoin_hold" in milestones:
        status_text = f"ALL MILESTONES PASSED  |  RALLY HOLD {rally_hold_s:.2f}s"
        status_color = (52, 211, 153)
    elif "round2_inspection_settled" in milestones:
        status_text = "RALLY CONVERGENCE & REJOIN"
        status_color = (87, 222, 255)
    elif "swap_crossover_deconflicted" in milestones:
        status_text = f"ROUND 2 CROSS-INSPECTION  {r2_hold_s:.2f}s / {task['criteria']['round2_hold_s']:.1f}s"
        status_color = (255, 209, 102)
    elif "round1_inspection_settled" in milestones:
        status_text = "DECONFLICTED TARGET SWAP (ALT + LAT)"
        status_color = (87, 222, 255)
    else:
        status_text = f"{seg_label}  ({r1_hold_s:.2f}s)" if r1_hold_s > 0 else seg_label
        status_color = (255, 209, 102)

    # Top header bar
    cv2.rectangle(canvas, (0, 0), (1920, 44), (26, 32, 42), -1)
    cv2.putText(canvas, "COFLY-S BENCH  |  L2-1 (S3_FARMSTEAD) GROUP SWAP & RALLY (FARMSTEAD)",
                (20, 30), font, 0.64, (242, 245, 248), 2, cv2.LINE_AA)
    cv2.putText(canvas, status_text, (1110, 30), font, 0.58, status_color, 2, cv2.LINE_AA)
    cv2.putText(canvas, f"t = {elapsed_s:05.2f} s", (1745, 30), font, 0.64, (226, 232, 240), 2, cv2.LINE_AA)

    # Main overview panel (x=0..1280, y=44..764)
    ov = images_bgr["overview"]
    if ov.shape[:2] != (720, 1280):
        ov = cv2.resize(ov, (1280, 720), interpolation=cv2.INTER_AREA)
    canvas[44:764, 0:1280] = ov
    cv2.rectangle(canvas, (14, 56), (560, 88), (18, 22, 28), -1)
    cv2.putText(canvas, "OVERVIEW  /  FARMSTEAD: TARGET 1 (T1) & TARGET 2 (T2)",
                (24, 78), font, 0.48, (235, 240, 245), 1, cv2.LINE_AA)

    # Right column: 4 FPV rows
    cv2.line(canvas, (1280, 44), (1280, 1080), (48, 58, 72), 2)
    drone_rows = (
        ("Drone1", "GrpA-1", 44, DRONE_COLORS_BGR["Drone1"]),
        ("Drone2", "GrpA-2", 268, DRONE_COLORS_BGR["Drone2"]),
        ("Drone3", "GrpB-1", 492, DRONE_COLORS_BGR["Drone3"]),
        ("Drone4", "GrpB-2", 716, DRONE_COLORS_BGR["Drone4"]),
    )
    for name, role, y0, accent in drone_rows:
        cv2.rectangle(canvas, (1280, y0), (1920, y0 + 24), (26, 32, 42), -1)
        cv2.rectangle(canvas, (1280, y0), (1286, y0 + 24), accent, -1)
        cv2.putText(canvas, f"{name}  /  {role}  (Cam -20d)", (1296, y0 + 18),
                    font, 0.47, accent, 1, cv2.LINE_AA)
        fpv = cv2.resize(images_bgr[name], (352, 198), interpolation=cv2.INTER_AREA)
        canvas[y0 + 24:y0 + 222, 1280:1632] = fpv
        cv2.rectangle(canvas, (1632, y0 + 24), (1920, y0 + 222), (22, 27, 35), -1)
        px, py, pz = agents[name]["position_world_ned_m"]
        am = fm["agents"][name]
        gt = fm["group_target"]
        gname = am["group"]
        if gt[f"{gname}@Target1"]["on_station"]:
            tgt_lbl = "AT T1"
            tgt_col = (52, 211, 153)
        elif gt[f"{gname}@Target2"]["on_station"]:
            tgt_lbl = "AT T2"
            tgt_col = (52, 211, 153)
        elif am["in_rally_zone"] and am["rally_error_m"] <= 1.0:
            tgt_lbl = "IN RALLY"
            tgt_col = (87, 222, 255)
        else:
            tgt_lbl = "TRANSIT"
            tgt_col = (255, 209, 102)
        col_flag = agents[name]["collision"]
        strip = [
            (f"X:{px:6.2f}m Y:{py:+6.2f}m", (226, 232, 240)),
            (f"Alt:{-pz:5.2f}m  Spd:{am['speed_mps']:4.2f}m/s", accent),
            (f"Yaw:{am['yaw_deg']:+6.1f}d", (203, 213, 225)),
            (f"State: {tgt_lbl}", tgt_col),
            (f"Col: {'YES' if col_flag else '0'}  RalErr:{am['rally_error_m']:4.1f}m",
             (248, 113, 113) if col_flag else (176, 188, 204)),
        ]
        for idx, (txt, col) in enumerate(strip):
            cv2.putText(canvas, txt, (1642, y0 + 52 + idx * 34), font, 0.41, col, 1, cv2.LINE_AA)

    # Bottom-left milestone pills
    cv2.line(canvas, (0, 764), (1280, 764), (48, 58, 72), 2)
    pills = (
        ("initial_staging", "0. STAGING"),
        ("round1_inspection_settled", "1. ROUND 1"),
        ("swap_crossover_deconflicted", "2. SWAP ARC"),
        ("round2_inspection_settled", "3. ROUND 2"),
        ("rally_rejoin_hold", "4. RALLY HOLD"),
    )
    pill_w = 242
    for idx, (key, title) in enumerate(pills):
        px = 16 + idx * (pill_w + 9)
        py = 774
        done = key in milestones
        active = (not done) and (idx == len(milestones))
        bg = (24, 62, 50) if done else ((58, 48, 24) if active else (26, 32, 42))
        border = (52, 211, 153) if done else ((255, 209, 102) if active else (56, 66, 82))
        cv2.rectangle(canvas, (px, py), (px + pill_w, py + 48), bg, -1)
        cv2.rectangle(canvas, (px, py), (px + pill_w, py + 48), border, 2)
        tag = f"OK {milestones[key]['t_s']:.2f}s" if done else ("ACTIVE" if active else "WAIT")
        cv2.putText(canvas, title, (px + 10, py + 21), font, 0.45, (240, 244, 248), 1, cv2.LINE_AA)
        cv2.putText(canvas, tag, (px + 10, py + 40), font, 0.40, border, 1, cv2.LINE_AA)

    _draw_minimap(canvas, task, agents, 16, 834, 544, 232)

    # Bottom-middle metrics card
    cv2.rectangle(canvas, (574, 834), (1264, 1066), (26, 32, 42), -1)
    cv2.rectangle(canvas, (574, 834), (1264, 838), (87, 222, 255), -1)
    t1_vis = ",".join(sorted(target_visitors.get("Target1", ()))) or "--"
    t2_vis = ",".join(sorted(target_visitors.get("Target2", ()))) or "--"
    any_col = any(agents[n]["collision"] for n in NAMES)
    safe_ok = fm["min_pair_m"] >= 2.0 and fm["downwash_violations"] == 0 and not any_col
    lines = [
        ("CROSS-INSPECTION & DECONFLICTION HUD", (87, 222, 255), 0.50, 2),
        (f"T1 Visitors: [{t1_vis}]   T2 Visitors: [{t2_vis}]",
         (52, 211, 153) if (len(target_visitors.get("Target1", ())) == 2 and len(target_visitors.get("Target2", ())) == 2) else (226, 232, 240), 0.43, 1),
        (f"R1 Hold: {r1_hold_s:.2f}s/{task['criteria']['round1_hold_s']:.1f}s  "
         f"R2 Hold: {r2_hold_s:.2f}s/{task['criteria']['round2_hold_s']:.1f}s  "
         f"Rally: {rally_hold_s:.2f}s/{task['criteria']['rally_hold_s']:.1f}s", (226, 232, 240), 0.42, 1),
        (f"Max Rally Err: {fm['max_rally_error_m']:5.2f}m   Max Spd: {fm['max_speed_mps']:4.2f}m/s",
         (203, 213, 225), 0.43, 1),
        (f"Min 3D Sep: {fm['min_pair_m']:.2f}m (>=2.0)  DW Clear: {fm['min_downwash_clearance_m']:+.2f}m  Col: {'YES' if any_col else '0'}",
         (52, 211, 153) if safe_ok else (248, 113, 113), 0.43, 1),
    ]
    for idx, (text, col, sc, th) in enumerate(lines):
        cv2.putText(canvas, text, (590, 870 + idx * 42), font, sc, col, th, cv2.LINE_AA)

    # Bottom-right summary card
    cv2.line(canvas, (1280, 940), (1920, 940), (48, 58, 72), 2)
    cv2.rectangle(canvas, (1296, 950), (1904, 1068), (26, 32, 42), -1)
    cv2.rectangle(canvas, (1296, 950), (1904, 954), (52, 211, 153), -1)
    summary = [
        (f"TASK: CoFly-S {task['task_id']}  |  {len(milestones)}/{len(task['milestone_order'])} MILESTONES", (52, 211, 153), 0.49, 2),
        ("Scene: StonePineForest (UnrealZoo UE 5.7)  |  GrpA(D1,D2) GrpB(D3,D4)", (203, 213, 225), 0.39, 1),
        (f"Swap Deconfliction: GrpA +5m/East  GrpB -2m/West  |  {HZ}Hz Lockstep", status_color, 0.42, 1),
    ]
    for idx, (text, col, sc, th) in enumerate(summary):
        cv2.putText(canvas, text, (1310, 982 + idx * 34), font, sc, col, th, cv2.LINE_AA)
    return canvas
