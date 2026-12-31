"""Closed-loop controller, min-jerk shift-relief planner, and 1920x1080 HUD renderer for L2-2 (S2 Fishing Village)."""
from fractions import Fraction
import math
from pathlib import Path
import time

import av
import cv2
import numpy as np

from cofly_l2_2_shift_relief.variants.s2_fishing_village.evaluator import (
    GROUP_A,
    GROUP_B,
    MILESTONE_ORDER,
    NAMES,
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

T_INIT_SETTLE = 0.50
T_APPROACH = 7.00
T_OVERLAP = 2.50
T_TURN = 22.0
T_RETREAT = 17.0
T_FINAL_HOLD = 2.50

APPROACH_END_S = T_INIT_SETTLE + T_APPROACH
OVERLAP_END_S = APPROACH_END_S + T_OVERLAP
TURN_END_S = OVERLAP_END_S + T_TURN
RETREAT_END_S = TURN_END_S + T_RETREAT
TOTAL_MOTION_S = RETREAT_END_S + T_FINAL_HOLD

DRONE_COLORS_BGR = {
    "Drone1": (255, 222, 87),   # Cyan-Blue (Outgoing Watch A)
    "Drone2": (252, 211, 125),  # Sky-Blue (Outgoing Watch A)
    "Drone3": (102, 209, 255),  # Amber (Relief Watch B)
    "Drone4": (36, 191, 251),   # Gold (Relief Watch B)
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
        self.last_pts = None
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


def trajectory_state_at(t):
    if t <= T_INIT_SETTLE:
        return "init", "0. INITIAL WATCH & STAGING", "initial_watch_and_staging"
    if t <= APPROACH_END_S:
        return "approach", "1. RELIEF APPROACH (GROUP B FLY-IN)", "relief_arrived"
    if t <= OVERLAP_END_S:
        return "overlap", "2. OVERLAP HANDOVER HOLD (A+B WATCH)", "overlap_handover_hold"
    if t <= RETREAT_END_S:
        return "retreat", "3. OUTGOING PAIR FLIES TO LANDMARK", "outgoing_forward_departure"
    return "hold", "4. RELIEF STEADY WATCH HOLD", "relief_steady_watch_hold"


def reference_pose(task, name, t):
    """Causal piecewise minimum-jerk 3D NED position and facing yaw (deg) for drone `name` at time `t`."""
    spec = task["agents"][name]
    start = np.array(spec["start"]["world_ned_m"], dtype=float)
    watch = np.array(spec["watch"]["world_ned_m"], dtype=float)
    goal = np.array(spec["goal"]["world_ned_m"], dtype=float)
    yaw = float(spec["watch"]["yaw_deg"])

    if name in GROUP_A:
        if t <= OVERLAP_END_S:
            return watch, yaw
        forward_yaw = spec["goal"]["yaw_deg"]
        if t <= TURN_END_S:
            u = _min_jerk((t - OVERLAP_END_S) / T_TURN)
            return watch, wrap(yaw + u * wrap(forward_yaw - yaw))
        if t <= RETREAT_END_S:
            u = _min_jerk((t - TURN_END_S) / T_RETREAT)
            return watch + u * (goal - watch), forward_yaw
        return goal, forward_yaw

    if t <= T_INIT_SETTLE:
        return start, yaw
    if t <= APPROACH_END_S:
        u = _min_jerk((t - T_INIT_SETTLE) / T_APPROACH)
        return start + u * (watch - start), yaw
    return watch, yaw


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
        tgt_now_ned, desired_yaw = reference_pose(task, name, t_s)
        tgt_next_ned, _ = reference_pose(task, name, t_s + STEP)
        tgt_now = np.array(ned_m_to_ue_cm(tgt_now_ned), dtype=float)
        tgt_next = np.array(ned_m_to_ue_cm(tgt_next_ned), dtype=float)

        pos_ue = np.array(agents[name]["position_ue_cm"], dtype=float)
        vel_ned = agents[name]["velocity_world_ned_mps"]
        vel_ue = np.array([vel_ned[0] * 100.0, vel_ned[1] * 100.0, -vel_ned[2] * 100.0], dtype=float)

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


def _draw_minimap(canvas, task, agents, trails_xy, x0, y0, w, h):
    cv2.rectangle(canvas, (x0, y0), (x0 + w, y0 + h), (22, 27, 35), -1)
    cv2.rectangle(canvas, (x0, y0), (x0 + w, y0 + h), (52, 62, 78), 1)
    font = cv2.FONT_HERSHEY_SIMPLEX
    t2d = task["target"]["target_2d_ned_m"]
    lbl = task["target"]["label"].upper()[:14]
    cv2.putText(canvas, f"{task['scene_id'].upper()} XY MINI-MAP (+N UP)", (x0 + 10, y0 + 20),
                font, 0.39, (176, 188, 204), 1, cv2.LINE_AA)

    xs = [t2d[0]]
    ys = [t2d[1]]
    for n in NAMES:
        for k in ("start", "watch", "goal"):
            p = task["agents"][n][k]["world_ned_m"]
            xs.append(p[0]); ys.append(p[1])
        p = agents[n]["position_world_ned_m"]
        xs.append(p[0]); ys.append(p[1])
    xmin, xmax = min(xs) - 8.0, max(xs) + 8.0
    ymin, ymax = min(ys) - 8.0, max(ys) + 8.0
    pad_l, pad_r, pad_t, pad_b = 14, 14, 28, 12

    def to_px(xm, ym):
        u = (xm - xmin) / max(1e-6, xmax - xmin)
        v = (ymax - ym) / max(1e-6, ymax - ymin)
        return int(round(x0 + pad_l + u * (w - pad_l - pad_r))), int(round(y0 + pad_t + v * (h - pad_t - pad_b)))

    t_px = to_px(t2d[0], t2d[1])
    scale = min((w - pad_l - pad_r) / max(1e-6, xmax - xmin), (h - pad_t - pad_b) / max(1e-6, ymax - ymin))
    for r_m, col in ((10.0, (48, 72, 62)), (20.0, (48, 72, 62))):
        cv2.circle(canvas, t_px, max(4, int(round(r_m * scale))), col, 1, cv2.LINE_AA)

    a_w = task["site"]["group_a_watch_center_ned_m"]
    a_r = task["site"]["group_a_retreat_center_ned_m"]
    b_s = task["site"]["group_b_start_center_ned_m"]
    b_w = task["site"]["group_b_watch_center_ned_m"]
    cv2.line(canvas, to_px(a_w[0], a_w[1]), to_px(a_r[0], a_r[1]), (140, 120, 60), 1, cv2.LINE_AA)
    cv2.line(canvas, to_px(b_s[0], b_s[1]), to_px(b_w[0], b_w[1]), (60, 110, 140), 1, cv2.LINE_AA)
    cv2.circle(canvas, to_px(a_r[0], a_r[1]), 4, (255, 222, 87), 1, cv2.LINE_AA)
    cv2.circle(canvas, to_px(b_w[0], b_w[1]), 4, (102, 209, 255), 1, cv2.LINE_AA)

    cv2.circle(canvas, t_px, 6, (90, 90, 240), -1, cv2.LINE_AA)
    cv2.circle(canvas, t_px, 8, (248, 250, 252), 1, cv2.LINE_AA)
    cv2.putText(canvas, lbl, (t_px[0] + 8, t_px[1] + 4), font, 0.34, (202, 202, 254), 1, cv2.LINE_AA)

    for n in NAMES:
        pts = [to_px(p[0], p[1]) for p in trails_xy[n]]
        col = DRONE_COLORS_BGR[n]
        if len(pts) >= 2:
            cv2.polylines(canvas, [np.array(pts, dtype=np.int32)], False, col, 2, cv2.LINE_AA)
        p_now = agents[n]["position_world_ned_m"]
        pt = to_px(p_now[0], p_now[1])
        cv2.circle(canvas, pt, 5, col, -1, cv2.LINE_AA)
        cv2.putText(canvas, f"D{n[-1]}", (pt[0] + 6, pt[1] + 4), font, 0.35, col, 1, cv2.LINE_AA)


def render_demo_frame(
    images_bgr,
    task,
    agents,
    elapsed,
    milestones_reached,
    *,
    geom,
    overlap_s,
    best_overlap_s,
    post_retreat_b_hold_s,
    obs_gap_frames,
    trails_xy,
):
    """Compose crisp 1920x1080 BGR multi-view video frame with overview, 4 FPVs, minimap, and HUD."""
    canvas = np.full((DEMO_H, DEMO_W, 3), (28, 22, 18), np.uint8)
    font = cv2.FONT_HERSHEY_SIMPLEX
    c = task["criteria"]
    phase_key, seg_label, active_ms = trajectory_state_at(elapsed)
    t2d = task["target"]["target_2d_ned_m"]
    t_lbl = task["target"]["label"].upper()

    if "relief_steady_watch_hold" in milestones_reached:
        status_text = f"PASS: ZERO GAP | RETREAT +{geom['retreat_increment_m']:.1f}m | RELIEF HOLD"
        status_color = (153, 211, 52)
    elif phase_key == "overlap":
        status_text = f"2. OVERLAP HANDOVER: {overlap_s:.2f} / {c['min_overlap_hold_s']:.1f}s (BOTH WATCH)"
        status_color = (153, 211, 52)
    elif phase_key == "retreat":
        status_text = f"3. GROUP A RETREAT +{geom['retreat_increment_m']:4.1f}m | B STEADY WATCH"
        status_color = (255, 222, 87)
    elif phase_key == "hold":
        status_text = f"4. RELIEF STEADY WATCH HOLD: {post_retreat_b_hold_s:.2f} / {c['min_final_hold_s']:.1f}s"
        status_color = (153, 211, 52)
    else:
        status_text = seg_label
        status_color = (102, 209, 255)

    cv2.rectangle(canvas, (0, 0), (1920, 44), (42, 32, 26), -1)
    cv2.putText(canvas, f"COFLY-S BENCH  |  L2-2 SHIFT RELIEF ({task['scene_id'].upper()} {t_lbl})",
                (18, 30), font, 0.64, (248, 245, 242), 2, cv2.LINE_AA)
    cv2.putText(canvas, status_text, (1010, 30), font, 0.56, status_color, 2, cv2.LINE_AA)
    cv2.putText(canvas, f"t = {elapsed:05.2f} s", (1755, 30), font, 0.64, (240, 232, 226), 2, cv2.LINE_AA)

    ov = images_bgr["overview"]
    if ov.shape[:2] != (720, 1280):
        ov = cv2.resize(ov, (1280, 720), interpolation=cv2.INTER_AREA)
    canvas[44:764, 0:1280] = ov
    cv2.rectangle(canvas, (14, 56), (620, 88), (28, 22, 18), -1)
    cv2.putText(canvas, f"OVERVIEW  /  {task['map'].upper()} {t_lbl} SHIFT RELIEF (UE 5.7)",
                (24, 79), font, 0.49, (245, 240, 235), 1, cv2.LINE_AA)

    cv2.line(canvas, (1280, 44), (1280, 1080), (72, 58, 48), 2)
    for idx, name in enumerate(NAMES):
        y0 = 44 + idx * 220
        is_a = name in GROUP_A
        accent = DRONE_COLORS_BGR[name]
        if is_a:
            role_txt = "RETREATING" if geom["retreat_increment_m"] > 0.75 and geom["max_speed_a_mps"] > 0.30 else (
                "RETREATED HOLD" if geom["retreat_increment_m"] >= 8.0 else "WATCH HOLD"
            )
            grp_lbl = f"GroupA [OUTGOING] | {role_txt}"
        else:
            role_txt = "ON WATCH" if geom["on_watch_b"] else "APPROACHING"
            grp_lbl = f"GroupB [RELIEF]   | {role_txt}"

        cv2.rectangle(canvas, (1280, y0), (1920, y0 + 22), (42, 32, 26), -1)
        cv2.rectangle(canvas, (1280, y0), (1286, y0 + 22), accent, -1)
        cv2.putText(canvas, f"{name}  |  {grp_lbl}", (1294, y0 + 16), font, 0.43, accent, 1, cv2.LINE_AA)

        fpv = cv2.resize(images_bgr[name], (352, 198), interpolation=cv2.INTER_AREA)
        canvas[y0 + 22:y0 + 220, 1280:1632] = fpv
        cv2.rectangle(canvas, (1632, y0 + 22), (1920, y0 + 220), (35, 27, 22), -1)

        r_tgt = geom["radial_dists_m"][name]
        spd = geom["speeds_mps"][name]
        seen = geom["target_in_frame"][name]
        col_flag = agents[name]["collision"] and (task["site"]["ground_z_ned_m"] - agents[name]["position_world_ned_m"][2]) > c["ground_contact_margin_m"]
        if is_a:
            stat_line = f"DeltaR: {geom['retreat_increment_m']:+5.2f} m"
            err_line = f"SlotErr: {geom['slot_errors_a_m'][name]:4.2f} m"
        else:
            stat_line = f"BandErr: {geom['station_errors_b_m'][name]:4.2f} m"
            err_line = f"Watch: {'STABLE' if geom['on_watch_b'] else 'TRANSIT'}"

        strip = [
            (f"R_tgt: {r_tgt:5.2f} m", (240, 232, 226)),
            (stat_line, accent),
            (err_line, (153, 211, 52) if (is_a and geom["slot_errors_a_m"][name] <= 0.65) or (not is_a and geom["on_watch_b"]) else (102, 209, 255)),
            (f"Spd: {spd:4.2f} m/s", (225, 213, 203)),
            (f"InFrame: {'YES' if seen else 'NO'}", (153, 211, 52) if seen else (113, 113, 248)),
            (f"AirCol: {'YES' if col_flag else '0'}  Yaw:{geom['yaws_deg'][name]:+5.1f}",
             (113, 113, 248) if col_flag else (204, 188, 176)),
        ]
        for r_i, (txt, col) in enumerate(strip):
            cv2.putText(canvas, txt, (1644, y0 + 48 + r_i * 28), font, 0.42, col, 1, cv2.LINE_AA)

    cv2.line(canvas, (0, 764), (1280, 764), (72, 58, 48), 2)
    pill_defs = (
        ("initial_watch_and_staging", "1. INIT WATCH"),
        ("relief_arrived", "2. RELIEF ARRIVED"),
        ("overlap_handover_hold", "3. OVERLAP >=1s"),
        ("outgoing_forward_departure", "4. RADIAL RETREAT"),
        ("relief_steady_watch_hold", "5. RELIEF HOLD"),
    )
    pill_w = 242
    for idx, (key, title) in enumerate(pill_defs):
        px = 16 + idx * (pill_w + 9)
        py = 776
        done = key in milestones_reached
        active = (not done) and (active_ms == key)
        bg = (50, 62, 24) if done else ((24, 48, 58) if active else (42, 32, 26))
        border = (153, 211, 52) if done else ((102, 209, 255) if active else (82, 66, 56))
        cv2.rectangle(canvas, (px, py), (px + pill_w, py + 44), bg, -1)
        cv2.rectangle(canvas, (px, py), (px + pill_w, py + 44), border, 2)
        tag = f"OK {milestones_reached[key]['t_s']:.2f}s" if done else ("ACTIVE" if active else "WAIT")
        cv2.putText(canvas, title, (px + 10, py + 19), font, 0.43, (248, 244, 240), 1, cv2.LINE_AA)
        cv2.putText(canvas, tag, (px + 10, py + 37), font, 0.39, border, 1, cv2.LINE_AA)

    _draw_minimap(canvas, task, agents, trails_xy, 16, 832, 560, 234)

    cv2.rectangle(canvas, (590, 832), (1268, 1066), (42, 32, 26), -1)
    cv2.rectangle(canvas, (590, 832), (1268, 836), (255, 222, 87), -1)
    any_col = any(
        agents[n]["collision"] and (task["site"]["ground_z_ned_m"] - agents[n]["position_world_ned_m"][2]) > c["ground_contact_margin_m"]
        for n in NAMES
    )
    watch_a_lbl = "ON" if geom["on_watch_a"] else "OFF"
    watch_b_lbl = "ON" if geom["on_watch_b"] else "OFF"
    zero_gap_ok = obs_gap_frames == 0
    safe_ok = geom["min_pair_m"] >= c["min_separation_m"] and geom["downwash_violations"] == 0 and not any_col
    info_lines = [
        ("SHIFT RELIEF & SAFETY TELEMETRY (OBSERVED)", (255, 222, 87), 0.49, 2),
        (f"Watch Coverage: GrpA={watch_a_lbl}  GrpB={watch_b_lbl}  |  Gap Frames: {obs_gap_frames}",
         (153, 211, 52) if zero_gap_ok else (113, 113, 248), 0.43, 1),
        (f"Overlap Hold: {max(overlap_s, best_overlap_s):4.2f}s (>=1.0s)  |  GrpB Post-Retreat Hold: {post_retreat_b_hold_s:4.2f}s",
         (153, 211, 52) if max(overlap_s, best_overlap_s) >= 1.0 else (102, 209, 255), 0.43, 1),
        (f"GrpA Retreat: {geom['retreat_increment_m']:+5.2f}m (>=8.0)  |  AxisErr: {geom['cross_track_error_m']:4.2f}m  Slot: {geom['max_slot_error_a_m']:4.2f}m",
         (153, 211, 52) if geom["cross_track_error_m"] <= c["max_cross_track_error_m"] else (113, 113, 248), 0.42, 1),
        (f"Min 3D Sep: {geom['min_pair_m']:4.2f}m (>=2.0)  |  Inter-Grp: {geom['min_inter_group_m']:4.2f}m  |  Col: {'YES' if any_col else '0'}",
         (153, 211, 52) if safe_ok else (113, 113, 248), 0.43, 1),
    ]
    for idx, (text, col, sc, th) in enumerate(info_lines):
        cv2.putText(canvas, text, (604, 868 + idx * 42), font, sc, col, th, cv2.LINE_AA)

    cv2.line(canvas, (1280, 924), (1920, 924), (72, 58, 48), 2)
    cv2.rectangle(canvas, (1294, 936), (1906, 1068), (42, 32, 26), -1)
    cv2.rectangle(canvas, (1294, 936), (1906, 940), (153, 211, 52), -1)
    summary = [
        (f"TASK: {task['task_id']} ({task['level']})  |  {len(milestones_reached)}/{len(MILESTONE_ORDER)} MILESTONES",
         (153, 211, 52), 0.48, 2),
        (f"{task['map']} {task['target']['label']} ({t2d[0]:.1f}, {t2d[1]:.1f})  |  D1,D2 -> D3,D4",
         (225, 213, 203), 0.41, 1),
        (f"10Hz Synchronized  |  Overlap {best_overlap_s:.2f}s  |  Retreat {geom['retreat_increment_m']:+.1f}m",
         status_color, 0.43, 1),
    ]
    for idx, (text, col, sc, th) in enumerate(summary):
        cv2.putText(canvas, text, (1308, 972 + idx * 38), font, sc, col, th, cv2.LINE_AA)
    return canvas
