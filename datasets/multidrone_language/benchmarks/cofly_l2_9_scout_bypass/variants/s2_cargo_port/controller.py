"""UnrealZoo controller, causal scout-report coordinator, and HUD for L2-9 S2."""
from __future__ import annotations

from fractions import Fraction
import math
from pathlib import Path
import time

import av
import cv2
import numpy as np

from evaluator import (
    FOLLOWERS,
    NAMES,
    SCOUT,
    body_slot_to_ned,
    euler_zyx_to_quat,
    frame_geometry,
    ned_m_to_ue_cm,
    rotate_yard_yaw,
    wrap,
)

HZ = 10
STEP = 1.0 / HZ
STEP_TICKS = 6
STREAM_W = 1280
STREAM_H = 720
DEMO_W = 1920
DEMO_H = 1080

T_INIT_HOLD = 0.60
T_PEEK_1_ARRIVE = 4.20
T_PEEK_1_HOLD_END = 5.40
T_PEEK_2_ARRIVE = 10.60
T_SCOUT_REPORT_NOMINAL = 11.00
T_SCOUT_DEPART_VANTAGE = 11.40
T_FOLLOWER_DEPART = 11.70
T_SCOUT_BYPASS_END = 20.60
T_FOLLOWER_BYPASS_END = 30.80
T_FINAL_HOLD = 3.80
TOTAL_MOTION_S = T_FOLLOWER_BYPASS_END + T_FINAL_HOLD  # 34.60 s
NATIVE_REJOIN_DELAY_S = 5.4
NATIVE_REJOIN_HOLD_START_S = 42.70 + NATIVE_REJOIN_DELAY_S
NATIVE_SCOUT_CROSS_EXTRA_S = 2.7
NATIVE_MOTION_TIME_SCALE = 1.3
NATIVE_QUEUE_SPACING_M = 4.5
LANE_ENTRY_LATERAL_MARGIN_M = 0.30
LANE_ENTRY_LATERAL_SPEED_MPS = 0.45
LANE_ENTRY_TRACKING_LENGTH_M = 3.5

DRONE_COLORS_BGR = {
    "Drone1": (255, 222, 87),   # Scout
    "Drone2": (153, 211, 52),   # Follower Lead
    "Drone3": (102, 209, 255),  # Follower Left
    "Drone4": (244, 114, 182),  # Follower Right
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
        self.stream.options = {"crf": "23", "preset": "medium", "threads": "2", "bf": "0"}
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


def _polyline_at(waypoints, t):
    if t <= waypoints[0][0]:
        return np.array(waypoints[0][1], dtype=float), float(waypoints[0][2])
    for (t0, p0, y0), (t1, p1, y1) in zip(waypoints[:-1], waypoints[1:]):
        if t <= t1:
            u = _min_jerk((t - t0) / max(1e-6, t1 - t0))
            p = np.array(p0, dtype=float) + u * (np.array(p1, dtype=float) - np.array(p0, dtype=float))
            dy = wrap(y1 - y0)
            return p, wrap(y0 + u * dy)
    return np.array(waypoints[-1][1], dtype=float), float(waypoints[-1][2])


def _smooth_path_eval(waypoints, s_norm):
    """Evaluate a piecewise-linear path smoothly by arc length without mid-route dead-stops."""
    cum = [0.0]
    for a, b in zip(waypoints[:-1], waypoints[1:]):
        cum.append(cum[-1] + math.dist(a, b))
    total = cum[-1]
    if total < 1e-9:
        return list(waypoints[-1])
    target = min(total, max(0.0, float(s_norm) * total))
    for i in range(len(cum) - 1):
        if cum[i + 1] >= target or i == len(cum) - 2:
            seg = cum[i + 1] - cum[i]
            u = (target - cum[i]) / seg if seg > 1e-9 else 0.0
            return [waypoints[i][k] + u * (waypoints[i + 1][k] - waypoints[i][k]) for k in range(3)]
    return list(waypoints[-1])


def _yaw_toward_xy(from_xy, to_xy):
    return math.degrees(math.atan2(to_xy[1] - from_xy[1], to_xy[0] - from_xy[0]))


def overview_camera_spec(task):
    ov = task["overview_camera"]
    p, y, r = ov["rotation_pyr_deg"]
    return {
        "position_world_ned_m": list(ov["eye_ned_m"]),
        "quaternion_xyzw": euler_zyx_to_quat(r, p, y),
        "hfov_deg": float(ov["hfov_deg"]),
        "size_px": list(ov["size_px"]),
    }


def post_recon_time_s(task, nominal_s):
    site = task["site"]
    scheduled = nominal_s + site.get("reconnaissance_extra_s", 0.0)
    if "native_rejoin_turn_y_ned_m" not in site:
        return scheduled
    return (scheduled + NATIVE_SCOUT_CROSS_EXTRA_S) * NATIVE_MOTION_TIME_SCALE


def motion_duration_s(task):
    duration = NATIVE_REJOIN_HOLD_START_S + T_FINAL_HOLD if "native_rejoin_turn_y_ned_m" in task["site"] else TOTAL_MOTION_S
    return post_recon_time_s(task, duration)


def native_lane_entry(task):
    site = task["site"]
    side = task["parameters"]["open_side"]
    entry_y = min(site["pier"]["center_ned_m"][1] + 7.0, site["pier"]["bounds_y_ned_m"][1] + 2.0)
    return [site[f"{side}_channel_x_ned_m"], entry_y, task["parameters"]["flight_z_ned_m"]]


def _reference_time(task, t):
    site = task["site"]
    native_route = "native_rejoin_turn_y_ned_m" in site
    if native_route:
        t /= NATIVE_MOTION_TIME_SCALE
    extra = site.get("reconnaissance_extra_s", 0.0)
    if t > T_INIT_HOLD and extra:
        approach = T_PEEK_1_ARRIVE - T_INIT_HOLD
        t = T_INIT_HOLD + (t - T_INIT_HOLD) * approach / (approach + extra) if t < T_PEEK_1_ARRIVE + extra else t - extra
    if native_route and t > T_PEEK_1_HOLD_END:
        cross = T_PEEK_2_ARRIVE - T_PEEK_1_HOLD_END
        if t < T_PEEK_2_ARRIVE + NATIVE_SCOUT_CROSS_EXTRA_S:
            t = T_PEEK_1_HOLD_END + (t - T_PEEK_1_HOLD_END) * cross / (cross + NATIVE_SCOUT_CROSS_EXTRA_S)
        else:
            t -= NATIVE_SCOUT_CROSS_EXTRA_S
    return t


def reference_pose(task, name, t):
    t = _reference_time(task, t)
    site = task["site"]
    native_turn_y = site.get("native_rejoin_turn_y_ned_m")
    heading = float(site["heading_deg"])
    open_side = task["parameters"]["open_side"]
    fz = float(task["parameters"]["flight_z_ned_m"])
    y_offset = site["pier"]["center_ned_m"][1] + 0.5
    initial_yaw = site.get("start_yaws_deg", {}).get(name, heading)

    left_x = float(site["left_channel_x_ned_m"])
    right_x = float(site["right_channel_x_ned_m"])
    open_x = left_x if open_side == "left" else right_x
    native_staging = site.get("follower_starts_ned_m")
    entry_y = native_lane_entry(task)[1] if native_staging else y_offset + 6.5

    if name == SCOUT:
        p_start = list(site["scout_start_ned_m"])
        p_left = list(site["scout_left_peek_ned_m"])
        p_right = list(site["scout_right_peek_ned_m"])
        # Inspect blocked side first, then swing across upstream to open-side vantage
        p1, p2 = (p_right, p_left) if open_side == "left" else (p_left, p_right)
        b = site["barrier"]
        y_tgt_1 = _yaw_toward_xy(p1[:2], [b["inspection_target_ned_m"][0], b["inspection_target_ned_m"][1]])
        open_tgt_x = left_x if open_side == "left" else right_x
        y_tgt_2 = _yaw_toward_xy(p2[:2], [open_tgt_x, b["inspection_target_ned_m"][1]])

        p_bypass_entry = [open_x, min(entry_y, p2[1]), fz]
        turn_offset = site.get("scout_exit_turn_lateral_m", 2.6)
        p_bypass_exit = [open_x + (turn_offset if open_side == "left" else -turn_offset), y_offset - 16.5, fz]
        if native_turn_y is not None:
            p_bypass_exit = [open_x, native_turn_y, fz]
        p_goal = list(site["scout_goal_ned_m"])
        p_goal_pre = [p_goal[0], y_offset - 16.5, fz]
        if t <= T_SCOUT_DEPART_VANTAGE:
            wps = [(0.0, p_start, initial_yaw), (T_INIT_HOLD, p_start, initial_yaw)]
            if native_turn_y is not None:
                # Cross in the surveyed apron, with separate straight approaches to the two peek points.
                cross_y = site["pier"]["bounds_y_ned_m"][1] + task["criteria"]["pier_zone_pad_m"] + 1.2
                cross_z = min(p1[2], fz - 2.15)
                cross_blocked = [p1[0], cross_y, cross_z]
                wps.extend([
                    (T_INIT_HOLD + 0.75, [p_start[0], cross_y, cross_z], heading),
                    (T_PEEK_1_ARRIVE - 0.55, cross_blocked, heading),
                ])
            elif native_staging:
                wps.append((T_INIT_HOLD + 1.0, [p_start[0], p_start[1] - 2.1, fz], heading))
            wps.extend([(T_PEEK_1_ARRIVE, p1, y_tgt_1), (T_PEEK_1_HOLD_END, p1, y_tgt_1)])
            if native_turn_y is not None:
                wps.extend([
                    (T_PEEK_1_HOLD_END + 0.7, cross_blocked, heading),
                    (T_PEEK_2_ARRIVE - 0.7, [p2[0], cross_y, cross_z], heading),
                ])
            wps.extend([(T_PEEK_2_ARRIVE, p2, y_tgt_2), (T_SCOUT_DEPART_VANTAGE, p2, y_tgt_2)])
            return _polyline_at(wps, t)
        t_exit = 19.2
        if t <= t_exit:
            s_norm = _min_jerk((t - T_SCOUT_DEPART_VANTAGE) / (t_exit - T_SCOUT_DEPART_VANTAGE))
            pos = _smooth_path_eval([p2, p_bypass_entry, p_bypass_exit], s_norm)
            return np.array(pos, dtype=float), heading
        if native_turn_y is not None:
            return _polyline_at([
                (t_exit, p_bypass_exit, heading),
                (26.2 + NATIVE_REJOIN_DELAY_S, p_bypass_exit, heading),
                (32.8 + NATIVE_REJOIN_DELAY_S, p_goal, heading),
            ], t)
        wps = [
            (19.2, p_bypass_exit, heading),
            (24.2, p_bypass_exit, heading),
            (29.0, p_goal_pre, heading),
            (30.8, p_goal, heading),
            (TOTAL_MOTION_S + 2.0, p_goal, heading),
        ]
        return _polyline_at(wps, t)

    slots = task["formation"]["follower_slots_body_m"]
    p_stg = body_slot_to_ned(site["follower_staging_center_ned_m"], heading, slots[name])
    p_stg = native_staging[name] if native_staging else p_stg
    p_goal = body_slot_to_ned(site["follower_goal_center_ned_m"], heading, slots[name])
    # Single-file column down open_x center (5.4m clearance): lead drone goes furthest (-13.9), mid (-11.2), tail (-8.5) -> zero passing!
    ch_x = open_x
    ch_z = fz
    seq_in = ("Drone3", "Drone2", "Drone4") if open_side == "left" else ("Drone4", "Drone2", "Drone3")
    headway = 1.4
    if native_staging:
        seq_in = sorted(FOLLOWERS, key=lambda follower: abs(native_staging[follower][0] - open_x))
        headway = site.get("follower_headway_s", 2.4)
    if native_turn_y is not None:
        headway = 4.8
    idx_in = seq_in.index(name)
    dt_in = headway * idx_in
    exit_y = y_offset + (-13.8, -10.8, -7.8)[idx_in]
    if native_turn_y is not None:
        exit_y = native_turn_y + (idx_in + 1) * NATIVE_QUEUE_SPACING_M
    p_entry = [ch_x, entry_y, ch_z]
    p_mid = [ch_x, y_offset - 1.0, ch_z]
    p_exit = [ch_x, exit_y, ch_z]

    t_dep_f = T_FOLLOWER_DEPART + dt_in
    t_ext_f = 21.2 + (headway if native_staging else 1.2) * idx_in

    if t <= t_dep_f:
        return np.array(p_stg, dtype=float), initial_yaw
    if t <= t_ext_f:
        if native_turn_y is not None:
            return _polyline_at([
                (t_dep_f, p_stg, initial_yaw),
                (t_dep_f + 3.8, p_entry, heading),
                (t_dep_f + 4.8, p_entry, heading),
                (t_ext_f, p_exit, heading),
            ], t)
        s_norm = _min_jerk((t - t_dep_f) / (t_ext_f - t_dep_f))
        pos = _smooth_path_eval([p_stg, p_entry, p_mid, p_exit], s_norm)
        return np.array(pos, dtype=float), heading

    if native_turn_y is not None:
        release = (27.0, 30.0, 33.0)[idx_in] + NATIVE_REJOIN_DELAY_S
        turn_start = (29.8, 33.6, 37.4)[idx_in] + NATIVE_REJOIN_DELAY_S
        goal_arrival = (35.8, 39.3, 42.7)[idx_in] + NATIVE_REJOIN_DELAY_S
        return _polyline_at([
            (t_ext_f, p_exit, heading),
            (release, p_exit, heading),
            (turn_start, [ch_x, native_turn_y, ch_z], heading),
            (goal_arrival, p_goal, heading),
        ], t)
    if idx_in == 0:
        p_pre_goal = [p_goal[0], y_offset - 13.8, ch_z]
        wps = [
            (t_ext_f, p_exit, heading),
            (24.2, p_exit, heading),
            (28.8, p_pre_goal, heading),
            (T_FOLLOWER_BYPASS_END, p_goal, heading),
            (TOTAL_MOTION_S + 2.0, p_goal, heading),
        ]
    else:
        t_leave = max(t_ext_f + 0.2, 24.0 + 0.4 * (2 - idx_in))
        wps = [
            (t_ext_f, p_exit, heading),
            (t_leave, p_exit, heading),
            (t_leave + 5.2, p_goal, heading),
            (TOTAL_MOTION_S + 2.0, p_goal, heading),
        ]
    return _polyline_at(wps, t)


def segment_info(t, open_side="left"):
    if t < T_INIT_HOLD:
        return "0. OCCLUDED STAGING"
    if t < T_SCOUT_DEPART_VANTAGE:
        return "1. SCOUT LOS PEEK"
    if t < T_FOLLOWER_BYPASS_END:
        return f"2. CAUSAL BYPASS ({open_side.upper()})"
    return "3. DOWNSTREAM REJOIN HOLD"


def _draw_minimap(canvas, task, agents, trails, x0, y0, w, h):
    cv2.rectangle(canvas, (x0, y0), (x0 + w, y0 + h), (22, 27, 35), -1)
    cv2.rectangle(canvas, (x0, y0), (x0 + w, y0 + h), (52, 62, 78), 1)
    font = cv2.FONT_HERSHEY_SIMPLEX
    cv2.putText(canvas, "CARGO PORT XY MINI-MAP (+Y NORTH UP, +X EAST RIGHT)",
                (x0 + 10, y0 + 19), font, 0.36, (176, 188, 204), 1, cv2.LINE_AA)

    pad_l, pad_r, pad_t, pad_b = 18, 18, 28, 12
    scale = min((w - pad_l - pad_r) / 42.0, (h - pad_t - pad_b) / 36.0)
    cx = x0 + pad_l + 0.5 * (w - pad_l - pad_r)
    cy = y0 + pad_t + 0.5 * (h - pad_t - pad_b)

    rx, ry = task["site"]["pier"]["center_ned_m"]

    def to_px(wx, wy):
        return int(round(cx + (wx - rx) * scale)), int(round(cy - (wy - ry) * scale))

    # Bay-2 container stack
    bx0, bx1 = task["site"]["pier"]["bounds_x_ned_m"]
    by0, by1 = task["site"]["pier"]["bounds_y_ned_m"]
    cv2.rectangle(canvas, to_px(bx0, by1), to_px(bx1, by0), (70, 90, 118), -1)
    cv2.rectangle(canvas, to_px(bx0, by1), to_px(bx1, by0), (140, 165, 195), 1)
    cv2.putText(canvas, "BAY-2", to_px(3.5, -1.0), font, 0.32, (226, 232, 240), 1, cv2.LINE_AA)

    # 3D Barricade wall
    bar = task["site"]["barrier"]
    rx0, rx1 = bar["bounds_x_ned_m"]
    ry0, ry1 = bar["bounds_y_ned_m"]
    cv2.rectangle(canvas, to_px(rx0, ry1), to_px(rx1, ry0), (45, 55, 220), -1)
    cv2.putText(canvas, "WALL", to_px(rx0 + 0.6, ry0 + 0.8), font, 0.28, (250, 220, 60), 1, cv2.LINE_AA)

    for n in NAMES:
        pts = [to_px(p[0], p[1]) for p in (trails.get(n) or [])[-140:]]
        if len(pts) >= 2:
            cv2.polylines(canvas, [np.array(pts, dtype=np.int32)], False, DRONE_COLORS_BGR[n], 1, cv2.LINE_AA)
        px, py, _ = agents[n]["position_world_ned_m"]
        pt = to_px(px, py)
        col = DRONE_COLORS_BGR[n]
        cv2.circle(canvas, pt, 5, col, -1, cv2.LINE_AA)
        cv2.putText(canvas, n[-1], (pt[0] + 6, pt[1] + 4), font, 0.34, col, 1, cv2.LINE_AA)


def render_demo_frame(
    images_bgr,
    task,
    agents,
    elapsed_s,
    milestones,
    *,
    fm=None,
    report_emitted=False,
    hold_s=0.0,
    trails=None,
):
    if fm is None:
        fm = frame_geometry(task, agents)
    trails = trails or {}
    canvas = np.full((DEMO_H, DEMO_W, 3), [18, 22, 28], np.uint8)
    font = cv2.FONT_HERSHEY_SIMPLEX
    open_side = task["parameters"]["open_side"]

    if "downstream_rejoin_hold" in milestones:
        status_text = f"ALL MILESTONES PASSED  |  REJOIN HOLD {hold_s:.2f}s"
        status_col = (52, 211, 153)
    else:
        status_text = segment_info(elapsed_s, open_side)
        status_col = (87, 222, 255) if report_emitted else (255, 209, 102)

    cv2.rectangle(canvas, (0, 0), (1920, 44), (26, 32, 42), -1)
    cv2.putText(canvas, "COFLY-S L2-9 (S2)  |  CARGO PORT SCOUT & NATIVE STACK BYPASS",
                (18, 30), font, 0.56, (242, 245, 248), 2, cv2.LINE_AA)
    cv2.putText(canvas, status_text, (1085, 30), font, 0.52, status_col, 2, cv2.LINE_AA)
    cv2.putText(canvas, f"t = {elapsed_s:05.2f} s", (1750, 30), font, 0.62, (226, 232, 240), 2, cv2.LINE_AA)

    ov = images_bgr["overview"]
    if ov.shape[:2] != (720, 1280):
        ov = cv2.resize(ov, (1280, 720), interpolation=cv2.INTER_AREA)
    canvas[44:764, 0:1280] = ov
    cv2.rectangle(canvas, (14, 56), (620, 88), (18, 22, 28), -1)
    cv2.putText(canvas, "OVERVIEW  /  CARGO PORT NIGHT (UE 5.7)  |  BAY-2 & 3D BARRICADE",
                (24, 78), font, 0.44, (235, 240, 245), 1, cv2.LINE_AA)

    cv2.line(canvas, (1280, 44), (1280, 1080), (48, 58, 72), 2)
    rows = (
        ("Drone1", "Scout", 44),
        ("Drone2", "Squad Lead", 268),
        ("Drone3", "Left Wing", 492),
        ("Drone4", "Right Wing", 716),
    )
    for name, role, y0 in rows:
        accent = DRONE_COLORS_BGR[name]
        cv2.rectangle(canvas, (1280, y0), (1920, y0 + 24), (26, 32, 42), -1)
        cv2.rectangle(canvas, (1280, y0), (1286, y0 + 24), accent, -1)
        cv2.putText(canvas, f"{name}  /  {role}  (-14d)", (1296, y0 + 18), font, 0.44, accent, 1, cv2.LINE_AA)
        fpv = cv2.resize(images_bgr[name], (352, 198), interpolation=cv2.INTER_AREA)
        canvas[y0 + 24:y0 + 222, 1280:1632] = fpv
        cv2.rectangle(canvas, (1632, y0 + 24), (1920, y0 + 222), (22, 27, 35), -1)
        px, py, pz = agents[name]["position_world_ned_m"]
        agl = -pz
        spd = fm["speeds_mps"][name]
        col_flag = agents[name]["collision"]
        strip = [
            (f"X:{px:6.2f}m Y:{py:+6.2f}m", (226, 232, 240)),
            (f"AGL:{agl:4.1f}m Spd:{spd:4.2f}m/s", accent),
            (f"LOS L/R: {int(fm['scout_los']['left'])}/{int(fm['scout_los']['right'])}" if name == SCOUT else f"Confirmed: {report_emitted}",
             (52, 211, 153) if (report_emitted or name == SCOUT) else (203, 213, 225)),
            (f"Col: {'YES' if col_flag else '0'}", (248, 113, 113) if col_flag else (176, 188, 204)),
        ]
        for idx, (txt, col) in enumerate(strip):
            cv2.putText(canvas, txt, (1642, y0 + 54 + idx * 42), font, 0.40, col, 1, cv2.LINE_AA)

    cv2.line(canvas, (0, 764), (1280, 764), (48, 58, 72), 2)
    pills = (
        ("initial_staging", "1. STAGING"),
        ("scout_los_vantage", "2. SCOUT LOS"),
        ("causal_departure", "3. CAUSAL DEP"),
        ("open_side_bypass", "4. BYPASS"),
        ("downstream_rejoin_hold", "5. REJOIN HOLD"),
    )
    pill_w = 244
    for idx, (key, title) in enumerate(pills):
        px = 14 + idx * (pill_w + 8)
        py = 774
        done = key in milestones
        active = (not done) and (idx == len(milestones))
        bg = (24, 62, 50) if done else ((58, 48, 24) if active else (26, 32, 42))
        border = (52, 211, 153) if done else ((255, 209, 102) if active else (56, 66, 82))
        cv2.rectangle(canvas, (px, py), (px + pill_w, py + 48), bg, -1)
        cv2.rectangle(canvas, (px, py), (px + pill_w, py + 48), border, 2)
        tag = f"OK {milestones[key]['t_s']:.2f}s" if done else ("ACTIVE" if active else "WAIT")
        cv2.putText(canvas, title, (px + 8, py + 21), font, 0.40, (240, 244, 248), 1, cv2.LINE_AA)
        cv2.putText(canvas, tag, (px + 8, py + 40), font, 0.38, border, 1, cv2.LINE_AA)

    _draw_minimap(canvas, task, agents, trails, 14, 834, 550, 232)

    cv2.rectangle(canvas, (578, 834), (1266, 1066), (26, 32, 42), -1)
    cv2.rectangle(canvas, (578, 834), (1266, 838), (87, 222, 255), -1)
    any_col = any(agents[n]["collision"] for n in NAMES)
    safe_ok = fm["min_pair_m"] >= 2.0 and not any_col
    lines = [
        ("SCOUT LOS & CAUSAL BYPASS HUD", (87, 222, 255), 0.48, 2),
        (f"OpenSide: {open_side.upper()}   ReportEmitted: {report_emitted}   FollowerDrift: {fm['max_follower_staging_drift_m']:.2f}m",
         (226, 232, 240), 0.40, 1),
        (f"PastBay2: {fm['past_pier_count']}/4   RejoinR: {fm['rejoin_radius_m']:.2f}m   Hold: {hold_s:.2f}s",
         (226, 232, 240), 0.41, 1),
        (f"Min3D: {fm['min_pair_m']:.2f}m (>=2.0)   MinAGL: {fm['min_agl_m']:.2f}m   Col: {'YES' if any_col else '0'}",
         (52, 211, 153) if safe_ok else (248, 113, 113), 0.42, 1),
    ]
    for idx, (txt, col, sc, th) in enumerate(lines):
        cv2.putText(canvas, txt, (596, 878 + idx * 46), font, sc, col, th, cv2.LINE_AA)
    return canvas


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


def command_drones(client, task, agents, t_s, report_time):
    site = task["site"]
    departure = post_recon_time_s(task, T_FOLLOWER_DEPART)
    delay = max(0.0, report_time + STEP - departure) if report_time is not None else None
    lane_entry = native_lane_entry(task) if "native_rejoin_turn_y_ned_m" in site else None
    for name in NAMES:
        pos_ue = np.array(agents[name]["position_ue_cm"], dtype=float)
        vel_ned = agents[name]["velocity_world_ned_mps"]
        vel_ue = np.array([vel_ned[0] * 100.0, vel_ned[1] * 100.0, -vel_ned[2] * 100.0], dtype=float)

        phase_time = t_s if name == SCOUT else (0.0 if delay is None else max(0.0, t_s - delay))
        tgt_now_ned, tgt_yaw_now = reference_pose(task, name, phase_time)
        tgt_next_ned, _ = reference_pose(task, name, phase_time + STEP)
        if (lane_entry is not None and name != SCOUT and tgt_next_ned[1] < lane_entry[1]
                and pos_ue[1] / 100.0 > lane_entry[1] - LANE_ENTRY_TRACKING_LENGTH_M
                and (abs(pos_ue[0] / 100.0 - lane_entry[0]) > LANE_ENTRY_LATERAL_MARGIN_M
                     or abs(vel_ned[0]) > LANE_ENTRY_LATERAL_SPEED_MPS)):
            tgt_now_ned = tgt_next_ned = [lane_entry[0], min(lane_entry[1], pos_ue[1] / 100.0), lane_entry[2]]
        tgt_now_ue = np.array(ned_m_to_ue_cm(tgt_now_ned), dtype=float)
        tgt_next_ue = np.array(ned_m_to_ue_cm(tgt_next_ned), dtype=float)
        ff_ue = (tgt_next_ue - tgt_now_ue) / STEP
        err_ue = tgt_now_ue - pos_ue
        v_cmd_ue = ff_ue + 2.2 * err_ue - 0.16 * vel_ue
        if lane_entry is not None:
            v_cmd_ue = ff_ue + 1.8 * err_ue + 0.55 * (ff_ue - vel_ue)

        yaw_rad = math.radians(float(agents[name]["yaw_deg"]))
        fx, fy = math.cos(yaw_rad), math.sin(yaw_rad)
        rx, ry = -math.sin(yaw_rad), math.cos(yaw_rad)
        v_fwd = v_cmd_ue[0] * fx + v_cmd_ue[1] * fy
        v_lat = v_cmd_ue[0] * rx + v_cmd_ue[1] * ry
        v_z = v_cmd_ue[2]

        norm_fwd = float(np.clip(v_fwd / 850.0, -1.0, 1.0))
        norm_lat = float(np.clip(v_lat / 850.0, -1.0, 1.0))
        norm_z = float(np.clip(v_z / 300.0, -1.0, 1.0))
        yaw_err = wrap(tgt_yaw_now - float(agents[name]["yaw_deg"]))
        if abs(yaw_err) > 0.4:
            world_yaw = rotate_yard_yaw(task, tgt_yaw_now)
            client.request(f"vbp {name} set_rotation {world_yaw - 180.0:.2f}")
        client.request(f"vbp {name} set_move {norm_fwd:.4f} {norm_lat:.4f} {norm_z:.4f} 0.0000")
