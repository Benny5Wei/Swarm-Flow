"""Closed-loop controller, behavioral leapfrog planner, and 1920x1080 HUD renderer for CoFly-S L2-12."""
from fractions import Fraction
import math
from pathlib import Path

import av
import cv2
import numpy as np

from evaluator import (
    NAMES,
    frame_metrics,
    wrap,
)

HZ = 10
STEP = 1.0 / HZ
STREAM_W = 1280
STREAM_H = 720
DEMO_W = 1920
DEMO_H = 1080

# Segment schedule (total 33.4 s = 334 frames @ 10 Hz)
T_STAGING_S = 0.50
T_STEP1_TRANSIT_S = 4.50
T_STEP1_HOLD_S = 1.60
T_STEP2_TRANSIT_S = 7.50
T_STEP2_HOLD_S = 1.60
T_STEP3_TRANSIT_S = 7.50
T_STEP3_HOLD_S = 1.60
T_STEP4_TRANSIT_S = 6.00
T_RALLY_HOLD_S = 2.60

SEGMENTS = (
    ("staging", "staging", T_STAGING_S, "0. STAGING AT JUNCTION"),
    ("staging", "step1", T_STEP1_TRANSIT_S, "1. PAIR1 ADVANCE"),
    ("step1", "step1", T_STEP1_HOLD_S, "1. OVERWATCH HOLD"),
    ("step1", "step2", T_STEP2_TRANSIT_S, "2. PAIR2 OVERTAKE #1"),
    ("step2", "step2", T_STEP2_HOLD_S, "2. OVERWATCH HOLD #1"),
    ("step2", "step3", T_STEP3_TRANSIT_S, "3. PAIR1 OVERTAKE #2"),
    ("step3", "step3", T_STEP3_HOLD_S, "3. OVERWATCH HOLD #2"),
    ("step3", "rally", T_STEP4_TRANSIT_S, "4. ABREAST CONVERGE"),
    ("rally", "rally", T_RALLY_HOLD_S, "4. ABREAST HOLD"),
)
TOTAL_MOTION_S = sum(seg[2] for seg in SEGMENTS)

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


def segment_info(t_s, phase_state=None):
    if phase_state is not None:
        t1_end = T_STAGING_S + T_STEP1_TRANSIT_S
        if t_s <= T_STAGING_S:
            return "staging", "staging", 1.0, "0. STAGING AT JUNCTION"
        if t_s <= t1_end:
            return "staging", "step1", _min_jerk((t_s - T_STAGING_S) / T_STEP1_TRANSIT_S), "1. PAIR1 ADVANCE"
        s1_t = phase_state.get("step1_t")
        if s1_t is None or t_s <= s1_t + 0.30:
            return "step1", "step1", 1.0, "1. OVERWATCH HOLD"

        t2_start = s1_t + 0.30
        t2_end = t2_start + T_STEP2_TRANSIT_S
        if t_s <= t2_end:
            return "step1", "step2", _min_jerk((t_s - t2_start) / T_STEP2_TRANSIT_S), "2. PAIR2 OVERTAKE #1"
        s2_t = phase_state.get("step2_t")
        if s2_t is None or t_s <= s2_t + 0.30:
            return "step2", "step2", 1.0, "2. OVERWATCH HOLD #1"

        t3_start = s2_t + 0.30
        t3_end = t3_start + T_STEP3_TRANSIT_S
        if t_s <= t3_end:
            return "step2", "step3", _min_jerk((t_s - t3_start) / T_STEP3_TRANSIT_S), "3. PAIR1 OVERTAKE #2"
        s3_t = phase_state.get("step3_t")
        if s3_t is None or t_s <= s3_t + 0.30:
            return "step3", "step3", 1.0, "3. OVERWATCH HOLD #2"

        t4_start = s3_t + 0.30
        t4_end = t4_start + T_STEP4_TRANSIT_S
        if t_s <= t4_end:
            return "step3", "rally", _min_jerk((t_s - t4_start) / T_STEP4_TRANSIT_S), "4. ABREAST CONVERGE"
        return "rally", "rally", 1.0, "4. ABREAST HOLD"

    elapsed = 0.0
    for src, dst, dur, label in SEGMENTS:
        if t_s <= elapsed + dur:
            u = (t_s - elapsed) / dur if dur > 0 else 1.0
            return src, dst, _min_jerk(u), label
        elapsed += dur
    return "rally", "rally", 1.0, "4. ABREAST HOLD"


def reference_ned(task, name, t_s, phase_state=None):
    src, dst, blend, _ = segment_info(t_s, phase_state)
    ref = task["planner_reference"]
    p0 = np.array(ref[src][name]["world_ned_m"], dtype=float)
    p1 = np.array(ref[dst][name]["world_ned_m"], dtype=float)
    return p0 + blend * (p1 - p0)


def reference_yaw_deg(task, name, t_s, phase_state=None):
    src, dst, blend, _ = segment_info(t_s, phase_state)
    ref = task["planner_reference"]
    y0 = float(ref[src][name]["yaw_deg"])
    y1 = float(ref[dst][name]["yaw_deg"])
    return wrap(y0 + blend * wrap(y1 - y0))


def command_drones(client, task, agents, t_s, phase_state=None):
    import cosysairsim as air

    for name, state in agents.items():
        current = reference_ned(task, name, t_s, phase_state)
        nxt = reference_ned(task, name, t_s + STEP, phase_state)
        feedforward = (nxt - current) / STEP
        error = current - np.array(state["position_world_ned_m"])
        velocity = feedforward + 1.6 * error - 0.45 * (np.array(state["velocity_world_ned_mps"]) - feedforward)
        velocity *= min(1.0, 8.0 / max(1e-6, float(np.linalg.norm(velocity))))
        client.moveByVelocityAsync(
            *map(float, velocity), 0.4,
            drivetrain=air.DrivetrainType.MaxDegreeOfFreedom,
            yaw_mode=air.YawMode(is_rate=False, yaw_or_rate=reference_yaw_deg(task, name, t_s, phase_state)),
            vehicle_name=name,
        )


def _draw_minimap(canvas, task, agents, trails, x0, y0, w, h):
    font = cv2.FONT_HERSHEY_SIMPLEX
    cor = task["corridor"]
    cv2.rectangle(canvas, (x0, y0), (x0 + w, y0 + h), (22, 27, 35), -1)

    def to_px(xm, ym):
        offset = np.array([xm, ym]) - cor["origin_ned_m"][:2]
        distance = np.dot(offset, cor["axis_unit_xy"])
        lateral = np.dot(offset, cor["perp_unit_xy"])
        return int(x0 + 26 + distance * (w - 90) / 58), int(y0 + h / 2 + lateral * h / 20)

    for i, label in (("start_landmark", "START"), ("dest_landmark", "STONE FACADE")):
        px, py = to_px(*task["landmarks"][i]["center_world_ned_m"][:2])
        cv2.line(canvas, (px, y0 + 25), (px, y0 + h - 10), (100, 120, 148), 1)
        cv2.putText(canvas, label, (px - 16, y0 + 16), font, 0.4, (184, 206, 217), 1, cv2.LINE_AA)

    for n in NAMES:
        pts = [to_px(p[0], p[1]) for p in (trails.get(n) or [])[-160:]]
        if len(pts) >= 2:
            cv2.polylines(canvas, [np.array(pts, dtype=np.int32)], False, DRONE_COLORS_BGR[n], 1, cv2.LINE_AA)
        px, py, _ = agents[n]["position_world_ned_m"]
        pt = to_px(px, py)
        col = DRONE_COLORS_BGR[n]
        cv2.circle(canvas, pt, 5, col, -1, cv2.LINE_AA)
        cv2.putText(canvas, n[-1], (pt[0] + 6, pt[1] + 4), font, 0.35, col, 1, cv2.LINE_AA)


def _draw_summary(canvas, task, milestones, status_color):
    cv2.line(canvas, (1280, 940), (1920, 940), (48, 58, 72), 2)
    cv2.rectangle(canvas, (1296, 950), (1904, 1068), (26, 32, 42), -1)
    cv2.rectangle(canvas, (1296, 950), (1904, 954), (52, 211, 153), -1)
    summary = [
        (f"TASK: CoFly-S {task['task_id']}  |  {len(milestones)}/{len(task['milestone_order'])} MILESTONES", (52, 211, 153), 0.49, 2),
        ("Scene: City Sample (UE 5.8.3)  |  Role-Agnostic 2+2", (203, 213, 225), 0.39, 1),
        (f"Corridor: Street Corner -> Stone Facade  |  {HZ}Hz", status_color, 0.40, 1),
    ]
    for idx, (text, col, sc, th) in enumerate(summary):
        cv2.putText(canvas, text, (1310, 982 + idx * 34), cv2.FONT_HERSHEY_SIMPLEX, sc, col, th, cv2.LINE_AA)


def render_demo_frame(
    images_bgr,
    task,
    agents,
    elapsed_s,
    milestones,
    *,
    fm=None,
    step1_hold_s=0.0,
    swap1_hold_s=0.0,
    swap2_hold_s=0.0,
    rally_hold_s=0.0,
    role_swaps=0,
    trails=None,
    phase_state=None,
):
    """Compose crisp 1920x1080 BGR composite frame: overview + 4 FPVs + behavioral HUD."""
    if fm is None:
        fm = frame_metrics(task, agents)
    trails = trails or {}

    canvas = np.full((DEMO_H, DEMO_W, 3), [18, 22, 28], np.uint8)
    font = cv2.FONT_HERSHEY_SIMPLEX
    _, _, _, seg_label = segment_info(elapsed_s, phase_state)

    if "destination_abreast_rally_hold" in milestones:
        status_text = f"ALL MILESTONES PASSED  |  ABREAST HOLD {rally_hold_s:.2f}s"
        status_color = (52, 211, 153)
    elif "swap2_lead_changed" in milestones:
        status_text = f"4. ABREAST RENDEZVOUS  ({rally_hold_s:.2f}s)"
        status_color = (87, 222, 255)
    elif "swap1_lead_changed" in milestones:
        status_text = f"3. LEAD SWAP #2  ({swap2_hold_s:.2f}s)"
        status_color = (255, 209, 102)
    elif "step1_overwatch_established" in milestones:
        status_text = f"2. LEAD SWAP #1  ({swap1_hold_s:.2f}s)"
        status_color = (255, 209, 102)
    else:
        status_text = f"{seg_label}  ({step1_hold_s:.2f}s)" if step1_hold_s > 0 else seg_label
        status_color = (255, 209, 102)

    # Top header bar
    cv2.rectangle(canvas, (0, 0), (1920, 44), (26, 32, 42), -1)
    cv2.putText(canvas, "COFLY-S BENCH  |  L2-12 LEAPFROG ADVANCE: CITY SAMPLE - STONE FACADE",
                (20, 30), font, 0.62, (242, 245, 248), 2, cv2.LINE_AA)
    cv2.putText(canvas, status_text, (1080, 30), font, 0.54, status_color, 2, cv2.LINE_AA)
    cv2.putText(canvas, f"t = {elapsed_s:05.2f} s", (1745, 30), font, 0.64, (226, 232, 240), 2, cv2.LINE_AA)

    # Main overview panel
    ov = images_bgr["overview"]
    if ov.shape[:2] != (720, 1280):
        ov = cv2.resize(ov, (1280, 720), interpolation=cv2.INTER_AREA)
    canvas[44:764, 0:1280] = ov
    cv2.rectangle(canvas, (14, 56), (660, 88), (18, 22, 28), -1)
    cv2.putText(canvas, "OVERVIEW  /  CITY SAMPLE - STONE FACADE",
                (24, 78), font, 0.46, (235, 240, 245), 1, cv2.LINE_AA)

    # Right column: 4 FPV rows
    cv2.line(canvas, (1280, 44), (1280, 1080), (48, 58, 72), 2)
    drone_rows = (
        ("Drone1", "Left Lane", 44, DRONE_COLORS_BGR["Drone1"]),
        ("Drone2", "Left Lane", 268, DRONE_COLORS_BGR["Drone2"]),
        ("Drone3", "Right Lane", 492, DRONE_COLORS_BGR["Drone3"]),
        ("Drone4", "Right Lane", 716, DRONE_COLORS_BGR["Drone4"]),
    )
    leader = fm["leader"]
    for name, role, y0, accent in drone_rows:
        cv2.rectangle(canvas, (1280, y0), (1920, y0 + 24), (26, 32, 42), -1)
        cv2.rectangle(canvas, (1280, y0), (1286, y0 + 24), accent, -1)
        cv2.putText(canvas, f"{name}  /  {role}", (1296, y0 + 18),
                    font, 0.46, accent, 1, cv2.LINE_AA)
        fpv = cv2.resize(images_bgr[name], (352, 198), interpolation=cv2.INTER_AREA)
        canvas[y0 + 24:y0 + 222, 1280:1632] = fpv
        cv2.rectangle(canvas, (1632, y0 + 24), (1920, y0 + 222), (22, 27, 35), -1)
        px, py, _ = agents[name]["position_world_ned_m"]
        am = fm["agents"][name]
        pair_tag = "Pair1" if name in fm["pair_a"] else "Pair2"
        if fm["rally_ok"]:
            role_lbl = "RALLY"
            role_col = (52, 211, 153)
        elif leader == pair_tag:
            role_lbl = "LEAD"
            role_col = (52, 211, 153)
        elif leader is not None:
            role_lbl = "REAR"
            role_col = (255, 209, 102)
        else:
            role_lbl = "SYNC"
            role_col = (87, 222, 255)
        col_flag = agents[name]["collision"]
        strip = [
            (f"X:{px:6.2f}m Y:{py:+6.2f}m", (226, 232, 240)),
            (f"AGL:{am['agl_m']:4.1f}m  Spd:{am['speed_mps']:4.2f}m/s", accent),
            (f"Yaw:{am['yaw_deg']:+6.1f}d  Role:{role_lbl}", role_col),
            (f"Facade:{am['destination_dist_xy_m']:4.1f}m  Vis:{am['destination_visible_anchors']}/3", (203, 213, 225)),
            (f"Col: {'YES' if col_flag else '0'}", (248, 113, 113) if col_flag else (176, 188, 204)),
        ]
        for idx, (txt, col) in enumerate(strip):
            cv2.putText(canvas, txt, (1642, y0 + 52 + idx * 34), font, 0.41, col, 1, cv2.LINE_AA)

    # Bottom-left milestone pills
    cv2.line(canvas, (0, 764), (1280, 764), (48, 58, 72), 2)
    pills = (
        ("initial_staging", "0. START STAGING"),
        ("step1_overwatch_established", "1. OVERWATCH"),
        ("swap1_lead_changed", "2. LEAD SWAP #1"),
        ("swap2_lead_changed", "3. LEAD SWAP #2"),
        ("destination_abreast_rally_hold", "4. ABREAST"),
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
        cv2.putText(canvas, title, (px + 10, py + 21), font, 0.43, (240, 244, 248), 1, cv2.LINE_AA)
        cv2.putText(canvas, tag, (px + 10, py + 40), font, 0.40, border, 1, cv2.LINE_AA)

    _draw_minimap(canvas, task, agents, trails, 16, 834, 544, 232)

    # Bottom-middle metrics card
    cv2.rectangle(canvas, (574, 834), (1264, 1066), (26, 32, 42), -1)
    cv2.rectangle(canvas, (574, 834), (1264, 838), (87, 222, 255), -1)
    any_col = any(agents[n]["collision"] for n in NAMES)
    safe_ok = fm["min_pair_m"] >= 2.0 and fm["downwash_violations"] == 0 and fm["min_agl_m"] >= 6.0 and not any_col
    s1 = fm["pair_mean_s_m"]["Pair1"]
    s2 = fm["pair_mean_s_m"]["Pair2"]
    lines = [
        ("LEAPFROG ADVANCE & RENDEZVOUS", (87, 222, 255), 0.48, 2),
        (f"Lead: {leader or 'EVEN'}   Swaps: {role_swaps}/2   s_P1:{s1:+5.1f}m  s_P2:{s2:+5.1f}m",
         (52, 211, 153) if role_swaps >= 2 else (226, 232, 240), 0.42, 1),
        (f"Holds: S1={step1_hold_s:.2f}s  Sw1={swap1_hold_s:.2f}s  Sw2={swap2_hold_s:.2f}s  Rally={rally_hold_s:.2f}s",
         (226, 232, 240), 0.40, 1),
        (f"LaneGap: {fm['lane_gap_m']:.2f}m   AbreastErr: {fm['abreast']['max_collinearity_error_m']:4.2f}m   MinAGL: {fm['min_agl_m']:4.1f}m",
         (203, 213, 225), 0.41, 1),
        (f"Min3D: {fm['min_pair_m']:.2f}m (>=2.0)  DWClr: {fm['min_downwash_clearance_m']:+.2f}m  Col: {'YES' if any_col else '0'}",
         (52, 211, 153) if safe_ok else (248, 113, 113), 0.41, 1),
    ]
    for idx, (text, col, sc, th) in enumerate(lines):
        cv2.putText(canvas, text, (590, 870 + idx * 42), font, sc, col, th, cv2.LINE_AA)

    _draw_summary(canvas, task, milestones, status_color)
    return canvas
