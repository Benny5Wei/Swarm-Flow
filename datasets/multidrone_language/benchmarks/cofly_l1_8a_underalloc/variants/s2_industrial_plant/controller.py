"""Batch-scheduled planner, UnrealZoo velocity tracker, and 1920x1080 2-drone HUD renderer for CoFly-S L1-8a S2 (Map_ChemicalPlant_1)."""
from fractions import Fraction
import json
import math
from pathlib import Path
import time

import av
import cv2
import numpy as np

from evaluator import (
    NAMES,
    frame_metrics,
    ned_m_to_ue_cm,
    wrap,
)

HZ = 10
STEP = 1.0 / HZ
STEP_TICKS = 6  # FixedFrameRate=60.0 -> 6 ticks = 0.10 s = 10 Hz
DEMO_W = 1920
DEMO_H = 1080

DRONE_COLORS_BGR = {
    "Drone1": (255, 222, 87),   # Cyan-Blue
    "Drone2": (253, 181, 196),  # Lavender-Pink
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
        self.stream.options = {"crf": "24", "preset": "fast", "threads": "2", "bf": "0"}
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


def _bearing(p, target):
    return math.degrees(math.atan2(target[1] - p[1], target[0] - p[0]))


def build_batch_schedule(task):
    """Build per-drone piecewise minimum-jerk schedule for 2 drones -> 4 rooftop fan arrays."""
    stations = task["stations"]
    b1_d1 = task["batch_assignments"]["batch1"]["Drone1"]
    b1_d2 = task["batch_assignments"]["batch1"]["Drone2"]
    b2_d1 = task["batch_assignments"]["batch2"]["Drone1"]
    b2_d2 = task["batch_assignments"]["batch2"]["Drone2"]

    s_d1 = list(task["phases"]["staging"]["Drone1"]["world_ned_m"])
    s_d2 = list(task["phases"]["staging"]["Drone2"]["world_ned_m"])
    y0_d1 = float(task["phases"]["staging"]["Drone1"]["yaw_deg"])
    y0_d2 = float(task["phases"]["staging"]["Drone2"]["yaw_deg"])

    v1 = list(stations[b1_d1]["nominal_standoff_ned_m"])
    v2 = list(stations[b1_d2]["nominal_standoff_ned_m"])
    v3 = list(stations[b2_d1]["nominal_standoff_ned_m"])
    v4 = list(stations[b2_d2]["nominal_standoff_ned_m"])

    yaw1 = _bearing(v1, stations[b1_d1]["center_world_ned_m"])
    yaw2 = _bearing(v2, stations[b1_d2]["center_world_ned_m"])
    yaw3 = _bearing(v3, stations[b2_d1]["center_world_ned_m"])
    yaw4 = _bearing(v4, stations[b2_d2]["center_world_ned_m"])

    # In Map_ChemicalPlant_1, ground is at NED z=+128.2m; higher altitude is smaller NED z.
    climb_d1 = [s_d1[0], s_d1[1], 110.0]   # ~18.2m AGL
    climb_d2 = [s_d2[0], s_d2[1], 110.0]
    road_entry = [15.0, -83.0, 110.0]
    road_turn = [25.0, -77.0, 110.0]
    bypass_d1 = [-25.0, -25.0, 92.0]       # ~36.2m AGL along clear west plant corridor
    bypass_d2 = [68.0, -45.0, 98.0]        # ~30.2m AGL along east corridor (6m below Drone1)

    d1_segs = [
        (s_d1, s_d1, 0.50, y0_d1, y0_d1, 0, None, "STAGING"),
        (s_d1, climb_d1, 1.50, y0_d1, y0_d1, 1, b1_d1, "TAKEOFF"),
        (climb_d1, [v1[0], v1[1], 110.0], 5.50, y0_d1, yaw1, 1, b1_d1, f"B1 -> {b1_d1}"),
        ([v1[0], v1[1], 110.0], v1, 2.00, yaw1, yaw1, 1, b1_d1, f"DESCEND {b1_d1}"),
        (v1, v1, 16.00, yaw1, yaw1, 1, b1_d1, f"INSPECT {b1_d1}"),
        (v1, [v1[0], v1[1], 92.0], 2.00, yaw1, yaw1, 2, b2_d1, f"CLIMB {b1_d1}"),
        ([v1[0], v1[1], 92.0], bypass_d1, 5.50, yaw1, 90.0, 2, b2_d1, f"BYPASS -> {b2_d1}"),
        (bypass_d1, [v3[0], v3[1], 92.0], 5.50, 90.0, yaw3, 2, b2_d1, f"B2 -> {b2_d1}"),
        ([v3[0], v3[1], 92.0], v3, 2.00, yaw3, yaw3, 2, b2_d1, f"DESCEND {b2_d1}"),
        (v3, v3, 5.00, yaw3, yaw3, 2, b2_d1, f"INSPECT {b2_d1}"),
        (v3, v3, 3.00, yaw3, yaw3, 2, b2_d1, "HOLD COMPLETE"),
    ]
    d2_segs = [
        (s_d2, s_d2, 0.50, y0_d2, y0_d2, 0, None, "STAGING"),
        (s_d2, climb_d2, 1.50, y0_d2, y0_d2, 1, b1_d2, "TAKEOFF"),
        (climb_d2, road_entry, 5.00, y0_d2, yaw2, 1, b1_d2, "ENTER SOUTH ROAD"),
        (road_entry, road_turn, 3.00, yaw2, yaw2, 1, b1_d2, "FOLLOW SOUTH ROAD"),
        (road_turn, [v2[0], v2[1], 110.0], 6.00, yaw2, yaw2, 1, b1_d2, f"B1 -> {b1_d2}"),
        ([v2[0], v2[1], 110.0], v2, 2.00, yaw2, yaw2, 1, b1_d2, f"DESCEND {b1_d2}"),
        (v2, v2, 7.00, yaw2, yaw2, 1, b1_d2, f"INSPECT {b1_d2}"),
        (v2, [v2[0], v2[1], 98.0], 2.00, yaw2, yaw2, 2, b2_d2, f"CLIMB {b1_d2}"),
        ([v2[0], v2[1], 98.0], bypass_d2, 5.50, yaw2, 45.0, 2, b2_d2, f"BYPASS -> {b2_d2}"),
        (bypass_d2, [v4[0], v4[1], 98.0], 5.50, 45.0, yaw4, 2, b2_d2, f"B2 -> {b2_d2}"),
        ([v4[0], v4[1], 98.0], v4, 2.00, yaw4, yaw4, 2, b2_d2, f"DESCEND {b2_d2}"),
        (v4, v4, 5.00, yaw4, yaw4, 2, b2_d2, f"INSPECT {b2_d2}"),
        (v4, v4, 3.50, yaw4, yaw4, 2, b2_d2, "HOLD COMPLETE"),
    ]
    return {"Drone1": d1_segs, "Drone2": d2_segs}


def total_motion_duration(schedule):
    return max(sum(seg[2] for seg in segs) for segs in schedule.values())


def segment_state(schedule, name, t_s):
    elapsed = 0.0
    for p0, p1, dur, y0, y1, batch_idx, tid, label in schedule[name]:
        if t_s <= elapsed + dur:
            u = (t_s - elapsed) / dur if dur > 0 else 1.0
            b = _min_jerk(u)
            pos = np.array(p0, dtype=float) + b * (np.array(p1, dtype=float) - np.array(p0, dtype=float))
            yaw = wrap(y0 + b * wrap(y1 - y0))
            return pos, float(yaw), batch_idx, tid, label
        elapsed += dur
    _, p1, _, _, y1, batch_idx, tid, label = schedule[name][-1]
    return np.array(p1, dtype=float), float(y1), batch_idx, tid, label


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


def command_drones(client, schedule, agents, t_s):
    """Closed-loop feedforward + PD velocity & yaw tracker driving 2 UnrealZoo drones."""
    for name in NAMES:
        pos_ue = np.array(agents[name]["position_ue_cm"], dtype=float)
        vel_ned = agents[name]["velocity_world_ned_mps"]
        vel_ue = np.array([vel_ned[0] * 100.0, vel_ned[1] * 100.0, -vel_ned[2] * 100.0], dtype=float)

        tgt_now_ned, desired_yaw, _, _, _ = segment_state(schedule, name, t_s)
        tgt_next_ned, desired_yaw_next, _, _, _ = segment_state(schedule, name, t_s + STEP)
        tgt_now = np.array(ned_m_to_ue_cm(tgt_now_ned), dtype=float)
        tgt_next = np.array(ned_m_to_ue_cm(tgt_next_ned), dtype=float)
        ff_ue = (tgt_next - tgt_now) / STEP
        err_ue = tgt_now - pos_ue
        v_cmd_ue = ff_ue + np.array([2.2, 2.2, 1.4]) * err_ue - np.array([0.18, 0.18, 0.25]) * vel_ue

        yaw_rad = math.radians(float(agents[name]["yaw_deg"]))
        fx, fy = math.cos(yaw_rad), math.sin(yaw_rad)
        rx, ry = -math.sin(yaw_rad), math.cos(yaw_rad)
        v_fwd = v_cmd_ue[0] * fx + v_cmd_ue[1] * fy
        v_lat = v_cmd_ue[0] * rx + v_cmd_ue[1] * ry
        v_z = v_cmd_ue[2]

        norm_fwd = float(np.clip(v_fwd / 950.0, -1.0, 1.0))
        norm_lat = float(np.clip(v_lat / 950.0, -1.0, 1.0))
        norm_z = float(np.clip(v_z / 350.0, -1.0, 1.0))
        ff_yaw = wrap(desired_yaw_next - desired_yaw) / STEP
        yaw_err = wrap(desired_yaw - float(agents[name]["yaw_deg"]))
        norm_yaw = float(np.clip((1.8 * yaw_err + 0.8 * ff_yaw) / 36.0, -0.5, 0.5))
        client.request(f"vbp {name} set_move {norm_fwd:.4f} {norm_lat:.4f} {norm_z:.4f} {norm_yaw:.4f}")


def _draw_minimap(canvas, task, agents, trails, station_verified, x0, y0, w, h):
    cv2.rectangle(canvas, (x0, y0), (x0 + w, y0 + h), (22, 27, 35), -1)
    cv2.rectangle(canvas, (x0, y0), (x0 + w, y0 + h), (52, 62, 78), 1)
    font = cv2.FONT_HERSHEY_SIMPLEX
    cv2.putText(canvas, "PLANT XY MAP (+Y NORTH ^, +X EAST ->)", (x0 + 10, y0 + 20),
                font, 0.40, (176, 188, 204), 1, cv2.LINE_AA)

    pad_l, pad_r, pad_t, pad_b = 18, 18, 28, 14

    def to_px(xm, ym):
        u = (xm - (-35.0)) / 150.0
        v = (38.0 - ym) / 140.0
        return int(round(x0 + pad_l + u * (w - pad_l - pad_r))), int(round(y0 + pad_t + v * (h - pad_t - pad_b)))

    for tid, st in task["stations"].items():
        cx, cy, _ = st["center_world_ned_m"]
        vx, vy, _ = st["nominal_standoff_ned_m"]
        c_px = to_px(cx, cy)
        v_px = to_px(vx, vy)
        done = tid in station_verified
        col = (52, 211, 153) if done else (255, 209, 102)
        cv2.line(canvas, v_px, c_px, (70, 82, 98), 1, cv2.LINE_AA)
        cv2.circle(canvas, v_px, 4, col, 1, cv2.LINE_AA)
        cv2.circle(canvas, c_px, 6, col, -1, cv2.LINE_AA)
        cv2.putText(canvas, tid, (c_px[0] + 7, c_px[1] + 4), font, 0.36, col, 1, cv2.LINE_AA)

    for n in NAMES:
        pts = [to_px(p[0], p[1]) for p in (trails.get(n) or [])[-200:]]
        if len(pts) >= 2:
            cv2.polylines(canvas, [np.array(pts, dtype=np.int32)], False, DRONE_COLORS_BGR[n], 2, cv2.LINE_AA)
        px, py, _ = agents[n]["position_world_ned_m"]
        cur = to_px(px, py)
        cv2.circle(canvas, cur, 5, DRONE_COLORS_BGR[n], -1, cv2.LINE_AA)
        cv2.putText(canvas, f"D{n[-1]}", (cur[0] + 7, cur[1] + (-5 if n == "Drone1" else 11)),
                    font, 0.38, DRONE_COLORS_BGR[n], 1, cv2.LINE_AA)


def render_demo_frame(
    images_bgr,
    task,
    agents,
    elapsed_s,
    milestones_reached,
    fm,
    station_hold_s,
    station_verified,
    trails,
    schedule_info,
    max_concurrency_seen,
):
    """Compose 1920x1080 BGR frame: overview + 2 FPVs + station progress + minimap & HUD."""
    canvas = np.full((DEMO_H, DEMO_W, 3), [18, 22, 28], np.uint8)
    font = cv2.FONT_HERSHEY_SIMPLEX
    c = task["criteria"]
    deadline_s = c["deadline_s"]

    if "all_stations_verified_within_deadline" in milestones_reached:
        status_text = "ALL 4/4 VERIFIED  |  CAP <= 1 PASS"
        status_color = (52, 211, 153)
    elif "batch1_dispatched_and_inspected" in milestones_reached:
        status_text = "BATCH 2 ACTIVE: REASSIGNED TO S3 & S4"
        status_color = (87, 222, 255)
    else:
        status_text = "BATCH 1 ACTIVE: S1 & S2"
        status_color = (255, 209, 102)

    cv2.rectangle(canvas, (0, 0), (1920, 44), (26, 32, 42), -1)
    cv2.putText(canvas, "COFLY-S BENCH  |  L1-8a UNDER-ALLOCATION (S2 INDUSTRIAL PLANT)",
                (20, 30), font, 0.62, (242, 245, 248), 2, cv2.LINE_AA)
    cv2.putText(canvas, status_text, (1120, 30), font, 0.56, status_color, 2, cv2.LINE_AA)
    timer_col = (52, 211, 153) if elapsed_s <= deadline_s else (248, 113, 113)
    cv2.putText(canvas, f"t = {elapsed_s:05.2f} / {deadline_s:.0f}s", (1695, 30), font, 0.62, timer_col, 2, cv2.LINE_AA)

    ov = images_bgr["overview"]
    if ov.shape[:2] != (720, 1280):
        ov = cv2.resize(ov, (1280, 720), interpolation=cv2.INTER_AREA)
    canvas[44:764, 0:1280] = ov
    cv2.rectangle(canvas, (14, 56), (620, 88), (18, 22, 28), -1)
    cv2.putText(canvas, "OVERVIEW  /  CHEMICAL PLANT ROOFTOP FAN ARRAYS (UE 5.7)", (24, 79),
                font, 0.46, (235, 240, 245), 1, cv2.LINE_AA)

    cv2.line(canvas, (1280, 44), (1280, 1080), (48, 58, 72), 2)
    drone_rows = (
        ("Drone1", 44, DRONE_COLORS_BGR["Drone1"]),
        ("Drone2", 324, DRONE_COLORS_BGR["Drone2"]),
    )
    for name, y0, accent in drone_rows:
        cv2.rectangle(canvas, (1280, y0), (1920, y0 + 26), (26, 32, 42), -1)
        cv2.rectangle(canvas, (1280, y0), (1286, y0 + 26), accent, -1)
        batch_idx, target_tid, seg_lbl = schedule_info[name]
        cv2.putText(canvas, f"{name}  |  {seg_lbl}  (Cam -20d)", (1296, y0 + 19),
                    font, 0.46, accent, 1, cv2.LINE_AA)
        fpv = cv2.resize(images_bgr[name], (416, 234), interpolation=cv2.INTER_AREA)
        canvas[y0 + 34:y0 + 268, 1286:1702] = fpv
        cv2.rectangle(canvas, (1708, y0 + 34), (1914, y0 + 268), (22, 27, 35), -1)
        m = fm["agents"][name]
        px, py, _ = agents[name]["position_world_ned_m"]
        col_flag = agents[name]["collision"]
        vis_cnt = m["visibility_by_station"][target_tid]["visible_anchors"] if target_tid else 0
        r_xy = m["visibility_by_station"][target_tid]["r_xy_m"] if target_tid else 0.0
        lines = [
            (f"Batch: {batch_idx if batch_idx else '-'}  Tgt: {target_tid or '--'}", accent),
            (f"X:{px:5.1f}  Y:{py:5.1f}", (226, 232, 240)),
            (f"AGL:{m['agl_m']:4.1f}m", (226, 232, 240)),
            (f"Spd:{m['speed_mps']:4.2f}m/s", (226, 232, 240)),
            (f"Dist:{r_xy:4.1f}m" if target_tid else "Dist: --", (203, 213, 225)),
            (f"Vis:{vis_cnt}/3  Col:{'YES' if col_flag else '0'}",
             (52, 211, 153) if vis_cnt >= 2 and not col_flag else (203, 213, 225)),
        ]
        for idx, (txt, col) in enumerate(lines):
            cv2.putText(canvas, txt, (1716, y0 + 62 + idx * 34), font, 0.43, col, 1, cv2.LINE_AA)

    cv2.rectangle(canvas, (1288, 612), (1912, 932), (24, 30, 39), -1)
    cv2.rectangle(canvas, (1288, 612), (1912, 616), (255, 209, 102), -1)
    cv2.putText(canvas, "FAN ARRAY PROGRESS & CONCURRENCY (CAP <= 1 / SITE)", (1302, 642),
                font, 0.48, (255, 209, 102), 1, cv2.LINE_AA)

    req_hold = c["required_hold_s"]
    station_ids = list(task["stations"])
    for idx, tid in enumerate(station_ids):
        ry = 660 + idx * 66
        conc = fm["concurrency_by_station"][tid]
        done = tid in station_verified
        hold_val = req_hold if done else station_hold_s[tid]
        frac = min(1.0, hold_val / req_hold)
        occupants = ",".join(fm["occupancy_by_station"][tid]) or "--"
        state_lbl = f"DONE ({station_verified[tid]['agent']})" if done else (
            f"ACTIVE ({occupants})" if conc > 0 else "QUEUED"
        )
        col = (52, 211, 153) if done else ((87, 222, 255) if conc > 0 else (160, 172, 188))
        cv2.putText(canvas, f"{tid}  {state_lbl}", (1304, ry + 18), font, 0.46, col, 1, cv2.LINE_AA)
        conc_col = (52, 211, 153) if conc <= 1 else (248, 113, 113)
        cv2.putText(canvas, f"Conc {conc}/1   Hold {hold_val:4.2f}/{req_hold:.1f}s", (1648, ry + 18),
                    font, 0.44, conc_col, 1, cv2.LINE_AA)
        bar_x0, bar_x1, bar_y0, bar_y1 = 1304, 1894, ry + 28, ry + 46
        cv2.rectangle(canvas, (bar_x0, bar_y0), (bar_x1, bar_y1), (36, 44, 58), -1)
        fill_x = bar_x0 + int(round((bar_x1 - bar_x0) * frac))
        if fill_x > bar_x0:
            cv2.rectangle(canvas, (bar_x0, bar_y0), (fill_x, bar_y1), col, -1)
        cv2.rectangle(canvas, (bar_x0, bar_y0), (bar_x1, bar_y1), (62, 74, 92), 1)

    cv2.line(canvas, (0, 764), (1280, 764), (48, 58, 72), 2)
    milestone_pills = (
        ("initial_ready", "1. INITIAL READY"),
        ("batch1_dispatched_and_inspected", "2. BATCH 1 (2/4)"),
        ("batch2_reassigned_and_inspected", "3. BATCH 2 (4/4)"),
        ("all_stations_verified_within_deadline", "4. DEADLINE PASS"),
    )
    pill_w = 298
    for idx, (key, title) in enumerate(milestone_pills):
        px = 18 + idx * (pill_w + 14)
        py = 774
        done = key in milestones_reached
        bg = (24, 62, 50) if done else (26, 32, 42)
        border = (52, 211, 153) if done else (70, 82, 98)
        cv2.rectangle(canvas, (px, py), (px + pill_w, py + 48), bg, -1)
        cv2.rectangle(canvas, (px, py), (px + pill_w, py + 48), border, 2)
        tag = f"OK {milestones_reached[key]['t_s']:.2f}s" if done else "WAIT"
        cv2.putText(canvas, title, (px + 10, py + 21), font, 0.48, (240, 244, 248), 1, cv2.LINE_AA)
        cv2.putText(canvas, tag, (px + 10, py + 40), font, 0.42, border, 1, cv2.LINE_AA)

    _draw_minimap(canvas, task, agents, trails, station_verified, 18, 834, 650, 234)

    cv2.rectangle(canvas, (682, 834), (1266, 1068), (24, 30, 39), -1)
    cv2.rectangle(canvas, (682, 834), (1266, 838), (87, 222, 255), -1)
    any_col = any(agents[n]["collision"] for n in NAMES)
    safe_ok = (
        fm["min_pair_m"] >= c["min_separation_m"]
        and fm["downwash_violations"] == 0
        and fm["min_agl_m"] >= c["min_agl_m"]
        and max_concurrency_seen <= c["max_concurrency_per_site"]
        and not any_col
    )
    safety_lines = [
        ("SCHEDULING & SAFETY TELEMETRY (OBSERVED)", (87, 222, 255), 0.50, 1),
        (f"Verified Arrays: {len(station_verified)} / 4   |   Max Conc: {max_concurrency_seen} / 1",
         (52, 211, 153) if max_concurrency_seen <= 1 else (248, 113, 113), 0.46, 1),
        (f"Inter-Drone Sep: {fm['min_pair_m']:5.2f} m (>= 2.0)   DW Clear: {fm['min_downwash_clearance_m']:+.2f} m",
         (226, 232, 240), 0.44, 1),
        (f"Min AGL: {fm['min_agl_m']:5.2f} m (>= 1.5)   Max Spd: {fm['max_speed_mps']:4.2f} m/s",
         (226, 232, 240), 0.44, 1),
        (f"Collisions: {'YES' if any_col else '0'}   |   Status: {'SAFE' if safe_ok else 'CHECK'}",
         (52, 211, 153) if safe_ok else (248, 113, 113), 0.46, 1),
    ]
    for idx, (text, col, scale, thick) in enumerate(safety_lines):
        cv2.putText(canvas, text, (698, 868 + idx * 42), font, scale, col, thick, cv2.LINE_AA)

    cv2.rectangle(canvas, (1288, 944), (1912, 1068), (24, 30, 39), -1)
    cv2.rectangle(canvas, (1288, 944), (1912, 948), (52, 211, 153), -1)
    summary = [
        (f"TASK: {task['task_id']}  |  {len(milestones_reached)}/{len(task['milestone_order'])} MILESTONES",
         (52, 211, 153), 0.44, 1),
        ("Scene: Map_ChemicalPlant_1 (UE 5.7)  |  2 Drones  |  Cap <= 1",
         (203, 213, 225), 0.42, 1),
        (f"Hold >= {req_hold:.1f}s / array  |  Elapsed {elapsed_s:.2f}s <= {deadline_s:.1f}s",
         status_color, 0.42, 1),
    ]
    for idx, (text, col, scale, thick) in enumerate(summary):
        cv2.putText(canvas, text, (1304, 978 + idx * 34), font, scale, col, thick, cv2.LINE_AA)
    return canvas
