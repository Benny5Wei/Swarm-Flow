"""Closed-loop UnrealZoo controller, deconflicted planner, and 1080p HUD renderer for L2-13 S2 (Fishing Village)."""
from fractions import Fraction
import json
import math
from pathlib import Path
import time

import av
import cv2
import numpy as np

from evaluator import (
    DEFAULT_NAMES,
    euler_zyx_to_quat,
    frame_metrics,
    infer_teams_at_start,
    inward_yaw_deg,
    ned_m_to_ue_cm,
    wrap_deg,
)

HZ = 10
STEP = 1.0 / HZ
STEP_TICKS = 6  # FixedFrameRate=60.0 -> 6 ticks = 0.10 s = 10 Hz
DEMO_W = 1920
DEMO_H = 1080

T_INIT_HOLD_S = 0.60
T_RETREAT_S = 6.00
T_CLEAR_CONFIRM_S = 1.20
T_ENTRY_S = 7.00
T_FINAL_HOLD_S = 2.60

SEGMENTS = (
    ("staging", "staging", T_INIT_HOLD_S, "0. WORK ZONE & STANDBY HOLD"),
    ("staging", "retreated", T_RETREAT_S, "1. OUTGOING RADIAL RETREAT"),
    ("retreated", "retreated", T_CLEAR_CONFIRM_S, "1. EXCLUSION CLEARED HOLD"),
    ("retreated", "relief_station", T_ENTRY_S, "2. INCOMING EXCLUSIVE ENTRY"),
    ("relief_station", "relief_station", T_FINAL_HOLD_S, "3. INCOMING FILMING HOLD"),
)
TOTAL_MOTION_S = sum(seg[2] for seg in SEGMENTS)

DRONE_COLORS_BGR = {
    "Drone1": (255, 222, 87),   # Cyan-Blue (Outgoing)
    "Drone2": (153, 211, 52),   # Emerald (Outgoing)
    "Drone3": (102, 209, 255),  # Amber (Incoming)
    "Drone4": (252, 132, 192),  # Violet (Incoming)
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
        self.stream.options = {"crf": "21", "preset": "medium", "threads": "2", "bf": "0"}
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
        frame = av.VideoFrame.from_ndarray(np.ascontiguousarray(rgb), format="rgb24")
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
    for src, dst, dur, label in SEGMENTS:
        if t_s <= elapsed + dur:
            u = (t_s - elapsed) / dur if dur > 0 else 1.0
            return src, dst, _min_jerk(u), label
        elapsed += dur
    return "relief_station", "relief_station", 1.0, "3. INCOMING FILMING HOLD"


def reference_ned(task, name, t_s):
    src, dst, blend, _ = segment_info(t_s)
    phases = task["reference_plan"]["phases"]
    p0 = np.array(phases[src][name]["world_ned_m"], dtype=float)
    p1 = np.array(phases[dst][name]["world_ned_m"], dtype=float)
    return p0 + blend * (p1 - p0)


def reference_yaw_deg(task, name, t_s):
    pos = reference_ned(task, name, t_s)
    return wrap_deg(inward_yaw_deg(task["target"]["target_2d_ned_m"], pos[:2]))


def reference_pose(task, name, t_s):
    return reference_ned(task, name, t_s), reference_yaw_deg(task, name, t_s)


def overview_camera_spec(task):
    ov = task["overview_camera"]
    eye = list(ov["position_world_ned_m"])
    look = list(ov["look_at_world_ned_m"])
    dx, dy, dz = (v - p for p, v in zip(eye, look))
    pitch_deg = -math.degrees(math.atan2(dz, math.hypot(dx, dy)))
    yaw_deg = math.degrees(math.atan2(dy, dx))
    return {
        "ue_cm": list(ov["ue_cm"]),
        "position_world_ned_m": eye,
        "rotation_pyr_deg": [pitch_deg, yaw_deg, 0.0],
        "quaternion_xyzw": euler_zyx_to_quat(0.0, pitch_deg, yaw_deg),
        "hfov_deg": float(ov["hfov_deg"]),
        "size_px": list(ov["size_px"]),
    }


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


def command_drones(client, task, agents, t_s):
    """Closed-loop feedforward + PD velocity & yaw tracker driving UnrealZoo BP_Drone_customized."""
    for name in DEFAULT_NAMES:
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
        yaw_err = wrap_deg(desired_yaw - float(agents[name]["yaw_deg"]))
        norm_yaw = float(np.clip(yaw_err / 32.0, -0.5, 0.5))
        client.request(f"vbp {name} set_move {norm_fwd:.4f} {norm_lat:.4f} {norm_z:.4f} {norm_yaw:.4f}")


def _draw_minimap(canvas, task, agents, trails_xy, x0, y0, w, h):
    cv2.rectangle(canvas, (x0, y0), (x0 + w, y0 + h), (22, 27, 35), -1)
    cv2.rectangle(canvas, (x0, y0), (x0 + w, y0 + h), (52, 62, 78), 1)
    font = cv2.FONT_HERSHEY_SIMPLEX
    r_work = float(task["site"]["r_work_m"])
    r_excl = float(task["site"]["r_excl_m"])
    cv2.putText(
        canvas,
        "FISHING VILLAGE MAP (+Y NORTH ^, +X EAST >)",
        (x0 + 10, y0 + 20),
        font,
        0.37,
        (176, 188, 204),
        1,
        cv2.LINE_AA,
    )

    t2d = task["target"]["target_2d_ned_m"]
    xs = [t2d[0] - 8.0]
    ys = [t2d[1] - 8.0]
    for ph in task["reference_plan"]["phases"].values():
        for p in ph.values():
            xs.append(p["world_ned_m"][0])
            ys.append(p["world_ned_m"][1])
    xmin, xmax = min(xs) - 5.0, max(xs) + 5.0
    ymin, ymax = min(ys) - 5.0, max(ys) + 5.0
    pad_l, pad_r, pad_t, pad_b = 16, 16, 28, 12
    scale = min((w - pad_l - pad_r) / max(1e-6, xmax - xmin), (h - pad_t - pad_b) / max(1e-6, ymax - ymin))

    def to_px(wx, wy):
        cx = x0 + pad_l + (wx - xmin) * scale
        cy = y0 + pad_t + (ymax - wy) * scale
        return int(round(cx)), int(round(cy))

    tc_px = to_px(t2d[0], t2d[1])
    cv2.circle(canvas, tc_px, max(4, int(round(r_excl * scale))), (255, 222, 87), 2, cv2.LINE_AA)
    cv2.circle(canvas, tc_px, max(4, int(round(task["site"]["station_radius_m"] * scale))), (98, 78, 66), 1, cv2.LINE_AA)
    cv2.circle(canvas, tc_px, 6, (68, 68, 239), -1, cv2.LINE_AA)
    cv2.putText(canvas, "ROCKS", (tc_px[0] + 8, tc_px[1] + 4), font, 0.33, (165, 165, 252), 1, cv2.LINE_AA)

    for idx, name in enumerate(sorted(agents.keys())):
        col = DRONE_COLORS_BGR.get(name, (240, 220, 200))
        pts_list = trails_xy.get(name, []) if trails_xy else []
        if len(pts_list) >= 2:
            pts = np.array([to_px(px, py) for px, py in pts_list], dtype=np.int32)
            cv2.polylines(canvas, [pts], False, col, 1, cv2.LINE_AA)
        px, py, _ = agents[name]["position_world_ned_m"]
        pt = to_px(px, py)
        cv2.circle(canvas, pt, 5, col, -1, cv2.LINE_AA)
        cv2.putText(canvas, str(idx + 1), (pt[0] + 7, pt[1] + 4), font, 0.38, col, 1, cv2.LINE_AA)


def render_demo_frame(
    images_bgr,
    task,
    agents,
    elapsed_s,
    milestones,
    *,
    teams=None,
    fm=None,
    in_hold_s=0.0,
    t_out_cleared_s=None,
    t_in_enter_s=None,
    overlap_frames=0,
    trails_xy=None,
):
    """Compose crisp 1920x1080 BGR composite frame: overview + 4 FPVs + HUD."""
    if teams is None:
        teams = infer_teams_at_start(task, agents)
    if fm is None:
        fm = frame_metrics(task, agents, teams)

    c = task["criteria"]
    r_work = float(task["site"]["r_work_m"])
    r_excl = float(task["site"]["r_excl_m"])
    canvas = np.full((DEMO_H, DEMO_W, 3), [28, 22, 18], np.uint8)
    font = cv2.FONT_HERSHEY_SIMPLEX
    _, _, _, seg_label = segment_info(elapsed_s)

    if "incoming_station_hold" in milestones:
        status_text = f"ALL MILESTONES PASSED  |  FILMING HOLD {in_hold_s:.2f}s"
        status_color = (153, 211, 52)
    elif "incoming_entered_work_zone" in milestones:
        status_text = f"INCOMING FILMING HOLD  {in_hold_s:.2f}s / {c['station_hold_s']:.1f}s"
        status_color = (102, 209, 255)
    elif "outgoing_cleared_exclusion" in milestones:
        status_text = f"OUTGOING CLEARED >{r_excl:.1f}m  ->  INCOMING ENTERING"
        status_color = (255, 222, 87)
    else:
        status_text = seg_label
        status_color = (102, 209, 255)

    cv2.rectangle(canvas, (0, 0), (1920, 44), (42, 32, 26), -1)
    cv2.putText(
        canvas,
        "COFLY-S BENCH  |  L2-13 (S2) RETREAT THEN ENTER (FISHING VILLAGE)",
        (20, 30),
        font,
        0.62,
        (248, 245, 242),
        2,
        cv2.LINE_AA,
    )
    cv2.putText(canvas, status_text, (1050, 30), font, 0.54, status_color, 2, cv2.LINE_AA)
    cv2.putText(canvas, f"t = {elapsed_s:05.2f} s", (1745, 30), font, 0.64, (240, 232, 226), 2, cv2.LINE_AA)

    ov = images_bgr["overview"]
    if ov.shape[:2] != (720, 1280):
        ov = cv2.resize(ov, (1280, 720), interpolation=cv2.INTER_AREA)
    canvas[44:764, 0:1280] = ov
    cv2.rectangle(canvas, (14, 56), (620, 88), (28, 22, 18), -1)
    cv2.putText(
        canvas,
        "OVERVIEW  /  CABIN_LAKE JETTY ROCKS ROTATION",
        (24, 78),
        font,
        0.47,
        (245, 240, 235),
        1,
        cv2.LINE_AA,
    )

    cv2.line(canvas, (1280, 44), (1280, 1080), (72, 58, 48), 2)
    drone_names = sorted(agents.keys())
    for idx, name in enumerate(drone_names):
        y0 = 44 + idx * 224
        accent = DRONE_COLORS_BGR.get(name, (240, 220, 200))
        am = fm["agents"][name]
        role_lbl = "OUTGOING" if am["team"] == "outgoing" else ("INCOMING" if am["team"] == "incoming" else "UNASSIGNED")
        cv2.rectangle(canvas, (1280, y0), (1920, y0 + 24), (42, 32, 26), -1)
        cv2.rectangle(canvas, (1280, y0), (1286, y0 + 24), accent, -1)
        cv2.putText(
            canvas,
            f"{name}  [{role_lbl}]  (Cam {task['camera']['mount_pitch_deg']:.0f}d)",
            (1296, y0 + 18),
            font,
            0.46,
            accent,
            1,
            cv2.LINE_AA,
        )
        fpv = cv2.resize(images_bgr[name], (352, 198), interpolation=cv2.INTER_AREA)
        canvas[y0 + 24 : y0 + 222, 1280:1632] = fpv
        cv2.rectangle(canvas, (1632, y0 + 24), (1920, y0 + 222), (35, 27, 22), -1)

        px, py, _ = agents[name]["position_world_ned_m"]
        if am["inside_work_zone"]:
            zone_lbl = f"IN WORK (<={r_work:.1f}m)"
            zone_col = (153, 211, 52)
        elif am["outside_excl"]:
            zone_lbl = f"OUT EXCL (>={r_excl:.1f}m)"
            zone_col = (255, 222, 87)
        else:
            zone_lbl = f"BUFFER ({r_work:.1f}-{r_excl:.1f}m)"
            zone_col = (102, 209, 255)
        col_flag = agents[name]["collision"]
        strip = [
            (f"X:{px:5.2f}m Y:{py:5.2f}m", (240, 232, 226)),
            (f"AGL:{am['agl_m']:4.2f}m  Spd:{am['speed_mps']:4.2f}m/s", accent),
            (f"YawE:{am['inward_heading_error_deg']:4.1f}d  r:{am['radial_dist_m']:5.2f}m", (225, 213, 203)),
            (zone_lbl, zone_col),
            (
                f"RocksVis:{'YES' if am['subject_in_frame'] else 'NO'}  Col:{'YES' if col_flag else '0'}",
                (113, 113, 248) if col_flag else (204, 188, 176),
            ),
        ]
        for s_idx, (txt, col) in enumerate(strip):
            cv2.putText(canvas, txt, (1642, y0 + 52 + s_idx * 34), font, 0.39, col, 1, cv2.LINE_AA)

    cv2.line(canvas, (0, 764), (1280, 764), (72, 58, 48), 2)
    pills = (
        ("initial_positions_verified", "0. INITIAL POS"),
        ("outgoing_cleared_exclusion", f"1. OUT CLEARED >{r_excl:.1f}m"),
        ("incoming_entered_work_zone", f"2. IN ENTERED <={r_work:.1f}m"),
        ("incoming_station_hold", "3. IN FILMING HOLD"),
    )
    pill_w = 305
    for idx, (key, title) in enumerate(pills):
        px = 16 + idx * (pill_w + 10)
        py = 774
        done = key in milestones
        active = (not done) and (idx == len(milestones))
        bg = (50, 62, 24) if done else ((24, 48, 58) if active else (42, 32, 26))
        border = (153, 211, 52) if done else ((102, 209, 255) if active else (82, 66, 56))
        cv2.rectangle(canvas, (px, py), (px + pill_w, py + 48), bg, -1)
        cv2.rectangle(canvas, (px, py), (px + pill_w, py + 48), border, 2)
        tag = f"OK {milestones[key]['t_s']:.2f}s" if done else ("ACTIVE" if active else "WAIT")
        cv2.putText(canvas, title, (px + 10, py + 21), font, 0.44, (248, 244, 240), 1, cv2.LINE_AA)
        cv2.putText(canvas, tag, (px + 10, py + 40), font, 0.40, border, 1, cv2.LINE_AA)

    _draw_minimap(canvas, task, agents, trails_xy, 16, 834, 544, 232)

    cv2.rectangle(canvas, (574, 834), (1264, 1066), (42, 32, 26), -1)
    cv2.rectangle(canvas, (574, 834), (1264, 838), (255, 222, 87), -1)
    any_col = any(agents[n]["collision"] for n in drone_names)
    safe_ok = fm["min_pair_m"] >= c["min_separation_m"] and fm["downwash_violations"] == 0 and not any_col
    tout_str = f"{t_out_cleared_s:.2f}s" if t_out_cleared_s is not None else "--"
    tin_str = f"{t_in_enter_s:.2f}s" if t_in_enter_s is not None else "--"
    lines = [
        ("EXCLUSIVE PERIMETER GATING & CLEARANCE HUD", (255, 222, 87), 0.49, 2),
        (
            f"Out min r: {fm.get('out_min_radial_m', 0.0):5.2f}m (R_excl={r_excl:.1f}m)   "
            f"In min r: {fm.get('in_min_radial_m', 0.0):5.2f}m",
            (153, 211, 52) if fm.get("out_all_cleared_excl", False) else (240, 232, 226),
            0.42,
            1,
        ),
        (
            f"t_out_clear: {tout_str}   t_in_enter: {tin_str}   OverlapFrames: {overlap_frames}",
            (153, 211, 52) if overlap_frames == 0 else (113, 113, 248),
            0.43,
            1,
        ),
        (
            f"Out CT:{fm.get('out_cross_track_error_m', 0.0):.2f}m  RetInc:{fm.get('out_retreat_increment_m', 0.0):+.2f}m  "
            f"In Hold:{in_hold_s:.2f}/{c['station_hold_s']:.1f}s",
            (225, 213, 203),
            0.40,
            1,
        ),
        (
            f"MinSep: {fm['min_pair_m']:.2f}m (>=2.5m)   DW_Clr: {fm['min_downwash_clearance_m']:.2f}m   Col: {int(any_col)}",
            (153, 211, 52) if safe_ok else (113, 113, 248),
            0.43,
            1,
        ),
    ]
    for idx, (txt, col, scale, thick) in enumerate(lines):
        cv2.putText(canvas, txt, (588, 870 + idx * 41), font, scale, col, thick, cv2.LINE_AA)

    cv2.line(canvas, (1280, 940), (1920, 940), (72, 58, 48), 2)
    cv2.rectangle(canvas, (1296, 950), (1904, 1068), (42, 32, 26), -1)
    cv2.rectangle(canvas, (1296, 950), (1904, 954), (153, 211, 52), -1)
    summary = [
        (f"TASK: {task['task_id']}  |  {len(milestones)}/{len(task['milestone_order'])} MILESTONES", (153, 211, 52), 0.46, 2),
        ("Scene: Cabin_Lake (Fishing Village)  |  UnrealZoo UE 5.7", (225, 213, 203), 0.40, 1),
        (f"Min Sep: {fm['min_pair_m']:.2f}m   |   OverlapFrames: {overlap_frames}", status_color, 0.42, 1),
    ]
    for idx, (txt, col, scale, thick) in enumerate(summary):
        cv2.putText(canvas, txt, (1310, 984 + idx * 32), font, scale, col, thick, cv2.LINE_AA)
    return canvas
