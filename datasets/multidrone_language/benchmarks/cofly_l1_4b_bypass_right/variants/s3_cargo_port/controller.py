"""Closed-loop UnrealZoo formation right-bypass controller & 1920x1080 HUD compositor for L1-4b S3 (Cargo Port)."""
from __future__ import annotations

from fractions import Fraction
import json
import math
from pathlib import Path
import time

import av
import cv2
import numpy as np

from evaluator import (
    PHASE_ORDER,
    body_slot_to_ned,
    channel_center_y,
    frame_geometry,
    load_task_spec,
    ned_m_to_ue_cm,
    wrap,
)

HZ = 10
STEP = 1.0 / HZ
STEP_TICKS = 6
DEMO_W = 1920
DEMO_H = 1080

T_INIT_HOLD = 0.60
T_APPROACH = 8.0
T_BYPASS = 21.00
T_EXIT_CURVE = 11.00
T_PATROL = T_BYPASS + T_EXIT_CURVE
T_FINAL_HOLD = 2.20
TOTAL_MOTION_S = T_INIT_HOLD + T_PATROL + T_FINAL_HOLD

DRONE_COLORS_BGR = {
    "Drone1": (255, 222, 87),
    "Drone2": (153, 211, 52),
    "Drone3": (102, 209, 255),
    "Drone4": (223, 154, 246),
}


class DemoVideoWriter:
    def __init__(self, path: Path, *, width: int = DEMO_W, height: int = DEMO_H, nominal_hz: int = HZ):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.container = av.open(str(self.path), mode="w", options={"movflags": "faststart"})
        self.stream = self.container.add_stream("libx264", rate=nominal_hz)
        self.stream.width = width
        self.stream.height = height
        self.stream.pix_fmt = "yuv420p"
        self.stream.time_base = Fraction(1, 1_000_000)
        self.stream.codec_context.time_base = Fraction(1, 1_000_000)
        self.stream.options = {"crf": "19", "preset": "fast", "threads": "2", "bf": "0"}
        self.last_pts: int | None = None
        self.closed = False

    def add_bgr(self, bgr_img: np.ndarray, stamp_ns: int, zero_ns: int) -> None:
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

    def close(self) -> None:
        if self.closed:
            return
        self.closed = True
        try:
            for pkt in self.stream.encode():
                self.container.mux(pkt)
        finally:
            self.container.close()


def _min_jerk(u: float) -> float:
    u = min(1.0, max(0.0, u))
    return u * u * u * (10.0 - 15.0 * u + 6.0 * u * u)


def trajectory_state_at(t: float, task: dict) -> tuple[list[float], str, str]:
    site = task["site"]
    start = site["start_center_ned_m"]
    approach = site["approach_center_ned_m"]
    clear_pt = site["clear_pier_center_ned_m"]
    goal = site["goal_center_ned_m"]
    if t <= T_INIT_HOLD:
        return list(start), "1. INITIAL FORMATION", "initial_formation"
    if t <= T_INIT_HOLD + T_APPROACH:
        u = _min_jerk((t - T_INIT_HOLD) / T_APPROACH)
        pos = [a + u * (b - a) for a, b in zip(start, approach)]
        return pos, "2. APPROACH STACK CORRIDOR", "approach_landmark"
    if t <= T_INIT_HOLD + T_BYPASS:
        blend = _min_jerk((t - T_INIT_HOLD - T_APPROACH) / (T_BYPASS - T_APPROACH))
        cx = approach[0] + blend * (clear_pt[0] - approach[0])
        cy = channel_center_y(site, cx)
        cz = approach[2] + blend * (clear_pt[2] - approach[2])
        bx_min, bx_max = site["landmark"]["bounds_x_ned_m"]
        lm_cx = site["landmark"]["center_ned_m"][0]
        if cx > bx_max + 1.0:
            return [cx, cy, cz], "2. APPROACH STACK CORRIDOR", "approach_landmark"
        if cx > lm_cx:
            return [cx, cy, cz], "3. PASS STACK ON RIGHT SIDE", "pass_landmark_right"
        return [cx, cy, cz], "4. CLEAR STACK CORRIDOR", "clear_landmark_corridor"
    if t <= T_INIT_HOLD + T_PATROL:
        blend = _min_jerk((t - T_INIT_HOLD - T_BYPASS) / T_EXIT_CURVE)
        cx = clear_pt[0] + blend * (goal[0] - clear_pt[0])
        cy = channel_center_y(site, cx)
        cz = clear_pt[2] + blend * (goal[2] - clear_pt[2])
        if t < T_INIT_HOLD + T_BYPASS + 0.45 * T_EXIT_CURVE:
            return [cx, cy, cz], "5. RESTORE INITIAL HEADING", "restore_initial_heading"
        return [cx, cy, cz], "6. ENTER HOVER AREA", "cross_finish_line_hold"
    return list(goal), "5. TERMINAL HOLD BEYOND STACK", "cross_finish_line_hold"


def reference_pose(task: dict, name: str, t: float) -> tuple[np.ndarray, float]:
    center, _, _ = trajectory_state_at(t, task)
    turn = _min_jerk((t - T_INIT_HOLD) / T_APPROACH)
    restore_time = T_INIT_HOLD + T_BYPASS
    if t > restore_time:
        turn = 1.0 - _min_jerk((t - restore_time) / (0.45 * T_EXIT_CURVE))
    yaw_deg = task["site"]["heading_deg"] + turn * task["parameters"]["bypass_yaw_offset_deg"]
    pos = body_slot_to_ned(center, yaw_deg, task["formation"]["slots_body_m"][name])
    return np.array(pos, dtype=float), yaw_deg


def overview_camera_spec(task: dict | None = None) -> dict:
    spec = load_task_spec() if task is None else task
    cam = spec["overview_camera"]
    eye = list(cam["eye_ned_m"])
    look = list(cam["look_ned_m"])
    dx, dy, dz = (v - p for p, v in zip(eye, look))
    pitch = -math.atan2(dz, math.hypot(dx, dy))
    yaw = math.atan2(dy, dx)
    cy, sy = math.cos(yaw / 2.0), math.sin(yaw / 2.0)
    cp, sp = math.cos(pitch / 2.0), math.sin(pitch / 2.0)
    return {
        "position_world_ned_m": eye,
        "quaternion_xyzw": [-sy * sp, cy * sp, sy * cp, cy * cp],
        "hfov_deg": float(cam["hfov_deg"]),
        "size_px": list(cam["size_px"]),
        "pitch_deg": math.degrees(pitch),
        "yaw_deg": math.degrees(yaw),
    }


def step_wait(client, ticks: int = STEP_TICKS, timeout_s: float = 15.0) -> None:
    res_q = client.request(f"vset /action/game/step_ticks {int(ticks)}")
    if "error" in str(res_q).lower():
        raise RuntimeError(f"step_ticks failed: {res_q}")
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        if str(client.request("vget /action/game/is_paused")).strip().lower() == "true":
            return
        time.sleep(0.003)
    raise RuntimeError("Timed out waiting for UnrealZoo step_ticks auto-pause")


def _parse_floats(text: str, expected: int = 3) -> list[float]:
    parts = str(text).strip().split()
    if len(parts) < expected:
        raise RuntimeError(f"Unexpected numeric response: {text!r}")
    return [float(parts[i]) for i in range(expected)]


def _parse_hit(text: str) -> bool:
    return bool(int(json.loads(str(text)).get("Hit", 0)))


def command_fleet(client, task: dict, agents: dict, t: float) -> None:
    for name in task["formation"]["slots_body_m"]:
        pos_ue = np.array(agents[name]["position_ue_cm"], dtype=float)
        vel_ned = agents[name]["velocity_world_ned_mps"]
        vel_ue = np.array([vel_ned[0] * 100.0, vel_ned[1] * 100.0, -vel_ned[2] * 100.0], dtype=float)

        tgt_now_ned, desired_yaw = reference_pose(task, name, t)
        tgt_next_ned, desired_yaw_next = reference_pose(task, name, t + STEP)
        tgt_now = np.array(ned_m_to_ue_cm(tgt_now_ned), dtype=float)
        tgt_next = np.array(ned_m_to_ue_cm(tgt_next_ned), dtype=float)
        ff_ue = (tgt_next - tgt_now) / STEP
        err_ue = tgt_now - pos_ue
        v_cmd_ue = ff_ue + 2.4 * err_ue - 0.16 * vel_ue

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


def _draw_bypass_minimap(canvas: np.ndarray, task: dict, agents: dict, trail_xy: list, x0: int, y0: int, w: int, h: int) -> None:
    cv2.rectangle(canvas, (x0, y0), (x0 + w, y0 + h), (22, 27, 35), -1)
    cv2.rectangle(canvas, (x0, y0), (x0 + w, y0 + h), (52, 62, 78), 1)
    font = cv2.FONT_HERSHEY_SIMPLEX
    cv2.putText(canvas, "CARGO PORT XY (-X -> RIGHT, RIGHT -Y DOWN)", (x0 + 10, y0 + 19), font, 0.39, (176, 188, 204), 1, cv2.LINE_AA)

    x_hi, x_lo = 42.0, -30.0
    y_lo, y_hi = -22.0, 10.0
    pad_l, pad_r, pad_t, pad_b = 14, 14, 28, 14
    scale = min((w - pad_l - pad_r) / (x_hi - x_lo), (h - pad_t - pad_b) / (y_hi - y_lo))
    ox = x0 + 0.5 * (w - (x_hi - x_lo) * scale)
    oy = y0 + pad_t + 0.5 * (h - pad_t - pad_b - (y_hi - y_lo) * scale)

    def to_px(wx: float, wy: float) -> tuple[int, int]:
        return int(round(ox + (x_hi - wx) * scale)), int(round(oy + (y_hi - wy) * scale))

    site = task["site"]
    lm = site["landmark"]
    bx_min, bx_max = lm["bounds_x_ned_m"]
    by_min, by_max = lm["bounds_y_ned_m"]

    ref_poly_top = [to_px(x, channel_center_y(site, x) + 2.2) for x in range(28, -26, -2)]
    ref_poly_bot = [to_px(x, channel_center_y(site, x) - 2.2) for x in range(-25, 29, 2)]
    cv2.fillPoly(canvas, [np.array(ref_poly_top + ref_poly_bot, dtype=np.int32)], (20, 44, 38))

    p1, p2 = to_px(bx_max, by_max), to_px(bx_min, by_min)
    cv2.rectangle(canvas, p1, p2, (42, 52, 130), -1)
    cv2.rectangle(canvas, p1, p2, (113, 113, 248), 2)
    pc = to_px(*lm["center_ned_m"])
    cv2.putText(canvas, "STACK", (pc[0] - 22, pc[1] + 5), font, 0.38, (226, 226, 254), 1, cv2.LINE_AA)

    # Bay-1 lower reference
    b1_1, b1_2 = to_px(14.1, -17.4), to_px(-0.9, -22.0)
    cv2.rectangle(canvas, b1_1, b1_2, (44, 52, 64), -1)
    cv2.rectangle(canvas, b1_1, b1_2, (95, 110, 128), 1)

    if len(trail_xy) >= 2:
        cv2.polylines(canvas, [np.array([to_px(px, py) for px, py in trail_xy], dtype=np.int32)], False, (248, 189, 56), 2, cv2.LINE_AA)

    names = tuple(task["formation"]["slots_body_m"])
    live_pts = [to_px(*agents[n]["position_world_ned_m"][:2]) for n in names]
    cv2.polylines(canvas, [np.array(live_pts + [live_pts[0]], dtype=np.int32)], False, (203, 213, 225), 1, cv2.LINE_AA)
    for n, pt in zip(names, live_pts, strict=True):
        cv2.circle(canvas, pt, 5, DRONE_COLORS_BGR[n], -1, cv2.LINE_AA)
        cv2.putText(canvas, n[-1], (pt[0] + 6, pt[1] + 4), font, 0.38, DRONE_COLORS_BGR[n], 1, cv2.LINE_AA)


def render_demo_frame(images_bgr: dict, task: dict, agents: dict, elapsed: float, reached_phases: dict, *, hold_s: float = 0.0, trail_xy: tuple = (), active_milestone: str = "") -> np.ndarray:
    canvas = np.full((DEMO_H, DEMO_W, 3), [18, 22, 28], np.uint8)
    font = cv2.FONT_HERSHEY_SIMPLEX
    _, seg_label, traj_ms = trajectory_state_at(elapsed, task)
    banner_ms = active_milestone or traj_ms
    hold_target = task["criteria"]["joint_hold_s"]
    all_done = len(reached_phases) == len(PHASE_ORDER)
    status_text = f"WEST QUAY HOLD  {hold_s:04.2f}s / {hold_target:.1f}s" if (all_done and hold_s > 0.0) else seg_label
    status_color = (52, 211, 153) if (all_done and hold_s > 0.0) else (102, 209, 255)

    cv2.rectangle(canvas, (0, 0), (1920, 44), (26, 32, 42), -1)
    cv2.putText(canvas, "COFLY-S  |  L1-4b STACK STACK RIGHT BYPASS (CARGO PORT NIGHT)", (20, 30), font, 0.64, (242, 245, 248), 2, cv2.LINE_AA)
    cv2.putText(canvas, status_text, (1120, 30), font, 0.58, status_color, 2, cv2.LINE_AA)
    cv2.putText(canvas, f"t = {elapsed:05.2f} s", (1745, 30), font, 0.64, (226, 232, 240), 2, cv2.LINE_AA)

    ov = images_bgr["overview"]
    if ov.shape[:2] != (720, 1280):
        ov = cv2.resize(ov, (1280, 720), interpolation=cv2.INTER_AREA)
    canvas[44:764, 0:1280] = ov
    cv2.rectangle(canvas, (14, 56), (600, 88), (18, 22, 28), -1)
    cv2.putText(canvas, "OVERVIEW  /  CONTAINERYARD_NIGHT STACK STACK RIGHT BYPASS", (24, 79), font, 0.46, (235, 240, 245), 1, cv2.LINE_AA)

    cv2.line(canvas, (1280, 44), (1280, 1080), (48, 58, 72), 2)
    geom = frame_geometry(task, agents)
    names = tuple(task["formation"]["slots_body_m"])
    row_height = min(340, (DEMO_H - 44) // len(names))
    first_y = 44 + (DEMO_H - 44 - row_height * len(names)) // 2
    for index, name in enumerate(names):
        y0 = first_y + index * row_height
        accent = DRONE_COLORS_BGR[name]
        cv2.rectangle(canvas, (1280, y0), (1920, y0 + 26), (26, 32, 42), -1)
        cv2.rectangle(canvas, (1280, y0), (1286, y0 + 26), accent, -1)
        cv2.putText(canvas, f"{name}  FPV", (1296, y0 + 19), font, 0.50, accent, 1, cv2.LINE_AA)
        fpv_height = min(270, row_height - 26)
        fpv_width = round(fpv_height * 16 / 9)
        fpv = cv2.resize(images_bgr[name], (fpv_width, fpv_height), interpolation=cv2.INTER_AREA)
        left = 1280 + (480 - fpv_width) // 2
        canvas[y0 + 26:y0 + 26 + fpv_height, left:left + fpv_width] = fpv
        cv2.rectangle(canvas, (1760, y0 + 26), (1920, y0 + row_height), (22, 27, 35), -1)
        pos = agents[name]["position_world_ned_m"]
        clr = geom["right_clearances_m"][name]
        agl = geom["agls_m"][name]
        serr = geom["slot_errors_m"][name]
        spd = geom["speeds_mps"][name]
        fin = geom["past_finish"][name]
        col_flag = agents[name]["collision"]
        strip = [
            (f"X:{pos[0]:6.2f}m", (226, 232, 240)),
            (f"Y:{pos[1]:+5.2f}m", (226, 232, 240)),
            (f"ClrR:{clr:4.2f}m", (52, 211, 153) if clr >= 1.5 else (102, 209, 255)),
            (f"AGL:{agl:5.2f}m", accent),
            (f"Spd:{spd:4.2f}m/s", (203, 213, 225)),
            (f"Slot:{serr:4.2f}m", (52, 211, 153) if serr <= 0.8 else (102, 209, 255)),
            (f"Fin:{'CROSSED' if fin else 'RUN'}", (52, 211, 153) if fin else (102, 209, 255)),
            (f"Col:{'YES' if col_flag else '0'}", (113, 113, 248) if col_flag else (52, 211, 153)),
        ]
        for idx, (txt, col) in enumerate(strip):
            cv2.putText(canvas, txt, (1768, y0 + 48 + idx * min(31, (row_height - 52) // len(strip))), font, 0.43, col, 1, cv2.LINE_AA)

    cv2.line(canvas, (0, 764), (1280, 764), (48, 58, 72), 2)
    pill_specs = (
        ("initial_formation", "1. INITIAL"),
        ("approach_landmark", "2. APPROACH"),
        ("pass_landmark_right", "3. RIGHT PASS"),
        ("clear_landmark_corridor", "4. CLEAR STACK"),
        ("restore_initial_heading", "5. RESTORE YAW"),
        ("cross_finish_line_hold", "6. FINISH+HOLD"),
    )
    pill_w = 195
    for idx, (key, title) in enumerate(pill_specs):
        px, py = 18 + idx * (pill_w + 11), 778
        done = key in reached_phases
        active = (not done) and (banner_ms == key)
        bg = (24, 62, 50) if done else ((58, 48, 24) if active else (26, 32, 42))
        border = (52, 211, 153) if done else ((102, 209, 255) if active else (56, 66, 82))
        cv2.rectangle(canvas, (px, py), (px + pill_w, py + 48), bg, -1)
        cv2.rectangle(canvas, (px, py), (px + pill_w, py + 48), border, 2)
        tag = f"OK {reached_phases[key]['t_s']:.1f}s" if done else ("ACTIVE" if active else "WAIT")
        cv2.putText(canvas, title, (px + 10, py + 21), font, 0.46, (240, 244, 248), 1, cv2.LINE_AA)
        cv2.putText(canvas, tag, (px + 10, py + 40), font, 0.41, border, 1, cv2.LINE_AA)

    _draw_bypass_minimap(canvas, task, agents, list(trail_xy), 18, 838, 460, 226)

    cv2.rectangle(canvas, (494, 838), (1264, 1064), (26, 32, 42), -1)
    cv2.rectangle(canvas, (494, 838), (1264, 842), (255, 222, 87), -1)
    any_col = any(agents[n]["collision"] for n in names)
    in_span = any(geom["in_landmark_zone"].values())
    if geom["all_past_landmark"]:
        side_label, side_color = "CLEARED RIGHT (-Y)", (52, 211, 153)
    elif not in_span:
        side_label, side_color = "APPROACH", (102, 209, 255)
    elif geom["all_on_right_side"] and geom["min_lateral_clearance_m"] >= task["criteria"]["min_lateral_clearance_m"]:
        side_label, side_color = "RIGHT OK", (52, 211, 153)
    else:
        side_label, side_color = "VIOLATION", (113, 113, 248)
    info_lines = [
        ("STACK RIGHT BYPASS & FORMATION TELEMETRY", (255, 222, 87), 0.54, 2),
        (f"Designated Side: RIGHT (-Y) of blue and white stack  |  Side Check: {side_label}", side_color, 0.44, 1),
        (f"Min Lateral Clr: {geom['min_lateral_clearance_m']:4.2f} m (min {task['criteria']['min_lateral_clearance_m']:.2f} m)  |  AGL: {geom['centroid_agl_m']:4.2f} m", (226, 232, 240), 0.44, 1),
        (f"Max Rigid Slot Err: {geom['max_slot_error_m']:4.2f} m  |  Max Yaw Err: {geom['max_heading_error_deg']:4.1f} deg", (226, 232, 240), 0.44, 1),
        (f"West Quay Exit: {geom['finish_crossed_count']}/{len(names)} Crossed  |  Min Sep: {geom['min_pair_m']:.2f} m  |  Col: {'YES' if any_col else '0'}",
         (52, 211, 153) if (geom["min_pair_m"] >= task["criteria"]["min_separation_m"] and not any_col) else (113, 113, 248), 0.44, 1),
    ]
    for idx, (text, col, scale, thick) in enumerate(info_lines):
        cv2.putText(canvas, text, (510, 874 + idx * 41), font, scale, col, thick, cv2.LINE_AA)

    cv2.line(canvas, (1280, 932), (1920, 932), (48, 58, 72), 2)
    cv2.rectangle(canvas, (1296, 944), (1904, 1066), (26, 32, 42), -1)
    cv2.rectangle(canvas, (1296, 944), (1904, 948), (52, 211, 153), -1)
    summary = [
        (f"TASK: {task['task_id']}  |  {len(reached_phases)}/{len(PHASE_ORDER)} MILESTONES PASSED", (52, 211, 153), 0.50, 2),
        (f"Map: ContainerYard_Night (UE 5.7)  |  Heading: {task['site']['heading_deg']:.0f}d (-X)", (203, 213, 225), 0.42, 1),
        (f"Finish Hold: {hold_s:.2f}s / {hold_target:.1f}s  |  Right Bypass (-Y)", status_color, 0.44, 1),
    ]
    for idx, (text, col, scale, thick) in enumerate(summary):
        cv2.putText(canvas, text, (1310, 976 + idx * 36), font, scale, col, thick, cv2.LINE_AA)
    return canvas
