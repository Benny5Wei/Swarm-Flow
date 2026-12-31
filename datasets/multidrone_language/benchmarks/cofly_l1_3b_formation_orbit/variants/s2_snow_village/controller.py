"""Closed-loop UnrealZoo rigid-formation CW orbit controller & 1920x1080 HUD compositor for L1-3b S2 (Snow Village)."""
from __future__ import annotations

from fractions import Fraction
import json
import math
from pathlib import Path
import time

import av
import cv2
import numpy as np

from evaluator import centroid_point_ned, frame_metrics, ned_m_to_ue_cm, wrap

HZ = 10
STEP = 1.0 / HZ
STEP_TICKS = 6  # FixedFrameRate=60.0 -> 6 ticks = 0.10 s = 10 Hz
DEMO_W = 1920
DEMO_H = 1080

T_INIT_HOLD = 0.60
T_ORBIT = 20.00
T_RAMP = 4.50
T_FINAL_HOLD = 2.00

ORBIT_START_S = T_INIT_HOLD
ORBIT_END_S = ORBIT_START_S + T_ORBIT
TOTAL_MOTION_S = ORBIT_END_S + T_FINAL_HOLD

DRONE_COLORS_BGR = {
    "Drone1": (255, 222, 87),
    "Drone2": (153, 211, 52),
    "Drone3": (102, 209, 255),
}


class DemoVideoWriter:
    """Encode 1920x1080 H.264 MP4 with +faststart and monotonic simulation PTS."""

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
        self.stream.options = {"crf": "17", "preset": "fast", "threads": "2", "bf": "0"}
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


def _min_jerk_integral(u: float) -> float:
    u = min(1.0, max(0.0, u))
    return u * u * u * u * (2.5 - 3.0 * u + u * u)


def orbit_progress_deg(spec: dict, t: float) -> float:
    total_deg = float(spec["orbit"]["target_angle_deg"])
    if t <= ORBIT_START_S:
        return 0.0
    if t >= ORBIT_END_S:
        return total_deg
    s = t - ORBIT_START_S
    t_const = T_ORBIT - 2.0 * T_RAMP
    omega_0 = total_deg / (t_const + T_RAMP)
    if s < T_RAMP:
        return omega_0 * T_RAMP * _min_jerk_integral(s / T_RAMP)
    if s <= T_RAMP + t_const:
        return omega_0 * (0.5 * T_RAMP + (s - T_RAMP))
    rem = T_ORBIT - s
    return total_deg - omega_0 * T_RAMP * _min_jerk_integral(rem / T_RAMP)


def reference_pose(spec: dict, name: str, t: float) -> tuple[np.ndarray, float]:
    orb = spec["orbit"]
    prog = orbit_progress_deg(spec, t)
    sign = 1.0 if orb["direction"] == "clockwise" else -1.0
    az = float(orb["start_az_ned_deg"]) + sign * prog
    center = centroid_point_ned(spec["target"]["target_2d_ned_m"], float(orb["radius_m"]), az, float(orb["orbit_z_ned_m"]))
    off = spec["formation"]["slot_offsets_ned_m"][name]
    pos = [center[i] + float(off[i]) for i in range(3)]
    return np.array(pos, dtype=float), float(spec["formation"]["fixed_yaw_deg"])


def overview_camera_spec(spec: dict) -> dict:
    ov = spec["overview_camera"]
    eye, look = list(ov["eye_ned_m"]), list(ov["look_ned_m"])
    dx, dy, dz = (v - p for p, v in zip(eye, look))
    pitch = -math.atan2(dz, math.hypot(dx, dy))
    yaw = math.atan2(dy, dx)
    cy, sy = math.cos(yaw / 2.0), math.sin(yaw / 2.0)
    cp, sp = math.cos(pitch / 2.0), math.sin(pitch / 2.0)
    return {
        "position_world_ned_m": eye,
        "quaternion_xyzw": [-sy * sp, cy * sp, sy * cp, cy * cp],
        "hfov_deg": float(ov["hfov_deg"]),
        "size_px": list(ov["size_px"]),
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


def command_fleet(client, spec: dict, agents: dict, t: float) -> None:
    """Closed-loop feedforward + PD velocity & yaw tracker driving 3 UnrealZoo drones."""
    for name in spec["names"]:
        pos_ue = np.array(agents[name]["position_ue_cm"], dtype=float)
        vel_ned = agents[name]["velocity_world_ned_mps"]
        vel_ue = np.array([vel_ned[0] * 100.0, vel_ned[1] * 100.0, -vel_ned[2] * 100.0], dtype=float)

        tgt_now_ned, desired_yaw = reference_pose(spec, name, t)
        tgt_next_ned, desired_yaw_next = reference_pose(spec, name, t + STEP)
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


def trajectory_label_at(spec: dict, t: float, *, hold_s: float = 0.0, done: bool = False) -> tuple[str, tuple[int, int, int], str]:
    hold_target = float(spec["criteria"]["min_hold_duration_s"])
    if done and hold_s > 0.0:
        return f"TERMINAL HOLD {hold_s:04.2f}s / {hold_target:.1f}s", (52, 211, 153), "terminal_hover_hold"
    if t <= ORBIT_START_S:
        return "1. INITIAL RIGID FORMATION", (102, 209, 255), "initial_formation_ready"
    if t <= ORBIT_END_S:
        prog = orbit_progress_deg(spec, t)
        ms = "orbit_45deg" if prog < 45.0 else ("orbit_90deg" if prog < 90.0 else "terminal_hover_hold")
        return f"2. CW FORMATION ORBIT ({prog:05.1f} / {spec['orbit']['target_angle_deg']:.0f} deg)", (255, 222, 87), ms
    return "3. TERMINAL HOVER HOLD", (52, 211, 153), "terminal_hover_hold"


def _draw_minimap(canvas: np.ndarray, spec: dict, agents: dict, trails_xy: dict, x0: int, y0: int, w: int, h: int) -> None:
    cv2.rectangle(canvas, (x0, y0), (x0 + w, y0 + h), (22, 27, 35), -1)
    cv2.rectangle(canvas, (x0, y0), (x0 + w, y0 + h), (52, 62, 78), 1)
    font = cv2.FONT_HERSHEY_SIMPLEX
    cv2.putText(canvas, "TOP-DOWN XY CW ORBIT (+X EAST ->, +Y DOWN)", (x0 + 10, y0 + 19), font, 0.39, (176, 188, 204), 1, cv2.LINE_AA)

    t2d = spec["target"]["target_2d_ned_m"]
    r_orb = float(spec["orbit"]["radius_m"])
    pad_l, pad_r, pad_t, pad_b = 18, 18, 28, 14
    scale = min((w - pad_l - pad_r) / 26.0, (h - pad_t - pad_b) / 36.0)
    cx = x0 + pad_l + 6.0 * scale
    cy = y0 + pad_t + 0.5 * (h - pad_t - pad_b)

    def to_px(wx: float, wy: float) -> tuple[int, int]:
        return int(round(cx + (wx - t2d[0]) * scale)), int(round(cy + (wy - t2d[1]) * scale))

    arc_pts = []
    a0 = int(round(spec["orbit"]["start_az_ned_deg"]))
    a1 = int(round(spec["orbit"]["end_az_ned_deg"]))
    for deg in range(a0, a1 + 1, 4):
        rad = math.radians(deg)
        arc_pts.append(to_px(t2d[0] + r_orb * math.cos(rad), t2d[1] + r_orb * math.sin(rad)))
    cv2.polylines(canvas, [np.array(arc_pts, dtype=np.int32)], False, (74, 92, 118), 2, cv2.LINE_AA)

    b_px = to_px(t2d[0], t2d[1])
    cv2.circle(canvas, b_px, max(4, int(round(3.0 * scale))), (113, 113, 248), 2, cv2.LINE_AA)
    cv2.circle(canvas, b_px, 4, (113, 113, 248), -1, cv2.LINE_AA)
    cv2.putText(canvas, "BARN", (b_px[0] - 18, b_px[1] - 10), font, 0.36, (165, 165, 252), 1, cv2.LINE_AA)

    for n in spec["names"]:
        pts_list = trails_xy.get(n, [])
        if len(pts_list) >= 2:
            pts = np.array([to_px(px, py) for px, py in pts_list], dtype=np.int32)
            cv2.polylines(canvas, [pts], False, DRONE_COLORS_BGR[n], 1, cv2.LINE_AA)

    live_pts = [to_px(*agents[n]["position_world_ned_m"][:2]) for n in spec["names"]]
    cv2.polylines(canvas, [np.array(live_pts, dtype=np.int32)], False, (226, 232, 240), 2, cv2.LINE_AA)
    for n, pt in zip(spec["names"], live_pts):
        cv2.circle(canvas, pt, 5, DRONE_COLORS_BGR[n], -1, cv2.LINE_AA)
        cv2.putText(canvas, n[-1], (pt[0] + 6, pt[1] + 12), font, 0.36, DRONE_COLORS_BGR[n], 1, cv2.LINE_AA)


def render_demo_frame(
    images_bgr: dict,
    spec: dict,
    agents: dict,
    elapsed: float,
    reached_phases: dict,
    *,
    cum_orbit_deg: float,
    cum_reverse_deg: float,
    hold_s: float,
    trails_xy: dict,
) -> np.ndarray:
    canvas = np.full((DEMO_H, DEMO_W, 3), [18, 22, 28], np.uint8)
    font = cv2.FONT_HERSHEY_SIMPLEX
    c = spec["criteria"]
    phase_order = spec["phase_order"]
    all_done = len(reached_phases) == len(phase_order)
    status_text, status_color, active_ms = trajectory_label_at(spec, elapsed, hold_s=hold_s, done=all_done)

    cv2.rectangle(canvas, (0, 0), (1920, 44), (26, 32, 42), -1)
    cv2.putText(canvas, "COFLY-S  |  L1-3b RIGID FORMATION CW ORBIT (SNOW VILLAGE BARN)", (20, 30), font, 0.62, (242, 245, 248), 2, cv2.LINE_AA)
    cv2.putText(canvas, status_text, (1120, 30), font, 0.58, status_color, 2, cv2.LINE_AA)
    cv2.putText(canvas, f"t = {elapsed:05.2f} s", (1745, 30), font, 0.64, (226, 232, 240), 2, cv2.LINE_AA)

    ov = images_bgr["overview"]
    if ov.shape[:2] != (720, 1280):
        ov = cv2.resize(ov, (1280, 720), interpolation=cv2.INTER_AREA)
    canvas[44:764, 0:1280] = ov
    cv2.rectangle(canvas, (14, 56), (620, 88), (18, 22, 28), -1)
    cv2.putText(canvas, "OVERVIEW  /  POSTSOVIET_VILLAGE ROADSIDE BARN  3-DRONE ABREAST", (24, 79), font, 0.46, (235, 240, 245), 1, cv2.LINE_AA)

    cv2.line(canvas, (1280, 44), (1280, 1080), (48, 58, 72), 2)
    fm = frame_metrics(spec, agents)
    for idx, name in enumerate(spec["names"]):
        y0 = 44 + idx * 280
        accent = DRONE_COLORS_BGR[name]
        role = spec["roles"][name].upper()
        cv2.rectangle(canvas, (1280, y0), (1920, y0 + 28), (26, 32, 42), -1)
        cv2.rectangle(canvas, (1280, y0), (1286, y0 + 28), accent, -1)
        cv2.putText(canvas, f"{name}  /  {role} (FPV -18d)", (1296, y0 + 20), font, 0.50, accent, 1, cv2.LINE_AA)
        fpv = cv2.resize(images_bgr[name], (384, 216), interpolation=cv2.INTER_AREA)
        canvas[y0 + 34:y0 + 250, 1286:1670] = fpv
        cv2.rectangle(canvas, (1676, y0 + 34), (1914, y0 + 250), (22, 27, 35), -1)
        slot_err = fm["slot_errors_m"][name]
        yaw_err = fm["heading_errors_deg"][name]
        spd = fm["speeds_mps"][name]
        z_err = fm["z_errors_m"][name]
        col_flag = agents[name]["collision"]
        strip = [
            (f"Slot Err: {slot_err:.3f}m", (52, 211, 153) if slot_err <= c["max_slot_error_m"] else (113, 113, 248)),
            (f"Yaw Err:  {yaw_err:.2f}d", (52, 211, 153) if yaw_err <= c["max_heading_error_deg"] else (102, 209, 255)),
            (f"Speed:    {spd:4.2f}m/s", (203, 213, 225)),
            (f"Z Err:    {z_err:.3f}m", accent),
            (f"Col:      {'YES' if col_flag else '0'}", (113, 113, 248) if col_flag else (52, 211, 153)),
        ]
        for r_idx, (txt, col) in enumerate(strip):
            cv2.putText(canvas, txt, (1686, y0 + 68 + r_idx * 38), font, 0.46, col, 1, cv2.LINE_AA)

    cv2.line(canvas, (0, 764), (1280, 764), (48, 58, 72), 2)
    pill_specs = (
        ("initial_formation_ready", "1. FORMATION READY"),
        ("orbit_45deg", "2. 45 DEG BASELINE"),
        ("orbit_90deg", "3. >=90 DEG ORBIT"),
        ("terminal_hover_hold", "4. HOVER HOLD >=1s"),
    )
    pill_w = 298
    for idx, (key, title) in enumerate(pill_specs):
        px, py = 18 + idx * (pill_w + 14), 776
        done = key in reached_phases
        active = (not done) and (active_ms == key)
        bg = (24, 62, 50) if done else ((58, 48, 24) if active else (26, 32, 42))
        border = (52, 211, 153) if done else ((102, 209, 255) if active else (56, 66, 82))
        cv2.rectangle(canvas, (px, py), (px + pill_w, py + 48), bg, -1)
        cv2.rectangle(canvas, (px, py), (px + pill_w, py + 48), border, 2)
        tag = f"OK {reached_phases[key]['t_s']:.1f}s" if done else ("ACTIVE" if active else "WAIT")
        cv2.putText(canvas, title, (px + 10, py + 21), font, 0.45, (240, 244, 248), 1, cv2.LINE_AA)
        cv2.putText(canvas, tag, (px + 10, py + 40), font, 0.40, border, 1, cv2.LINE_AA)

    _draw_minimap(canvas, spec, agents, trails_xy, 18, 836, 460, 230)

    cv2.rectangle(canvas, (494, 836), (1264, 1066), (26, 32, 42), -1)
    cv2.rectangle(canvas, (494, 836), (1264, 840), (255, 222, 87), -1)
    d12, d23 = fm["adjacent_spacings_m"]
    air_col = any(agents[n]["collision"] for n in spec["names"])
    info_lines = [
        ("RIGID FORMATION & CW ORBIT TELEMETRY", (255, 222, 87), 0.54, 2),
        (f"CW Orbit: {cum_orbit_deg:5.1f}d (min >= 90d)   |   Cum Backtrack: {cum_reverse_deg:4.2f}d", (226, 232, 240), 0.45, 1),
        (f"Centroid R: {fm['centroid_radius_m']:5.2f}m (R Err {fm['radial_error_m']:.3f}m <= {c['max_radial_error_m']:.2f}m)", (226, 232, 240), 0.45, 1),
        (f"Spacing: [{d12:.2f}, {d23:.2f}]m   |   Max Slot Err: {fm['max_slot_error_m']:.3f}m", (203, 213, 225), 0.45, 1),
        (f"Min Sep: {fm['min_pair_m']:.2f}m (>= 2.0m)   |   Collisions: {'YES' if air_col else '0'}",
         (52, 211, 153) if (fm["min_pair_m"] >= c["min_separation_m"] and not air_col) else (113, 113, 248), 0.46, 1),
    ]
    for idx, (text, col, scale, thick) in enumerate(info_lines):
        cv2.putText(canvas, text, (510, 872 + idx * 41), font, scale, col, thick, cv2.LINE_AA)

    cv2.line(canvas, (1280, 892), (1920, 892), (48, 58, 72), 2)
    cv2.rectangle(canvas, (1296, 906), (1904, 1066), (26, 32, 42), -1)
    cv2.rectangle(canvas, (1296, 906), (1904, 910), (52, 211, 153), -1)
    summary = [
        (f"TASK: {spec['task_id']} ({len(reached_phases)}/{len(phase_order)} MILESTONES)", (52, 211, 153), 0.50, 2),
        ("Scene: PostSoviet_Village (UE 5.7)  |  3 Drones Abreast", (203, 213, 225), 0.42, 1),
        (f"Target: Roadside Barn  |  R={spec['orbit']['radius_m']:.1f}m  Zup={-spec['orbit']['orbit_z_ned_m']:.1f}m", (203, 213, 225), 0.42, 1),
        (f"Terminal Hold: {hold_s:.2f}s / {c['min_hold_duration_s']:.1f}s  |  Clockwise >= 90 deg", status_color, 0.43, 1),
    ]
    for idx, (text, col, scale, thick) in enumerate(summary):
        cv2.putText(canvas, text, (1310, 942 + idx * 34), font, scale, col, thick, cv2.LINE_AA)
    return canvas
