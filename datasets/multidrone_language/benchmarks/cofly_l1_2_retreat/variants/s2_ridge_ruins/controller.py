"""Role-agnostic radial retreat planner, UnrealZoo velocity tracker, and 1080p HUD for CoFly-S L1-2 S2 (AncientRuins)."""
from __future__ import annotations

from fractions import Fraction
import math
from pathlib import Path

import av
import cv2
import numpy as np

from evaluator import (
    body_slot_to_ned,
    ned_m_to_ue_cm,
    radial_center_ned,
    wrap,
    yaw_quat,
)

HZ = 10
STEP = 1.0 / HZ
STEP_TICKS = 6
MAX_SPEED_MPS = 5.0

T_INIT_HOLD = 0.60
T_RETREAT_DUR = 8.00
T_FINAL_HOLD = 2.60
TOTAL_MOTION_S = T_INIT_HOLD + T_RETREAT_DUR + T_FINAL_HOLD

DRONE_COLORS_BGR = {
    "Drone1": (255, 222, 87),
    "Drone2": (153, 211, 52),
    "Drone3": (102, 209, 255),
}


class DemoVideoWriter:
    """Encode 1920x1080 H.264 MP4 with +faststart and monotonic simulation PTS."""

    def __init__(self, path: Path, *, width: int = 1920, height: int = 1080, nominal_hz: int = HZ):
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
        self.count = 0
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
        self.count += 1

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
    u = min(1.0, max(0.0, float(u)))
    return u * u * u * (10.0 - 15.0 * u + 6.0 * u * u)


def reference_pose(spec: dict, name: str, t_s: float) -> tuple[np.ndarray, float, str]:
    p_cfg = spec["parameters"]
    t2d = spec["target"]["target_2d_ned_m"]
    u_ret = spec["site"]["retreat_unit_xy"]
    gz = spec["site"]["ground_z_ned_m"]
    agl = float(p_cfg["cruise_agl_m"])
    d0 = float(p_cfg["initial_radial_dist_m"])
    d1 = float(p_cfg["terminal_radial_dist_m"])
    yaw = float(spec["site"]["heading_deg"])
    slot = spec["formation"]["slots_body_m"][name]

    if t_s <= T_INIT_HOLD:
        d = d0
        stage = "1. INITIAL ABREAST HOLD"
    elif t_s <= T_INIT_HOLD + T_RETREAT_DUR:
        u = _min_jerk((t_s - T_INIT_HOLD) / T_RETREAT_DUR)
        d = d0 + u * (d1 - d0)
        stage = "2. RADIAL RETREAT"
    else:
        d = d1
        stage = "3. TERMINAL RETREAT HOLD"

    center = radial_center_ned(t2d, u_ret, gz, d, agl)
    pos = body_slot_to_ned(center, yaw, slot)
    return np.array(pos, dtype=float), yaw, stage


def overview_camera_spec(spec: dict) -> dict:
    ov = spec["overview_camera"]
    eye = list(ov["eye_ned_m"])
    look = list(ov["look_ned_m"])
    dx, dy, dz = (b - a for a, b in zip(eye, look))
    yaw = math.degrees(math.atan2(dy, dx))
    pitch = -math.degrees(math.atan2(dz, math.hypot(dx, dy)))
    return {
        "position_world_ned_m": eye,
        "quaternion_xyzw": yaw_quat(yaw, pitch),
        "hfov_deg": float(ov["hfov_deg"]),
        "size_px": list(ov["size_px"]),
    }


def simulate_reference_trajectory(spec: dict, *, dt_s: float = STEP) -> list[dict]:
    names = list(spec["names"])
    cam_cfg = spec["camera_mount"]
    zero_ns = 1_000_000_000_000
    step_ns = round(dt_s * 1e9)
    n_steps = int(round(TOTAL_MOTION_S / dt_s)) + 1

    frames: list[dict] = []
    for i in range(n_steps):
        t = i * dt_s
        stamp = zero_ns + i * step_ns
        agents = {}
        for n in names:
            pos, yaw, _ = reference_pose(spec, n, t)
            if i == 0 or t >= T_INIT_HOLD + T_RETREAT_DUR + 0.05:
                vel = [0.0, 0.0, 0.0]
            else:
                nxt, _, _ = reference_pose(spec, n, t + dt_s)
                vel = ((nxt - pos) / dt_s).tolist()
            p_list = pos.tolist()
            agents[n] = {
                "position_world_ned_m": p_list,
                "velocity_world_ned_mps": vel,
                "quaternion_xyzw": yaw_quat(yaw, 0.0),
                "collision": False,
                "camera": {
                    "position_world_ned_m": p_list,
                    "quaternion_xyzw": yaw_quat(yaw, float(cam_cfg["pitch_deg"])),
                    "hfov_deg": float(cam_cfg["hfov_deg"]),
                    "size_px": list(cam_cfg["size_px"]),
                    "simulation_timestamp_ns": stamp,
                },
            }
        frames.append({"frame": i, "simulation_timestamp_ns": stamp, "t_s": t, "agents": agents})
    return frames


def command_drones(client, spec: dict, agents: dict, t_s: float) -> None:
    for name in spec["names"]:
        pos_ue = np.array(agents[name]["position_ue_cm"], dtype=float)
        vel_ned = agents[name]["velocity_world_ned_mps"]
        vel_ue = np.array([vel_ned[0] * 100.0, vel_ned[1] * 100.0, -vel_ned[2] * 100.0], dtype=float)

        tgt_now_ned, desired_yaw, _ = reference_pose(spec, name, t_s + 0.5 * STEP)
        tgt_next_ned, desired_yaw_next, _ = reference_pose(spec, name, t_s + 1.5 * STEP)
        tgt_now = np.array(ned_m_to_ue_cm(tgt_now_ned), dtype=float)
        tgt_next = np.array(ned_m_to_ue_cm(tgt_next_ned), dtype=float)
        ff_ue = (tgt_next - tgt_now) / STEP
        err_ue = tgt_now - pos_ue
        v_cmd_ue = ff_ue + 2.6 * err_ue - 0.18 * vel_ue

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


def _draw_minimap(canvas, spec: dict, agents: dict, trails_xy: dict, x0: int, y0: int, w: int, h: int) -> None:
    cv2.rectangle(canvas, (x0, y0), (x0 + w, y0 + h), (22, 27, 35), -1)
    cv2.rectangle(canvas, (x0, y0), (x0 + w, y0 + h), (52, 62, 78), 1)
    font = cv2.FONT_HERSHEY_SIMPLEX
    cv2.putText(canvas, "ANCIENT RUINS XY MINI-MAP (+Y NORTH ^, +X EAST ->)", (x0 + 10, y0 + 19),
                font, 0.36, (176, 188, 204), 1, cv2.LINE_AA)

    pad_l, pad_r, pad_t, pad_b = 18, 18, 26, 12
    x_min, x_max = -82.0, -44.0
    y_min, y_max = 0.0, 20.0
    scale = min((w - pad_l - pad_r) / (x_max - x_min), (h - pad_t - pad_b) / (y_max - y_min))
    ox = x0 + pad_l + 0.5 * (w - pad_l - pad_r) - 0.5 * (x_min + x_max) * scale
    oy = y0 + pad_t + 0.5 * (h - pad_t - pad_b) + 0.5 * (y_min + y_max) * scale

    def to_px(wx: float, wy: float) -> tuple[int, int]:
        return int(round(ox + wx * scale)), int(round(oy - wy * scale))

    t2d = spec["target"]["target_2d_ned_m"]
    t_px = to_px(t2d[0], t2d[1])
    cv2.circle(canvas, t_px, 6, (102, 209, 255), -1, cv2.LINE_AA)
    cv2.putText(canvas, "ARCH", (t_px[0] + 6, t_px[1] + 4), font, 0.33, (102, 209, 255), 1, cv2.LINE_AA)

    u_ret = spec["site"]["retreat_unit_xy"]
    p_start = to_px(t2d[0] + 10.0 * u_ret[0], t2d[1] + 10.0 * u_ret[1])
    p_end = to_px(t2d[0] + 25.0 * u_ret[0], t2d[1] + 25.0 * u_ret[1])
    cv2.line(canvas, p_start, p_end, (70, 90, 110), 2, cv2.LINE_AA)

    for n in spec["names"]:
        pts_list = trails_xy.get(n, [])
        col = DRONE_COLORS_BGR.get(n, (226, 232, 240))
        if len(pts_list) >= 2:
            pts = np.array([to_px(px, py) for px, py in pts_list], dtype=np.int32)
            cv2.polylines(canvas, [pts], False, col, 1, cv2.LINE_AA)
        pt = to_px(*agents[n]["position_world_ned_m"][:2])
        cv2.circle(canvas, pt, 4, col, -1, cv2.LINE_AA)
        cv2.putText(canvas, f"D{n[-1]}", (pt[0] + 5, pt[1] + 9), font, 0.33, col, 1, cv2.LINE_AA)


def render_demo_frame(
    images_bgr: dict,
    spec: dict,
    agents: dict,
    elapsed: float,
    milestones: dict,
    *,
    geom: dict,
    hold_s: float,
    trails_xy: dict,
) -> np.ndarray:
    canvas = np.full((1080, 1920, 3), [18, 22, 28], np.uint8)
    font = cv2.FONT_HERSHEY_SIMPLEX
    c = spec["criteria"]

    if "terminal_retreat_hold" in milestones:
        status_text = f"4. TERMINAL RETREAT HOLD COMPLETE ({hold_s:04.2f}s / {c['joint_hold_s']:.1f}s)"
        status_color = (52, 211, 153)
    elif "retreat_distance_reached" in milestones:
        status_text = f"3. TERMINAL HOLD {hold_s:04.2f}s / {c['joint_hold_s']:.1f}s"
        status_color = (52, 211, 153)
    elif "radial_retreat_progress" in milestones:
        status_text = "2. RADIAL FORMATION RETREAT (-15m)"
        status_color = (255, 222, 87)
    else:
        status_text = "1. INITIAL ABREAST STAGING"
        status_color = (102, 209, 255)

    cv2.rectangle(canvas, (0, 0), (1920, 44), (26, 32, 42), -1)
    cv2.putText(canvas, "COFLY-S  |  L1-2 S2 RADIAL FORMATION RETREAT (ANCIENT RUINS STONE ARCH)", (20, 30),
                font, 0.58, (242, 245, 248), 2, cv2.LINE_AA)
    cv2.putText(canvas, status_text, (1080, 30), font, 0.54, status_color, 2, cv2.LINE_AA)
    cv2.putText(canvas, f"t = {elapsed:05.2f} s", (1745, 30), font, 0.65, (226, 232, 240), 2, cv2.LINE_AA)

    ov = images_bgr["overview"]
    if ov.shape[:2] != (720, 1280):
        ov = cv2.resize(ov, (1280, 720), interpolation=cv2.INTER_AREA)
    canvas[44:764, 0:1280] = ov
    cv2.rectangle(canvas, (14, 56), (560, 88), (18, 22, 28), -1)
    cv2.putText(canvas, "OVERVIEW  /  HILLTOP STONE ARCH + WEST COURTYARD RETREAT", (24, 79),
                font, 0.44, (235, 240, 245), 1, cv2.LINE_AA)

    cv2.line(canvas, (1280, 44), (1280, 1080), (48, 58, 72), 2)
    for idx, name in enumerate(spec["names"]):
        y0 = 44 + idx * 290
        accent = DRONE_COLORS_BGR.get(name, (226, 232, 240))
        _, _, stage = reference_pose(spec, name, elapsed)
        cv2.rectangle(canvas, (1280, y0), (1920, y0 + 26), (26, 32, 42), -1)
        cv2.rectangle(canvas, (1280, y0), (1286, y0 + 26), accent, -1)
        cv2.putText(canvas, f"{name}  |  {stage}", (1296, y0 + 18), font, 0.44, accent, 1, cv2.LINE_AA)

        fpv = cv2.resize(images_bgr[name], (384, 216), interpolation=cv2.INTER_AREA)
        canvas[y0 + 30:y0 + 246, 1290:1674] = fpv
        cv2.rectangle(canvas, (1682, y0 + 30), (1910, y0 + 246), (22, 27, 35), -1)

        spd = geom["speeds_mps"][name]
        agl = geom["agls_m"][name]
        yaw_e = geom["heading_errors_deg"][name]
        slot_e = geom["slot_errors_m"][name]
        in_f = geom["target_in_frame"][name]
        col_flag = agents[name]["collision"]
        strip = [
            (f"Spd:   {spd:4.2f} m/s", (203, 213, 225)),
            (f"AGL:   {agl:4.2f} m", (203, 213, 225)),
            (f"SlotE: {slot_e:4.2f} m", (52, 211, 153) if slot_e <= c["max_slot_error_m"] else (113, 113, 248)),
            (f"YawE:  {yaw_e:4.1f} deg", (52, 211, 153) if yaw_e <= c["heading_error_deg"] else (113, 113, 248)),
            (f"Arch:  {'IN FRAME' if in_f else 'OUT'}  Col:{'Y' if col_flag else '0'}", (52, 211, 153) if (in_f and not col_flag) else (102, 209, 255)),
        ]
        for r_idx, (txt, col) in enumerate(strip):
            cv2.putText(canvas, txt, (1690, y0 + 62 + r_idx * 38), font, 0.41, col, 1, cv2.LINE_AA)

    cv2.line(canvas, (0, 764), (1280, 764), (48, 58, 72), 2)
    pill_specs = (
        ("initial_formation", "1. INITIAL ABREAST"),
        ("radial_retreat_progress", "2. HALFWAY (+7.5m)"),
        ("retreat_distance_reached", "3. TARGET (+15m)"),
        ("terminal_retreat_hold", "4. HOLD >=2.0s"),
    )
    pill_w = 302
    for idx, (key, title) in enumerate(pill_specs):
        px = 16 + idx * (pill_w + 13)
        py = 774
        done = key in milestones
        bg = (24, 62, 50) if done else (26, 32, 42)
        border = (52, 211, 153) if done else (56, 66, 82)
        cv2.rectangle(canvas, (px, py), (px + pill_w, py + 48), bg, -1)
        cv2.rectangle(canvas, (px, py), (px + pill_w, py + 48), border, 2)
        tag = f"OK {milestones[key].get('t_s', 0.0):.2f}s" if done else "PENDING"
        cv2.putText(canvas, title, (px + 10, py + 20), font, 0.42, (240, 244, 248), 1, cv2.LINE_AA)
        cv2.putText(canvas, tag, (px + 10, py + 39), font, 0.37, border, 1, cv2.LINE_AA)

    _draw_minimap(canvas, spec, agents, trails_xy, 16, 832, 460, 236)

    cv2.rectangle(canvas, (492, 832), (1264, 1068), (26, 32, 42), -1)
    cv2.rectangle(canvas, (492, 832), (1264, 836), (255, 222, 87), -1)
    air_col = any(agents[n]["collision"] for n in spec["names"])
    info_lines = [
        ("RADIAL FORMATION RETREAT TELEMETRY", (255, 222, 87), 0.50, 2),
        (f"Radial Dist: {geom['radial_dist_m']:5.2f} m  |  Retreat Inc: {geom['retreat_increment_m']:+5.2f} m (Target +15.0m)",
         (226, 232, 240), 0.40, 1),
        (f"Cross-Track Err: {geom['cross_track_error_m']:4.2f} m (<=1.0)  |  Max Slot Err: {geom['max_slot_error_m']:4.2f} m (<=0.8)",
         (52, 211, 153), 0.40, 1),
        (f"Max Heading Err: {geom['max_heading_error_deg']:4.1f} deg  |  Terminal Hold: {hold_s:4.2f}s / {c['joint_hold_s']:.1f}s",
         (203, 213, 225), 0.40, 1),
        (f"Min 3D Sep: {geom['min_pair_m']:4.2f} m (>=2.0)  |  All Arch In Frame: {geom['all_target_in_frame']}  |  Col: {'Y' if air_col else '0'}",
         (52, 211, 153) if not air_col else (113, 113, 248), 0.40, 1),
    ]
    for idx, (text, col, scale, thick) in enumerate(info_lines):
        cv2.putText(canvas, text, (506, 868 + idx * 42), font, scale, col, thick, cv2.LINE_AA)

    cv2.line(canvas, (1280, 920), (1920, 920), (48, 58, 72), 2)
    cv2.rectangle(canvas, (1296, 932), (1904, 1068), (26, 32, 42), -1)
    cv2.rectangle(canvas, (1296, 932), (1904, 936), (52, 211, 153), -1)
    summary = [
        (f"TASK: {spec['task_id']} ({len(milestones)}/4 MILESTONES)", (52, 211, 153), 0.47, 2),
        ("Scene: AncientRuins (UE 5.7) | Hilltop Stone Arch", (203, 213, 225), 0.39, 1),
        ("Role-Agnostic Abreast Retreat | +15.0m | Hold >= 2.0s", status_color, 0.39, 1),
    ]
    for idx, (text, col, scale, thick) in enumerate(summary):
        cv2.putText(canvas, text, (1310, 968 + idx * 36), font, scale, col, thick, cv2.LINE_AA)
    return canvas
