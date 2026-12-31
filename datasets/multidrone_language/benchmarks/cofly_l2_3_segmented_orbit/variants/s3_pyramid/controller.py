"""Closed-loop controller, segmented CW orbit planner, and 1080p HUD compositor for L2-3 (S3 Pyramid)."""
from fractions import Fraction
import math
from pathlib import Path
import time

import av
import cv2
import numpy as np

from evaluator import (
    NAMES,
    frame_geometry,
    inward_yaw_deg,
    ned_m_to_ue_cm,
    ring_point_ned,
    wrap_deg,
    wrap_360,
)

HZ = 10
STEP = 1.0 / HZ
STEP_TICKS = 6  # FixedFrameRate=60.0 -> 6 ticks = 0.10 s = 10 Hz
MAX_SPEED_MPS = 6.2
DEMO_W = 1920
DEMO_H = 1080

T_INIT_HOLD = 0.50
T_DEPLOY = 15.00
T_ENTRY_HOLD = 1.60
T_SWEEP = 16.00
T_SWEEP_RAMP = 3.50
T_FINAL_HOLD = 2.40

DEPLOY_END_S = T_INIT_HOLD + T_DEPLOY
SWEEP_START_S = DEPLOY_END_S + T_ENTRY_HOLD
SWEEP_END_S = SWEEP_START_S + T_SWEEP
TOTAL_MOTION_S = SWEEP_END_S + T_FINAL_HOLD

DRONE_COLORS_BGR = {
    "Drone1": (255, 222, 87),
    "Drone2": (153, 211, 52),
    "Drone3": (102, 209, 255),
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
    u = min(1.0, max(0.0, u))
    return u * u * u * (10.0 - 15.0 * u + 6.0 * u * u)


def _min_jerk_integral(u):
    u = min(1.0, max(0.0, u))
    return u * u * u * u * (2.5 - 3.0 * u + u * u)


def _sweep_angle_at(s, target_arc_deg):
    if s <= 0.0:
        return 0.0
    if s >= T_SWEEP:
        return target_arc_deg
    t_const = T_SWEEP - 2.0 * T_SWEEP_RAMP
    omega = target_arc_deg / (t_const + T_SWEEP_RAMP)
    if s < T_SWEEP_RAMP:
        return omega * T_SWEEP_RAMP * _min_jerk_integral(s / T_SWEEP_RAMP)
    if s <= T_SWEEP_RAMP + t_const:
        return omega * (0.5 * T_SWEEP_RAMP + (s - T_SWEEP_RAMP))
    rem = T_SWEEP - s
    return target_arc_deg - omega * T_SWEEP_RAMP * _min_jerk_integral(rem / T_SWEEP_RAMP)


def trajectory_state_at(t, target_arc_deg=128.0):
    if t <= T_INIT_HOLD:
        return "staging", 0.0, "1. DESERT STAGING", "initial_staging"
    if t <= DEPLOY_END_S:
        return "deploy", 0.0, "2. FLY TO START SECTORS", "sector_start_arrival"
    if t <= SWEEP_START_S:
        return "entry_hold", 0.0, "2. STABILIZE AT START SECTORS", "sector_start_arrival"
    if t <= SWEEP_END_S:
        ang = _sweep_angle_at(t - SWEEP_START_S, target_arc_deg)
        ms = "arc_mid_sweep" if ang < 120.0 else "full_coverage_and_hold"
        return "sweep", ang, f"3. CW SEGMENTED SWEEP ({ang:05.1f}/{target_arc_deg:.0f} deg)", ms
    return "hold", target_arc_deg, "4. 360 FULL COVERAGE HOLD", "full_coverage_and_hold"


def reference_pose(task, name, t):
    """Smooth 3D NED reference position and inward yaw (deg) for `name` at time `t`."""
    t2d = task["target"]["target_2d_ned_m"]
    z_ned = task["parameters"]["orbit_z_ned_m"]
    r_orb = task["parameters"]["orbit_radius_m"]
    sec = task["sectors"][name]
    r0, az0 = sec["staging_polar"]
    az_start = sec["start_az_deg"]
    target_arc = sec["target_arc_deg"]
    orbit_sign = 1.0 if sec["direction"] == "clockwise" else -1.0

    if t <= T_INIT_HOLD:
        r, az = r0, az0
    elif t <= DEPLOY_END_S:
        s = (t - T_INIT_HOLD) / T_DEPLOY
        u_r = _min_jerk(min(1.0, s / sec["r_pull_frac"]))
        u_az = _min_jerk(s)
        r = r0 + u_r * (r_orb - r0)
        d_az = az_start - az0
        az = wrap_deg(az0 + u_az * d_az)
    elif t <= SWEEP_START_S:
        r, az = r_orb, az_start
    elif t <= SWEEP_END_S:
        ang = _sweep_angle_at(t - SWEEP_START_S, target_arc)
        r, az = r_orb, wrap_deg(az_start + orbit_sign * ang)
    else:
        r, az = r_orb, wrap_deg(az_start + orbit_sign * target_arc)

    pos = ring_point_ned(t2d, r, az, z_ned)
    yaw_deg = wrap_deg(inward_yaw_deg(t2d, pos[:2]))
    return np.array(pos, dtype=float), yaw_deg


def overview_camera_spec(task):
    ov = task["overview_camera"]
    eye = list(ov["position_world_ned_m"])
    look = list(ov["look_at_world_ned_m"])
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
        yaw_err = wrap_deg(desired_yaw - float(agents[name]["yaw_deg"]))
        norm_yaw = float(np.clip(yaw_err / 32.0, -0.5, 0.5))
        client.request(f"vbp {name} set_move {norm_fwd:.4f} {norm_lat:.4f} {norm_z:.4f} {norm_yaw:.4f}")


def _draw_arc_ring(canvas, cx, cy, radius_px, start_az_deg, end_az_deg, color, thickness=4):
    if end_az_deg <= start_az_deg + 1e-3:
        return
    steps = max(4, int(math.ceil((end_az_deg - start_az_deg) / 2.5)))
    pts = []
    for k in range(steps + 1):
        az = start_az_deg + (end_az_deg - start_az_deg) * (k / steps)
        rad = math.radians(az)
        px = int(round(cx + radius_px * math.sin(rad)))
        py = int(round(cy - radius_px * math.cos(rad)))
        pts.append([px, py])
    cv2.polylines(canvas, [np.array(pts, dtype=np.int32)], False, color, thickness, cv2.LINE_AA)


def _draw_segmented_minimap(canvas, task, agents, trails_xy, per_drone_intervals, x0, y0, w, h):
    cv2.rectangle(canvas, (x0, y0), (x0 + w, y0 + h), (22, 27, 35), -1)
    cv2.rectangle(canvas, (x0, y0), (x0 + w, y0 + h), (52, 62, 78), 1)
    font = cv2.FONT_HERSHEY_SIMPLEX
    cv2.putText(canvas, "SEGMENTED ARC COVERAGE (+N UP, +E RIGHT)", (x0 + 10, y0 + 19),
                font, 0.40, (176, 188, 204), 1, cv2.LINE_AA)
    t2d = task["target"]["target_2d_ned_m"]
    r_orb = task["parameters"]["orbit_radius_m"]
    span = 26.0
    pad_t = 28
    avail_w = w - 24
    avail_h = h - pad_t - 12
    scale = min(avail_w, avail_h) / (2.0 * span)
    cx = x0 + w // 2
    cy = y0 + pad_t + avail_h // 2

    def to_px(px_m, py_m):
        return int(round(cx + (py_m - t2d[1]) * scale)), int(round(cy - (px_m - t2d[0]) * scale))

    tc_px = to_px(t2d[0], t2d[1])
    ring_px = int(round(r_orb * scale))
    cv2.circle(canvas, tc_px, ring_px, (52, 64, 80), 2, cv2.LINE_AA)

    for n in NAMES:
        col = DRONE_COLORS_BGR[n]
        for a, b in per_drone_intervals.get(n, []):
            _draw_arc_ring(canvas, tc_px[0], tc_px[1], ring_px, a, b, col, thickness=4)

    cv2.circle(canvas, tc_px, 6, (90, 90, 240), -1, cv2.LINE_AA)
    cv2.putText(canvas, "OBELISK", (tc_px[0] + 8, tc_px[1] + 4), font, 0.34, (202, 202, 254), 1, cv2.LINE_AA)

    for n in NAMES:
        pts_list = trails_xy.get(n, [])
        if len(pts_list) >= 2:
            pts = np.array([to_px(px, py) for px, py in pts_list], dtype=np.int32)
            cv2.polylines(canvas, [pts], False, DRONE_COLORS_BGR[n], 1, cv2.LINE_AA)
        pt = to_px(*agents[n]["position_world_ned_m"][:2])
        cv2.circle(canvas, pt, 5, DRONE_COLORS_BGR[n], -1, cv2.LINE_AA)
        cv2.putText(canvas, n[-1], (pt[0] + 7, pt[1] + 4), font, 0.38, DRONE_COLORS_BGR[n], 1, cv2.LINE_AA)


def render_demo_frame(images_bgr, task, agents, elapsed, reached_phases, *,
                      cum_deg, per_drone_intervals, covered_deg, gap_deg, hold_s, trails_xy, active_milestone):
    """Compose 1920x1080 BGR frame: 720p overview + 3x 400x225 FPVs + telemetry HUD."""
    canvas = np.full((DEMO_H, DEMO_W, 3), (28, 22, 18), np.uint8)
    font = cv2.FONT_HERSHEY_SIMPLEX
    _, _, seg_label, traj_ms = trajectory_state_at(elapsed, task["parameters"]["target_arc_deg"])
    banner_ms = active_milestone or traj_ms
    hold_target = task["criteria"]["joint_hold_s"]
    all_done = len(reached_phases) == len(task["phase_order"])
    status_text = (
        f"360 UNION HOLD  {hold_s:04.2f}s / {hold_target:.1f}s"
        if (all_done and hold_s > 0.0) else seg_label
    )
    status_color = (153, 211, 52) if (all_done and hold_s > 0.0) else (102, 209, 255)

    cv2.rectangle(canvas, (0, 0), (1920, 44), (42, 32, 26), -1)
    cv2.putText(canvas, "COFLY-S  |  L2-3 SEGMENTED COOPERATIVE OBELISK ORBIT",
                (20, 30), font, 0.68, (248, 245, 242), 2, cv2.LINE_AA)
    cv2.putText(canvas, status_text, (1080, 30), font, 0.60, status_color, 2, cv2.LINE_AA)
    cv2.putText(canvas, f"t = {elapsed:05.2f} s", (1745, 30), font, 0.68, (240, 232, 226), 2, cv2.LINE_AA)

    ov_img = images_bgr["overview"]
    if ov_img.shape[:2] != (720, 1280):
        ov_img = cv2.resize(ov_img, (1280, 720), interpolation=cv2.INTER_AREA)
    canvas[44:764, 0:1280] = ov_img
    cv2.rectangle(canvas, (14, 56), (570, 88), (28, 22, 18), -1)
    t2d = task["target"]["target_2d_ned_m"]
    cv2.putText(canvas, f"OVERVIEW  /  PYRAMID OBELISK ({t2d[0]:.1f}, {t2d[1]:.1f}) 3-SECTOR ORBIT",
                (24, 79), font, 0.49, (245, 240, 235), 1, cv2.LINE_AA)

    cv2.line(canvas, (1280, 44), (1280, 1080), (72, 58, 48), 2)
    geom = frame_geometry(task, agents)
    for idx, name in enumerate(NAMES):
        sec = task["sectors"][name]
        y0 = 44 + idx * 298
        col = DRONE_COLORS_BGR[name]
        cv2.rectangle(canvas, (1280, y0), (1920, y0 + 28), (42, 32, 26), -1)
        cv2.rectangle(canvas, (1280, y0), (1287, y0 + 28), col, -1)
        cv2.putText(canvas, f"{name}  |  SECTOR {sec['start_az_deg']:.0f}->{sec['end_az_deg']:.0f} deg (CW 128d)",
                    (1296, y0 + 20), font, 0.45, col, 1, cv2.LINE_AA)

        fpv = cv2.resize(images_bgr[name], (400, 225), interpolation=cv2.INTER_AREA)
        canvas[y0 + 36:y0 + 261, 1294:1694] = fpv
        cv2.rectangle(canvas, (1694, y0 + 36), (1920, y0 + 261), (35, 27, 22), -1)

        r_now = geom["radii_m"][name]
        az_now = geom["azimuths_deg"][name]
        z_now = agents[name]["position_world_ned_m"][2]
        agl = geom["agls_m"][name]
        spd = geom["speeds_mps"][name]
        yaw_e = geom["heading_errors_deg"][name]
        arc_done = cum_deg[name]
        in_f = geom["target_in_frame"][name]
        air_c = agents[name]["collision"] and agl > task["criteria"]["ground_contact_margin_m"]

        strip = [
            (f"Arc: {arc_done:5.1f} / {sec['target_arc_deg']:.0f}d", col),
            (f"R: {r_now:5.2f}m (e={abs(r_now - task['parameters']['orbit_radius_m']):.2f})", (240, 232, 226)),
            (f"Az:{az_now:5.1f}d {spd:4.2f}m/s", (225, 213, 203)),
            (f"Z:{z_now:6.2f} AGL:{agl:4.1f}", (225, 213, 203)),
            (f"YawE:{yaw_e:4.1f}d {'IN' if in_f else 'OUT'}", (153, 211, 52) if (yaw_e <= 15.0 and in_f) else (102, 209, 255)),
            (f"Col: {'YES' if air_c else '0'}", (113, 113, 248) if air_c else (153, 211, 52)),
        ]
        for r_i, (txt, c_txt) in enumerate(strip):
            cv2.putText(canvas, txt, (1706, y0 + 64 + r_i * 34), font, 0.43, c_txt, 1, cv2.LINE_AA)

    cv2.line(canvas, (0, 764), (1280, 764), (72, 58, 48), 2)
    pill_defs = (
        ("initial_staging", "1. DESERT STAGING"),
        ("sector_start_arrival", "2. START SECTORS"),
        ("arc_mid_sweep", "3. ARC SWEEP"),
        ("full_coverage_and_hold", "4. 360 UNION+HOLD"),
    )
    pill_w = 304
    for idx, (key, title) in enumerate(pill_defs):
        px = 16 + idx * (pill_w + 10)
        py = 776
        done = key in reached_phases
        active = (not done) and (banner_ms == key)
        bg = (50, 62, 24) if done else ((24, 48, 58) if active else (42, 32, 26))
        border = (153, 211, 52) if done else ((102, 209, 255) if active else (82, 66, 56))
        cv2.rectangle(canvas, (px, py), (px + pill_w, py + 46), bg, -1)
        cv2.rectangle(canvas, (px, py), (px + pill_w, py + 46), border, 2)
        tag = f"OK {reached_phases[key]['t_s']:.1f}s" if done else ("ACTIVE" if active else "WAIT")
        cv2.putText(canvas, title, (px + 12, py + 20), font, 0.46, (248, 244, 240), 1, cv2.LINE_AA)
        cv2.putText(canvas, tag, (px + 12, py + 39), font, 0.42, border, 1, cv2.LINE_AA)

    _draw_segmented_minimap(canvas, task, agents, trails_xy, per_drone_intervals, 16, 834, 464, 232)

    cv2.rectangle(canvas, (494, 834), (1266, 1066), (42, 32, 26), -1)
    cv2.rectangle(canvas, (494, 834), (1266, 838), (255, 222, 87), -1)
    airborne_col = any(agents[n]["collision"] and geom["agls_m"][n] > task["criteria"]["ground_contact_margin_m"] for n in NAMES)
    r_target = task["parameters"]["orbit_radius_m"]
    z_target = task["parameters"]["orbit_z_ned_m"]
    r_err = geom["max_radius_error_m"]
    z_err = geom["max_z_error_m"]
    all_seen = geom["all_target_in_frame"]
    info_lines = [
        ("SEGMENTED COOPERATIVE COVERAGE TELEMETRY", (255, 222, 87), 0.50, 2),
        (f"Union Coverage: {covered_deg:5.1f} / 360.0 deg  |  Uncovered Gap: {gap_deg:5.1f} deg",
         (153, 211, 52) if gap_deg <= 0.05 else (102, 209, 255), 0.46, 1),
        (f"Swept Arcs: D1:{cum_deg['Drone1']:.1f}d  D2:{cum_deg['Drone2']:.1f}d  D3:{cum_deg['Drone3']:.1f}d (req >= 90d each)",
         (240, 232, 226), 0.44, 1),
        (f"Max R Err: {r_err:.2f}m  |  Max Z Err: {z_err:.2f}m  |  Obelisk in FPVs: {'YES' if all_seen else 'PARTIAL'}",
         (153, 211, 52) if (all_seen and r_err <= 0.65) else (102, 209, 255), 0.44, 1),
        (f"Min Sep: {geom['min_pair_m']:.2f} m (lim >= 2.5m)   |   Airborne Collisions: {'YES' if airborne_col else '0'}",
         (153, 211, 52) if (geom["min_pair_m"] >= task["criteria"]["min_separation_m"] and not airborne_col)
         else (113, 113, 248), 0.46, 1),
    ]
    for idx, (text, col, scale, thick) in enumerate(info_lines):
        cv2.putText(canvas, text, (510, 872 + idx * 41), font, scale, col, thick, cv2.LINE_AA)

    cv2.line(canvas, (1280, 938), (1920, 938), (72, 58, 48), 2)
    cv2.rectangle(canvas, (1296, 948), (1904, 1068), (42, 32, 26), -1)
    cv2.rectangle(canvas, (1296, 948), (1904, 952), (153, 211, 52), -1)
    summary = [
        (f"TASK: {task['id']} ({task['level']})  |  {len(reached_phases)}/{len(task['phase_order'])} MILESTONES",
         (153, 211, 52), 0.50, 2),
        (f"Pyramid Obelisk ({t2d[0]:.1f}, {t2d[1]:.1f})  |  R={r_target:.1f}m  Z={z_target:.1f}m",
         (225, 213, 203), 0.43, 1),
        (f"Endpoint Hold: {hold_s:.2f}s / {hold_target:.1f}s   |   3-Drone Segmented Orbit",
         status_color, 0.44, 1),
    ]
    for idx, (text, col, scale, thick) in enumerate(summary):
        cv2.putText(canvas, text, (1310, 982 + idx * 33), font, scale, col, thick, cv2.LINE_AA)
    return canvas
