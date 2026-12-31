"""Closed-loop UnrealZoo controller, real FOV marker tracker, and 1080p HUD composer for L2-11 S3 (Pyramid)."""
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
    SCOUT_NAME,
    VERIFIER_NAME,
    derive_verify_station,
    euler_zyx_to_quat,
    inward_yaw_deg,
    ned_m_to_ue_cm,
    polar_from_target,
    ring_point_ned,
    wrap_deg,
)

HZ = 10
STEP = 1.0 / HZ
STEP_TICKS = 6  # FixedFrameRate=60.0 -> 6 ticks = 0.10 s = 10 Hz
DEMO_W = 1920
DEMO_H = 1080
MAX_SPEED_MPS = 5.2

T_INIT_HOLD = 0.60
T_DEPLOY = 4.00
T_ENTRY_HOLD = 1.20
T_ORBIT = 24.00
T_ORBIT_RAMP = 4.00
T_VERIFY_TRANSIT = 5.50
T_FINAL_HOLD = 2.40

DEPLOY_END_S = T_INIT_HOLD + T_DEPLOY
ORBIT_START_S = DEPLOY_END_S + T_ENTRY_HOLD
ORBIT_END_S = ORBIT_START_S + T_ORBIT
TOTAL_MOTION_S = ORBIT_END_S + T_FINAL_HOLD

DRONE_COLORS_BGR = {
    SCOUT_NAME: (255, 222, 87),     # Cyan-Blue
    VERIFIER_NAME: (153, 211, 52),  # Emerald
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
        frame = av.VideoFrame.from_ndarray(np.ascontiguousarray(rgb), format="rgb24")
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


def _min_jerk_integral(u):
    u = min(1.0, max(0.0, float(u)))
    return u * u * u * u * (2.5 - 3.0 * u + u * u)


def _sweep_angle_at(s, target_arc_deg):
    if s <= 0.0:
        return 0.0
    if s >= T_ORBIT:
        return target_arc_deg
    t_const = T_ORBIT - 2.0 * T_ORBIT_RAMP
    omega = target_arc_deg / (t_const + T_ORBIT_RAMP)
    if s < T_ORBIT_RAMP:
        return omega * T_ORBIT_RAMP * _min_jerk_integral(s / T_ORBIT_RAMP)
    if s <= T_ORBIT_RAMP + t_const:
        return omega * (0.5 * T_ORBIT_RAMP + (s - T_ORBIT_RAMP))
    rem = T_ORBIT - s
    return target_arc_deg - omega * T_ORBIT_RAMP * _min_jerk_integral(rem / T_ORBIT_RAMP)


def scout_reference_pose(task, t):
    t2d = task["target"]["target_2d_ned_m"]
    r_orb = float(task["parameters"]["orbit_radius_m"])
    z_orb = float(task["parameters"]["orbit_z_ned_m"])
    orbit_sign = 1.0 if task["parameters"]["orbit_direction"] == "clockwise" else -1.0
    r0, az0 = task["roles"][SCOUT_NAME]["staging_polar"]
    az_start = float(task["parameters"]["orbit_start_az_deg"])
    target_arc = float(task["parameters"]["orbit_target_arc_deg"])

    if t <= T_INIT_HOLD:
        r, az = r0, az0
    elif t <= DEPLOY_END_S:
        u = _min_jerk((t - T_INIT_HOLD) / T_DEPLOY)
        r = r0 + u * (r_orb - r0)
        az = wrap_deg(az0 + u * wrap_deg(az_start - az0))
    elif t <= ORBIT_START_S:
        r, az = r_orb, az_start
    elif t <= ORBIT_END_S:
        ang = _sweep_angle_at(t - ORBIT_START_S, target_arc)
        r, az = r_orb, wrap_deg(az_start + orbit_sign * ang)
    else:
        r, az = r_orb, wrap_deg(az_start + orbit_sign * target_arc)

    pos = ring_point_ned(t2d, r, az, z_orb)
    yaw_deg = wrap_deg(inward_yaw_deg(t2d, pos[:2]))
    return np.array(pos, dtype=float), yaw_deg


def verifier_reference_pose(task, t, *, marker_info=None, t_cleared_s=None):
    t2d = task["target"]["target_2d_ned_m"]
    standby = np.array(task["agents"][VERIFIER_NAME]["standby"]["world_ned_m"], dtype=float)
    if marker_info is None or t_cleared_s is None or t <= t_cleared_s:
        return standby, wrap_deg(inward_yaw_deg(t2d, standby[:2]))

    verify = derive_verify_station(task, marker_info)
    verify_pos = np.array(verify["world_ned_m"], dtype=float)
    r_sb, az_sb = polar_from_target(t2d, standby[:2])
    r_ver, az_ver = polar_from_target(t2d, verify_pos[:2])
    u = _min_jerk((t - t_cleared_s) / T_VERIFY_TRANSIT)
    u_r = u ** 1.6
    r = r_sb + u_r * (r_ver - r_sb)
    az = az_sb + u * wrap_deg(az_ver - az_sb)
    z = float(standby[2] + u * (verify_pos[2] - standby[2]))
    pos = np.array(ring_point_ned(t2d, r, az, z), dtype=float)
    mc = marker_info["center_world_ned_m"]
    yaw_deg = wrap_deg(math.degrees(math.atan2(mc[1] - pos[1], mc[0] - pos[0])))
    return pos, yaw_deg


def reference_pose(task, name, t, *, marker_info=None, t_cleared_s=None):
    if name == SCOUT_NAME:
        return scout_reference_pose(task, t)
    if name == VERIFIER_NAME:
        return verifier_reference_pose(task, t, marker_info=marker_info, t_cleared_s=t_cleared_s)
    raise KeyError(name)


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


def command_drones(client, task, agents, t_s, *, marker_info=None, t_cleared_s=None):
    for name in NAMES:
        tgt_now_ned, desired_yaw = reference_pose(
            task, name, t_s, marker_info=marker_info, t_cleared_s=t_cleared_s
        )
        tgt_next_ned, _ = reference_pose(
            task, name, t_s + STEP, marker_info=marker_info, t_cleared_s=t_cleared_s
        )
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


def _draw_locate_verify_minimap(
    canvas, task, agents, trails_xy, swept_intervals, marker_info, observed_info, cleared_info, x0, y0, w, h
):
    cv2.rectangle(canvas, (x0, y0), (x0 + w, y0 + h), (22, 27, 35), -1)
    cv2.rectangle(canvas, (x0, y0), (x0 + w, y0 + h), (52, 62, 78), 1)
    font = cv2.FONT_HERSHEY_SIMPLEX
    cv2.putText(canvas, "OBELISK ORBIT & VERIFY (+Y NORTH ^, +X EAST >)", (x0 + 10, y0 + 19),
                font, 0.37, (176, 188, 204), 1, cv2.LINE_AA)

    t2d = task["target"]["target_2d_ned_m"]
    r_orb = float(task["parameters"]["orbit_radius_m"])
    vacate_r = float(task["criteria"]["vacate_radius_m"])
    pad_l, pad_r, pad_t, pad_b = 18, 18, 28, 12
    scale = min((w - pad_l - pad_r) / 28.0, (h - pad_t - pad_b) / 22.0)
    cx = x0 + pad_l + 0.56 * (w - pad_l - pad_r)
    cy = y0 + pad_t + 0.50 * (h - pad_t - pad_b)

    def to_px(wx, wy):
        dx = wx - t2d[0]
        dy = wy - t2d[1]
        return int(round(cx + dx * scale)), int(round(cy - dy * scale))

    tc_px = to_px(t2d[0], t2d[1])
    ring_px = max(1, int(round(r_orb * scale)))
    cv2.circle(canvas, tc_px, ring_px, (58, 72, 92), 1, cv2.LINE_AA)

    for a, b in swept_intervals:
        pts = []
        steps = max(2, int(abs(b - a) / 4.0) + 1)
        for k in range(steps + 1):
            az = a + (b - a) * k / steps
            p = ring_point_ned(t2d, r_orb + 0.5, az, 0.0)
            pts.append(to_px(p[0], p[1]))
        if len(pts) >= 2:
            cv2.polylines(canvas, [np.array(pts, dtype=np.int32)], False, DRONE_COLORS_BGR[SCOUT_NAME], 2, cv2.LINE_AA)

    hx = int(round(2.02 * scale))
    hy = int(round(2.46 * scale))
    cv2.rectangle(canvas, (tc_px[0] - hx, tc_px[1] - hy), (tc_px[0] + hx, tc_px[1] + hy), (92, 130, 168), 1)

    mc = marker_info["center_world_ned_m"]
    mk_px = to_px(mc[0], mc[1])
    cv2.circle(canvas, mk_px, 6, (68, 68, 239), -1, cv2.LINE_AA)

    ver_pt = derive_verify_station(task, marker_info)["world_ned_m"]
    ver_px = to_px(ver_pt[0], ver_pt[1])
    vac_px = max(2, int(round(vacate_r * scale)))
    zone_col = (153, 211, 52) if cleared_info is not None else ((102, 209, 255) if observed_info else (139, 116, 100))
    cv2.circle(canvas, ver_px, vac_px, zone_col, 1, cv2.LINE_AA)
    cv2.line(canvas, mk_px, ver_px, (102, 209, 255), 1, cv2.LINE_AA)
    cv2.drawMarker(canvas, ver_px, (102, 209, 255), cv2.MARKER_DIAMOND, 8, 2, cv2.LINE_AA)

    standby_pt = task["agents"][VERIFIER_NAME]["standby"]["world_ned_m"]
    sb_px = to_px(standby_pt[0], standby_pt[1])
    cv2.drawMarker(canvas, sb_px, (184, 163, 148), cv2.MARKER_CROSS, 7, 1, cv2.LINE_AA)
    cv2.putText(canvas, "OBELISK", (tc_px[0] - 20, tc_px[1] + 4), font, 0.30, (240, 232, 226), 1, cv2.LINE_AA)

    for n in NAMES:
        pts_list = trails_xy.get(n, [])
        if len(pts_list) >= 2:
            pts = np.array([to_px(px, py) for px, py in pts_list], dtype=np.int32)
            cv2.polylines(canvas, [pts], False, DRONE_COLORS_BGR[n], 1, cv2.LINE_AA)
        pt = to_px(*agents[n]["position_world_ned_m"][:2])
        cv2.circle(canvas, pt, 5, DRONE_COLORS_BGR[n], -1, cv2.LINE_AA)
        cv2.putText(canvas, n[-1], (pt[0] + 7, pt[1] + 4), font, 0.38, DRONE_COLORS_BGR[n], 1, cv2.LINE_AA)


def demo_view(
    images_bgr,
    task,
    agents,
    elapsed,
    reached_phases,
    *,
    geom,
    marker_info,
    cum_orbit_deg,
    swept_intervals,
    covered_deg,
    observed_info,
    cleared_info,
    dist_scout_to_verify,
    verify_hold_s,
    joint_hold_s,
    trails_xy,
):
    canvas = np.full((DEMO_H, DEMO_W, 3), [28, 22, 18], np.uint8)
    font = cv2.FONT_HERSHEY_SIMPLEX
    c = task["criteria"]
    hold_target = c["joint_hold_s"]
    all_done = len(reached_phases) == len(task["phase_order"])

    if all_done and joint_hold_s > 0.0:
        status_text = f"4. VERIFIED & ORBIT COMPLETE ({joint_hold_s:04.2f}s / {hold_target:.1f}s)"
        status_color = (153, 211, 52)
    elif cleared_info is not None:
        status_text = (
            "3. SECTOR CLEARED - VERIFIER APPROACHING MARKER"
            if verify_hold_s <= 0.0
            else f"4. VERIFYING 3D RED MARKER ({verify_hold_s:04.2f}s / {c['verify_hold_s']:.1f}s)"
        )
        status_color = (153, 211, 52)
    elif observed_info is not None:
        status_text = f"2. RED MARKER IN FOV @ {observed_info['scout_azimuth_deg']:.1f}d - CLEARING"
        status_color = (102, 209, 255)
    else:
        status_text = f"1. SCOUT ORBITING ({abs(cum_orbit_deg):05.1f}/360d) | VERIFIER STANDBY"
        status_color = (255, 222, 87)

    cv2.rectangle(canvas, (0, 0), (1920, 44), (42, 32, 26), -1)
    cv2.putText(canvas, "COFLY-S  |  L2-11 (S3) OBELISK RED MARKER SEARCH & VERIFY",
                (20, 30), font, 0.62, (248, 245, 242), 2, cv2.LINE_AA)
    cv2.putText(canvas, status_text, (960, 30), font, 0.54, status_color, 2, cv2.LINE_AA)
    cv2.putText(canvas, f"t = {elapsed:05.2f} s", (1750, 30), font, 0.65, (240, 232, 226), 2, cv2.LINE_AA)

    ov_img = images_bgr["overview"]
    if ov_img.shape[:2] != (720, 1280):
        ov_img = cv2.resize(ov_img, (1280, 720), interpolation=cv2.INTER_AREA)
    canvas[44:764, 0:1280] = ov_img
    cv2.rectangle(canvas, (14, 56), (620, 88), (28, 22, 18), -1)
    cv2.putText(canvas, f"OVERVIEW  /  PYRAMID WEST OBELISK 3D RED MARKER ({marker_info['wall_face'].upper()} WALL)",
                (24, 79), font, 0.46, (245, 240, 235), 1, cv2.LINE_AA)

    cv2.line(canvas, (1280, 44), (1280, 1080), (72, 58, 48), 2)
    for idx, name in enumerate(NAMES):
        y0 = 44 + idx * 286
        accent = DRONE_COLORS_BGR[name]
        role_title = (
            f"{name} [ORBIT SCOUT]  |  R={task['parameters']['orbit_radius_m']:.1f}m"
            if name == SCOUT_NAME
            else f"{name} [VERIFIER]  |  {'CLOSE-UP VERIFY' if cleared_info else 'STANDBY'}"
        )
        cv2.rectangle(canvas, (1280, y0), (1920, y0 + 28), (42, 32, 26), -1)
        cv2.rectangle(canvas, (1280, y0), (1286, y0 + 28), accent, -1)
        cv2.putText(canvas, role_title, (1296, y0 + 19), font, 0.47, accent, 1, cv2.LINE_AA)

        fpv = cv2.resize(images_bgr[name], (448, 252), interpolation=cv2.INTER_AREA)
        canvas[y0 + 28 : y0 + 280, 1280:1728] = fpv
        cv2.rectangle(canvas, (1728, y0 + 28), (1920, y0 + 280), (35, 27, 22), -1)

        r_d = geom["radii_m"][name]
        az = geom["azimuths_deg"][name]
        spd = geom["speeds_mps"][name]
        seen = geom["target_in_frame"][name]
        agl = geom["agls_m"][name]
        col_flag = agents[name]["collision"] and agl > c["ground_contact_margin_m"]
        m_vis = geom["marker_visibility"][name]
        uv_txt = (
            f"({m_vis['u']:.2f},{m_vis['v']:.2f})"
            if (m_vis and m_vis["in_frame"] and m_vis["front_cos"] > 0.1)
            else "OUT"
        )
        if name == SCOUT_NAME:
            extra_line = (f"Arc: {abs(cum_orbit_deg):5.1f}/360d", (153, 211, 52) if abs(cum_orbit_deg) >= 350.0 else accent)
            dist_line = (f"MrkD: {m_vis['dist_m']:4.2f} m", (153, 211, 52) if m_vis["in_frame"] else (225, 213, 203))
        else:
            extra_line = (
                f"Hold: {verify_hold_s:4.2f}/{c['verify_hold_s']:.1f}s",
                (153, 211, 52) if verify_hold_s >= c["verify_hold_s"] else (102, 209, 255),
            )
            dist_line = (
                f"MrkD: {m_vis['dist_m']:4.2f} m",
                (153, 211, 52) if (c["verify_min_dist_m"] <= m_vis["dist_m"] <= c["verify_max_dist_m"]) else (225, 213, 203),
            )
        strip = [
            extra_line,
            dist_line,
            (f"R: {r_d:5.2f} m", (240, 232, 226)),
            (f"Az: {az:5.1f} deg", (240, 232, 226)),
            (f"Spd: {spd:4.2f} m/s", (225, 213, 203)),
            (f"MrkUV:{uv_txt}", (153, 211, 52) if uv_txt != "OUT" else (225, 213, 203)),
            (f"Obk:{'IN' if seen else 'OUT'} Col:{'Y' if col_flag else '0'}", (113, 113, 248) if col_flag else (153, 211, 52)),
        ]
        for s_idx, (txt, col) in enumerate(strip):
            cv2.putText(canvas, txt, (1736, y0 + 54 + s_idx * 34), font, 0.39, col, 1, cv2.LINE_AA)

    cv2.rectangle(canvas, (1296, 620), (1904, 928), (40, 30, 24), -1)
    cv2.rectangle(canvas, (1296, 620), (1904, 624), (102, 209, 255), -1)
    cv2.putText(canvas, "VISUAL OBSERVATION & DECONFLICTION GATE", (1312, 650), font, 0.50, (102, 209, 255), 2, cv2.LINE_AA)
    v_vis = geom["marker_visibility"][VERIFIER_NAME]
    v_uv = f"({v_vis['u']:.2f},{v_vis['v']:.2f})" if v_vis["in_frame"] else "OUT"
    gate_lines = [
        (f"1. Marker Seen: {'YES @ ' + format(observed_info['scout_azimuth_deg'], '.1f') + 'd' if observed_info else 'SCANNING'}",
         (153, 211, 52) if observed_info else (225, 213, 203)),
        (f"2. Sector Clear: {'YES @ ' + format(cleared_info['scout_azimuth_deg'], '.1f') + 'd' if cleared_info else 'PENDING'}",
         (153, 211, 52) if cleared_info else (225, 213, 203)),
        (f"3. Scout->Verify Dist: {dist_scout_to_verify:5.2f} m (vacate >= {c['vacate_radius_m']:.1f}m)",
         (153, 211, 52) if dist_scout_to_verify >= c["vacate_radius_m"] else (102, 209, 255)),
        (f"4. Verifier Hold: {verify_hold_s:4.2f}s / {c['verify_hold_s']:.1f}s   UV={v_uv}   Cos={v_vis['front_cos']:.2f}",
         (153, 211, 52) if verify_hold_s >= c["verify_hold_s"] else (225, 213, 203)),
        (f"5. Covered Arc: {covered_deg:5.1f} / 360.0 deg   |   MinSep: {geom['min_pair_m']:4.2f} m",
         (153, 211, 52) if (covered_deg >= 359.0 and geom["min_pair_m"] >= c["min_separation_m"]) else (225, 213, 203)),
    ]
    for g_idx, (txt, col) in enumerate(gate_lines):
        cv2.putText(canvas, txt, (1312, 690 + g_idx * 45), font, 0.43, col, 1, cv2.LINE_AA)

    cv2.line(canvas, (0, 764), (1280, 764), (72, 58, 48), 2)
    pill_specs = (
        ("staging", "1. OUTER STAGING"),
        ("marker_observed", "2. MARKER IN FOV"),
        ("sector_cleared", "3. SECTOR CLEARED"),
        ("verify_and_orbit_complete", "4. VERIFY + 360 HOLD"),
    )
    pill_w = 296
    for idx, (key, title) in enumerate(pill_specs):
        px = 18 + idx * (pill_w + 18)
        py = 776
        done = key in reached_phases
        active = (not done) and (idx == len(reached_phases))
        bg = (50, 62, 24) if done else ((24, 48, 58) if active else (42, 32, 26))
        border = (153, 211, 52) if done else ((102, 209, 255) if active else (82, 66, 56))
        cv2.rectangle(canvas, (px, py), (px + pill_w, py + 48), bg, -1)
        cv2.rectangle(canvas, (px, py), (px + pill_w, py + 48), border, 2)
        tag = f"OK {reached_phases[key]['t_s']:.1f}s" if done else ("ACTIVE" if active else "WAIT")
        cv2.putText(canvas, title, (px + 12, py + 21), font, 0.45, (248, 244, 240), 1, cv2.LINE_AA)
        cv2.putText(canvas, tag, (px + 12, py + 40), font, 0.40, border, 1, cv2.LINE_AA)

    _draw_locate_verify_minimap(
        canvas, task, agents, trails_xy, swept_intervals, marker_info, observed_info, cleared_info, 18, 836, 460, 230
    )

    cv2.rectangle(canvas, (494, 836), (1264, 1066), (42, 32, 26), -1)
    cv2.rectangle(canvas, (494, 836), (1264, 840), (255, 222, 87), -1)
    airborne_col = any(
        agents[n]["collision"] and geom["agls_m"][n] > c["ground_contact_margin_m"]
        for n in NAMES
    )
    info_lines = [
        ("3D RED ANOMALY MARKER & VERIFICATION TELEMETRY", (255, 222, 87), 0.52, 2),
        (f"Marker Pose: {marker_info['wall_face'].upper()} wall @ az={marker_info['azimuth_deg']:.1f}d, N={marker_info['normal_ned']}",
         (240, 232, 226), 0.44, 1),
        (f"Orbit Arc: {abs(cum_orbit_deg):5.1f}d  |  Covered Union: {covered_deg:5.1f}d  |  Joint Hold: {joint_hold_s:4.2f}/{hold_target:.1f}s",
         (153, 211, 52) if covered_deg >= 359.0 else (102, 209, 255), 0.44, 1),
        (f"Verifier Dist: {v_vis['dist_m']:4.2f}m  |  FrontCos: {v_vis['front_cos']:+.2f}  |  ObeliskVis: {'YES' if geom['all_target_in_frame'] else 'NO'}",
         (225, 213, 203), 0.44, 1),
        (f"Min Sep: {geom['min_pair_m']:.2f} m (lim >= 2.5m)   |   Airborne Collisions: {'YES' if airborne_col else '0'}",
         (153, 211, 52) if (geom["min_pair_m"] >= c["min_separation_m"] and not airborne_col) else (113, 113, 248), 0.45, 1),
    ]
    for idx, (text, col, scale, thick) in enumerate(info_lines):
        cv2.putText(canvas, text, (510, 872 + idx * 41), font, scale, col, thick, cv2.LINE_AA)

    cv2.line(canvas, (1280, 938), (1920, 938), (72, 58, 48), 2)
    cv2.rectangle(canvas, (1296, 948), (1904, 1068), (42, 32, 26), -1)
    cv2.rectangle(canvas, (1296, 948), (1904, 952), (153, 211, 52), -1)
    summary = [
        (f"TASK: {task['task_id']} ({task['level']})  |  {len(reached_phases)}/{len(task['phase_order'])} MILESTONES",
         (153, 211, 52), 0.48, 2),
        ("Pyramid West Obelisk (41.94, -1.90)  |  UnrealZoo UE 5.7", (225, 213, 203), 0.41, 1),
        (f"Joint Hold: {joint_hold_s:.2f}s / {hold_target:.1f}s   |   3D Marker Grounded", status_color, 0.42, 1),
    ]
    for idx, (text, col, scale, thick) in enumerate(summary):
        cv2.putText(canvas, text, (1310, 982 + idx * 33), font, scale, col, thick, cv2.LINE_AA)
    return canvas
