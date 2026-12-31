"""Closed-loop UnrealZoo controller, 3D tower marker helpers, and 1080p HUD for CoFly-S L3-3 (S3 Industrial Plant)."""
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
    NAMES,
    add_arc_interval,
    compute_seam_overlaps,
    derive_verify_station,
    evaluate,
    frame_geometry,
    interval_covers_arc,
    inward_yaw_deg,
    merge_circle_intervals,
    polar_from_target,
    ring_point_ned,
    wrap_360,
    wrap_deg,
    write_json,
)

HZ = 10
STEP = 1.0 / HZ
STEP_TICKS = 6
MAX_SPEED_MPS = 5.2

T_INIT_HOLD = 0.60
T_DEPLOY = 4.40
T_ENTRY_HOLD = 1.60
T_SWEEP_START = T_INIT_HOLD + T_DEPLOY + T_ENTRY_HOLD
T_SWEEP = 14.40
T_RAMP = 2.60
T_SWEEP_END = T_SWEEP_START + T_SWEEP
T_DROPOUT_EXIT = 5.00
T_TRANSIT = 6.80
T_BP_SETTLE = 0.80
T_RESUME_START = T_SWEEP_END + T_TRANSIT + T_BP_SETTLE
T_RESUME_SWEEP = 9.40
T_RESUME_RAMP = 2.40
T_RESUME_END = T_RESUME_START + T_RESUME_SWEEP
T_VERIFY_APPROACH = 7.40
T_TOTAL_MAX = 50.0

DRONE_COLORS_RGB = {
    "Drone1": (87, 222, 255),
    "Drone2": (52, 211, 153),
    "Drone3": (248, 113, 113),
    "Drone4": (255, 209, 102),
}


def ned_m_to_ue_cm(pt):
    return [float(pt[0]) * 100.0, float(pt[1]) * 100.0, -float(pt[2]) * 100.0]


def ue_cm_to_ned_m(pt):
    return [float(pt[0]) / 100.0, float(pt[1]) / 100.0, -float(pt[2]) / 100.0]


def euler_zyx_to_quat(roll_deg, pitch_deg, yaw_deg):
    r = math.radians(float(roll_deg)) * 0.5
    p = math.radians(float(pitch_deg)) * 0.5
    y = math.radians(float(yaw_deg)) * 0.5
    cr, sr = math.cos(r), math.sin(r)
    cp, sp = math.cos(p), math.sin(p)
    cy, sy = math.cos(y), math.sin(y)
    return [
        sr * cp * cy - cr * sp * sy,
        cr * sp * cy + sr * cp * sy,
        cr * cp * sy - sr * sp * cy,
        cr * cp * cy + sr * sp * sy,
    ]


class DemoVideoWriter:
    """Encode 1920x1080 H.264 MP4 with +faststart and monotonic simulation PTS."""

    def __init__(self, path, *, width=1920, height=1080, nominal_hz=HZ):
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
        self.last_pts = None
        self.closed = False

    def add_rgb(self, rgb_img, stamp_ns, zero_ns):
        pts = round((stamp_ns - zero_ns) / 1000)
        if self.last_pts is not None and pts <= self.last_pts:
            raise RuntimeError("Simulation timestamp repeated or went backward")
        frame = av.VideoFrame.from_ndarray(np.ascontiguousarray(rgb_img), format="rgb24")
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


def _min_jerk(u: float) -> float:
    u = min(1.0, max(0.0, float(u)))
    return u * u * u * (10.0 - 15.0 * u + 6.0 * u * u)


def _min_jerk_integral(u: float) -> float:
    u = min(1.0, max(0.0, float(u)))
    return u * u * u * u * (2.5 - 3.0 * u + u * u)


def _c2_sweep(s: float, duration: float, ramp: float, total_deg: float) -> float:
    if s <= 0.0:
        return 0.0
    if s >= duration:
        return total_deg
    t_const = duration - 2.0 * ramp
    omega_0 = total_deg / (t_const + ramp)
    if s < ramp:
        return omega_0 * ramp * _min_jerk_integral(s / ramp)
    if s <= ramp + t_const:
        return omega_0 * (0.5 * ramp + (s - ramp))
    rem = duration - s
    return total_deg - omega_0 * ramp * _min_jerk_integral(rem / ramp)


def reference_pose(
    task: dict,
    name: str,
    t: float,
    *,
    marker_info: dict | None = None,
    t_sweep_start_actual: float | None = None,
    dropout_az_deg: float | None = None,
    t_drop_actual: float | None = None,
    t_cleared_actual: float | None = None,
) -> tuple[np.ndarray, float]:
    """Return 3D world NED reference position and inward yaw (deg) for `name` at time `t`."""
    t2d = task["target"]["target_2d_ned_m"]
    params = task["parameters"]
    r_orb = float(params["orbit_radius_m"])
    z_orb = float(params["orbit_z_ned_m"])
    ag = task["agents"][name]
    r_stg, az_stg = float(ag["staging_polar"][0]), float(ag["staging_polar"][1])
    dp_cfg = task["nominal_dropout"]
    dropout_agent = dp_cfg["agent"]
    resume_agent = dp_cfg["resume_agent"]
    verifier_agent = dp_cfg["verifier_agent"]
    marker = marker_info if marker_info is not None else task["marker_geometry"]

    if name == verifier_agent:
        standby = np.array(ag["standby"]["world_ned_m"], dtype=float)
        if t_cleared_actual is None or t <= t_cleared_actual:
            pos = standby
            yaw = float(wrap_deg(inward_yaw_deg(t2d, pos[:2].tolist())))
            return pos, yaw
        verify = derive_verify_station(task, marker)
        v_pos = np.array(verify["world_ned_m"], dtype=float)
        r_sb, az_sb = polar_from_target(t2d, standby[:2].tolist())
        r_ver, az_ver = polar_from_target(t2d, v_pos[:2].tolist())
        u = _min_jerk((t - t_cleared_actual) / T_VERIFY_APPROACH)
        u_r = u ** 1.5
        r = r_sb + u_r * (r_ver - r_sb)
        az = az_sb + u * wrap_deg(az_ver - az_sb)
        z = float(standby[2] + u * (v_pos[2] - standby[2]))
        pos = np.array(ring_point_ned(t2d, r, az, z), dtype=float)
        mc = marker["center_world_ned_m"]
        yaw = float(wrap_deg(math.degrees(math.atan2(mc[1] - pos[1], mc[0] - pos[0]))))
        return pos, yaw

    start_az = float(ag["start_az_deg"])
    end_az = float(ag["end_az_deg"])
    t_sw_start = T_SWEEP_START if t_sweep_start_actual is None else float(t_sweep_start_actual)
    t_sw_end = t_sw_start + T_SWEEP
    t_transit_end = t_sw_end + T_TRANSIT
    t_res_start = t_transit_end + T_BP_SETTLE

    if t <= T_INIT_HOLD:
        r, az, z = r_stg, az_stg, z_orb
    elif t <= T_INIT_HOLD + T_DEPLOY:
        u = _min_jerk((t - T_INIT_HOLD) / T_DEPLOY)
        r = r_stg + u * (r_orb - r_stg)
        az = az_stg + u * wrap_deg(start_az - az_stg)
        z = z_orb
    elif t_sweep_start_actual is None and t > T_INIT_HOLD + T_DEPLOY:
        r, az, z = r_orb, start_az, z_orb
    elif t <= t_sw_start:
        r, az, z = r_orb, start_az, z_orb
    elif name == dropout_agent and t_drop_actual is not None and t >= t_drop_actual:
        az_bp = float(dp_cfg["dropout_az_deg"]) if dropout_az_deg is None else float(dropout_az_deg)
        u = _min_jerk((t - t_drop_actual) / T_DROPOUT_EXIT)
        r = r_orb + u * (float(dp_cfg["park_radius_m"]) - r_orb)
        az = az_bp
        z = z_orb + u * (float(dp_cfg["park_z_ned_m"]) - z_orb)
    elif name != resume_agent:
        prog = _c2_sweep(t - t_sw_start, T_SWEEP, T_RAMP, end_az - start_az)
        r, az, z = r_orb, start_az + prog, z_orb
    else:
        if t <= t_sw_end:
            prog = _c2_sweep(t - t_sw_start, T_SWEEP, T_RAMP, end_az - start_az)
            r, az, z = r_orb, start_az + prog, z_orb
        else:
            bp_nom = float(dp_cfg["dropout_az_deg"]) if dropout_az_deg is None else float(dropout_az_deg)
            d_fwd = (bp_nom - end_az) % 360.0
            bp_entry = end_az + d_fwd - float(params["breakpoint_overlap_deg"])
            resume_end_cfg = float(ag["resume_end_az_deg"])
            resume_fwd = (resume_end_cfg - bp_entry) % 360.0
            if resume_fwd < 20.0:
                resume_fwd += 360.0
            resume_end = bp_entry + resume_fwd
            if t <= t_transit_end:
                u = (t - t_sw_end) / T_TRANSIT
                bump = math.sin(math.pi * u) ** 2
                r = r_orb + bump * (float(params["transit_outer_peak_radius_m"]) - r_orb)
                z = z_orb + bump * (float(params["transit_peak_z_ned_m"]) - z_orb)
                az = end_az + _min_jerk(u) * (bp_entry - end_az)
            elif t <= t_res_start:
                r, az, z = r_orb, bp_entry, z_orb
            else:
                prog_r = _c2_sweep(t - t_res_start, T_RESUME_SWEEP, T_RESUME_RAMP, resume_end - bp_entry)
                r, az, z = r_orb, bp_entry + prog_r, z_orb

    pos = np.array(ring_point_ned(t2d, r, az, z), dtype=float)
    yaw = float(wrap_deg(inward_yaw_deg(t2d, pos[:2].tolist())))
    return pos, yaw


def overview_camera_spec(task: dict) -> dict:
    ov = task["overview_camera"]
    eye, look = list(ov["eye_ned_m"]), list(ov["look_ned_m"])
    dx, dy, dz = (v - p for p, v in zip(eye, look))
    pitch = -math.atan2(dz, math.hypot(dx, dy))
    yaw = math.atan2(dy, dx)
    return {
        "position_world_ned_m": eye,
        "quaternion_xyzw": euler_zyx_to_quat(0.0, math.degrees(pitch), math.degrees(yaw)),
        "hfov_deg": float(ov["hfov_deg"]),
        "size_px": list(ov["size_px"]),
    }


def step_wait(client, ticks: int = STEP_TICKS, timeout_s: float = 15.0) -> None:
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
    return bool(int(json.loads(str(text)).get("Hit", 0))) if "{" in str(text) else ("true" in str(text).lower())


def command_fleet(
    client,
    task: dict,
    agents: dict,
    t: float,
    *,
    marker_info: dict | None = None,
    t_sweep_start_actual: float | None = None,
    dropout_az_deg: float | None = None,
    t_drop_actual: float | None = None,
    t_cleared_actual: float | None = None,
) -> None:
    """Closed-loop feedforward + PD velocity & yaw tracker driving UnrealZoo BP_Drone_customized."""
    eps = 0.005
    t_eval = t + 0.5 * STEP
    kw = dict(
        marker_info=marker_info,
        t_sweep_start_actual=t_sweep_start_actual,
        dropout_az_deg=dropout_az_deg,
        t_drop_actual=t_drop_actual,
        t_cleared_actual=t_cleared_actual,
    )
    for name, state in agents.items():
        tgt_pos, desired_yaw = reference_pose(task, name, t_eval, **kw)
        nxt, _ = reference_pose(task, name, t_eval + eps, **kw)
        prv, _ = reference_pose(task, name, max(0.0, t_eval - eps), **kw)
        ff_ned = (nxt - prv) / ((t_eval + eps) - max(0.0, t_eval - eps))

        pos_ue = np.array(state["position_ue_cm"], dtype=float)
        vel_ned = state["velocity_world_ned_mps"]
        vel_ue = np.array([vel_ned[0] * 100.0, vel_ned[1] * 100.0, -vel_ned[2] * 100.0], dtype=float)
        tgt_ue = np.array(ned_m_to_ue_cm(tgt_pos), dtype=float)
        ff_ue = np.array([ff_ned[0] * 100.0, ff_ned[1] * 100.0, -ff_ned[2] * 100.0], dtype=float)
        v_cmd_ue = ff_ue + 2.2 * (tgt_ue - pos_ue) - 0.16 * (vel_ue - ff_ue)

        yaw_rad = math.radians(float(state["yaw_deg"]))
        fx, fy = math.cos(yaw_rad), math.sin(yaw_rad)
        rx, ry = -math.sin(yaw_rad), math.cos(yaw_rad)
        v_fwd = v_cmd_ue[0] * fx + v_cmd_ue[1] * fy
        v_lat = v_cmd_ue[0] * rx + v_cmd_ue[1] * ry
        v_z = v_cmd_ue[2]

        norm_fwd = float(np.clip(v_fwd / 850.0, -1.0, 1.0))
        norm_lat = float(np.clip(v_lat / 850.0, -1.0, 1.0))
        norm_z = float(np.clip(v_z / 300.0, -1.0, 1.0))

        yaw_err = wrap_deg(desired_yaw - float(state["yaw_deg"]))
        if abs(yaw_err) > 0.4:
            client.request(f"vbp {name} set_rotation {desired_yaw - 180.0:.2f}")
        client.request(f"vbp {name} set_move {norm_fwd:.4f} {norm_lat:.4f} {norm_z:.4f} 0.0000")


def _draw_arc_segments(canvas, to_px, t2d, radius_m, intervals, color, thickness=3):
    for a0, a1 in intervals:
        n_pts = max(2, int(math.ceil((a1 - a0) / 4.0)) + 1)
        pts = []
        for k in range(n_pts):
            ang = math.radians(a0 + (a1 - a0) * k / (n_pts - 1))
            pts.append(to_px(t2d[0] + radius_m * math.cos(ang), t2d[1] + radius_m * math.sin(ang)))
        cv2.polylines(canvas, [np.array(pts, dtype=np.int32)], False, color, thickness, cv2.LINE_AA)


def _draw_minimap(canvas, task, agents, trails_xy, per_drone_intervals, marker_info, observed_info, dropout_info, cleared_info, x0, y0, w, h):
    cv2.rectangle(canvas, (x0, y0), (x0 + w, y0 + h), (22, 27, 35), -1)
    cv2.rectangle(canvas, (x0, y0), (x0 + w, y0 + h), (52, 62, 78), 1)
    font = cv2.FONT_HERSHEY_SIMPLEX
    cv2.putText(canvas, "TOWER03 360d COVERAGE, 3D MARKER & TAKEOVER (+N UP, +E RIGHT)", (x0 + 10, y0 + 18),
                font, 0.34, (176, 188, 204), 1, cv2.LINE_AA)

    t2d = task["target"]["target_2d_ned_m"]
    params = task["parameters"]
    r_orb = float(params["orbit_radius_m"])
    r_park = float(params["park_radius_m"])
    vacate_r = float(task["criteria"]["vacate_radius_m"])
    pad_l, pad_r, pad_t, pad_b = 14, 14, 24, 10
    span = max(36.0, 2.25 * r_park)
    scale = min((w - pad_l - pad_r) / (span * 1.15), (h - pad_t - pad_b) / span)
    cx = x0 + w * 0.5
    cy = y0 + pad_t + (h - pad_t - pad_b) * 0.5

    def to_px(wx, wy):
        return int(round(cx + (wx - t2d[0]) * scale)), int(round(cy - (wy - t2d[1]) * scale))

    lh_px = to_px(t2d[0], t2d[1])
    cv2.circle(canvas, lh_px, int(round(r_park * scale)), (52, 60, 74), 1, cv2.LINE_AA)
    cv2.circle(canvas, lh_px, int(round(r_orb * scale)), (74, 92, 118), 1, cv2.LINE_AA)

    for n, ivs in per_drone_intervals.items():
        _draw_arc_segments(canvas, to_px, t2d, r_orb, ivs, DRONE_COLORS_RGB[n], thickness=4)

    mc = marker_info["center_world_ned_m"]
    mk_px = to_px(mc[0], mc[1])
    cv2.circle(canvas, mk_px, 6, (239, 68, 68), -1, cv2.LINE_AA)

    ver_pt = derive_verify_station(task, marker_info)["world_ned_m"]
    ver_px = to_px(ver_pt[0], ver_pt[1])
    vac_px = max(2, int(round(vacate_r * scale)))
    zone_col = (52, 211, 153) if cleared_info is not None else ((255, 209, 102) if observed_info else (100, 116, 139))
    cv2.circle(canvas, ver_px, vac_px, zone_col, 1, cv2.LINE_AA)
    cv2.drawMarker(canvas, ver_px, (255, 209, 102), cv2.MARKER_DIAMOND, 7, 2, cv2.LINE_AA)

    if dropout_info is not None:
        bp_rad = math.radians(float(dropout_info["dropout_az_deg"]))
        bp_px = to_px(t2d[0] + r_orb * math.cos(bp_rad), t2d[1] + r_orb * math.sin(bp_rad))
        cv2.circle(canvas, bp_px, 6, (248, 113, 113), 2, cv2.LINE_AA)
        cv2.putText(canvas, "BP", (bp_px[0] - 22, bp_px[1] - 6), font, 0.34, (248, 113, 113), 1, cv2.LINE_AA)

    cv2.circle(canvas, lh_px, max(3, int(round(float(marker_info.get("wall_radius_m", 1.33)) * scale))), (226, 232, 240), 1, cv2.LINE_AA)

    for n in task["names"]:
        pts_list = trails_xy.get(n, [])
        if len(pts_list) >= 2:
            pts = np.array([to_px(px, py) for px, py in pts_list], dtype=np.int32)
            cv2.polylines(canvas, [pts], False, DRONE_COLORS_RGB[n], 1, cv2.LINE_AA)
        pt = to_px(*agents[n]["position_world_ned_m"][:2])
        cv2.circle(canvas, pt, 5, DRONE_COLORS_RGB[n], -1, cv2.LINE_AA)
        cv2.putText(canvas, n[-1], (pt[0] + 6, pt[1] + 10), font, 0.36, DRONE_COLORS_RGB[n], 1, cv2.LINE_AA)


def _banner_status(arrived, observed_info, dropout_info, cleared_info, covered_deg, verify_hold_s, joint_hold_s, hold_target):
    if joint_hold_s > 0.0 and covered_deg >= 358.0:
        return f"5. VERIFIED & 360d COMPLETE ({joint_hold_s:04.2f}s / {hold_target:.1f}s)", (52, 211, 153), "verify_and_coverage_complete"
    if cleared_info is not None:
        txt = (
            f"5. CLOSE-UP VERIFY HOLD ({verify_hold_s:04.2f}s)"
            if verify_hold_s > 0.0
            else "4. SECTOR CLEARED -> VERIFIER APPROACHING"
        )
        return txt, (52, 211, 153), "verify_and_coverage_complete"
    if dropout_info is not None:
        return f"3. FAULT EXIT @ {dropout_info['dropout_az_deg']:.1f}d -> RESUME", (248, 113, 113), "sector_cleared"
    if observed_info is not None:
        return f"2. 3D MARKER SEEN BY {observed_info['observer_agent']}", (255, 209, 102), "dropout_exited"
    if arrived:
        return "1. ORBIT SWEEP IN PROGRESS | VERIFIER STANDBY", (87, 222, 255), "marker_observed"
    return "0. STAGING -> DEPLOYING TO ORBIT SECTORS", (87, 222, 255), "staging"


def render_demo_frame(
    images,
    task,
    agents,
    elapsed,
    reached_phases,
    *,
    geom,
    marker_info,
    arrived,
    covered_deg,
    uncovered_gap_deg,
    seam_stats,
    per_drone_intervals,
    observed_info,
    dropout_info,
    cleared_info,
    verify_hold_s,
    joint_hold_s,
    trails_xy,
):
    canvas = np.full((1080, 1920, 3), [18, 22, 28], np.uint8)
    font = cv2.FONT_HERSHEY_SIMPLEX
    c = task["criteria"]
    dp_cfg = task["nominal_dropout"]
    dropout_agent = dp_cfg["agent"]
    resume_agent = dp_cfg["resume_agent"]
    verifier_agent = dp_cfg["verifier_agent"]
    phase_order = task["phase_order"]

    status_text, status_color, active_ms = _banner_status(
        arrived, observed_info, dropout_info, cleared_info,
        covered_deg, verify_hold_s, joint_hold_s, float(c["joint_hold_s"]),
    )

    cv2.rectangle(canvas, (0, 0), (1920, 44), (26, 32, 42), -1)
    cv2.putText(canvas, f"COFLY-S  |  {task['task_id']} (INDUSTRIAL PLANT) DROPOUT RESUME & VERIFY", (20, 30), font, 0.56, (242, 245, 248), 2, cv2.LINE_AA)
    cv2.putText(canvas, status_text, (1030, 30), font, 0.50, status_color, 2, cv2.LINE_AA)
    cv2.putText(canvas, f"t = {elapsed:05.2f} s", (1750, 30), font, 0.64, (226, 232, 240), 2, cv2.LINE_AA)

    overview_img = images["overview"]
    if overview_img.shape[:2] != (720, 1280):
        overview_img = cv2.resize(overview_img, (1280, 720), interpolation=cv2.INTER_AREA)
    canvas[44:764, 0:1280] = overview_img
    cv2.rectangle(canvas, (14, 56), (720, 88), (18, 22, 28), -1)
    cv2.putText(
        canvas,
        f"OVERVIEW  /  CHIMNEY TOWER 03 3D MARKER ({marker_info['wall_face'].upper()} @ {marker_info['azimuth_deg']:.0f}d)",
        (24, 79), font, 0.47, (235, 240, 245), 1, cv2.LINE_AA,
    )

    cv2.line(canvas, (1280, 44), (1280, 1080), (48, 58, 72), 2)
    for idx, name in enumerate(task["names"]):
        y0 = 44 + idx * 224
        accent = DRONE_COLORS_RGB[name]
        if name == dropout_agent:
            tag = "OUTER PARK" if dropout_info is not None else "ORBITER / FAULT"
        elif name == resume_agent:
            tag = "ORBIT + RESUME"
        elif name == verifier_agent:
            tag = f"VERIFY ({verify_hold_s:.1f}s)" if cleared_info is not None else "STANDBY"
        else:
            tag = "ORBITER"

        cv2.rectangle(canvas, (1280, y0), (1920, y0 + 24), (26, 32, 42), -1)
        cv2.rectangle(canvas, (1280, y0), (1286, y0 + 24), accent, -1)
        cv2.putText(canvas, f"{name}  /  {tag} (FPV {task['camera_mount']['pitch_deg']:.0f}d)", (1296, y0 + 18), font, 0.44, accent, 1, cv2.LINE_AA)
        fpv = cv2.resize(images[name], (352, 198), interpolation=cv2.INTER_AREA)
        canvas[y0 + 24:y0 + 222, 1280:1632] = fpv
        cv2.rectangle(canvas, (1632, y0 + 24), (1920, y0 + 222), (22, 27, 35), -1)

        r_m = geom["radii_m"][name]
        az_d = geom["azimuths_deg"][name]
        spd = geom["speeds_mps"][name]
        mvis = geom["marker_visibility"][name]
        if mvis is not None and mvis["in_frame"]:
            m_txt = f"MrkUV: ({mvis['u']:.2f},{mvis['v']:.2f})"
            m_col = (52, 211, 153)
            d_txt = f"MrkD:  {mvis['dist_m']:4.2f}m c={mvis['front_cos']:.2f}"
        else:
            m_txt = "MrkUV: OUT OF FOV"
            m_col = (148, 163, 184)
            d_txt = f"MrkD:  {mvis['dist_m']:4.2f}m" if mvis is not None else "MrkD:  --"

        col_flag = agents[name]["collision"]
        strip = [
            (f"Az/R:  {az_d:5.1f}d / {r_m:4.1f}m", accent),
            (m_txt, m_col),
            (d_txt, (226, 232, 240)),
            (f"Speed: {spd:4.2f} m/s", (203, 213, 225)),
            (f"AGL:   {geom['agls_m'][name]:4.1f}m | Col:{'Y' if col_flag else '0'}", (248, 113, 113) if col_flag else (52, 211, 153)),
        ]
        for r_idx, (txt, col) in enumerate(strip):
            cv2.putText(canvas, txt, (1644, y0 + 52 + r_idx * 34), font, 0.41, col, 1, cv2.LINE_AA)

    cv2.line(canvas, (0, 764), (1280, 764), (48, 58, 72), 2)
    pill_specs = (
        ("staging", "1. STAGING"),
        ("marker_observed", "2. MARKER FOV"),
        ("dropout_exited", "3. FAULT EXIT"),
        ("sector_cleared", "4. SEC CLEARED"),
        ("verify_and_coverage_complete", "5. 360+VERIFY"),
    )
    pill_w = 238
    for idx, (key, title) in enumerate(pill_specs):
        px = 14 + idx * (pill_w + 15)
        py = 774
        done = key in reached_phases
        active = (not done) and (active_ms == key)
        bg = (24, 62, 50) if done else ((58, 48, 24) if active else (26, 32, 42))
        border = (52, 211, 153) if done else ((255, 209, 102) if active else (56, 66, 82))
        cv2.rectangle(canvas, (px, py), (px + pill_w, py + 48), bg, -1)
        cv2.rectangle(canvas, (px, py), (px + pill_w, py + 48), border, 2)
        tag = f"OK {reached_phases[key]['t_s']:.1f}s" if done else ("ACTIVE" if active else "WAIT")
        cv2.putText(canvas, title, (px + 10, py + 21), font, 0.42, (240, 244, 248), 1, cv2.LINE_AA)
        cv2.putText(canvas, tag, (px + 10, py + 40), font, 0.37, border, 1, cv2.LINE_AA)

    _draw_minimap(
        canvas, task, agents, trails_xy, per_drone_intervals, marker_info, observed_info, dropout_info, cleared_info, 14, 834, 490, 232
    )

    cv2.rectangle(canvas, (518, 834), (1264, 1066), (26, 32, 42), -1)
    cv2.rectangle(canvas, (518, 834), (1264, 838), (87, 222, 255), -1)
    obs_str = "PENDING" if observed_info is None else f"{observed_info['observer_agent']}@{observed_info['observer_azimuth_deg']:.1f}d"
    bp_str = "PENDING" if dropout_info is None else f"{dropout_agent}@{dropout_info['dropout_az_deg']:.1f}d"
    ver_str = f"HOLD {verify_hold_s:.2f}s/{c['verify_hold_s']:.1f}s" if cleared_info is not None else "WAIT CLEAR"
    air_col = any(agents[n]["collision"] for n in task["names"])
    info_lines = [
        ("OBSERVATION-DRIVEN BREAKPOINT RESUME & VERIFY", (87, 222, 255), 0.47, 2),
        (f"Coverage: {covered_deg:5.1f} / 360.0d   |   Uncovered Gap: {uncovered_gap_deg:5.2f}d", (226, 232, 240), 0.43, 1),
        (f"Max Seam Ov: {seam_stats['max_single_seam_overlap_deg']:4.1f}d   |   3D Marker: {marker_info['azimuth_deg']:.1f}d", (226, 232, 240), 0.42, 1),
        (f"FOV Obs: {obs_str}  |  Drop BP: {bp_str}  |  Verify: {ver_str}", (255, 209, 102), 0.40, 1),
        (
            f"Fault R: {geom['radii_m'][dropout_agent]:.2f}m  |  Min Sep: {geom['min_pair_m']:.2f}m  |  Min AGL: {geom['min_agl_m']:.1f}m",
            (52, 211, 153) if (geom["min_pair_m"] >= c["min_separation_m"] and not air_col) else (248, 113, 113),
            0.42, 1,
        ),
    ]
    for idx, (text, col, scale, thick) in enumerate(info_lines):
        cv2.putText(canvas, text, (534, 870 + idx * 42), font, scale, col, thick, cv2.LINE_AA)

    cv2.line(canvas, (1280, 940), (1920, 940), (48, 58, 72), 2)
    cv2.rectangle(canvas, (1296, 950), (1904, 1068), (26, 32, 42), -1)
    cv2.rectangle(canvas, (1296, 950), (1904, 954), (52, 211, 153), -1)
    summary = [
        (f"TASK: {task['task_id']}  |  {len(reached_phases)}/{len(phase_order)} MILESTONES PASSED", (52, 211, 153), 0.48, 2),
        (f"Map_ChemicalPlant_1 (UnrealZoo UE 5.7)  |  3D Marker Az={marker_info['azimuth_deg']:.1f}d", (203, 213, 225), 0.40, 1),
        (f"Verify Hold: {verify_hold_s:.2f}s  |  Joint Hold: {joint_hold_s:.2f}s / {c['joint_hold_s']:.1f}s", status_color, 0.43, 1),
    ]
    for idx, (text, col, scale, thick) in enumerate(summary):
        cv2.putText(canvas, text, (1310, 986 + idx * 34), font, scale, col, thick, cv2.LINE_AA)
    return canvas


def read_observations(api, task: dict, cam_ids: dict, stamp_ns: int, prev_pos_ned: dict, dt_s: float) -> dict:
    client = api.client
    cam_cfg = task["camera_mount"]
    agents = {}
    for name in task["names"]:
        loc_ue = _parse_floats(client.request(f"vget /object/{name}/location"), 3)
        rot_pyr = _parse_floats(client.request(f"vget /object/{name}/rotation"), 3)
        hit = _parse_hit(client.request(f"vbp {name} get_hit"))
        cid = cam_ids[name]
        cam_loc_ue = _parse_floats(client.request(f"vget /camera/{cid}/location"), 3)
        cam_rot_pyr = _parse_floats(client.request(f"vget /camera/{cid}/rotation"), 3)

        pos_ned = ue_cm_to_ned_m(loc_ue)
        if name in prev_pos_ned and dt_s > 0:
            vel_ned = [(pos_ned[k] - prev_pos_ned[name][k]) / dt_s for k in range(3)]
        else:
            vel_ned = [0.0, 0.0, 0.0]

        agents[name] = {
            "position_world_ned_m": pos_ned,
            "position_ue_cm": loc_ue,
            "velocity_world_ned_mps": vel_ned,
            "quaternion_xyzw": euler_zyx_to_quat(rot_pyr[2], rot_pyr[0], rot_pyr[1]),
            "yaw_deg": rot_pyr[1],
            "collision": hit,
            "camera": {
                "position_world_ned_m": ue_cm_to_ned_m(cam_loc_ue),
                "quaternion_xyzw": euler_zyx_to_quat(cam_rot_pyr[2], cam_rot_pyr[0], cam_rot_pyr[1]),
                "hfov_deg": float(cam_cfg["hfov_deg"]),
                "size_px": list(cam_cfg["size_px"]),
                "pitch_deg": cam_rot_pyr[0],
                "simulation_timestamp_ns": stamp_ns,
            },
        }
    return agents


def read_images_rgb(api, cam_ids: dict) -> dict:
    images = {}
    for key in ("overview", *NAMES):
        cid = cam_ids[key]
        raw = api.client.request(f"vget /camera/{cid}/lit bmp", timeout=30)
        bgr = api.decoder.decode_img(raw, "bmp", False)
        images[key] = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    return images


def capture_episode(
    api,
    task: dict,
    out_dir: Path,
    cam_ids: dict,
    scene_objects: dict,
    *,
    keyframe_dir: Path | None = None,
) -> dict:
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    if keyframe_dir is not None:
        Path(keyframe_dir).mkdir(parents=True, exist_ok=True)

    marker_info = scene_objects["red_anomaly_marker"]
    nominal_verify = derive_verify_station(task, marker_info)
    marker_az = wrap_360(marker_info["azimuth_deg"])

    c = task["criteria"]
    dp_cfg = task["nominal_dropout"]
    dropout_agent = dp_cfg["agent"]
    verifier_agent = dp_cfg["verifier_agent"]
    orbit_drones = [n for n in task["names"] if n != verifier_agent]
    active_orbiters = [n for n in orbit_drones if n != dropout_agent]
    phase_order = list(task["phase_order"])
    uv_margin = float(c["scout_marker_uv_margin"])
    r_min, r_max = float(c["orbit_r_min_m"]), float(c["orbit_r_max_m"])
    alt_min, alt_max = float(c["alt_min_ned_m"]), float(c["alt_max_ned_m"])

    frames = []
    reached_phases = {}
    phase_idx = 0
    arrived_sectors = False
    t_sweep_start_actual = None
    entry_hold_since = None
    prev_az = dict.fromkeys(orbit_drones, None)
    swept_intervals = []
    per_drone_intervals = {n: [] for n in orbit_drones}

    obs_since_ns = None
    obs_streak = 0
    obs_cand_agent = None
    observed_info = None
    dropout_info = None
    dropout_exited_idx = None
    cleared_info = None
    verify_hold_since = None
    best_verify_hold_s = 0.0
    joint_hold_since = None
    joint_hold_s = 0.0
    trails_xy = {n: [] for n in task["names"]}
    prev_pos_ned = {}

    zero = 1_000_000_000_000
    step_ns = round(STEP * 1e9)
    max_frames = int(T_TOTAL_MAX * HZ)

    video_path = out_dir / "demo_video.mp4"
    writer = DemoVideoWriter(video_path, width=1920, height=1080, nominal_hz=HZ)
    try:
        for idx in range(max_frames):
            stamp = zero + idx * step_ns
            t = idx * STEP
            agents = read_observations(api, task, cam_ids, stamp, prev_pos_ned, STEP)
            prev_pos_ned = {n: list(agents[n]["position_world_ned_m"]) for n in task["names"]}
            images = read_images_rgb(api, cam_ids)
            geom = frame_geometry(task, agents, marker_info=marker_info)

            for n in task["names"]:
                trails_xy[n].append(agents[n]["position_world_ned_m"][:2])
                if agents[n]["collision"] and geom["agls_m"][n] > c["ground_contact_margin_m"]:
                    raise RuntimeError(f"Airborne collision for {n} at t={t:.2f}s")

            if idx == 0:
                reached_phases["staging"] = {"frame": idx, "t_s": t}
                phase_idx = 1

            if not arrived_sectors and phase_idx == 1:
                entry_ok = all(
                    abs(geom["radii_m"][n] - float(task["parameters"]["orbit_radius_m"])) <= 0.55
                    and abs(wrap_deg(geom["azimuths_deg"][n] - float(task["agents"][n]["start_az_deg"]))) <= 5.0
                    and geom["speeds_mps"][n] <= 0.35
                    for n in orbit_drones
                )
                if entry_ok:
                    if entry_hold_since is None:
                        entry_hold_since = stamp
                    if (stamp - entry_hold_since) / 1e9 >= 0.50:
                        arrived_sectors = True
                        t_sweep_start_actual = t
                        for n in orbit_drones:
                            prev_az[n] = geom["azimuths_deg"][n]
                        print(f"Orbit entry stabilized at frame {idx} (t={t:.2f}s)", flush=True)
                else:
                    entry_hold_since = None

            if arrived_sectors:
                for n in orbit_drones:
                    if n == dropout_agent and dropout_info is not None:
                        continue
                    on_orbit = (r_min <= geom["radii_m"][n] <= r_max) and (alt_min <= geom["positions"][n][2] <= alt_max)
                    if on_orbit:
                        if prev_az[n] is not None:
                            d_az = wrap_deg(geom["azimuths_deg"][n] - prev_az[n])
                            if d_az > 0.0 and abs(d_az) <= c["max_step_az_deg"] and geom["target_in_frame"][n]:
                                add_arc_interval(swept_intervals, prev_az[n], d_az)
                                add_arc_interval(per_drone_intervals[n], prev_az[n], d_az)
                        prev_az[n] = geom["azimuths_deg"][n]
                    else:
                        prev_az[n] = None

            if arrived_sectors and observed_info is None:
                best_obs = None
                for n in orbit_drones:
                    vis = geom["marker_visibility"][n]
                    if (
                        vis is not None
                        and vis["in_frame"]
                        and uv_margin <= vis["u"] <= (1.0 - uv_margin)
                        and uv_margin <= vis["v"] <= (1.0 - uv_margin)
                        and vis["front_cos"] >= c["scout_marker_min_front_cos"]
                        and vis["dist_m"] <= c["scout_marker_max_dist_m"]
                    ):
                        if best_obs is None or vis["front_cos"] > best_obs[1]["front_cos"]:
                            best_obs = (n, vis)
                if best_obs is not None:
                    n_obs, v_obs = best_obs
                    if obs_cand_agent == n_obs and obs_since_ns is not None:
                        obs_streak += 1
                    else:
                        obs_cand_agent = n_obs
                        obs_since_ns = stamp
                        obs_streak = 1
                    if (stamp - obs_since_ns) / 1e9 >= c["scout_marker_min_obs_s"] - 1e-6 or obs_streak >= 2:
                        observed_info = {
                            "frame": idx, "t_s": t,
                            "observer_agent": n_obs,
                            "observer_azimuth_deg": geom["azimuths_deg"][n_obs],
                            "marker_dist_m": v_obs["dist_m"],
                            "front_cos": v_obs["front_cos"],
                            "uv": [v_obs["u"], v_obs["v"]],
                        }
                        reached_phases["marker_observed"] = dict(observed_info)
                        phase_idx = 2
                        print(f"Marker observed by {n_obs} @ az={geom['azimuths_deg'][n_obs]:.1f}d (t={t:.2f}s)", flush=True)
                else:
                    obs_cand_agent = None
                    obs_since_ns = None
                    obs_streak = 0

            if observed_info is not None and dropout_info is None:
                az_dp = geom["azimuths_deg"][dropout_agent]
                if wrap_deg(az_dp - float(dp_cfg["dropout_az_deg"])) >= -0.5:
                    dropout_info = {"frame": idx, "t_s": t, "dropout_az_deg": az_dp, "r_orbit_ref_m": geom["radii_m"][dropout_agent]}
                    print(f"Dropout triggered for {dropout_agent} @ az={az_dp:.1f}d (t={t:.2f}s)", flush=True)

            if dropout_info is not None and dropout_exited_idx is None:
                if geom["radii_m"][dropout_agent] >= max(r_max, float(task["parameters"]["orbit_radius_m"]) + 4.0):
                    dropout_exited_idx = idx
                    reached_phases["dropout_exited"] = {"frame": idx, "t_s": t, "exit_radius_m": geom["radii_m"][dropout_agent]}
                    phase_idx = 3

            _, covered_now, _, gap_now = merge_circle_intervals(swept_intervals)
            seam_stats = compute_seam_overlaps(per_drone_intervals)
            if observed_info is not None and dropout_exited_idx is not None and cleared_info is None:
                dp_clear = (
                    math.dist(geom["positions"][dropout_agent], nominal_verify["world_ned_m"]) >= c["vacate_radius_m"]
                    and math.dist(geom["positions"][dropout_agent], marker_info["center_world_ned_m"]) >= c["vacate_radius_m"]
                )
                peers_clear = all(
                    math.dist(geom["positions"][n], nominal_verify["world_ned_m"]) >= c["vacate_radius_m"]
                    and math.dist(geom["positions"][n], marker_info["center_world_ned_m"]) >= c["vacate_radius_m"]
                    and abs(wrap_deg(geom["azimuths_deg"][n] - marker_az)) >= c["vacate_sector_deg"]
                    for n in active_orbiters
                )
                merged_now, _, _, _ = merge_circle_intervals(swept_intervals)
                if dp_clear and peers_clear and interval_covers_arc(merged_now, marker_az, c["vacate_sector_deg"]):
                    cleared_info = {"frame": idx, "t_s": t}
                    reached_phases["sector_cleared"] = dict(cleared_info)
                    phase_idx = 4
                    print(f"Sector cleared at frame {idx} (t={t:.2f}s)", flush=True)

            v_vis = geom["marker_visibility"][verifier_agent]
            if cleared_info is not None and idx > cleared_info["frame"] and v_vis is not None:
                ver_alt_ok = alt_min <= geom["positions"][verifier_agent][2] <= alt_max
                at_verify = (
                    c["verify_min_dist_m"] <= v_vis["dist_m"] <= c["verify_max_dist_m"]
                    and v_vis["in_frame"]
                    and abs(v_vis["u"] - 0.5) <= c["verify_fov_center_u_tol"]
                    and abs(v_vis["v"] - 0.5) <= c["verify_fov_center_v_tol"]
                    and v_vis["front_cos"] >= c["verify_min_front_cos"]
                    and ver_alt_ok
                    and geom["speeds_mps"][verifier_agent] <= c["verify_hold_speed_mps"]
                )
                if at_verify:
                    verify_hold_since = stamp if verify_hold_since is None else verify_hold_since
                    best_verify_hold_s = max(best_verify_hold_s, (stamp - verify_hold_since) / 1e9)
                else:
                    verify_hold_since = None

                orbiters_settled = (
                    covered_now >= c["min_target_coverage_deg"]
                    and gap_now <= c["max_uncovered_gap_deg"]
                    and all(
                        r_min <= geom["radii_m"][n] <= r_max
                        and alt_min <= geom["positions"][n][2] <= alt_max
                        and geom["speeds_mps"][n] <= c["max_hold_speed_mps"]
                        and math.dist(geom["positions"][n], nominal_verify["world_ned_m"]) >= c["vacate_radius_m"]
                        for n in active_orbiters
                    )
                    and (
                        dropout_info is not None
                        and geom["radii_m"][dropout_agent] >= max(c["min_outer_park_radius_m"], dropout_info["r_orbit_ref_m"] + c["min_dropout_exit_delta_r_m"])
                        and alt_min <= geom["positions"][dropout_agent][2] <= alt_max
                        and geom["speeds_mps"][dropout_agent] <= c["dropout_park_max_speed_mps"]
                    )
                )
                if at_verify and orbiters_settled:
                    joint_hold_since = stamp if joint_hold_since is None else joint_hold_since
                    joint_hold_s = (stamp - joint_hold_since) / 1e9
                    if phase_idx == 4 and best_verify_hold_s >= c["verify_hold_s"] - 1e-6 and joint_hold_s >= c["joint_hold_s"] - 1e-6:
                        reached_phases["verify_and_coverage_complete"] = {"frame": idx, "t_s": t}
                        phase_idx = 5
                        print(f"Reached verify_and_coverage_complete at t={t:.2f}s", flush=True)
                else:
                    joint_hold_since = None
                    joint_hold_s = 0.0

            hud_rgb = render_demo_frame(
                images, task, agents, t, reached_phases,
                geom=geom, marker_info=marker_info, arrived=arrived_sectors,
                covered_deg=covered_now, uncovered_gap_deg=gap_now, seam_stats=seam_stats,
                per_drone_intervals=per_drone_intervals, observed_info=observed_info,
                dropout_info=dropout_info, cleared_info=cleared_info,
                verify_hold_s=best_verify_hold_s, joint_hold_s=joint_hold_s, trails_xy=trails_xy,
            )
            writer.add_rgb(hud_rgb, stamp, zero)

            if keyframe_dir is not None:
                bgr_kf = cv2.cvtColor(hud_rgb, cv2.COLOR_RGB2BGR)
                if idx == 0:
                    cv2.imwrite(str(Path(keyframe_dir) / "f000_start.png"), bgr_kf)
                elif dropout_info is not None and not (Path(keyframe_dir) / "f_dropout.png").exists():
                    cv2.imwrite(str(Path(keyframe_dir) / "f_dropout.png"), bgr_kf)
                elif cleared_info is not None and not (Path(keyframe_dir) / "f_cleared.png").exists():
                    cv2.imwrite(str(Path(keyframe_dir) / "f_cleared.png"), bgr_kf)

            command_fleet(
                api.client, task, agents, t,
                marker_info=marker_info,
                t_sweep_start_actual=t_sweep_start_actual,
                dropout_az_deg=dropout_info["dropout_az_deg"] if dropout_info else None,
                t_drop_actual=dropout_info["t_s"] if dropout_info else None,
                t_cleared_actual=cleared_info["t_s"] if cleared_info else None,
            )
            frames.append({"frame": idx, "simulation_timestamp_ns": stamp, "t_s": t, "agents": agents})

            if idx % 40 == 0:
                print(
                    f"Frame {idx:3d}  t={t:5.2f}s  cov={covered_now:5.1f}d  gap={gap_now:5.1f}d  sep={geom['min_pair_m']:.2f}m",
                    flush=True,
                )
            if phase_idx == len(phase_order) and joint_hold_since is not None and joint_hold_s >= c["joint_hold_s"] + 0.35:
                if keyframe_dir is not None:
                    cv2.imwrite(str(Path(keyframe_dir) / "f_final.png"), cv2.cvtColor(hud_rgb, cv2.COLOR_RGB2BGR))
                break
            step_wait(api.client, STEP_TICKS)
    finally:
        writer.close()

    traj_payload = {
        "schema": "cofly-trajectory-v2",
        "task_id": task["task_id"],
        "map": task["map"],
        "scene_id": task["scene_id"],
        "hz": HZ,
        "scene_objects": scene_objects,
        "frames": frames,
    }
    write_json(out_dir / "trajectory.json", traj_payload)
    result = evaluate(task, traj_payload)
    write_json(out_dir / "metrics.json", result)
    if not result["success"]:
        raise RuntimeError(f"Episode failed evaluation: {json.dumps(result, ensure_ascii=False)}")
    print(
        f"L3-3 S3 PASS: {len(frames)} frames, cov={result['covered_union_deg']:.1f}d, "
        f"gap={result['uncovered_gap_deg']:.2f}d, verify_hold={result['best_verify_hold_s']:.2f}s",
        flush=True,
    )
    return result
