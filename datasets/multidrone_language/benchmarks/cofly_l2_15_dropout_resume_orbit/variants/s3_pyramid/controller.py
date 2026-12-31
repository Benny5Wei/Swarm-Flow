"""Orbital coverage controller and HUD for CoFly-S L2-15."""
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
    compass_az_deg,
    evaluate,
    inward_yaw_deg,
    ned_m_to_ue_cm,
    ring_point_ned,
    wrap_360,
    wrap_deg,
    yaw_quat,
)

from cofly_l2_15_dropout_resume_orbit.motor_loss import fall_position
HZ = 10
STEP = 1.0 / HZ
STEP_TICKS = 6
DEMO_W = 1920
DEMO_H = 1080

T_INIT_HOLD = 1.0
T_DEPLOY = 6.5
DEPLOY_END_S = T_INIT_HOLD + T_DEPLOY  # 7.5
T_ENTRY_HOLD = 0.8
SWEEP_START_S = DEPLOY_END_S + T_ENTRY_HOLD  # 8.3
T_PRE_DROP = 6.5
T_DROP_S = SWEEP_START_S + T_PRE_DROP  # 14.8
T_POST_SWEEP = 36.5
ORBIT_END_S = T_DROP_S + T_POST_SWEEP  # 33.3
T_FINAL_HOLD = 2.7
TOTAL_END_S = ORBIT_END_S + T_FINAL_HOLD  # 36.0

DRONE_COLORS_RGB = {
    "Drone1": (87, 222, 255),
    "Drone2": (52, 211, 153),
    "Drone3": (255, 209, 102),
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


def _min_jerk(u: float) -> float:
    u = max(0.0, min(1.0, float(u)))
    return u * u * u * (10.0 + u * (-15.0 + 6.0 * u))


def build_dropout_schedule(spec: dict, *, dropout_drone: str | None = None) -> dict:
    names = list(spec["names"])
    drop_d = dropout_drone or spec["parameters"]["nominal_dropout_drone"]
    if drop_d not in names:
        raise ValueError(f"Unknown dropout drone {drop_d}")
    pre_deg = float(spec["parameters"]["dropout_pre_sweep_deg"])
    seam_deg = float(spec["parameters"]["seam_overlap_deg"])

    start_az = {n: float(spec["sectors"][n]["start_az_deg"]) for n in names}
    drop_s = start_az[drop_d]
    others = [n for n in names if n != drop_d]
    pred_d = min(others, key=lambda n: (drop_s - start_az[n]) % 360.0)
    succ_d = next((n for n in others if n != pred_d), pred_d)

    breakpoint_az = wrap_360(drop_s + pre_deg)
    pred_span_to_succ = (start_az[succ_d] - start_az[pred_d]) % 360.0
    if pred_span_to_succ < 1e-3:
        pred_span_to_succ = 360.0
    succ_span_to_pred = 360.0 - pred_span_to_succ

    target_total_arc = {pred_d: pred_span_to_succ + seam_deg, drop_d: pre_deg}
    if succ_d != pred_d:
        target_total_arc[succ_d] = succ_span_to_pred + seam_deg
    return {
        "dropout_drone": drop_d,
        "pred_survivor": pred_d,
        "succ_survivor": succ_d,
        "start_az": start_az,
        "breakpoint_az": breakpoint_az,
        "target_total_arc": target_total_arc,
    }


def _c2_post_drop_arc(u: float, total_after_drop: float, initial_omega_norm: float) -> float:
    u = max(0.0, min(1.0, float(u)))
    v0 = max(0.0, min(2.0 * total_after_drop, initial_omega_norm))
    h0 = u * (1.0 - u) * (1.0 - u)
    return total_after_drop * _min_jerk(u) + v0 * h0


def reference_pose(spec: dict, sched: dict, name: str, t: float) -> tuple[np.ndarray, float]:
    t2d = spec["target"]["target_2d_ned_m"]
    r_orb = float(spec["parameters"]["orbit_radius_m"])
    z_orb = float(spec["parameters"]["orbit_z_ned_m"])
    sec = spec["sectors"][name]
    r0, az0 = float(sec["staging_polar"][0]), float(sec["staging_polar"][1])
    z_off = float(sec.get("deploy_z_offset_m", 0.0))
    az_start = float(sched["start_az"][name])
    drop_d = sched["dropout_drone"]
    pre_deg = float(spec["parameters"]["dropout_pre_sweep_deg"])

    if t <= T_INIT_HOLD:
        r, az, z = r0, az0, z_orb
    elif t <= DEPLOY_END_S:
        s = (t - T_INIT_HOLD) / T_DEPLOY
        u = _min_jerk(s)
        r = r0 + _min_jerk(min(1.0, s / 0.65)) * (r_orb - r0)
        ddir = float(sec.get("deploy_dir", 1.0))
        d_az = ((az_start - az0) % 360.0) if ddir >= 0.0 else (-((az0 - az_start) % 360.0))
        az = wrap_360(az0 + u * d_az)
        z = z_orb + z_off * math.sin(math.pi * s)
    elif t <= SWEEP_START_S:
        r, az, z = r_orb, az_start, z_orb
    elif t <= T_DROP_S:
        u = (t - SWEEP_START_S) / T_PRE_DROP
        if name == drop_d:
            arc = pre_deg * _min_jerk(u)
        else:
            arc = pre_deg * (u - math.sin(math.pi * u) / math.pi)
        r, az, z = r_orb, wrap_360(az_start + arc), z_orb
    elif name == drop_d:
        r, az, z = r_orb, wrap_360(az_start + pre_deg), z_orb
    else:
        u = (t - T_DROP_S) / T_POST_SWEEP
        v0_norm = 2.0 * pre_deg * (T_POST_SWEEP / T_PRE_DROP)
        remaining_arc = sched["target_total_arc"][name] - pre_deg
        arc = pre_deg + _c2_post_drop_arc(u, remaining_arc, v0_norm)
        r, az, z = r_orb, wrap_360(az_start + arc), z_orb
        if len(spec["names"]) == 2:
            # The survivor transfers above the arc already imaged by the failed drone.
            start_gap = (sched["start_az"][drop_d] - az_start) % 360.0
            seam = spec["parameters"]["seam_overlap_deg"]
            industrial = spec["scene_id"] == "industrial_plant"
            lift_start = 3.5 if industrial else seam
            recovery_lead = 16.0 if industrial else seam
            lift = min(_min_jerk((arc - start_gap - lift_start) / 5.0),
                       _min_jerk((start_gap + pre_deg - recovery_lead - arc) / 5.0))
            z -= 3.5 * lift

    pos = np.array(ring_point_ned(t2d, r, az, z), dtype=float)
    yaw = wrap_deg(inward_yaw_deg(t2d, pos[:2]))
    return pos, yaw


def simulate_reference_trajectory(spec: dict, *, dropout_drone: str | None = None) -> dict:
    sched = build_dropout_schedule(spec, dropout_drone=dropout_drone)
    cam_cfg = spec["camera_mount"]
    frames = []
    n_steps = int(round(TOTAL_END_S * HZ)) + 1
    eps = 0.005
    drop_frame = int(round(T_DROP_S * HZ))
    for k in range(n_steps):
        t = round(k * STEP, 4)
        stamp_ns = 1_000_000_000 + int(round(t * 1e9))
        agents = {}
        for name in spec["names"]:
            pos, yaw = reference_pose(spec, sched, name, t)
            nxt, _ = reference_pose(spec, sched, name, t + eps)
            prv, _ = reference_pose(spec, sched, name, max(0.0, t - eps))
            vel = (nxt - prv) / ((t + eps) - max(0.0, t - eps))
            if t <= T_INIT_HOLD or t >= ORBIT_END_S + 0.4 or (name == sched["dropout_drone"] and t >= T_DROP_S + 6.0):
                vel = np.zeros(3, dtype=float)
            failed = name == sched["dropout_drone"] and k >= drop_frame
            if failed:
                ground = spec["site"]["ground_z_ned_m"]
                p0 = pos
                pos = np.asarray(fall_position(p0, t - T_DROP_S, ground))
                nxt_fail = np.asarray(fall_position(p0, t - T_DROP_S + STEP, ground))
                vel = (nxt_fail - pos) / STEP
            agents[name] = {
                "position_world_ned_m": [float(v) for v in pos],
                "velocity_world_ned_mps": [float(v) for v in vel],
                "quaternion_xyzw": yaw_quat(yaw, 0.0),
                "collision": False,
                "camera": {
                    "position_world_ned_m": [float(v) for v in pos],
                    "quaternion_xyzw": yaw_quat(yaw, float(cam_cfg["pitch_deg"])),
                    "hfov_deg": float(cam_cfg["hfov_deg"]),
                    "size_px": list(cam_cfg["size_px"]),
                    "simulation_timestamp_ns": stamp_ns,
                },
            }
            if failed:
                del agents[name]["camera"]
                agents[name]["camera_lost"] = True
        frames.append({"frame": k, "simulation_timestamp_ns": stamp_ns, "t_s": t, "agents": agents})
    events = [{
        "type": "logical_node_dropout",
        "frame": drop_frame,
        "t_s": round(drop_frame * STEP, 2),
        "drone": sched["dropout_drone"],
        "mechanism": "simulator_power_loss",
    }]
    return {
        "schema": "cofly-trajectory-v1",
        "task_id": spec["task_id"],
        "hz": HZ,
        "events": events,
        "frames": frames,
    }


def command_drones(client, spec: dict, sched: dict, agents: dict, t_s: float) -> None:
    """Closed-loop feedforward + PD tracker driving UnrealZoo BP_Drone_customized."""
    for name in spec["names"]:
        if t_s >= T_DROP_S and name == sched["dropout_drone"]:
            continue
        tgt_now_ned, desired_yaw = reference_pose(spec, sched, name, t_s)
        tgt_next_ned, _ = reference_pose(spec, sched, name, t_s + STEP)
        pos_ue = np.array(agents[name]["position_ue_cm"], dtype=float)
        vel_ned = agents[name]["velocity_world_ned_mps"]
        vel_ue = np.array([vel_ned[0] * 100.0, vel_ned[1] * 100.0, -vel_ned[2] * 100.0], dtype=float)

        tgt_now = np.array(ned_m_to_ue_cm(tgt_now_ned.tolist()), dtype=float)
        tgt_next = np.array(ned_m_to_ue_cm(tgt_next_ned.tolist()), dtype=float)
        ff_ue = (tgt_next - tgt_now) / STEP
        err_ue = tgt_now - pos_ue
        v_cmd_ue = ff_ue + 2.5 * err_ue - 0.16 * vel_ue

        yaw_rad = math.radians(float(agents[name]["yaw_deg"]))
        fx, fy = math.cos(yaw_rad), math.sin(yaw_rad)
        rx, ry = -math.sin(yaw_rad), math.cos(yaw_rad)
        v_fwd = v_cmd_ue[0] * fx + v_cmd_ue[1] * fy
        v_lat = v_cmd_ue[0] * rx + v_cmd_ue[1] * ry
        v_z = v_cmd_ue[2]

        norm_fwd = float(np.clip(v_fwd / 950.0, -1.0, 1.0))
        norm_lat = float(np.clip(v_lat / 950.0, -1.0, 1.0))
        norm_z = float(np.clip(v_z / 350.0, -1.0, 1.0))
        yaw_err = wrap_deg(desired_yaw - float(agents[name]["yaw_deg"]))
        norm_yaw = float(np.clip(yaw_err / 32.0, -0.5, 0.5))
        client.request(f"vbp {name} set_move {norm_fwd:.4f} {norm_lat:.4f} {norm_z:.4f} {norm_yaw:.4f}")


def _draw_orbit_minimap(canvas_bgr, spec, agents, trails_xy, drop_d, t, x0, y0, w, h):
    cv2.rectangle(canvas_bgr, (x0, y0), (x0 + w, y0 + h), (35, 27, 22), -1)
    cv2.rectangle(canvas_bgr, (x0, y0), (x0 + w, y0 + h), (78, 62, 52), 1)
    font = cv2.FONT_HERSHEY_SIMPLEX
    cv2.putText(canvas_bgr, "CLOCKWISE ORBIT", (x0 + 10, y0 + 19),
                font, 0.36, (204, 188, 176), 1, cv2.LINE_AA)
    t2d = spec["target"]["target_2d_ned_m"]
    r_orb = float(spec["parameters"]["orbit_radius_m"])
    pad_l, pad_r, pad_t, pad_b = 18, 18, 28, 12
    scale = min((w - pad_l - pad_r) / 42.0, (h - pad_t - pad_b) / 38.0)
    cx = x0 + pad_l + 0.54 * (w - pad_l - pad_r)
    cy = y0 + pad_t + 0.50 * (h - pad_t - pad_b)

    def to_px(wx, wy):
        dn = wx - t2d[0]
        de = wy - t2d[1]
        return int(round(cx + de * scale)), int(round(cy - dn * scale))

    tc_px = to_px(t2d[0], t2d[1])
    cv2.circle(canvas_bgr, tc_px, max(1, int(round(r_orb * scale))), (98, 78, 64), 1, cv2.LINE_AA)
    cv2.circle(canvas_bgr, tc_px, 4, (68, 68, 239), -1, cv2.LINE_AA)

    for n in spec["names"]:
        pts_list = trails_xy.get(n, [])
        rgb = DRONE_COLORS_RGB[n]
        bgr = (rgb[2], rgb[1], rgb[0])
        if len(pts_list) >= 2:
            pts = np.array([to_px(px, py) for px, py in pts_list], dtype=np.int32)
            cv2.polylines(canvas_bgr, [pts], False, bgr, 1, cv2.LINE_AA)
        pt = to_px(*agents[n]["position_world_ned_m"][:2])
        col = (92, 92, 255) if (n == drop_d and t >= T_DROP_S) else bgr
        cv2.circle(canvas_bgr, pt, 5, col, -1, cv2.LINE_AA)
        tag = f"{n[-1]}*" if (n == drop_d and t >= T_DROP_S) else n[-1]
        cv2.putText(canvas_bgr, tag, (pt[0] + 7, pt[1] + 4), font, 0.38, col, 1, cv2.LINE_AA)


def render_demo_frame(images: dict, spec: dict, agents: dict, t: float, *,
                      covered_deg: float, gap_deg: float, drop_d: str,
                      active_milestone: str, trails_xy: dict) -> np.ndarray:
    """Compose 1920x1080 BGR frame for DemoVideoWriter.add_bgr: 720p overview + 3x FPVs + HUD."""
    canvas = np.full((DEMO_H, DEMO_W, 3), [28, 22, 18], np.uint8)
    font = cv2.FONT_HERSHEY_SIMPLEX

    ov = images.get("overview")
    if ov is not None:
        if ov.shape[:2] != (720, 1280):
            ov = cv2.resize(ov, (1280, 720), interpolation=cv2.INTER_AREA)
        canvas[0:720, 0:1280] = ov

    cv2.rectangle(canvas, (0, 0), (1280, 42), (26, 20, 16), -1)
    cv2.putText(canvas, f"{spec['task_id']} | FULL ORBIT INSPECTION",
                (16, 28), font, 0.62, (250, 242, 235), 2, cv2.LINE_AA)

    for idx, n in enumerate(spec["names"]):
        y0 = 12 + idx * 242
        x0 = 1296
        fpv = images.get(n)
        if fpv is not None:
            thumb = cv2.resize(fpv, (400, 225), interpolation=cv2.INTER_AREA) if fpv.shape[:2] != (225, 400) else fpv
            canvas[y0:y0 + 225, x0:x0 + 400] = thumb
        rgb = DRONE_COLORS_RGB[n]
        bgr = (rgb[2], rgb[1], rgb[0])
        border = (92, 92, 255) if (n == drop_d and t >= T_DROP_S) else bgr
        cv2.rectangle(canvas, (x0, y0), (x0 + 400, y0 + 225), border, 2)
        status = "CAMERA LOST" if (n == drop_d and t >= T_DROP_S) else "ACTIVE"
        cv2.rectangle(canvas, (x0, y0), (x0 + 185, y0 + 24), (26, 20, 16), -1)
        cv2.putText(canvas, f"{n} [{status}]", (x0 + 8, y0 + 17), font, 0.44, border, 1, cv2.LINE_AA)

    cv2.rectangle(canvas, (0, 720), (1920, 1080), (32, 24, 20), -1)
    cv2.putText(canvas, f"t = {t:5.2f}s   Phase: {active_milestone}   Union Cov: {covered_deg:5.1f}/360 deg (Gap: {gap_deg:4.1f} deg)",
                (24, 764), font, 0.65, (250, 242, 235), 2, cv2.LINE_AA)
    col_cnt = sum(1 for n in spec["names"] if agents[n].get("collision", False))
    drop_state = f"{drop_d} CAMERA LOST" if t >= T_DROP_S else "ALL ACTIVE"
    cv2.putText(canvas, f"Dropout: {drop_state}   Col: {col_cnt}",
                (24, 804), font, 0.56, (180, 230, 165) if col_cnt == 0 else (90, 90, 255), 1, cv2.LINE_AA)

    t2d = spec["target"]["target_2d_ned_m"]
    for idx, n in enumerate(spec["names"]):
        pos = agents[n]["position_world_ned_m"]
        r_now = math.hypot(pos[0] - t2d[0], pos[1] - t2d[1])
        az_now = compass_az_deg(t2d, pos[:2])
        spd = float(np.linalg.norm(agents[n]["velocity_world_ned_mps"]))
        rgb = DRONE_COLORS_RGB[n]
        bgr = (rgb[2], rgb[1], rgb[0])
        cv2.putText(canvas, f"{n}: R={r_now:4.1f}m  Az={az_now:5.1f}d  Z={pos[2]:5.1f}m  V={spd:3.1f}m/s",
                    (24, 855 + idx * 42), font, 0.52, bgr, 1, cv2.LINE_AA)

    _draw_orbit_minimap(canvas, spec, agents, trails_xy, drop_d, t, 1296, 738, 600, 326)
    return canvas
