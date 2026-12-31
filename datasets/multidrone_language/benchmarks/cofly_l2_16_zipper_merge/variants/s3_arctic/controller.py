"""Role-agnostic alternating zipper-merge controller & HUD for CoFly-S L2-16 S3 (Arctic)."""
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
    evaluate,
    heading_axes,
    ned_m_to_ue_cm,
    progress_and_lat,
    wrap_deg,
    yaw_quat,
)

NAMES = ["Drone1", "Drone2", "Drone3", "Drone4"]
HZ = 10
STEP = 1.0 / HZ
STEP_TICKS = 6
DEMO_W = 1920
DEMO_H = 1080

T_INIT_HOLD = 1.0
T_PAR_CRUISE = 3.5
PAR_END_S = T_INIT_HOLD + T_PAR_CRUISE  # 4.5
T_ZIPPER = 5.0
ZIP_END_S = PAR_END_S + T_ZIPPER  # 9.5
T_TRANSIT = 12.0
TRANSIT_END_S = ZIP_END_S + T_TRANSIT  # 16.0
T_FINAL_HOLD = 4.2
TOTAL_END_S = TRANSIT_END_S + T_FINAL_HOLD

DRONE_COLORS_RGB = {
    "Drone1": (87, 222, 255),
    "Drone2": (52, 211, 153),
    "Drone3": (255, 209, 102),
    "Drone4": (244, 114, 182),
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


def build_zipper_schedule(spec: dict, *, first_side: str = "L") -> dict:
    cor = spec["corridor"]
    origin = cor["origin_xy_ned_m"]
    heading = float(cor["heading_deg"])
    s0, lat0 = {}, {}
    for n in spec["names"]:
        p = spec["agents"][n]["start"]["world_ned_m"]
        s0[n], lat0[n] = progress_and_lat(p[:2], origin, heading)

    left_col = sorted([n for n in spec["names"] if lat0[n] < 0.0], key=lambda n: -s0[n])
    right_col = sorted([n for n in spec["names"] if lat0[n] > 0.0], key=lambda n: -s0[n])
    if len(left_col) != 2 or len(right_col) != 2:
        raise ValueError(f"Expected 2 left and 2 right drones at t=0, got L={left_col}, R={right_col}")

    if first_side == "L":
        order = [left_col[0], right_col[0], left_col[1], right_col[1]]
    else:
        order = [right_col[0], left_col[0], right_col[1], left_col[1]]

    spacing = float(cor["target_file_spacing_m"])
    slot_offset = {order[idx]: -idx * spacing for idx in range(4)}
    return {
        "order": order,
        "left_col": left_col,
        "right_col": right_col,
        "s0": s0,
        "lat0": lat0,
        "slot_offset": slot_offset,
        "par_end_s_lead": float(cor["merge_start_s_m"]),
        "merge_end_s_lead": float(cor["merge_end_s_m"]),
        "final_lead_s": float(cor["final_lead_s_m"]),
    }


def _travel(start, finish, t, duration, v_start, v_finish):
    u = min(1.0, max(0.0, t / duration))
    return (start + (finish - start) * u * u * (3.0 - 2.0 * u)
            + duration * u * (1.0 - u) * (v_start * (1.0 - u) - v_finish * u))


def reference_pose(spec: dict, sched: dict, name: str, t: float) -> tuple[np.ndarray, float]:
    cor = spec["corridor"]
    origin = np.array(cor["origin_xy_ned_m"], dtype=float)
    heading = float(cor["heading_deg"])
    z_cruise = float(cor["cruise_z_ned_m"])
    fwd, right = heading_axes(heading)

    s_start = sched["s0"][name]
    lat_start = sched["lat0"][name]
    s_par = s_start + (sched["par_end_s_lead"] - max(sched["s0"].values()))
    s_merge = sched["merge_end_s_lead"] + sched["slot_offset"][name]
    s_final = sched["final_lead_s"] + sched["slot_offset"][name]

    if t <= T_INIT_HOLD:
        s, lat = s_start, lat_start
    elif t <= PAR_END_S:
        s = _travel(s_start, s_par, t - T_INIT_HOLD, T_PAR_CRUISE, 0.0, 1.4)
        lat = lat_start
    elif t <= ZIP_END_S:
        u = (t - PAR_END_S) / T_ZIPPER
        s = _travel(s_par, s_merge, t - PAR_END_S, T_ZIPPER, 1.4, 2.2)
        lat = lat_start * (1.0 - _min_jerk(u))
    elif t <= TRANSIT_END_S:
        s = _travel(s_merge, s_final, t - ZIP_END_S, T_TRANSIT, 2.2, 0.0)
        lat = 0.0
    else:
        s = s_final
        lat = 0.0

    xy = origin + s * fwd + lat * right
    return np.array([float(xy[0]), float(xy[1]), z_cruise], dtype=float), heading


def simulate_reference_trajectory(spec: dict, *, first_side: str = "L") -> dict:
    sched = build_zipper_schedule(spec, first_side=first_side)
    cam_cfg = spec["camera_mount"]
    frames = []
    n_steps = int(round(TOTAL_END_S * HZ)) + 1
    eps = 0.005
    for k in range(n_steps):
        t = round(k * STEP, 4)
        stamp_ns = 1_000_000_000 + int(round(t * 1e9))
        agents = {}
        for n in spec["names"]:
            pos, yaw = reference_pose(spec, sched, n, t)
            nxt, _ = reference_pose(spec, sched, n, t + eps)
            prv, _ = reference_pose(spec, sched, n, max(0.0, t - eps))
            vel = np.zeros(3, dtype=float) if (t <= T_INIT_HOLD or t >= TRANSIT_END_S + 0.2) else ((nxt - prv) / ((t + eps) - max(0.0, t - eps)))
            agents[n] = {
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
        frames.append({"frame": k, "simulation_timestamp_ns": stamp_ns, "t_s": t, "agents": agents})
    return {"schema": "cofly-trajectory-v1", "task_id": spec["task_id"], "hz": HZ, "frames": frames}


def command_drones(client, spec: dict, sched: dict, agents: dict, t_s: float) -> None:
    for name in spec["names"]:
        tgt_now_ned, desired_yaw = reference_pose(spec, sched, name, t_s)
        tgt_next_ned, _ = reference_pose(spec, sched, name, t_s + STEP)
        pos_ue = np.array(agents[name]["position_ue_cm"], dtype=float)
        vel_ned = agents[name]["velocity_world_ned_mps"]
        vel_ue = np.array([vel_ned[0] * 100.0, vel_ned[1] * 100.0, -vel_ned[2] * 100.0], dtype=float)

        tgt_now = np.array(ned_m_to_ue_cm(tgt_now_ned.tolist()), dtype=float)
        tgt_next = np.array(ned_m_to_ue_cm(tgt_next_ned.tolist()), dtype=float)
        ff_ue = (tgt_next - tgt_now) / STEP
        err_ue = tgt_now - pos_ue
        v_cmd_ue = ff_ue + 1.8 * err_ue - 0.28 * vel_ue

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


def render_demo_frame(images: dict, spec: dict, agents: dict, t: float, *,
                      active_milestone: str, trails_xy: dict) -> np.ndarray:
    canvas = np.full((DEMO_H, DEMO_W, 3), [28, 22, 18], np.uint8)
    font = cv2.FONT_HERSHEY_SIMPLEX

    ov = images.get("overview")
    if ov is not None:
        if ov.shape[:2] != (720, 1280):
            ov = cv2.resize(ov, (1280, 720), interpolation=cv2.INTER_AREA)
        canvas[0:720, 0:1280] = ov

    cv2.rectangle(canvas, (0, 0), (1280, 42), (26, 20, 16), -1)
    cv2.putText(canvas, f"{spec['task_id']} | Arctic Bay 2-Col Zipper Merge & Rock-Pillar Transit",
                (16, 28), font, 0.62, (250, 242, 235), 2, cv2.LINE_AA)

    for idx, n in enumerate(NAMES):
        y0 = 10 + idx * 176
        x0 = 1296
        fpv = images.get(n)
        if fpv is not None:
            thumb = cv2.resize(fpv, (300, 168), interpolation=cv2.INTER_AREA)
            canvas[y0:y0 + 168, x0:x0 + 300] = thumb
        rgb = DRONE_COLORS_RGB[n]
        bgr = (rgb[2], rgb[1], rgb[0])
        cv2.rectangle(canvas, (x0, y0), (x0 + 300, y0 + 168), bgr, 2)
        cv2.putText(canvas, n, (x0 + 8, y0 + 20), font, 0.48, bgr, 1, cv2.LINE_AA)

    cv2.rectangle(canvas, (0, 720), (1920, 1080), (32, 24, 20), -1)
    cor = spec["corridor"]
    origin = cor["origin_xy_ned_m"]
    heading = float(cor["heading_deg"])
    ordered = sorted(NAMES, key=lambda n: -progress_and_lat(agents[n]["position_world_ned_m"][:2], origin, heading)[0])
    s_vals = {n: progress_and_lat(agents[n]["position_world_ned_m"][:2], origin, heading)[0] for n in NAMES}
    l_vals = {n: progress_and_lat(agents[n]["position_world_ned_m"][:2], origin, heading)[1] for n in NAMES}
    gaps = [s_vals[ordered[i]] - s_vals[ordered[i + 1]] for i in range(3)]
    col_cnt = sum(1 for n in NAMES if agents[n].get("collision", False))

    cv2.putText(canvas, f"t = {t:5.2f}s  |  Phase: {active_milestone}  |  File Order: {' > '.join(ordered)}  |  Col: {col_cnt}",
                (24, 764), font, 0.58, (250, 242, 235), 2, cv2.LINE_AA)
    cv2.putText(canvas, f"Gaps (m): {[round(g, 2) for g in gaps]}   Floe Leading Edge: {cor['gate_s_m']:.1f}m",
                (24, 804), font, 0.52, (180, 230, 165), 1, cv2.LINE_AA)
    for idx, n in enumerate(NAMES):
        rgb = DRONE_COLORS_RGB[n]
        bgr = (rgb[2], rgb[1], rgb[0])
        spd = float(np.linalg.norm(agents[n]["velocity_world_ned_mps"]))
        cv2.putText(canvas, f"{n}: s={s_vals[n]:5.1f}m  lat={l_vals[n]:+5.2f}m  V={spd:4.1f}m/s",
                    (24, 855 + idx * 45), font, 0.50, bgr, 1, cv2.LINE_AA)
    return canvas
