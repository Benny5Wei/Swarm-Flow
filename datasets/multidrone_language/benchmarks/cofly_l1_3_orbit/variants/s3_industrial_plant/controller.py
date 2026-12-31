"""Role-agnostic CCW circular ring orbit planner, UnrealZoo velocity tracker, and 1080p HUD for CoFly-S L1-3 S3 (Map_ChemicalPlant_1)."""
from __future__ import annotations

from fractions import Fraction
from copy import deepcopy
import math
from pathlib import Path

import av
import cv2
import numpy as np

from evaluator import (
    evaluate,
    frame_geometry,
    inward_yaw_deg,
    ned_m_to_ue_cm,
    polar_from_target,
    polar_point_ned,
    wrap_deg,
    yaw_quat,
)

HZ = 10
STEP = 1.0 / HZ
STEP_TICKS = 6

T_INIT_HOLD = 0.60
T_DEPLOY_DUR = 8.00
T_RING_SETTLE = 3.30
MAX_RING_SETTLE_EXTENSION_S = 5.0
T_ORBIT_DUR = 22.00
T_FINAL_HOLD = 3.40

STREAM_SIZES = {
    "Drone1": (1280, 720),
    "Drone2": (1280, 720),
    "Drone3": (1280, 720),
    "Drone4": (1280, 720),
    "overview": (1280, 720),
    "demo": (1920, 1080),
}

DRONE_COLORS_BGR = {
    "Drone1": (255, 222, 87),
    "Drone2": (153, 211, 52),
    "Drone3": (102, 209, 255),
    "Drone4": (182, 114, 244),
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
        self.stream.options = {"crf": "23", "preset": "fast", "threads": "2", "bf": "0"}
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


def _cosine_ease(u: float) -> float:
    u = min(1.0, max(0.0, float(u)))
    return 0.5 * (1.0 - math.cos(math.pi * u))


def _min_jerk(u: float) -> float:
    u = min(1.0, max(0.0, float(u)))
    return u * u * u * (10.0 - 15.0 * u + 6.0 * u * u)


def configure_fleet(spec: dict, count: int | None, formation: str | None) -> dict:
    configured = deepcopy(spec)
    if count is None and formation is None:
        return configured

    surveyed = spec.get("surveyed_agents", spec["agents"])
    count = len(spec["names"]) if count is None else count
    formation = formation or spec.get("formation_mode", "surveyed")
    if not 2 <= count <= len(surveyed):
        raise ValueError(f"Choose 2 to {len(surveyed)} aircraft for the surveyed orbit.")

    names = list(surveyed)
    selected = [names[round(i * (len(names) - 1) / (count - 1))] for i in range(count)]
    active = names[:count]
    configured["surveyed_agents"] = deepcopy(surveyed)
    configured["drone_count"] = count
    configured["formation_mode"] = formation
    configured["names"] = active
    configured["agents"] = {name: deepcopy(surveyed[slot]) for name, slot in zip(active, selected, strict=True)}
    if formation == "staggered":
        for i, agent in enumerate(configured["agents"].values()):
            agent["ring_start_az_deg"] -= 24.0 * (i % 2)
    configured["staging"]["polar_slots"] = [a["start_polar"] for a in configured["agents"].values()]
    configured["staging"]["ring_start_az_deg"] = [a["ring_start_az_deg"] for a in configured["agents"].values()]
    for name, pose in start_positions_by_drone(configured).items():
        configured["agents"][name]["start"] = pose
    return configured

def start_positions_by_drone(spec: dict) -> dict[str, dict]:
    t2d = spec["target"]["center_2d_ned_m"]
    z_ned = float(spec["target"]["orbit_z_ned_m"])
    out = {}
    for name in spec["names"]:
        sp = spec["agents"][name]["start_polar"]
        pos = polar_point_ned(t2d, float(sp["radius_m"]), float(sp["az_deg"]), z_ned)
        out[name] = {
            "world_ned_m": pos,
            "yaw_deg": inward_yaw_deg(t2d, pos[:2]),
            "radius_m": float(sp["radius_m"]),
            "az_deg": float(sp["az_deg"]),
        }
    return out


def build_orbit_plan(spec: dict) -> dict:
    tspec = spec["target"]
    t2d = list(tspec["center_2d_ned_m"])
    orbit_r = float(tspec["radius_m"])
    orbit_z = float(tspec["orbit_z_ned_m"])
    starts = start_positions_by_drone(spec)

    t1 = T_INIT_HOLD
    t2 = t1 + T_DEPLOY_DUR
    t3 = t2 + T_RING_SETTLE
    t4 = t3 + T_ORBIT_DUR
    t5 = t4 + T_FINAL_HOLD

    drones = {}
    for name in spec["names"]:
        st = starts[name]
        az0 = float(st["az_deg"])
        az_ring0 = float(spec["agents"][name]["ring_start_az_deg"])
        ccw_deploy_deg = (az0 - az_ring0) % 360.0
        drones[name] = {
            "r0": float(st["radius_m"]),
            "az0": az0,
            "az_ring0": az0 - ccw_deploy_deg,
            "ccw_deploy_deg": ccw_deploy_deg,
        }

    return {
        "target_2d_ned_m": t2d,
        "orbit_radius_m": orbit_r,
        "orbit_z_ned_m": orbit_z,
        "times": {"t1": t1, "t2": t2, "t3": t3, "t4": t4, "t5": t5},
        "total_duration_s": t5,
        "drones": drones,
    }


def wait_for_ring_deployment(plan: dict, t_s: float, deadline_s: float) -> None:
    """Keep the command lookahead at the ring waypoint until measured deployment."""
    times = plan["times"]
    earliest_start = t_s + 2 * STEP
    if earliest_start <= times["t3"] + 1e-9:
        return
    if earliest_start > deadline_s + 1e-9:
        raise RuntimeError(f"Fleet did not stabilize at the ring by {deadline_s:.1f}s")
    delay = earliest_start - times["t3"]
    for key in ("t3", "t4", "t5"):
        times[key] += delay
    plan["total_duration_s"] = times["t5"]


def reference_pose(plan: dict, name: str, t_s: float) -> tuple[np.ndarray, float, str]:
    tm = plan["times"]
    d = plan["drones"][name]
    t2d = plan["target_2d_ned_m"]
    r_orb = float(plan["orbit_radius_m"])
    z_orb = float(plan["orbit_z_ned_m"])

    if t_s <= tm["t1"]:
        r = d["r0"]
        az = d["az0"]
        phase = "STAGING HOLD"
    elif t_s <= tm["t2"]:
        u = (t_s - tm["t1"]) / T_DEPLOY_DUR
        sr = _min_jerk(min(1.0, u / 0.50))
        saz = _min_jerk(max(0.0, (u - 0.38) / 0.62))
        r = d["r0"] + sr * (r_orb - d["r0"])
        az = d["az0"] - saz * d["ccw_deploy_deg"]
        phase = "RING DEPLOY"
    elif t_s <= tm["t3"]:
        r = r_orb
        az = d["az_ring0"]
        phase = "RING LOCK"
    elif t_s <= tm["t4"]:
        s = _cosine_ease((t_s - tm["t3"]) / T_ORBIT_DUR)
        r = r_orb
        az = d["az_ring0"] - s * 362.0
        phase = "CCW ORBIT"
    else:
        r = r_orb
        az = d["az_ring0"] - 362.0
        phase = "TERMINAL HOLD"

    pos = np.array(polar_point_ned(t2d, r, az, z_orb), dtype=float)
    yaw = inward_yaw_deg(t2d, pos[:2])
    return pos, yaw, phase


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


def simulate_reference_trajectory(
    spec: dict,
    plan: dict | None = None,
    *,
    dt_s: float = STEP,
    role_permutation: dict[str, str] | None = None,
    orbit_radius_override_m: float | None = None,
    orbit_z_override_m: float | None = None,
) -> list[dict]:
    plan = plan or build_orbit_plan(spec)
    if orbit_radius_override_m is not None:
        plan = {**plan, "orbit_radius_m": float(orbit_radius_override_m)}
    if orbit_z_override_m is not None:
        plan = {**plan, "orbit_z_ned_m": float(orbit_z_override_m)}

    names = list(spec["names"])
    cam_cfg = spec["camera_mount"]
    zero_ns = 1_000_000_000_000
    step_ns = round(dt_s * 1e9)
    n_steps = int(round(plan["total_duration_s"] / dt_s)) + 1
    tm = plan["times"]

    frames: list[dict] = []
    for i in range(n_steps):
        t = i * dt_s
        stamp = zero_ns + i * step_ns
        agents = {}
        for name in names:
            src = role_permutation[name] if role_permutation else name
            pos, yaw, _ = reference_pose(plan, src, t)
            if i == 0 or t >= tm["t4"] + 0.05 or tm["t2"] <= t <= tm["t3"]:
                vel = [0.0, 0.0, 0.0]
            else:
                p_next, _, _ = reference_pose(plan, src, min(plan["total_duration_s"], t + 0.05))
                vel = ((p_next - pos) / 0.05).tolist()
            p_list = [float(v) for v in pos]
            agents[name] = {
                "position_world_ned_m": p_list,
                "position_ue_cm": ned_m_to_ue_cm(p_list),
                "velocity_world_ned_mps": [float(v) for v in vel],
                "quaternion_xyzw": yaw_quat(yaw),
                "yaw_deg": float(yaw),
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


def command_drones(client, spec: dict, plan: dict, agents: dict, t_s: float) -> None:
    for name in spec["names"]:
        pos_ue = np.array(agents[name]["position_ue_cm"], dtype=float)
        vel_ned = agents[name]["velocity_world_ned_mps"]
        vel_ue = np.array([vel_ned[0] * 100.0, vel_ned[1] * 100.0, -vel_ned[2] * 100.0], dtype=float)

        tgt_now_ned, desired_yaw, _ = reference_pose(plan, name, t_s + 0.5 * STEP)
        tgt_next_ned, desired_yaw_next, _ = reference_pose(plan, name, t_s + 1.5 * STEP)
        tgt_now = np.array(ned_m_to_ue_cm(tgt_now_ned), dtype=float)
        tgt_next = np.array(ned_m_to_ue_cm(tgt_next_ned), dtype=float)
        ff_ue = (tgt_next - tgt_now) / STEP
        err_ue = tgt_now - pos_ue
        v_cmd_ue = ff_ue + 3.0 * err_ue - 0.20 * vel_ue

        yaw_rad = math.radians(float(agents[name]["yaw_deg"]))
        fx, fy = math.cos(yaw_rad), math.sin(yaw_rad)
        rx, ry = -math.sin(yaw_rad), math.cos(yaw_rad)
        v_fwd = v_cmd_ue[0] * fx + v_cmd_ue[1] * fy
        v_lat = v_cmd_ue[0] * rx + v_cmd_ue[1] * ry
        v_z = v_cmd_ue[2]

        norm_fwd = float(np.clip(v_fwd / 950.0, -1.0, 1.0))
        norm_lat = float(np.clip(v_lat / 950.0, -1.0, 1.0))
        norm_z = float(np.clip(v_z / 350.0, -1.0, 1.0))
        ff_yaw = wrap_deg(desired_yaw_next - desired_yaw) / STEP
        yaw_err = wrap_deg(desired_yaw - float(agents[name]["yaw_deg"]))
        norm_yaw = float(np.clip((2.4 * yaw_err + 1.0 * ff_yaw) / 40.0, -1.0, 1.0))
        client.request(f"vbp {name} set_move {norm_fwd:.4f} {norm_lat:.4f} {norm_z:.4f} {norm_yaw:.4f}")


def _draw_minimap(canvas, spec: dict, agents: dict, trails_xy: dict, x0: int, y0: int, w: int, h: int) -> None:
    cv2.rectangle(canvas, (x0, y0), (x0 + w, y0 + h), (22, 27, 35), -1)
    cv2.rectangle(canvas, (x0, y0), (x0 + w, y0 + h), (52, 62, 78), 1)
    font = cv2.FONT_HERSHEY_SIMPLEX
    cv2.putText(canvas, "STRIPED CHIMNEY ORBIT MINI-MAP (CCW RING)", (x0 + 10, y0 + 19),
                font, 0.36, (176, 188, 204), 1, cv2.LINE_AA)

    tspec = spec["target"]
    cx, cy = tspec["center_2d_ned_m"]
    r_orb = float(tspec["radius_m"])
    pad_l, pad_r, pad_t, pad_b = 16, 16, 28, 14
    span = 16.5
    x_min, x_max = cx - span, cx + span
    y_min, y_max = cy - span, cy + span
    scale = min((w - pad_l - pad_r) / (x_max - x_min), (h - pad_t - pad_b) / (y_max - y_min))
    ox = x0 + pad_l + 0.5 * (w - pad_l - pad_r) - cx * scale
    oy = y0 + pad_t + 0.5 * (h - pad_t - pad_b) + cy * scale

    def to_px(wx: float, wy: float) -> tuple[int, int]:
        return int(round(ox + wx * scale)), int(round(oy - wy * scale))

    c_px = to_px(cx, cy)
    cv2.circle(canvas, c_px, max(4, int(round(r_orb * scale))), (52, 211, 153), 1, cv2.LINE_AA)
    cv2.circle(canvas, c_px, max(3, int(round(float(spec["criteria"]["min_orbit_radius_m"]) * scale))), (71, 85, 105), 1, cv2.LINE_AA)
    cv2.drawMarker(canvas, c_px, (102, 209, 255), cv2.MARKER_DIAMOND, 10, 2, cv2.LINE_AA)
    cv2.putText(canvas, "STRIPED CHIMNEY", (c_px[0] + 6, c_px[1] + 4), font, 0.32, (235, 240, 248), 1, cv2.LINE_AA)

    for name in spec["names"]:
        col = DRONE_COLORS_BGR[name]
        pts = [to_px(x, y) for x, y in trails_xy.get(name, [])[-140:]]
        for k in range(1, len(pts)):
            cv2.line(canvas, pts[k - 1], pts[k], col, 1, cv2.LINE_AA)
        pos = agents[name]["position_world_ned_m"]
        p_px = to_px(pos[0], pos[1])
        cv2.circle(canvas, p_px, 5, col, -1, cv2.LINE_AA)
        yaw = float(agents[name]["yaw_deg"])
        hd = to_px(pos[0] + 1.8 * math.cos(math.radians(yaw)), pos[1] + 1.8 * math.sin(math.radians(yaw)))
        cv2.line(canvas, p_px, hd, (255, 255, 255), 1, cv2.LINE_AA)
        cv2.putText(canvas, f"D{name[-1]}", (p_px[0] + 6, p_px[1] - 4), font, 0.34, col, 1, cv2.LINE_AA)


def render_demo_frame(
    images_bgr: dict[str, np.ndarray],
    spec: dict,
    plan: dict,
    agents: dict,
    t_s: float,
    milestones: dict,
    *,
    geom: dict,
    min_orbit_deg: float,
    hold_s: float,
    trails_xy: dict,
) -> np.ndarray:
    canvas = np.full((1080, 1920, 3), (15, 18, 24), dtype=np.uint8)
    font = cv2.FONT_HERSHEY_SIMPLEX

    ov = cv2.resize(images_bgr["overview"], (1260, 720), interpolation=cv2.INTER_AREA)
    cv2.putText(ov, "UNREALZOO CHEMICAL PLANT | STRIPED CHIMNEY OVERVIEW", (18, 30), font, 0.62, (238, 242, 248), 2, cv2.LINE_AA)
    canvas[20:740, 20:1280] = ov
    cv2.rectangle(canvas, (20, 20), (1280, 740), (54, 65, 82), 1)

    rx, rw = 1300, 600
    cv2.rectangle(canvas, (rx, 20), (rx + rw, 740), (22, 27, 35), -1)
    cv2.rectangle(canvas, (rx, 20), (rx + rw, 740), (54, 65, 82), 1)

    cv2.putText(canvas, "COFLY-S L1-3 (S3)  CHEMICAL PLANT RING ORBIT", (rx + 18, 52), font, 0.54, (102, 209, 255), 2, cv2.LINE_AA)
    cv2.putText(canvas, f"Scene: Map_ChemicalPlant_1 (UE5.7) | {len(spec['names'])}-Drone CCW", (rx + 18, 76), font, 0.42, (164, 176, 194), 1, cv2.LINE_AA)

    prog_pct = min(100.0, max(0.0, 100.0 * min_orbit_deg / 360.0))
    rows = [
        ("Sim Time:", f"{t_s:5.2f} s", (235, 240, 248)),
        ("Milestones:", f"{len(milestones)}/6  ({', '.join(milestones.keys()) if milestones else 'init'})", (235, 240, 248)),
        ("Min CCW Orbit:", f"{min_orbit_deg:5.1f} / 360.0 deg  ({prog_pct:4.0f}%)", (52, 211, 153) if min_orbit_deg >= 355.0 else (102, 209, 255)),
        ("Ring Radius Err:", f"{geom['max_radius_error_m']:.2f} m (<= 1.00 m)", (52, 211, 153) if geom["max_radius_error_m"] <= 1.0 else (245, 196, 81)),
        ("Joint Hold:", f"{hold_s:.2f} s / {spec['criteria']['joint_hold_s']:.2f} s", (52, 211, 153) if hold_s >= spec["criteria"]["joint_hold_s"] else (245, 196, 81)),
        ("Min Pair Sep:", f"{geom['min_pair_m']:.2f} m (>= 2.50 m)", (52, 211, 153) if geom["min_pair_m"] >= 2.5 else (110, 110, 245)),
    ]
    y_cur = 108
    for label, val, col in rows:
        cv2.putText(canvas, label, (rx + 18, y_cur), font, 0.43, (152, 165, 184), 1, cv2.LINE_AA)
        cv2.putText(canvas, val[:42], (rx + 165, y_cur), font, 0.43, col, 1, cv2.LINE_AA)
        y_cur += 24

    y_cur += 8
    cv2.line(canvas, (rx + 16, y_cur), (rx + rw - 16, y_cur), (45, 55, 70), 1)
    y_cur += 22
    t2d = spec["target"]["center_2d_ned_m"]
    for name in spec["names"]:
        ag = agents[name]
        r_xy, az = polar_from_target(t2d, ag["position_world_ned_m"][:2])
        spd = math.hypot(*ag["velocity_world_ned_mps"])
        vis = "IN-CAM" if geom["target_in_frame"].get(name) else "SEARCH"
        col = DRONE_COLORS_BGR[name]
        cv2.putText(canvas, f"{name}: r={r_xy:5.2f}m  az={az:6.1f}deg  v={spd:4.2f}m/s  {vis}", (rx + 18, y_cur), font, 0.40, col, 1, cv2.LINE_AA)
        y_cur += 23

    _draw_minimap(canvas, spec, agents, trails_xy, rx + 18, y_cur + 8, rw - 36, 728 - (y_cur + 12))

    tile_w, tile_h = 456, 300
    gap = 18
    for idx, name in enumerate(spec["names"]):
        tx = 20 + idx * (tile_w + gap)
        ty = 760
        tile = cv2.resize(images_bgr[name], (tile_w, tile_h), interpolation=cv2.INTER_AREA)
        canvas[ty:ty + tile_h, tx:tx + tile_w] = tile
        col = DRONE_COLORS_BGR[name]
        cv2.rectangle(canvas, (tx, ty), (tx + tile_w, ty + tile_h), col, 2)
        cv2.rectangle(canvas, (tx, ty), (tx + tile_w, ty + 28), (15, 18, 24), -1)
        r_xy = geom["radii_m"][name]
        in_f = "OK" if geom["target_in_frame"].get(name) else "OUT"
        cv2.putText(canvas, f"{name} FPV | R={r_xy:.1f}m | {in_f}", (tx + 10, ty + 19), font, 0.43, col, 1, cv2.LINE_AA)

    return canvas
