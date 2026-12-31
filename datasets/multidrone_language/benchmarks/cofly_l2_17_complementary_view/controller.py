"""Reference flight and live three-camera composition for L2-17."""
from __future__ import annotations

from fractions import Fraction
import json
import math
from pathlib import Path
import sys
import time

import av
import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parents[4]))
from cofly_l2_17_complementary_view.evaluator import (
    ned_m_to_ue_cm, observer_roles, resolve_winning_bay, wrap_deg, yaw_quat,
)
from cofly_l2_17_complementary_view.trucks import spawn_container_trucks
from tools.cofly_eval.trajectory_minimap import (
    MINIMAP_TAG_FULL, MinimapCardRenderer, TrajectorySeries, compute_bounds_ne,
)
from tools.cofly_eval.video_compose import DRONE_COLORS_BGR

HZ = 10
STEP = 1 / HZ
STEP_TICKS = 6
DEMO_W, DEMO_H = 1920, 1080
T_INIT_HOLD = 0.4
T_SCAN_END = 11.5
CONVERGE_END_S = 19.0
TOTAL_END_S = 25.0


class DemoVideoWriter:
    def __init__(self, path: Path, *, width: int = DEMO_W, height: int = DEMO_H, nominal_hz: int = HZ):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.container = av.open(str(self.path), mode="w", options={"movflags": "faststart"})
        self.container.metadata["comment"] = MINIMAP_TAG_FULL
        self.stream = self.container.add_stream("libx264", rate=nominal_hz)
        self.stream.width = width
        self.stream.height = height
        self.stream.pix_fmt = "yuv420p"
        self.stream.time_base = Fraction(1, 1_000_000)
        self.stream.codec_context.time_base = Fraction(1, 1_000_000)
        self.stream.options = {"crf": "21", "preset": "fast", "threads": "2", "bf": "0"}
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
    return bool(int(json.loads(str(text))["Hit"]))


def _min_jerk(u: float) -> float:
    u = max(0.0, min(1.0, float(u)))
    return u * u * u * (10.0 + u * (-15.0 + 6.0 * u))


def _interp_polyline(waypoints: list[tuple[float, list[float], float]], t: float) -> tuple[np.ndarray, float]:
    if t <= waypoints[0][0]:
        return np.array(waypoints[0][1], dtype=float), waypoints[0][2]
    for (t0, p0, y0), (t1, p1, y1) in zip(waypoints[:-1], waypoints[1:]):
        if t <= t1 + 1e-9:
            u = 1.0 if t1 <= t0 + 1e-9 else _min_jerk((t - t0) / (t1 - t0))
            pos = np.array(p0, dtype=float) + u * (np.array(p1, dtype=float) - np.array(p0, dtype=float))
            dy = wrap_deg(y1 - y0)
            return pos, wrap_deg(y0 + u * dy)
    return np.array(waypoints[-1][1], dtype=float), waypoints[-1][2]


def build_complementary_schedule(spec):
    starts = {n: agent["start"] for n, agent in spec["agents"].items()}
    poses = {n: {"position_world_ned_m": s["world_ned_m"]} for n, s in starts.items()}
    axis, front, rear = observer_roles(spec, poses)
    x, y, ground = resolve_winning_bay(spec)["center_ned_m"]
    yard = spec["yard"]
    center = yard["center_xy_ned_m"]
    hover = ground - yard["hover_agl_m"]
    paths = {}
    for name, sign in ((front, 1), (rear, -1)):
        yaw = starts[name]["yaw_deg"]
        start = starts[name]["world_ned_m"]
        wide = [*center, ground - 3]
        wide[axis] += yard["wide_distance_m"] * sign
        left = [*center, ground - 3]
        left[axis] += yard["scan_distance_m"] * sign
        right = left.copy()
        left[1-axis] -= sign * yard["scan_offset_m"]
        right[1-axis] += sign * yard["scan_offset_m"]
        climb = [*right[:2], hover]
        goal = [x, y, hover]
        goal[axis] += sign * 1.75
        paths[name] = [(t, p, yaw) for t, p in (
            (0, start), (T_INIT_HOLD, start), (1.9, left), (2.95, left),
            (4.6, wide), (7.9, wide), (9.8, right), (T_SCAN_END, right),
            (14.0, climb), (CONVERGE_END_S, goal), (TOTAL_END_S, goal),
        )]
    return {"front_drone": front, "rear_drone": rear, "waypoints": paths}


def reference_pose(sched: dict, name: str, t: float) -> tuple[np.ndarray, float]:
    return _interp_polyline(sched["waypoints"][name], t)


def simulate_reference_trajectory(spec: dict) -> dict:
    sched = build_complementary_schedule(spec)
    cam_cfg = spec["camera_mount"]
    frames = []
    n_steps = int(round(TOTAL_END_S * HZ)) + 1
    eps = 0.005
    for k in range(n_steps):
        t = round(k * STEP, 4)
        stamp_ns = 1_000_000_000 + int(round(t * 1e9))
        agents = {}
        for n in spec["names"]:
            pos, yaw = reference_pose(sched, n, t)
            nxt, _ = reference_pose(sched, n, t + eps)
            prv, _ = reference_pose(sched, n, max(0.0, t - eps))
            vel = np.zeros(3, dtype=float) if (t <= T_INIT_HOLD or t >= CONVERGE_END_S + 0.15) else ((nxt - prv) / ((t + eps) - max(0.0, t - eps)))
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
        tgt_now_ned, desired_yaw = reference_pose(sched, name, t_s)
        tgt_next_ned, _ = reference_pose(sched, name, t_s + STEP)
        pos_ue = np.array(agents[name]["position_ue_cm"], dtype=float)
        vel_ned = agents[name]["velocity_world_ned_mps"]
        vel_ue = np.array([vel_ned[0] * 100.0, vel_ned[1] * 100.0, -vel_ned[2] * 100.0], dtype=float)

        tgt_now = np.array(ned_m_to_ue_cm(tgt_now_ned.tolist()), dtype=float)
        tgt_next = np.array(ned_m_to_ue_cm(tgt_next_ned.tolist()), dtype=float)
        ff_ue = (tgt_next - tgt_now) / STEP
        err_ue = tgt_now - pos_ue
        # Brake horizontal inertia before the two aircraft enter their hover slots.
        v_cmd_ue = 1.9 * ff_ue + 3.0 * err_ue - 2.15 * vel_ue
        v_cmd_ue[2] = ff_ue[2] + 1.8 * err_ue[2] - 0.28 * vel_ue[2]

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

        if T_SCAN_END <= t_s <= CONVERGE_END_S:
            progress = _min_jerk((t_s - T_SCAN_END) / (CONVERGE_END_S - T_SCAN_END))
            pitch = spec["camera_mount"]["pitch_deg"] * (1 - progress) - 66 * progress
            client.request(f"vbp {name} set_cam 0 40 0 0 {pitch:.2f} 90")


class FlightDisplay:
    def __init__(self, spec, sched):
        self.names = tuple(spec["names"])
        self.front = sched["front_drone"]
        self.title = f'L2-17    /    {spec["scene_slot"]}    /    {spec["map"]}'
        self.ground = spec["site"]["ground_z_ned_m"]
        # UnrealZoo gives east, north, down. The minimap expects north, east.
        points = [a["start"]["world_ned_m"][1::-1] for a in spec["agents"].values()]
        points.extend(b["center_ned_m"][1::-1] for b in spec["bays"])
        self.series = TrajectorySeries(self.names, [], {n: [] for n in self.names}, [], compute_bounds_ne(points, []))
        self.map = MinimapCardRenderer(self.series, card_size=396, alpha=1, show_reference_track=False)

    def render(self, images, agents, t):
        canvas = np.full((1080, 1920, 3), (29, 23, 16), np.uint8)
        canvas[54:594, :960] = cv2.resize(images["overview"], (960, 540), interpolation=cv2.INTER_AREA)
        white = (247, 244, 235)
        muted = (183, 166, 147)

        def label(text, x, y, color=white, scale=0.72):
            cv2.putText(canvas, text, (x, y), cv2.FONT_HERSHEY_SIMPLEX, scale, color, 2, cv2.LINE_AA)

        label(self.title, 24, 36)
        label(f"{t:05.1f} s", 808, 36)
        phase = "DUAL INSPECTION" if t < T_SCAN_END else "CONVERGENCE" if t < CONVERGE_END_S else "JOINT HOVER"
        label(phase, 460, 678, white, 0.92)
        self.series.times_s.append(t)
        for i, n in enumerate(self.names):
            a = agents[n]
            x, y, z = a["position_world_ned_m"]
            self.series.tracks[n].append((y, x, 90 - a["yaw_deg"]))
            row = 540 * i
            color = DRONE_COLORS_BGR[i]
            role = "FRONT" if n == self.front else "REAR"
            label(f"{n}    /    {role}", 990, row + 36, color)
            canvas[row+54:row+540, 1008:1872] = cv2.resize(images[n], (864, 486), interpolation=cv2.INTER_AREA)
            label(n, 460, 750 + i * 107, color)
            speed = math.hypot(*a["velocity_world_ned_mps"])
            label(f"AGL {self.ground-z:4.1f} m      {speed:4.1f} m/s", 460, 791 + i * 107, muted)
        separation = math.dist(*(agents[n]["position_world_ned_m"] for n in self.names))
        label(f"SEPARATION    {separation:4.1f} m", 460, 998)
        return self.map.overlay_on_frame(canvas, len(self.series.times_s)-1, (24, 638, 396, 396))
