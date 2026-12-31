"""Follow the two-way inspection and record synchronized views."""
from fractions import Fraction
import math
from pathlib import Path
import time

import av
import cv2
import numpy as np

from native_change import (
    NAMES,
    ned_m_to_ue_cm,
    wrap_deg,
)

HZ = 10
STEP = 1.0 / HZ
STEP_TICKS = 6  # FixedFrameRate=60.0 -> 6 ticks = 0.10 s = 10 Hz
STREAM_W = 1280
STREAM_H = 720
DEMO_W = 1920
DEMO_H = 1080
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
        self.stream.options = {"crf": "18", "preset": "fast", "threads": "2", "bf": "0"}
        self.width = width
        self.height = height
        self.last_pts = None
        self.count = 0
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
        self.count += 1

    def close(self):
        if self.closed:
            return
        self.closed = True
        try:
            for pkt in self.stream.encode():
                self.container.mux(pkt)
        finally:
            self.container.close()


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
    return bool(int(json_loads_hit(text)))


def json_loads_hit(text):
    import json
    return json.loads(str(text)).get("Hit", 0)


def command_drones(client, task, agents, t_s, phase_state=None):
    """Closed-loop feedforward + PD velocity & yaw tracker driving UnrealZoo BP_Drone_customized."""
    for name in NAMES:
        pos_ue = np.array(agents[name]["position_ue_cm"], dtype=float)
        vel_ned = agents[name]["velocity_world_ned_mps"]
        vel_ue = np.array([vel_ned[0] * 100.0, vel_ned[1] * 100.0, -vel_ned[2] * 100.0], dtype=float)

        tgt_now, desired_yaw, _ = reference_pose_ned(task, name, t_s, phase_state)
        tgt_next, desired_yaw_next, _ = reference_pose_ned(task, name, t_s + STEP, phase_state)
        tgt_now_ue = np.array(ned_m_to_ue_cm(tgt_now), dtype=float)
        tgt_next_ue = np.array(ned_m_to_ue_cm(tgt_next), dtype=float)
        ff_ue = (tgt_next_ue - tgt_now_ue) / STEP
        err_ue = tgt_now_ue - pos_ue
        v_cmd_ue = ff_ue + 2.00 * err_ue - 0.55 * vel_ue

        yaw_rad = math.radians(float(agents[name]["yaw_deg"]))
        fx, fy = math.cos(yaw_rad), math.sin(yaw_rad)
        rx, ry = -math.sin(yaw_rad), math.cos(yaw_rad)
        v_fwd = v_cmd_ue[0] * fx + v_cmd_ue[1] * fy
        v_lat = v_cmd_ue[0] * rx + v_cmd_ue[1] * ry
        v_z = v_cmd_ue[2]

        norm_fwd = float(np.clip(v_fwd / 1350.0, -1.0, 1.0))
        norm_lat = float(np.clip(v_lat / 1350.0, -1.0, 1.0))
        norm_z = float(np.clip(v_z / 500.0, -1.0, 1.0))
        ff_yaw = wrap_deg(desired_yaw_next - desired_yaw) / STEP
        yaw_err = wrap_deg(desired_yaw - float(agents[name]["yaw_deg"]))
        norm_yaw = float(np.clip((2.2 * yaw_err + 1.0 * ff_yaw) / 38.0, -1.0, 1.0))
        client.request(f"vbp {name} set_move {norm_fwd:.4f} {norm_lat:.4f} {norm_z:.4f} {norm_yaw:.4f}")


def schedule(task):
    """Construct two passes in opposite directions, with a separated U-turn."""
    side = task["side_axis"]
    points = [obj["aim"] for obj in task["stations_native"]]
    path = []
    now = 0.0

    def knot(index, duration, switched=False, crossing=False):
        nonlocal now
        now += duration
        pair = {}
        for name, initial in zip(NAMES, (-1, 1)):
            sign = initial * (-1 if switched else 1)
            pos = [*points[index][:2], task["site"]["flight_z_ned_m"]]
            pos[side] += 0 if crossing else sign * task["observer_distance_m"]
            if crossing:
                pos[1 - side] += initial * 5.0
            yaw = 90 * side + (0 if sign < 0 else 180)
            if crossing:
                yaw += 90
            pair[name] = pos, yaw
        path.append((round(now, 4), pair))

    knot(0, 0)
    knot(0, 1.3)
    for dest in (1, 2):
        knot(dest, max(3.0, math.dist(points[dest - 1], points[dest]) / 4.4))
        knot(dest, 2.0)
    changed = now + 1.0
    knot(2, 4.0, crossing=True)
    knot(2, 4.0, switched=True)
    knot(2, 2.0, switched=True)
    for dest in (1, 0):
        knot(dest, max(3.0, math.dist(points[dest + 1], points[dest]) / 4.4), switched=True)
        knot(dest, 2.0, switched=True)
    goal = task["changed_index"]
    knot(goal, max(3.0, math.dist(points[0], points[goal]) / 4.4), switched=True)
    knot(goal, 7.0 if task["scene_slot"] != "S3" else 4.0, switched=True)
    return path, changed


def reference_pose_ned(task, name, t_s, phase_state=None):
    path, event = phase_state or schedule(task)
    for (start, src), (end, dst) in zip(path, path[1:]):
        if t_s <= end:
            a, yaw = src[name]
            b, final = dst[name]
            u = max(0, (t_s - start) / (end - start))
            f = u * u * (3 - 2 * u)
            pose = [x + f * (y - x) for x, y in zip(a, b)]
            return pose, wrap_deg(yaw + f * wrap_deg(final - yaw)), t_s >= event
    pos, yaw = path[-1][1][name]
    return pos, wrap_deg(yaw), True
