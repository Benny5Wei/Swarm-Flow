"""Closed-loop UnrealZoo controller and 1080p HUD renderer for L2-10 S2 (Industrial Plant)."""
from fractions import Fraction
import json
import math
from pathlib import Path
import time

import av
import cv2
import numpy as np

from evaluator import (
    DEFAULT_NAMES,
    euler_zyx_to_quat,
    frame_metrics,
    ned_m_to_ue_cm,
    ue_cm_to_ned_m,
    wrap_deg,
)

HZ = 10
STEP = 1.0 / HZ
STEP_TICKS = 6
DEMO_W = 1920
DEMO_H = 1080

SEGMENTS = (
    ("stage", 0.90, "0. UPSTREAM LINE-ABREAST"),
    ("batch1_go", 13.50, "1. BATCH 1 LEFT BYPASS"),
    ("gate_hold", 1.50, "2. EXIT GATE CONFIRM"),
    ("batch2_go", 13.50, "3. BATCH 2 LEFT BYPASS"),
    ("rejoin_hold", 3.20, "4. DOWNSTREAM ABREAST HOLD"),
)
TOTAL_MOTION_S = sum(seg[1] for seg in SEGMENTS)

DRONE_COLORS_BGR = {
    "Drone1": (255, 222, 87),
    "Drone2": (153, 211, 52),
    "Drone3": (102, 209, 255),
    "Drone4": (252, 132, 192),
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
        self.stream.options = {"crf": "21", "preset": "medium", "threads": "2", "bf": "0"}
        self.last_pts = None
        self.count = 0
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


def _min_jerk(u):
    u = min(1.0, max(0.0, float(u)))
    return u * u * u * (10.0 - 15.0 * u + 6.0 * u * u)


def segment_info(t_s):
    acc = 0.0
    for name, dur, label in SEGMENTS:
        if t_s <= acc + dur + 1e-9:
            return name, min(1.0, max(0.0, (t_s - acc) / dur)), label
        acc += dur
    return SEGMENTS[-1][0], 1.0, SEGMENTS[-1][2]


def _world_from_corridor(task, s_m, side_m):
    cor = task["corridor"]
    ox, oy = cor["origin_ned_m"][:2]
    uf = np.array(cor["forward_unit_xy"], dtype=float)
    us = np.array(cor["channel_side_unit_xy"], dtype=float)
    xy = np.array([ox, oy], dtype=float) + float(s_m) * uf + float(side_m) * us
    return np.array([float(xy[0]), float(xy[1]), float(cor["flight_z_ned_m"])], dtype=float)


def reference_ned(task, name, t_s):
    cor = task["corridor"]
    idx = DEFAULT_NAMES.index(name)
    s_up = float(cor["upstream_s_m"])
    s_dn = float(cor["downstream_s_m"])
    side_stage = float(cor["staging_side_offsets_m"][idx])
    side_rejoin = float(cor["rejoin_side_offsets_m"][idx])

    seg, u, _ = segment_info(t_s)
    m = _min_jerk(u)

    if idx < 2:  # Batch 1
        side_tr = float(cor["batch1_transit_side_offsets_m"][idx])
        if seg == "stage":
            s, side = s_up, side_stage
        elif seg == "batch1_go":
            s = s_up + (s_dn - s_up) * m
            # Transition smoothly from stage->transit->rejoin
            if u < 0.25:
                side = side_stage + (side_tr - side_stage) * _min_jerk(u / 0.25)
            elif u > 0.75:
                side = side_tr + (side_rejoin - side_tr) * _min_jerk((u - 0.75) / 0.25)
            else:
                side = side_tr
        else:
            s, side = s_dn, side_rejoin
    else:  # Batch 2
        side_tr = float(cor["batch2_transit_side_offsets_m"][idx - 2])
        if seg in ("stage", "batch1_go", "gate_hold"):
            s, side = s_up, side_stage
        elif seg == "batch2_go":
            s = s_up + (s_dn - s_up) * m
            if u < 0.22:
                side = side_stage + (side_tr - side_stage) * _min_jerk(u / 0.22)
            elif u > 0.78:
                side = side_tr + (side_rejoin - side_tr) * _min_jerk((u - 0.78) / 0.22)
            else:
                side = side_tr
        else:
            s, side = s_dn, side_rejoin

    return _world_from_corridor(task, s, side)


def reference_yaw_deg(task, name, t_s):
    return float(task["corridor"]["heading_deg"])


def step_wait(client, n_ticks=STEP_TICKS, timeout_s=15.0):
    if n_ticks <= 0:
        return
    res_q = client.request(f"vset /action/game/step_ticks {int(n_ticks)}")
    if "error" in str(res_q).lower():
        raise RuntimeError(f"step_ticks failed: {res_q}")
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        if str(client.request("vget /action/game/is_paused")).strip().lower() == "true":
            return
        time.sleep(0.003)
    raise RuntimeError("Timed out waiting for UnrealZoo step_ticks auto-pause")


def _parse_floats(resp, expected=None):
    if not isinstance(resp, str):
        return []
    vals = [float(tok) for tok in resp.replace(",", " ").split()]
    if expected is not None and len(vals) < expected:
        raise RuntimeError(f"Unexpected numeric response: {resp!r}")
    return vals


def _parse_hit(resp):
    return bool(int(json.loads(str(resp)).get("Hit", 0)))


def overview_camera_spec(task):
    ov = task["overview_camera"]
    eye = np.array(ue_cm_to_ned_m(ov["eye_ue_cm"]), dtype=float)
    look = np.array(ue_cm_to_ned_m(ov["look_ue_cm"]), dtype=float)
    dx, dy, dz = look - eye
    pitch_deg = -math.degrees(math.atan2(float(dz), math.hypot(float(dx), float(dy))))
    yaw_deg = math.degrees(math.atan2(float(dy), float(dx)))
    return {
        "position_world_ned_m": eye.tolist(),
        "quaternion_xyzw": euler_zyx_to_quat(0.0, pitch_deg, yaw_deg),
        "hfov_deg": float(ov["hfov_deg"]),
        "size_px": list(ov["size_px"]),
        "look_ned_m": look.tolist(),
        "ue_pitch_deg": pitch_deg,
        "ue_yaw_deg": yaw_deg,
    }


def command_drones(client, task, agents_obs, t_s):
    eps = STEP
    yaw_cmd = float(task["corridor"]["heading_deg"])
    for n in DEFAULT_NAMES:
        pos_ue = np.array(ned_m_to_ue_cm(agents_obs[n]["position_world_ned_m"]), dtype=float)
        vel_ned = agents_obs[n]["velocity_world_ned_mps"]
        vel_ue = np.array([vel_ned[0] * 100.0, vel_ned[1] * 100.0, -vel_ned[2] * 100.0], dtype=float)
        ref = np.array(ned_m_to_ue_cm(reference_ned(task, n, t_s)), dtype=float)
        ref_nxt = np.array(ned_m_to_ue_cm(reference_ned(task, n, t_s + eps)), dtype=float)
        ff_ue = (ref_nxt - ref) / eps
        v_cmd_ue = ff_ue + 2.2 * (ref - pos_ue) - 0.16 * vel_ue

        cur_yaw = float(agents_obs[n].get("yaw_deg", yaw_cmd))
        yaw_rad = math.radians(cur_yaw)
        fx, fy = math.cos(yaw_rad), math.sin(yaw_rad)
        rx, ry = -math.sin(yaw_rad), math.cos(yaw_rad)
        v_fwd = float(v_cmd_ue[0] * fx + v_cmd_ue[1] * fy)
        v_lat = float(v_cmd_ue[0] * rx + v_cmd_ue[1] * ry)
        v_z = float(v_cmd_ue[2])

        norm_fwd = float(np.clip(v_fwd / 850.0, -1.0, 1.0))
        norm_lat = float(np.clip(v_lat / 850.0, -1.0, 1.0))
        norm_z = float(np.clip(v_z / 300.0, -1.0, 1.0))
        yaw_err = wrap_deg(yaw_cmd - cur_yaw)
        norm_yaw = float(np.clip(yaw_err / 32.0, -0.5, 0.5))
        client.request(f"vbp {n} set_move {norm_fwd:.4f} {norm_lat:.4f} {norm_z:.4f} {norm_yaw:.4f}")


def _draw_minimap(canvas, task, agents, trails, x0, y0, w, h):
    cv2.rectangle(canvas, (x0, y0), (x0 + w, y0 + h), (26, 32, 42), -1)
    cv2.rectangle(canvas, (x0, y0), (x0 + w, y0 + h), (52, 64, 80), 1)
    font = cv2.FONT_HERSHEY_SIMPLEX

    def to_px(wx, wy):
        u = 1.0 - (wy + 4.0) / 56.0
        v = (wx + 6.0) / 28.0
        return (int(x0 + 14 + u * (w - 28)), int(y0 + 22 + v * (h - 36)))

    cv2.putText(canvas, "PLANT TOP-DOWN (NORTH -> SOUTH, LEFT CHANNEL)", (x0 + 12, y0 + 17), font, 0.35, (186, 198, 214), 1, cv2.LINE_AA)
    p1, p2 = to_px(10.0, 34.0), to_px(18.0, 15.0)
    cv2.rectangle(canvas, p1, p2, (74, 85, 195), -1)
    cv2.rectangle(canvas, p1, p2, (120, 130, 248), 2)
    cv2.putText(canvas, "PIPE BRIDGE", (min(p1[0], p2[0]) + 6, min(p1[1], p2[1]) + 16), font, 0.32, (240, 240, 245), 1, cv2.LINE_AA)

    for n in DEFAULT_NAMES:
        pts = [to_px(p[0], p[1]) for p in (trails.get(n) or [])[-160:]]
        if len(pts) >= 2:
            cv2.polylines(canvas, [np.array(pts, dtype=np.int32)], False, DRONE_COLORS_BGR[n], 1, cv2.LINE_AA)
        px, py, _ = agents[n]["position_world_ned_m"]
        pt = to_px(px, py)
        cv2.circle(canvas, pt, 5, DRONE_COLORS_BGR[n], -1, cv2.LINE_AA)
        cv2.putText(canvas, n[-1], (pt[0] + 6, pt[1] + 4), font, 0.35, DRONE_COLORS_BGR[n], 1, cv2.LINE_AA)


def render_demo_frame(images_bgr, task, agents, elapsed_s, milestones, *, fm=None, trails=None, batches=None):
    if fm is None:
        fm = frame_metrics(task, agents, batches=batches)
    trails = trails or {}
    canvas = np.full((DEMO_H, DEMO_W, 3), [18, 22, 28], np.uint8)
    font = cv2.FONT_HERSHEY_SIMPLEX
    _, _, seg_label = segment_info(elapsed_s)

    done_all = "downstream_abreast_rejoin_hold" in milestones
    status_color = (52, 211, 153) if done_all else (255, 209, 102)
    status_text = "ALL MILESTONES PASSED  |  DOWNSTREAM ABREAST" if done_all else seg_label

    cv2.rectangle(canvas, (0, 0), (1920, 44), (26, 32, 42), -1)
    cv2.putText(canvas, "COFLY-S BENCH  |  L2-10 S2 BATCHED BYPASS: CHEMICAL PLANT PIPE BRIDGE",
                (20, 30), font, 0.58, (242, 245, 248), 2, cv2.LINE_AA)
    cv2.putText(canvas, status_text, (1090, 30), font, 0.52, status_color, 2, cv2.LINE_AA)
    cv2.putText(canvas, f"t = {elapsed_s:05.2f} s", (1745, 30), font, 0.64, (226, 232, 240), 2, cv2.LINE_AA)

    ov = images_bgr["overview"]
    if ov.shape[:2] != (720, 1280):
        ov = cv2.resize(ov, (1280, 720), interpolation=cv2.INTER_AREA)
    canvas[44:764, 0:1280] = ov
    cv2.rectangle(canvas, (14, 56), (620, 88), (18, 22, 28), -1)
    cv2.putText(canvas, "OVERVIEW  /  INDUSTRIAL PLANT (UE 5.7): LEFT CHANNEL BYPASS",
                (24, 78), font, 0.45, (235, 240, 245), 1, cv2.LINE_AA)

    cv2.line(canvas, (1280, 44), (1280, 1080), (48, 58, 72), 2)
    for idx, name in enumerate(DEFAULT_NAMES):
        y0 = 44 + idx * 224
        batch_lbl = "Batch 1" if idx < 2 else "Batch 2"
        accent = DRONE_COLORS_BGR[name]
        cv2.rectangle(canvas, (1280, y0), (1920, y0 + 24), (26, 32, 42), -1)
        cv2.rectangle(canvas, (1280, y0), (1286, y0 + 24), accent, -1)
        cv2.putText(canvas, f"{name}  /  {batch_lbl} (Cam -18d)", (1296, y0 + 18), font, 0.45, accent, 1, cv2.LINE_AA)
        fpv = cv2.resize(images_bgr[name], (352, 198), interpolation=cv2.INTER_AREA)
        canvas[y0 + 24:y0 + 222, 1280:1632] = fpv
        cv2.rectangle(canvas, (1632, y0 + 24), (1920, y0 + 222), (22, 27, 35), -1)
        px, py, _ = agents[name]["position_world_ned_m"]
        am = fm["agents"][name]
        strip = (
            (f"X:{px:+6.2f}m Y:{py:+6.2f}m", (226, 232, 240)),
            (f"AGL:{am['agl_m']:4.1f}m Spd:{am['speed_mps']:4.2f}m/s", accent),
            (f"s:{am['s_m']:+5.1f}m Clr:{am['channel_clearance_m']:+4.1f}m", (203, 213, 225)),
            (f"Zone:{'IN' if am['in_channel_zone'] else ('EXIT' if am['exited'] else 'UP')}", (52, 211, 153) if am['exited'] else (255, 209, 102)),
            (f"Col: {'YES' if agents[name]['collision'] else '0'}", (176, 188, 204)),
        )
        for j, (txt, col) in enumerate(strip):
            cv2.putText(canvas, txt, (1642, y0 + 52 + j * 34), font, 0.40, col, 1, cv2.LINE_AA)

    cv2.line(canvas, (0, 764), (1280, 764), (48, 58, 72), 2)
    pills = (
        ("initial_staging_hover", "0. STAGING"),
        ("batch1_channel_bypass_complete", "1. BATCH 1 EXIT"),
        ("batch2_gated_entry_verified", "2. GATE VERIFIED"),
        ("batch2_channel_bypass_complete", "3. BATCH 2 EXIT"),
        ("downstream_abreast_rejoin_hold", "4. REJOIN HOLD"),
    )
    pill_w = 242
    for idx, (key, title) in enumerate(pills):
        px = 16 + idx * (pill_w + 9)
        py = 774
        done = key in milestones
        active = (not done) and (idx == len(milestones))
        bg = (24, 62, 50) if done else ((58, 48, 24) if active else (26, 32, 42))
        border = (52, 211, 153) if done else ((255, 209, 102) if active else (56, 66, 82))
        cv2.rectangle(canvas, (px, py), (px + pill_w, py + 48), bg, -1)
        cv2.rectangle(canvas, (px, py), (px + pill_w, py + 48), border, 2)
        tag = f"OK {milestones[key]['t_s']:.2f}s" if done else ("ACTIVE" if active else "WAIT")
        cv2.putText(canvas, title, (px + 10, py + 21), font, 0.41, (240, 244, 248), 1, cv2.LINE_AA)
        cv2.putText(canvas, tag, (px + 10, py + 40), font, 0.40, border, 1, cv2.LINE_AA)

    _draw_minimap(canvas, task, agents, trails, 16, 834, 544, 232)

    cv2.rectangle(canvas, (574, 834), (1264, 1066), (26, 32, 42), -1)
    cv2.rectangle(canvas, (574, 834), (1264, 838), (87, 222, 255), -1)
    lines = (
        ("BATCHED SEQUENTIAL LEFT-CHANNEL BYPASS HUD", (87, 222, 255), 0.46, 2),
        (f"Min3D: {fm['min_pair_m']:.2f}m  MinAGL: {fm['min_agl_m']:.1f}m  DWViol: {fm['downwash_violations']}", (52, 211, 153), 0.41, 1),
        (f"AbreastColErr: {fm['abreast']['max_collinearity_error_m']:.2f}m  AdjGap: [{fm['abreast']['min_adj_spacing_m']:.1f}, {fm['abreast']['max_adj_spacing_m']:.1f}]m", (203, 213, 225), 0.39, 1),
    )
    for idx, (text, col, sc, th) in enumerate(lines):
        cv2.putText(canvas, text, (590, 886 + idx * 54), font, sc, col, th, cv2.LINE_AA)

    cv2.line(canvas, (1280, 940), (1920, 940), (48, 58, 72), 2)
    cv2.rectangle(canvas, (1296, 950), (1904, 1068), (26, 32, 42), -1)
    cv2.rectangle(canvas, (1296, 950), (1904, 954), (52, 211, 153), -1)
    summary = (
        (f"TASK: CoFly-S {task['variant_id']} | {len(milestones)}/{len(task['milestone_order'])}", (52, 211, 153), 0.44, 2),
        (f"Scene: {task['map']} (UnrealZoo) | Role-Agnostic 2+2", (203, 213, 225), 0.39, 1),
        (f"Obstacle: PipeBridgePillars | Left Channel | {HZ}Hz", status_color, 0.39, 1),
    )
    for idx, (text, col, sc, th) in enumerate(summary):
        cv2.putText(canvas, text, (1310, 982 + idx * 34), font, sc, col, th, cv2.LINE_AA)
    return canvas
