"""Closed-loop UnrealZoo controller and 1080p HUD renderer for L2-12 S2 (Stadium)."""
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
    corridor_axes,
    euler_zyx_to_quat,
    frame_metrics,
    infer_pairs_at_start,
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
    ("stage", 0.90, "0. SOUTH GOAL STAGING"),
    ("step1_move", 7.20, "1. PAIR A ADVANCE"),
    ("step1_hold", 1.50, "1. OVERWATCH HOLD"),
    ("swap1_move", 13.50, "2. PAIR B LEAPFROG #1"),
    ("swap1_hold", 1.50, "2. LEAD SWAP #1 HOLD"),
    ("swap2_move", 14.00, "3. PAIR A LEAPFROG #2"),
    ("swap2_hold", 1.50, "3. LEAD SWAP #2 HOLD"),
    ("rally_move", 9.50, "4. NORTH GOAL ABREAST"),
    ("rally_hold", 3.20, "4. NORTH GOAL RALLY HOLD"),
)
TOTAL_MOTION_S = sum(seg[1] for seg in SEGMENTS)

DRONE_COLORS_BGR = {
    "Drone1": (255, 222, 87),   # Cyan-Blue (West lane)
    "Drone2": (153, 211, 52),   # Emerald (West lane)
    "Drone3": (102, 209, 255),  # Amber (East lane)
    "Drone4": (252, 132, 192),  # Violet (East lane)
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


def _lane_pos(task, s_m, perp_m, z_ned_m):
    start_xy, _, u_fwd, u_perp = corridor_axes(task)
    xy = start_xy + float(s_m) * u_fwd + float(perp_m) * u_perp
    return np.array([float(xy[0]), float(xy[1]), float(z_ned_m)], dtype=float)


def reference_ned(task, name, t_s):
    cor = task["corridor"]
    z = float(cor["cruise_z_ned_m"])
    west = task["drones"]["west_lane_offsets_m"]
    east = task["drones"]["east_lane_offsets_m"]
    rally_offs = cor["rally_lane_offsets_m"]

    s0 = float(cor["staging_s_m"])
    s1 = float(cor["step1_s_m"])
    s2 = float(cor["swap1_s_m"])
    s3 = float(cor["swap2_s_m"])
    sr = float(cor["rally_s_m"])

    lane_idx = DEFAULT_NAMES.index(name)
    lane_perp = float(west[lane_idx]) if lane_idx < 2 else float(east[lane_idx - 2])
    rally_perp = float(rally_offs[lane_idx])
    is_pair_a = lane_idx < 2

    seg, u, _ = segment_info(t_s)
    m = _min_jerk(u)

    if seg == "stage":
        s, perp = s0, lane_perp
    elif seg in ("step1_move", "step1_hold"):
        s = (s0 + (s1 - s0) * m) if (seg == "step1_move" and is_pair_a) else (s1 if is_pair_a else s0)
        perp = lane_perp
    elif seg in ("swap1_move", "swap1_hold"):
        if is_pair_a:
            s = s1
        else:
            s = (s0 + (s2 - s0) * m) if seg == "swap1_move" else s2
        perp = lane_perp
    elif seg in ("swap2_move", "swap2_hold"):
        if is_pair_a:
            s = (s1 + (s3 - s1) * m) if seg == "swap2_move" else s3
        else:
            s = s2
        perp = lane_perp
    elif seg == "rally_move":
        s_start = s3 if is_pair_a else s2
        s = s_start + (sr - s_start) * m
        perp = lane_perp + (rally_perp - lane_perp) * m
    else:
        s, perp = sr, rally_perp

    return _lane_pos(task, s, perp, z)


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
        agents_obs[n]["reference_world_ned_m"] = ue_cm_to_ned_m(ref.tolist())
        agents_obs[n]["command_yaw_deg"] = yaw_cmd


def _draw_minimap(canvas, task, agents, trails, x0, y0, w, h):
    cv2.rectangle(canvas, (x0, y0), (x0 + w, y0 + h), (26, 32, 42), -1)
    cv2.rectangle(canvas, (x0, y0), (x0 + w, y0 + h), (52, 64, 80), 1)
    font = cv2.FONT_HERSHEY_SIMPLEX
    # Map stadium pitch: x in [-26, 26], y in [-70, 70] -> rotated horizontal (y along x-axis!)
    def to_px(wx, wy):
        u = (wy + 70.0) / 140.0
        v = 1.0 - (wx + 24.0) / 48.0
        return (int(x0 + 14 + u * (w - 28)), int(y0 + 22 + v * (h - 36)))

    cv2.putText(canvas, "STADIUM TOP-DOWN (SOUTH -> NORTH)", (x0 + 12, y0 + 17), font, 0.37, (186, 198, 214), 1, cv2.LINE_AA)
    cv2.line(canvas, to_px(-18.0, 0.0), to_px(18.0, 0.0), (58, 72, 92), 1, cv2.LINE_AA)
    for lm_key, col, tag in (
        ("start_landmark", (248, 113, 113), "S-GOAL"),
        ("dest_landmark", (52, 211, 153), "N-GOAL"),
    ):
        cx, cy = task["landmarks"][lm_key]["center_world_ned_m"][:2]
        p1, p2 = to_px(cx - 3.7, cy - 0.8), to_px(cx + 3.7, cy + 0.8)
        cv2.rectangle(canvas, p1, p2, col, 2)
        cv2.putText(canvas, tag, (min(p1[0], p2[0]) - 8, min(p1[1], p2[1]) - 6), font, 0.32, col, 1, cv2.LINE_AA)

    for n in DEFAULT_NAMES:
        pts = [to_px(p[0], p[1]) for p in (trails.get(n) or [])[-160:]]
        if len(pts) >= 2:
            cv2.polylines(canvas, [np.array(pts, dtype=np.int32)], False, DRONE_COLORS_BGR[n], 1, cv2.LINE_AA)
        px, py, _ = agents[n]["position_world_ned_m"]
        pt = to_px(px, py)
        cv2.circle(canvas, pt, 5, DRONE_COLORS_BGR[n], -1, cv2.LINE_AA)
        cv2.putText(canvas, n[-1], (pt[0] + 6, pt[1] + 4), font, 0.35, DRONE_COLORS_BGR[n], 1, cv2.LINE_AA)


def render_demo_frame(
    images_bgr,
    task,
    agents,
    elapsed_s,
    milestones,
    *,
    fm=None,
    trails=None,
    role_swaps=0,
):
    if fm is None:
        fm = frame_metrics(task, agents)
    trails = trails or {}
    canvas = np.full((DEMO_H, DEMO_W, 3), [18, 22, 28], np.uint8)
    font = cv2.FONT_HERSHEY_SIMPLEX
    _, _, seg_label = segment_info(elapsed_s)

    status_color = (52, 211, 153) if "dest_abreast_rally_hold" in milestones else (255, 209, 102)
    status_text = "ALL MILESTONES PASSED  |  NORTH GOAL ABREAST" if "dest_abreast_rally_hold" in milestones else seg_label

    cv2.rectangle(canvas, (0, 0), (1920, 44), (26, 32, 42), -1)
    cv2.putText(canvas, "COFLY-S BENCH  |  L2-12 S2 LEAPFROG: SOUTH GOAL -> NORTH GOAL",
                (20, 30), font, 0.60, (242, 245, 248), 2, cv2.LINE_AA)
    cv2.putText(canvas, status_text, (1080, 30), font, 0.54, status_color, 2, cv2.LINE_AA)
    cv2.putText(canvas, f"t = {elapsed_s:05.2f} s", (1745, 30), font, 0.64, (226, 232, 240), 2, cv2.LINE_AA)

    ov = images_bgr["overview"]
    if ov.shape[:2] != (720, 1280):
        ov = cv2.resize(ov, (1280, 720), interpolation=cv2.INTER_AREA)
    canvas[44:764, 0:1280] = ov
    cv2.rectangle(canvas, (14, 56), (590, 88), (18, 22, 28), -1)
    cv2.putText(canvas, "OVERVIEW  /  STADIUM (UE 5.7): SOUTH GOAL -> NORTH GOAL",
                (24, 78), font, 0.46, (235, 240, 245), 1, cv2.LINE_AA)

    cv2.line(canvas, (1280, 44), (1280, 1080), (48, 58, 72), 2)
    rows = (
        ("Drone1", "West Lane", 44),
        ("Drone2", "West Lane", 268),
        ("Drone3", "East Lane", 492),
        ("Drone4", "East Lane", 716),
    )
    for name, lane_lbl, y0 in rows:
        accent = DRONE_COLORS_BGR[name]
        cv2.rectangle(canvas, (1280, y0), (1920, y0 + 24), (26, 32, 42), -1)
        cv2.rectangle(canvas, (1280, y0), (1286, y0 + 24), accent, -1)
        cv2.putText(canvas, f"{name}  /  {lane_lbl} (Cam -22d)", (1296, y0 + 18), font, 0.45, accent, 1, cv2.LINE_AA)
        fpv = cv2.resize(images_bgr[name], (352, 198), interpolation=cv2.INTER_AREA)
        canvas[y0 + 24:y0 + 222, 1280:1632] = fpv
        cv2.rectangle(canvas, (1632, y0 + 24), (1920, y0 + 222), (22, 27, 35), -1)
        px, py, _ = agents[name]["position_world_ned_m"]
        am = fm["agents"][name]
        strip = (
            (f"X:{px:+6.2f}m Y:{py:+6.2f}m", (226, 232, 240)),
            (f"AGL:{am['agl_m']:4.1f}m Spd:{am['speed_mps']:4.2f}m/s", accent),
            (f"Yaw:{am['yaw_deg']:+5.1f}d  s:{am['s_m']:5.1f}m", (203, 213, 225)),
            (f"N-Goal:{am['dest_dist_xy_m']:4.1f}m Vis:{am['dest_visible_anchors']}/3", (203, 213, 225)),
            (f"Col: {'YES' if agents[name]['collision'] else '0'}", (176, 188, 204)),
        )
        for idx, (txt, col) in enumerate(strip):
            cv2.putText(canvas, txt, (1642, y0 + 52 + idx * 34), font, 0.40, col, 1, cv2.LINE_AA)

    cv2.line(canvas, (0, 764), (1280, 764), (48, 58, 72), 2)
    pills = (
        ("initial_staging", "0. S-GOAL STAGING"),
        ("step1_overwatch_established", "1. OVERWATCH"),
        ("swap1_lead_changed", "2. SWAP #1"),
        ("swap2_lead_changed", "3. SWAP #2"),
        ("dest_abreast_rally_hold", "4. N-GOAL RALLY"),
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
        cv2.putText(canvas, title, (px + 10, py + 21), font, 0.42, (240, 244, 248), 1, cv2.LINE_AA)
        cv2.putText(canvas, tag, (px + 10, py + 40), font, 0.40, border, 1, cv2.LINE_AA)

    _draw_minimap(canvas, task, agents, trails, 16, 834, 544, 232)

    cv2.rectangle(canvas, (574, 834), (1264, 1066), (26, 32, 42), -1)
    cv2.rectangle(canvas, (574, 834), (1264, 838), (87, 222, 255), -1)
    lines = (
        ("BEHAVIORAL LEAPFROG & NORTH GOAL RENDEZVOUS HUD", (87, 222, 255), 0.46, 2),
        (f"Lead: {fm['leader'] or 'EVEN'}  Swaps: {role_swaps}/2  Gap: {fm['lead_gap_m']:.1f}m", (226, 232, 240), 0.42, 1),
        (f"LaneGap: {fm['lane_gap_m']:.2f}m  AbreastErr: {fm['abreast']['max_collinearity_error_m']:.2f}m", (203, 213, 225), 0.41, 1),
        (f"Min3D: {fm['min_pair_m']:.2f}m  MinAGL: {fm['min_agl_m']:.1f}m  DWViol: {fm['downwash_violations']}", (52, 211, 153), 0.41, 1),
    )
    for idx, (text, col, sc, th) in enumerate(lines):
        cv2.putText(canvas, text, (590, 876 + idx * 48), font, sc, col, th, cv2.LINE_AA)

    cv2.line(canvas, (1280, 940), (1920, 940), (48, 58, 72), 2)
    cv2.rectangle(canvas, (1296, 950), (1904, 1068), (26, 32, 42), -1)
    cv2.rectangle(canvas, (1296, 950), (1904, 954), (52, 211, 153), -1)
    summary = (
        (f"TASK: CoFly-S {task['variant_id']} | {len(milestones)}/{len(task['milestone_order'])}", (52, 211, 153), 0.46, 2),
        (f"Scene: {task['map']} (UnrealZoo) | Role-Agnostic 2+2", (203, 213, 225), 0.39, 1),
        (f"Corridor: South Goal -> North Goal | {HZ}Hz", status_color, 0.40, 1),
    )
    for idx, (text, col, sc, th) in enumerate(summary):
        cv2.putText(canvas, text, (1310, 982 + idx * 34), font, sc, col, th, cv2.LINE_AA)
    return canvas
