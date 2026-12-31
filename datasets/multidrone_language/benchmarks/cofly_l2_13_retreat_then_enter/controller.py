"""Closed-loop SimpleFlight controller, deconflicted planner, and 1080p RGB HUD composer for CoFly-S L2-13."""
import json
import math
from fractions import Fraction
from pathlib import Path
import sys

import av
import cosysairsim as air
import cv2
import numpy as np

from evaluator import (
    DEFAULT_NAMES,
    evaluate,
    frame_metrics,
    infer_teams_at_start,
    inward_yaw_deg,
    wrap_deg,
    write_json,
)

SERVICE_DIR = Path(__file__).resolve().parents[2] / "service"
if str(SERVICE_DIR) not in sys.path:
    sys.path.insert(0, str(SERVICE_DIR))
from image_capture import ImageCapture  # noqa: E402
from landmark_framing import quaternion, xyz  # noqa: E402
from runtime import CameraRig, apply_collection_lighting  # noqa: E402

HZ = 20
STEP = 1.0 / HZ
MAX_SPEED_MPS = 5.2
DEMO_W = 1920
DEMO_H = 1080

# Segment schedule (total 16.5 s = 331 frames @ 20 Hz)
T_INIT_HOLD_S = 1.00
T_RETREAT_S = 5.50
T_CLEAR_CONFIRM_S = 1.00
T_ENTRY_S = 6.50
T_FINAL_HOLD_S = 2.50

SEGMENTS = (
    ("staging", "staging", T_INIT_HOLD_S, "0. WORK ZONE & STANDBY HOLD"),
    ("staging", "retreated", T_RETREAT_S, "1. OUTGOING RADIAL RETREAT"),
    ("retreated", "retreated", T_CLEAR_CONFIRM_S, "1. EXCLUSION CLEARED HOLD"),
    ("retreated", "relief_station", T_ENTRY_S, "2. INCOMING EXCLUSIVE ENTRY"),
    ("relief_station", "relief_station", T_FINAL_HOLD_S, "3. INCOMING FILMING HOLD"),
)
TOTAL_MOTION_S = sum(seg[2] for seg in SEGMENTS)

DRONE_COLORS_RGB = {
    "Drone1": (87, 222, 255),   # Cyan
    "Drone2": (52, 211, 153),   # Emerald
    "Drone3": (255, 209, 102),  # Amber
    "Drone4": (192, 132, 252),  # Violet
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
        self.stream.options = {"crf": "18", "preset": "fast", "threads": "2", "bf": "0"}
        self.width = width
        self.height = height
        self.last_pts = None
        self.count = 0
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
    elapsed = 0.0
    for src, dst, dur, label in SEGMENTS:
        if t_s <= elapsed + dur:
            u = (t_s - elapsed) / dur if dur > 0 else 1.0
            return src, dst, _min_jerk(u), label
        elapsed += dur
    return "relief_station", "relief_station", 1.0, "3. INCOMING FILMING HOLD"


def reference_ned(task, name, t_s):
    """Smooth 3D NED reference position for `name` at time `t_s`."""
    src, dst, blend, _ = segment_info(t_s)
    phases = task["reference_plan"]["phases"]
    p0 = np.array(phases[src][name]["world_ned_m"], dtype=float)
    p1 = np.array(phases[dst][name]["world_ned_m"], dtype=float)
    return p0 + blend * (p1 - p0)


def reference_yaw_deg(task, name, t_s):
    """Inward yaw (deg) facing the lookout tower from the reference position."""
    pos = reference_ned(task, name, t_s)
    return wrap_deg(inward_yaw_deg(task["target"]["target_2d_ned_m"], pos[:2]))


def reference_pose(task, name, t_s):
    return reference_ned(task, name, t_s), reference_yaw_deg(task, name, t_s)


def overview_camera_spec(task):
    """Compute world NED pose and FOV dict for the overview camera."""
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


def observations(client, spawn_origins, names=DEFAULT_NAMES):
    agents = {}
    stamps = []
    for name in names:
        k = client.simGetGroundTruthKinematics(vehicle_name=name)
        st = client.getMultirotorState(vehicle_name=name)
        home = spawn_origins[name]
        col = client.simGetCollisionInfo(vehicle_name=name)
        agents[name] = {
            "position_world_ned_m": [h + p for h, p in zip(home, xyz(k.position))],
            "velocity_world_ned_mps": xyz(k.linear_velocity),
            "quaternion_xyzw": quaternion(k.orientation),
            "landed_state": int(st.landed_state),
            "collision": bool(col.has_collided),
            "collision_object": col.object_name,
        }
        stamps.append(int(st.timestamp))
    if len(set(stamps)) != 1 or not client.simIsPause():
        raise RuntimeError(f"Unsynchronized {len(names)}-drone state: {stamps}")
    return stamps[0], agents


def command(client, task, agents, t_s):
    eps = 0.005
    for name, state in agents.items():
        target, yaw = reference_pose(task, name, t_s)
        nxt, _ = reference_pose(task, name, t_s + eps)
        prv, _ = reference_pose(task, name, max(0.0, t_s - eps))
        denom = (t_s + eps) - max(0.0, t_s - eps)
        feedforward = (nxt - prv) / denom
        pos = np.array(state["position_world_ned_m"], dtype=float)
        vel = np.array(state["velocity_world_ned_mps"], dtype=float)
        velocity = feedforward + 3.10 * (target - pos) - 0.40 * (vel - feedforward)
        speed = float(np.linalg.norm(velocity))
        if speed > MAX_SPEED_MPS:
            velocity *= MAX_SPEED_MPS / speed
        client.moveByVelocityAsync(
            *map(float, velocity),
            0.4,
            drivetrain=air.DrivetrainType.MaxDegreeOfFreedom,
            yaw_mode=air.YawMode(is_rate=False, yaw_or_rate=yaw),
            vehicle_name=name,
        )


def cameras(client, task, spawn_origins, names=DEFAULT_NAMES):
    pitch = math.radians(task["camera_mount"]["pitch_deg"])
    hfov = float(task["camera_mount"]["hfov_deg"])
    for n in names:
        client.simSetCameraPose(
            "0",
            air.Pose(air.Vector3r(), air.Quaternionr(0.0, math.sin(pitch / 2.0), 0.0, math.cos(pitch / 2.0))),
            vehicle_name=n,
        )
        client.simSetCameraFov("0", hfov, vehicle_name=n)
    rig = CameraRig(client, spawn_origins)
    ov = task["overview_camera"]
    eye = list(ov["position_world_ned_m"])
    look = list(ov["look_at_world_ned_m"])
    dx, dy, dz = (v - p for p, v in zip(eye, look))
    rot = air.euler_to_quaternion(0.0, -math.atan2(dz, math.hypot(dx, dy)), math.atan2(dy, dx))
    client.simSetCameraPose(
        "overview",
        air.Pose(air.Vector3r(*(np.array(eye) - np.array(rig.offset))), rot),
        vehicle_name="Drone1",
    )
    client.simSetCameraFov("overview", float(ov["hfov_deg"]), vehicle_name="Drone1")
    readback = client.simGetCameraInfo("overview", vehicle_name="Drone1")
    overview = {
        "position_world_ned_m": [h + p for h, p in zip(spawn_origins["Drone1"], xyz(readback.pose.position))],
        "quaternion_xyzw": quaternion(readback.pose.orientation),
        "hfov_deg": float(readback.fov),
        "size_px": list(ov["size_px"]),
    }
    for n in names:
        if abs(client.simGetCameraInfo("0", vehicle_name=n).fov - hfov) > 0.05:
            raise RuntimeError(f"{n} camera FOV mismatch")
    return ImageCapture(client, names, mode="batch"), overview


def read_images(img_cap, spawn_origins, agents, stamp, hfov_deg):
    _, channels, responses, _, _ = next(img_cap.groups())
    images = {}
    for (name, _), response in zip(channels, responses):
        if response.time_stamp != stamp:
            raise RuntimeError(f"{name} timestamp mismatch: {stamp} vs {response.time_stamp}")
        buf = response.image_data_uint8
        images[name] = np.frombuffer(buf, np.uint8).reshape((response.height, response.width, 3))
        if name in agents:
            home = spawn_origins[name]
            agents[name]["camera"] = {
                "position_world_ned_m": [h + p for h, p in zip(home, xyz(response.camera_position))],
                "quaternion_xyzw": quaternion(response.camera_orientation),
                "hfov_deg": hfov_deg,
                "size_px": [response.width, response.height],
                "simulation_timestamp_ns": response.time_stamp,
            }
    return images


def _draw_minimap(canvas, task, agents, trails_xy, x0, y0, w, h):
    """Top-down NED mini-map (+N up, +E right) centered on ForestLookoutTower."""
    cv2.rectangle(canvas, (x0, y0), (x0 + w, y0 + h), (22, 27, 35), -1)
    cv2.rectangle(canvas, (x0, y0), (x0 + w, y0 + h), (52, 62, 78), 1)
    font = cv2.FONT_HERSHEY_SIMPLEX
    r_work = float(task["site"]["r_work_m"])
    r_excl = float(task["site"]["r_excl_m"])
    cv2.putText(
        canvas,
        "FOREST TOWER MAP (+N UP, +E RIGHT)",
        (x0 + 10, y0 + 20),
        font,
        0.39,
        (176, 188, 204),
        1,
        cv2.LINE_AA,
    )

    t2d = task["target"]["target_2d_ned_m"]
    pad_l, pad_r, pad_t, pad_b = 16, 16, 30, 14
    scale = min((w - pad_l - pad_r) / 40.0, (h - pad_t - pad_b) / 33.0)
    cx = x0 + pad_l + 0.58 * (w - pad_l - pad_r)
    cy = y0 + pad_t + 0.42 * (h - pad_t - pad_b)

    def to_px(wx, wy):
        dn = wx - t2d[0]
        de = wy - t2d[1]
        return int(round(cx + de * scale)), int(round(cy - dn * scale))

    tc_px = to_px(t2d[0], t2d[1])
    cv2.circle(canvas, tc_px, max(4, int(round(task["site"]["station_radius_m"] * scale))), (66, 78, 98), 1, cv2.LINE_AA)
    cv2.circle(canvas, tc_px, max(4, int(round(r_work * scale))), (52, 211, 153), 1, cv2.LINE_AA)
    cv2.circle(canvas, tc_px, max(4, int(round(r_excl * scale))), (87, 222, 255), 2, cv2.LINE_AA)
    half_deck = max(3, int(round(3.5 * scale)))
    cv2.rectangle(
        canvas,
        (tc_px[0] - half_deck, tc_px[1] - half_deck),
        (tc_px[0] + half_deck, tc_px[1] + half_deck),
        (239, 68, 68),
        1,
    )
    cv2.circle(canvas, tc_px, 4, (239, 68, 68), -1, cv2.LINE_AA)
    cv2.putText(canvas, "TOWER", (tc_px[0] + 6, tc_px[1] + 4), font, 0.33, (252, 165, 165), 1, cv2.LINE_AA)

    for idx, name in enumerate(sorted(agents.keys())):
        col = DRONE_COLORS_RGB.get(name, (200, 220, 240))
        pts_list = trails_xy.get(name, []) if trails_xy else []
        if len(pts_list) >= 2:
            pts = np.array([to_px(px, py) for px, py in pts_list], dtype=np.int32)
            cv2.polylines(canvas, [pts], False, col, 1, cv2.LINE_AA)
        px, py, _ = agents[name]["position_world_ned_m"]
        pt = to_px(px, py)
        cv2.circle(canvas, pt, 5, col, -1, cv2.LINE_AA)
        cv2.putText(canvas, str(idx + 1), (pt[0] + 7, pt[1] + 4), font, 0.38, col, 1, cv2.LINE_AA)


def render_demo_frame(
    images_rgb,
    task,
    agents,
    elapsed_s,
    milestones,
    *,
    teams=None,
    fm=None,
    in_hold_s=0.0,
    t_out_cleared_s=None,
    t_in_enter_s=None,
    overlap_frames=0,
    trails_xy=None,
):
    """Compose crisp 1920x1080 RGB composite frame: overview + 4 FPVs + clean HUD."""
    if teams is None:
        teams = infer_teams_at_start(task, agents)
    if fm is None:
        fm = frame_metrics(task, agents, teams)

    c = task["criteria"]
    r_work = float(task["site"]["r_work_m"])
    r_excl = float(task["site"]["r_excl_m"])
    canvas = np.full((DEMO_H, DEMO_W, 3), [18, 22, 28], np.uint8)
    font = cv2.FONT_HERSHEY_SIMPLEX
    _, _, _, seg_label = segment_info(elapsed_s)

    if "incoming_station_hold" in milestones:
        status_text = f"ALL MILESTONES PASSED  |  FILMING HOLD {in_hold_s:.2f}s"
        status_color = (52, 211, 153)
    elif "incoming_entered_work_zone" in milestones:
        status_text = f"INCOMING FILMING HOLD  {in_hold_s:.2f}s / {c['station_hold_s']:.1f}s"
        status_color = (255, 209, 102)
    elif "outgoing_cleared_exclusion" in milestones:
        status_text = f"OUTGOING CLEARED >{r_excl:.1f}m  ->  INCOMING ENTERING"
        status_color = (87, 222, 255)
    else:
        status_text = seg_label
        status_color = (255, 209, 102)

    cv2.rectangle(canvas, (0, 0), (1920, 44), (26, 32, 42), -1)
    cv2.putText(
        canvas,
        "COFLY-S BENCH  |  L2-13 RETREAT THEN ENTER (FOREST TOWER)",
        (20, 30),
        font,
        0.64,
        (242, 245, 248),
        2,
        cv2.LINE_AA,
    )
    cv2.putText(canvas, status_text, (1050, 30), font, 0.54, status_color, 2, cv2.LINE_AA)
    cv2.putText(canvas, f"t = {elapsed_s:05.2f} s", (1745, 30), font, 0.64, (226, 232, 240), 2, cv2.LINE_AA)

    ov = images_rgb["overview"]
    if ov.shape[:2] != (720, 1280):
        ov = cv2.resize(ov, (1280, 720), interpolation=cv2.INTER_AREA)
    canvas[44:764, 0:1280] = ov
    cv2.rectangle(canvas, (14, 56), (595, 88), (18, 22, 28), -1)
    cv2.putText(
        canvas,
        "OVERVIEW  /  FOREST LOOKOUT TOWER (46, 14) ROTATION",
        (24, 78),
        font,
        0.47,
        (235, 240, 245),
        1,
        cv2.LINE_AA,
    )

    cv2.line(canvas, (1280, 44), (1280, 1080), (48, 58, 72), 2)
    drone_names = sorted(agents.keys())
    for idx, name in enumerate(drone_names):
        y0 = 44 + idx * 224
        accent = DRONE_COLORS_RGB.get(name, (200, 220, 240))
        am = fm["agents"][name]
        role_lbl = "OUTGOING" if am["team"] == "outgoing" else ("INCOMING" if am["team"] == "incoming" else "UNASSIGNED")
        cv2.rectangle(canvas, (1280, y0), (1920, y0 + 24), (26, 32, 42), -1)
        cv2.rectangle(canvas, (1280, y0), (1286, y0 + 24), accent, -1)
        cv2.putText(
            canvas,
            f"{name}  [{role_lbl}]  (Cam -6d)",
            (1296, y0 + 18),
            font,
            0.46,
            accent,
            1,
            cv2.LINE_AA,
        )
        fpv = cv2.resize(images_rgb[name], (352, 198), interpolation=cv2.INTER_AREA)
        canvas[y0 + 24 : y0 + 222, 1280:1632] = fpv
        cv2.rectangle(canvas, (1632, y0 + 24), (1920, y0 + 222), (22, 27, 35), -1)

        px, py, pz = agents[name]["position_world_ned_m"]
        if am["inside_work_zone"]:
            zone_lbl = f"IN WORK (<={r_work:.1f}m)"
            zone_col = (52, 211, 153)
        elif am["outside_excl"]:
            zone_lbl = f"OUT EXCL (>={r_excl:.1f}m)"
            zone_col = (87, 222, 255)
        else:
            zone_lbl = f"BUFFER ({r_work:.1f}-{r_excl:.1f}m)"
            zone_col = (255, 209, 102)
        col_flag = agents[name]["collision"]
        strip = [
            (f"N:{px:5.2f}m E:{py:5.2f}m", (226, 232, 240)),
            (f"AGL:{am['agl_m']:4.2f}m  Spd:{am['speed_mps']:4.2f}m/s", accent),
            (f"YawE:{am['inward_heading_error_deg']:4.1f}d  r:{am['radial_dist_m']:5.2f}m", (203, 213, 225)),
            (zone_lbl, zone_col),
            (
                f"TowerVis:{'YES' if am['subject_in_frame'] else 'NO'}  Col:{'YES' if col_flag else '0'}",
                (248, 113, 113) if col_flag else (176, 188, 204),
            ),
        ]
        for s_idx, (txt, col) in enumerate(strip):
            cv2.putText(canvas, txt, (1642, y0 + 52 + s_idx * 34), font, 0.39, col, 1, cv2.LINE_AA)

    cv2.line(canvas, (0, 764), (1280, 764), (48, 58, 72), 2)
    pills = (
        ("initial_positions_verified", "0. INITIAL POS"),
        ("outgoing_cleared_exclusion", f"1. OUT CLEARED >{r_excl:.1f}m"),
        ("incoming_entered_work_zone", f"2. IN ENTERED <={r_work:.1f}m"),
        ("incoming_station_hold", "3. IN FILMING HOLD"),
    )
    pill_w = 305
    for idx, (key, title) in enumerate(pills):
        px = 16 + idx * (pill_w + 10)
        py = 774
        done = key in milestones
        active = (not done) and (idx == len(milestones))
        bg = (24, 62, 50) if done else ((58, 48, 24) if active else (26, 32, 42))
        border = (52, 211, 153) if done else ((255, 209, 102) if active else (56, 66, 82))
        cv2.rectangle(canvas, (px, py), (px + pill_w, py + 48), bg, -1)
        cv2.rectangle(canvas, (px, py), (px + pill_w, py + 48), border, 2)
        tag = f"OK {milestones[key]['t_s']:.2f}s" if done else ("ACTIVE" if active else "WAIT")
        cv2.putText(canvas, title, (px + 10, py + 21), font, 0.44, (240, 244, 248), 1, cv2.LINE_AA)
        cv2.putText(canvas, tag, (px + 10, py + 40), font, 0.40, border, 1, cv2.LINE_AA)

    _draw_minimap(canvas, task, agents, trails_xy, 16, 834, 544, 232)

    cv2.rectangle(canvas, (574, 834), (1264, 1066), (26, 32, 42), -1)
    cv2.rectangle(canvas, (574, 834), (1264, 838), (87, 222, 255), -1)
    any_col = any(agents[n]["collision"] for n in drone_names)
    safe_ok = fm["min_pair_m"] >= c["min_separation_m"] and fm["downwash_violations"] == 0 and not any_col
    tout_str = f"{t_out_cleared_s:.2f}s" if t_out_cleared_s is not None else "--"
    tin_str = f"{t_in_enter_s:.2f}s" if t_in_enter_s is not None else "--"
    lines = [
        ("EXCLUSIVE PERIMETER GATING & CLEARANCE HUD", (87, 222, 255), 0.49, 2),
        (
            f"Out min r: {fm.get('out_min_radial_m', 0.0):5.2f}m (R_excl={r_excl:.1f}m)   "
            f"In min r: {fm.get('in_min_radial_m', 0.0):5.2f}m",
            (52, 211, 153) if fm.get("out_all_cleared_excl", False) else (226, 232, 240),
            0.42,
            1,
        ),
        (
            f"t_out_clear: {tout_str}   t_in_enter: {tin_str}   OverlapFrames: {overlap_frames}",
            (52, 211, 153) if overlap_frames == 0 else (248, 113, 113),
            0.43,
            1,
        ),
        (
            f"Out CT:{fm.get('out_cross_track_error_m', 0.0):.2f}m  RetInc:{fm.get('out_retreat_increment_m', 0.0):+.2f}m  "
            f"In Hold:{in_hold_s:.2f}/{c['station_hold_s']:.1f}s",
            (203, 213, 225),
            0.40,
            1,
        ),
        (
            f"Min 3D Sep: {fm['min_pair_m']:.2f}m (>={c['min_separation_m']:.1f})  "
            f"DW Clear: {fm['min_downwash_clearance_m']:+.2f}m  Col: {'YES' if any_col else '0'}",
            (52, 211, 153) if safe_ok else (248, 113, 113),
            0.41,
            1,
        ),
    ]
    for idx, (text, col, sc, th) in enumerate(lines):
        cv2.putText(canvas, text, (590, 870 + idx * 42), font, sc, col, th, cv2.LINE_AA)

    cv2.line(canvas, (1280, 940), (1920, 940), (48, 58, 72), 2)
    cv2.rectangle(canvas, (1296, 950), (1904, 1068), (26, 32, 42), -1)
    cv2.rectangle(canvas, (1296, 950), (1904, 954), (52, 211, 153), -1)
    out_lbl = ",".join(teams["outgoing"]) if teams["valid"] else "--"
    in_lbl = ",".join(teams["incoming"]) if teams["valid"] else "--"
    summary = [
        (f"TASK: CoFly-S {task['task_id']}  |  {len(milestones)}/{len(task['milestone_order'])} MILESTONES", (52, 211, 153), 0.49, 2),
        (f"Forest Tower (46, 14)  |  Out({out_lbl}) In({in_lbl})", (203, 213, 225), 0.39, 1),
        (f"Rule: Out Clears R_excl={r_excl:.1f}m Before In Enters R_work={r_work:.1f}m  |  {HZ}Hz", status_color, 0.40, 1),
    ]
    for idx, (text, col, sc, th) in enumerate(summary):
        cv2.putText(canvas, text, (1310, 982 + idx * 34), font, sc, col, th, cv2.LINE_AA)
    return canvas


def capture(client, task, work, spawn_origins, out_dir, names=DEFAULT_NAMES):
    """Run closed-loop AirSim Forest episode, render 1080p demo video, and evaluate."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    client.simPause(True)
    client.reset()
    client.simPause(True)
    apply_collection_lighting(client, {"scene_id": "forest", "capture": {}})
    for setting in ("r.MotionBlurQuality 0", "r.DepthOfFieldQuality 0", "r.LensFlareQuality 0"):
        client.simRunConsoleCommand(setting)

    for name in names:
        client.enableApiControl(True, vehicle_name=name)
        if not client.armDisarm(True, vehicle_name=name):
            raise RuntimeError(f"Failed to arm {name}")

    hfov = float(task["camera_mount"]["hfov_deg"])
    sensor, overview = cameras(client, task, spawn_origins, names=names)
    for step in range(20):
        stamp, agents = observations(client, spawn_origins, names=names)
        command(client, task, agents, 0.0)
        if step in (0, 10, 19):
            read_images(sensor, spawn_origins, agents, stamp, hfov)
        client.simContinueForTime(STEP)

    c = task["criteria"]
    frames = []
    milestones = {}
    teams = None
    t_out_cleared_s = None
    t_in_enter_s = None
    overlap_frames = 0
    in_hold_start_ns = None
    trails_xy = {n: [] for n in names}
    max_frames = int((TOTAL_MOTION_S + 2.5) * HZ)

    tmp_mp4 = out_dir / ".tmp_demo_video.mp4"
    writer = DemoVideoWriter(tmp_mp4, width=DEMO_W, height=DEMO_H, nominal_hz=HZ)
    try:
        for index in range(max_frames):
            stamp, agents = observations(client, spawn_origins, names=names)
            if not frames:
                zero_ns = stamp
            t_s = (stamp - zero_ns) / 1e9
            images_rgb = read_images(sensor, spawn_origins, agents, stamp, hfov)

            for n in names:
                trails_xy[n].append(agents[n]["position_world_ned_m"][:2])
                if agents[n]["collision"]:
                    raise RuntimeError(f"Collision reported for {n} at t={t_s:.2f}s")

            if index == 0:
                teams = infer_teams_at_start(task, agents)
                if not teams["valid"]:
                    raise RuntimeError(f"Initial team inference failed: {teams}")

            fm = frame_metrics(task, agents, teams)
            if index == 0:
                out_ok = all(
                    fm["agents"][n]["z_error_m"] <= c["station_alt_tol_m"]
                    and fm["agents"][n]["inward_heading_error_deg"] <= c["heading_error_deg"]
                    and fm["agents"][n]["subject_in_frame"]
                    for n in teams["outgoing"]
                )
                init_ok = (
                    fm["out_all_in_work"]
                    and fm["in_all_outside_excl"]
                    and out_ok
                    and fm["max_speed_mps"] <= c["max_start_speed_mps"]
                    and fm["min_pair_m"] >= c["min_separation_m"]
                )
                if not init_ok:
                    raise RuntimeError(f"Initial positions rejected: {fm}")
                milestones["initial_positions_verified"] = {"frame": 0, "t_s": 0.0}
                print("Reached initial_positions_verified at t=0.00s", flush=True)

            if fm["zone_overlap_now"]:
                overlap_frames += 1

            if t_out_cleared_s is None and "initial_positions_verified" in milestones and fm["out_all_cleared_excl"]:
                t_out_cleared_s = t_s
                milestones["outgoing_cleared_exclusion"] = {"frame": index, "t_s": t_s}
                print(
                    f"Reached outgoing_cleared_exclusion at t={t_s:.2f}s "
                    f"(out_min_r={fm['out_min_radial_m']:.2f}m)",
                    flush=True,
                )

            if t_in_enter_s is None and fm["in_any_inside_excl"]:
                t_in_enter_s = t_s
                print(
                    f"Incoming crossed exclusion perimeter at t={t_s:.2f}s "
                    f"(t_out_cleared={t_out_cleared_s})",
                    flush=True,
                )

            if (
                t_out_cleared_s is not None
                and "incoming_entered_work_zone" not in milestones
                and fm["in_all_in_work"]
            ):
                milestones["incoming_entered_work_zone"] = {"frame": index, "t_s": t_s}
                print(f"Reached incoming_entered_work_zone at t={t_s:.2f}s", flush=True)

            in_hold_s = 0.0
            if "incoming_entered_work_zone" in milestones:
                if fm["in_steady_station"] and fm["out_steady_outside"]:
                    if in_hold_start_ns is None:
                        in_hold_start_ns = stamp
                    in_hold_s = (stamp - in_hold_start_ns) / 1e9
                    if "incoming_station_hold" not in milestones and in_hold_s >= c["station_hold_s"]:
                        milestones["incoming_station_hold"] = {"frame": index, "t_s": t_s}
                        print(f"Reached incoming_station_hold at t={t_s:.2f}s", flush=True)
                else:
                    in_hold_start_ns = None

            hud_rgb = render_demo_frame(
                images_rgb,
                task,
                agents,
                t_s,
                milestones,
                teams=teams,
                fm=fm,
                in_hold_s=in_hold_s,
                t_out_cleared_s=t_out_cleared_s,
                t_in_enter_s=t_in_enter_s,
                overlap_frames=overlap_frames,
                trails_xy=trails_xy,
            )
            writer.add_rgb(hud_rgb, stamp, zero_ns)

            command(client, task, agents, t_s)
            frames.append({"frame": index, "simulation_timestamp_ns": stamp, "t_s": t_s, "agents": agents})

            if index % 40 == 0:
                print(
                    f"Frame {index:3d}  t={t_s:5.2f}s  milestones={len(milestones)}/{len(task['milestone_order'])}  "
                    f"out_min_r={fm['out_min_radial_m']:5.2f}m  in_min_r={fm['in_min_radial_m']:5.2f}m  "
                    f"sep={fm['min_pair_m']:4.2f}m",
                    flush=True,
                )

            if "incoming_station_hold" in milestones and in_hold_s >= c["station_hold_s"] + 0.40:
                break
            client.simContinueForTime(STEP)
    finally:
        writer.close()

    traj_payload = {
        "schema": "cofly-trajectory-v1",
        "task_id": task["task_id"],
        "map": task["map"],
        "scene_id": task["scene_id"],
        "hz": HZ,
        "overview_camera": overview,
        "frames": frames,
    }
    result = evaluate(task, traj_payload)
    write_json(out_dir / "metrics.json", result)
    if not result["success"]:
        raise RuntimeError(f"Episode failed evaluation: {json.dumps(result, ensure_ascii=False)}")

    write_json(out_dir / "trajectory.json", traj_payload)
    tmp_mp4.replace(out_dir / "demo_video.mp4")
    print(
        f"L2-13 PASS: {len(frames)} frames, duration={result['duration_s']:.2f}s, "
        f"t_out_clear={result['t_outgoing_cleared_s']:.2f}s, t_in_enter={result['t_incoming_enter_s']:.2f}s, "
        f"hold={result['incoming_station_hold_s']:.2f}s, min_sep={result['min_separation_m']:.2f}m",
        flush=True,
    )
    return result
