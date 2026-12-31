"""UnrealZoo Stadium split-merge controller, synchronized 5-camera capture, and 1920x1080 demo HUD."""
from contextlib import ExitStack
import csv
from fractions import Fraction
import hashlib
import io
import json
import math
from pathlib import Path
import time

import av
import cv2
import numpy as np
from PIL import Image

from task import (
    ALL_MILESTONES,
    GROUP_A,
    GROUP_B,
    INITIAL_MILESTONE,
    NAMES,
    PHASE_ORDER,
    _agent_metrics,
    euler_to_quat_xyzw,
    evaluate,
    local_to_ned,
    ned_to_ue_cm,
    split_merge_metrics,
    ue_cm_to_ned,
    write_json,
)

HZ = 10
STEP = 1.0 / HZ
STEP_TICKS = 3  # FixedFrameRate=30.0 -> 3 ticks = 0.10 s = 10 Hz
HFOV = 82.0
CAMERA_PITCH_DEG = -15.0

STREAM_SIZES = {
    "Drone1": (1280, 720),
    "Drone2": (1280, 720),
    "Drone3": (1280, 720),
    "Drone4": (1280, 720),
    "overview": (1280, 720),
    "demo": (1920, 1080),
}

# Unobstructed south-end Stadium overview looking along +Y across the center circle & rally zone.
# Local coords relative to home (X=0, Y=-18 m): forward=-24.0 m (UE Y=-42 m), right=0.0 m, agl=24.0 m.
OVERVIEW_EYE_LOCAL_M = [-24.0, 0.0, 24.0]
OVERVIEW_LOOK_LOCAL_M = [20.0, 0.0, 5.0]
OVERVIEW_HFOV_DEG = 82.0

DRONE_COLORS_BGR = {
    "Drone1": (255, 222, 87),   # Cyan-Blue (RGB #57deff)
    "Drone2": (153, 211, 52),   # Emerald   (RGB #34d399)
    "Drone3": (102, 209, 255),  # Amber     (RGB #ffd166)
    "Drone4": (182, 114, 244),  # Pink      (RGB #f472b6)
}


class VideoSink:
    """Encode each stream once with exact simulation PTS and timestamps.csv."""

    def __init__(self, directory, width, height, *, nominal_hz=HZ):
        directory.mkdir(parents=True, exist_ok=True)
        self.path = directory / "video.mp4"
        self.container = av.open(str(self.path), mode="w")
        self.nominal_hz = nominal_hz
        self.stream = self.container.add_stream("libx264", rate=nominal_hz)
        self.stream.width = width
        self.stream.height = height
        self.stream.pix_fmt = "yuv420p"
        self.stream.time_base = Fraction(1, 1_000_000)
        self.stream.codec_context.time_base = Fraction(1, 1_000_000)
        self.stream.options = {"crf": "15", "preset": "fast", "threads": "2", "bf": "0"}
        self.rows_file = (directory / "timestamps.csv").open("w", newline="", encoding="utf-8")
        self.rows = csv.writer(self.rows_file)
        self.rows.writerow(["frame", "simulation_timestamp_ns", "simulation_elapsed_s", "wall_timestamp_ns", "image_sha256"])
        self.width = width
        self.height = height
        self.times = []
        self.count = 0
        self.closed = False

    def add(self, data, stamp, zero, *, raw_rgb=False):
        if self.times and stamp <= self.times[-1]:
            raise RuntimeError("Duplicate or non-monotonic simulation timestamp")
        if raw_rgb:
            arr = np.frombuffer(data, dtype=np.uint8).reshape((self.height, self.width, 3))
            frame = av.VideoFrame.from_ndarray(arr, format="rgb24")
            digest = hashlib.sha256(data).hexdigest()
        else:
            with Image.open(io.BytesIO(data)) as source:
                image = source.convert("RGB")
            if image.size != (self.width, self.height):
                raise RuntimeError(f"Unexpected frame size: {image.size} != {(self.width, self.height)}")
            frame = av.VideoFrame.from_image(image)
            digest = hashlib.sha256(image.tobytes()).hexdigest()
        frame.pts = round((stamp - zero) / 1000)
        frame.time_base = Fraction(1, 1_000_000)
        for packet in self.stream.encode(frame):
            self.container.mux(packet)
        self.rows.writerow([self.count, int(stamp), f"{(stamp - zero) / 1e9:.6f}", time.time_ns(), digest])
        self.times.append(int(stamp))
        self.count += 1

    def close(self):
        if self.closed:
            return
        self.closed = True
        try:
            for packet in self.stream.encode():
                self.container.mux(packet)
        finally:
            self.container.close()
            self.rows_file.close()


def overview_camera_spec(task):
    eye = local_to_ned(task["site"], OVERVIEW_EYE_LOCAL_M)
    look = local_to_ned(task["site"], OVERVIEW_LOOK_LOCAL_M)
    dx, dy, dz = (v - p for p, v in zip(eye, look))
    pitch_deg = -math.degrees(math.atan2(dz, math.hypot(dx, dy)))
    yaw_deg = math.degrees(math.atan2(dy, dx))
    return {
        "position_world_ned_m": eye,
        "ue_world_cm": ned_to_ue_cm(eye),
        "ue_rotation_pyr_deg": [pitch_deg, yaw_deg, 0.0],
        "quaternion_xyzw": euler_to_quat_xyzw(0.0, pitch_deg, yaw_deg),
        "hfov_deg": OVERVIEW_HFOV_DEG,
        "size_px": [1280, 720],
        "eye_local_m": list(OVERVIEW_EYE_LOCAL_M),
        "look_local_m": list(OVERVIEW_LOOK_LOCAL_M),
    }


def _draw_xy_minimap(canvas, task, geom, x0, y0, w, h, active_target):
    """Draw live top-down XY Stadium trackside & rally-zone mini-map."""
    font = cv2.FONT_HERSHEY_SIMPLEX
    cv2.rectangle(canvas, (x0, y0), (x0 + w, y0 + h), (22, 27, 35), -1)
    cv2.rectangle(canvas, (x0, y0), (x0 + w, y0 + h), (52, 62, 78), 1)
    cv2.putText(canvas, "STADIUM XY MINI-MAP (+S TRACK ->)", (x0 + 10, y0 + 20), font, 0.42, (186, 198, 214), 1, cv2.LINE_AA)

    # Map local s in [-4, 40] m, right_m in [-15, +15] m
    scale_x = (w - 28) / 44.0
    scale_y = (h - 40) / 30.0

    def to_px(s, r):
        return int(round(x0 + 14 + (s + 4.0) * scale_x)), int(round(y0 + 30 + (r + 15.0) * scale_y))

    tc = task["track_corridor"]
    # Center line & center circle (radius 9.15 m at s = 18.0 m)
    c_px = to_px(tc["center_circle_forward_m"], 0.0)
    cv2.line(canvas, to_px(tc["center_circle_forward_m"], -14.0), to_px(tc["center_circle_forward_m"], 14.0), (54, 78, 66), 1)
    cv2.ellipse(canvas, c_px, (max(4, int(round(9.15 * scale_x))), max(4, int(round(9.15 * scale_y)))), 0, 0, 360, (66, 98, 82), 1)

    # Left (GroupA) & Right (GroupB) track flanking corridors
    la1, la2 = to_px(tc["flank_entry_forward_m"], -12.5), to_px(tc["flank_end_forward_m"], -7.0)
    rb1, rb2 = to_px(tc["flank_entry_forward_m"], 7.0), to_px(tc["flank_end_forward_m"], 12.5)
    cv2.rectangle(canvas, la1, la2, (48, 42, 24), -1)
    cv2.rectangle(canvas, la1, la2, (255, 222, 87), 1)
    cv2.rectangle(canvas, rb1, rb2, (48, 38, 46), -1)
    cv2.rectangle(canvas, rb1, rb2, (102, 209, 255), 1)
    cv2.putText(canvas, "GrpA", (la1[0] + 4, la1[1] + 13), font, 0.34, (255, 222, 87), 1, cv2.LINE_AA)
    cv2.putText(canvas, "GrpB", (rb1[0] + 4, rb2[1] - 5), font, 0.34, (102, 209, 255), 1, cv2.LINE_AA)

    # Rally zone rectangle
    rz1 = to_px(tc["rally_zone_min_forward_m"], -tc["rally_zone_half_width_m"])
    rz2 = to_px(tc["rally_zone_max_forward_m"], tc["rally_zone_half_width_m"])
    cv2.rectangle(canvas, rz1, rz2, (24, 58, 48), -1)
    cv2.rectangle(canvas, rz1, rz2, (52, 211, 153), 1)
    cv2.putText(canvas, "RALLY", (rz1[0] + 4, rz1[1] + 14), font, 0.35, (52, 211, 153), 1, cv2.LINE_AA)

    # Target slots and live drone markers
    for n in NAMES:
        tx, ty, _ = task["formations"][active_target][n]["local_m"]
        cv2.circle(canvas, to_px(tx, ty), 5, (100, 112, 130), 1, cv2.LINE_AA)
    for n in NAMES:
        lx, ly, _ = geom["local_by_drone"][n]
        pt = to_px(lx, ly)
        col = DRONE_COLORS_BGR[n]
        cv2.circle(canvas, pt, 6, col, -1, cv2.LINE_AA)
        cv2.putText(canvas, n[-1], (pt[0] + 7, pt[1] + 4), font, 0.38, col, 1, cv2.LINE_AA)


def demo_view(images, task, agents, elapsed, reached_phases, *, active_phase="split_flank_entry",
              flank_hold_s=0.0, rally_hold_s=0.0):
    """Compose crisp 1920x1080 demo frame with overview, 4 FPVs, roster/separation HUD, and XY mini-map."""
    canvas = np.full((1080, 1920, 3), [18, 22, 28], np.uint8)
    font = cv2.FONT_HERSHEY_SIMPLEX
    geom = split_merge_metrics(task, agents)
    c = task["criteria"]
    flank_target = c["min_flank_hold_s"]
    hold_target = c["joint_hold_s"]

    phase_labels = {
        "initial_united_formation": "0. UNITED FORMATION",
        "split_flank_entry": "1. SPLIT BY ROSTER (GrpA LEFT / GrpB RIGHT)",
        "split_flank_cruise_end": f"2. FLANK CRUISE  SEP={geom['inter_group_min_lateral_gap_m']:.1f}m  HOLD {flank_hold_s:.1f}/{flank_target:.1f}s",
        "rally_zone_rejoin": "3. CONVERGE TO RALLY ZONE",
        "rally_hold": f"4. RALLY REJOIN & HOLD  {rally_hold_s:.1f}/{hold_target:.1f}s",
    }
    status_text = phase_labels.get(active_phase, active_phase)
    status_color = (52, 211, 153) if rally_hold_s > 0 else ((87, 222, 255) if flank_hold_s > 0 else (255, 209, 102))

    # Top bar (0..44)
    cv2.rectangle(canvas, (0, 0), (1920, 44), (26, 32, 42), -1)
    cv2.putText(canvas, "SWARM-FLOW  |  L1-6 SPLIT & MERGE - STADIUM TRACK FLANKING",
                (18, 30), font, 0.66, (242, 245, 248), 2, cv2.LINE_AA)
    cv2.putText(canvas, status_text, (1010, 30), font, 0.58, status_color, 2, cv2.LINE_AA)
    cv2.putText(canvas, f"t = {elapsed:05.2f} s", (1755, 30), font, 0.64, (226, 232, 240), 2, cv2.LINE_AA)

    # Left main panel: 1280x720 overview (x=0..1280, y=44..764)
    ov = images["overview"]
    if ov.shape[:2] != (720, 1280):
        ov = cv2.resize(ov, (1280, 720), interpolation=cv2.INTER_AREA)
    canvas[44:764, 0:1280] = cv2.cvtColor(ov, cv2.COLOR_RGB2BGR)
    cv2.rectangle(canvas, (14, 56), (485, 88), (18, 22, 28), -1)
    cv2.putText(canvas, "OVERVIEW  /  UNREALZOO STADIUM TRACK", (24, 79), font, 0.52, (235, 240, 245), 1, cv2.LINE_AA)

    # Right column: 4 stacked 352x198 FPVs + 288px telemetry strips (y=44..924, 220px each)
    cv2.line(canvas, (1280, 44), (1280, 1080), (48, 58, 72), 2)
    active_target = active_phase if active_phase in task["formations"] else "rally_hold"
    for idx, name in enumerate(NAMES):
        y0 = 44 + idx * 220
        grp = "GroupA [LEFT]" if name in GROUP_A else "GroupB [RIGHT]"
        accent = DRONE_COLORS_BGR[name]
        cv2.rectangle(canvas, (1280, y0), (1920, y0 + 22), (26, 32, 42), -1)
        cv2.rectangle(canvas, (1280, y0), (1286, y0 + 22), accent, -1)
        cv2.putText(canvas, f"{name}  |  {grp}", (1294, y0 + 16), font, 0.45, accent, 1, cv2.LINE_AA)
        fpv = cv2.resize(cv2.cvtColor(images[name], cv2.COLOR_RGB2BGR), (352, 198), interpolation=cv2.INTER_AREA)
        canvas[y0 + 22:y0 + 220, 1280:1632] = fpv
        cv2.rectangle(canvas, (1632, y0 + 22), (1920, y0 + 220), (22, 27, 35), -1)
        m = _agent_metrics(task, name, agents[name], active_target)
        lx, ly, lagl = m["local_pos_m"]
        strip = [
            (f"Group: {'A (Left)' if name in GROUP_A else 'B (Right)'}", accent),
            (f"Fwd S: {lx:+6.2f} m", (226, 232, 240)),
            (f"Lat R: {ly:+6.2f} m", (226, 232, 240)),
            (f"AGL Z: {lagl:5.2f} m  Spd:{m['speed_mps']:4.2f}", (203, 213, 225)),
            (f"Slot Err: {m['position_error_m']:4.2f} m", (52, 211, 153) if m["pass"] else (255, 209, 102)),
            (f"Hit: {'YES' if agents[name]['collision'] else '0'}  Yaw:{m['yaw_deg']:+5.1f}",
             (248, 113, 113) if agents[name]["collision"] else (176, 188, 204)),
        ]
        for row_i, (txt, col) in enumerate(strip):
            cv2.putText(canvas, txt, (1642, y0 + 48 + row_i * 28), font, 0.43, col, 1, cv2.LINE_AA)

    # Bottom-left panel (x=0..1280, y=764..1080): 5 milestone pills + XY mini-map + split/rally HUD card
    cv2.line(canvas, (0, 764), (1280, 764), (48, 58, 72), 2)
    pill_defs = (
        ("initial_united_formation", "0. UNITED"),
        ("split_flank_entry", "1. SPLIT ENTRY"),
        ("split_flank_cruise_end", "2. FLANK CRUISE"),
        ("rally_zone_rejoin", "3. RALLY REJOIN"),
        ("rally_hold", "4. RALLY HOLD"),
    )
    pill_w = 242
    for idx, (key, title) in enumerate(pill_defs):
        px = 16 + idx * (pill_w + 9)
        py = 776
        done = key in reached_phases
        active = (not done) and (active_phase == key)
        bg = (24, 62, 50) if done else ((58, 48, 24) if active else (26, 32, 42))
        border = (52, 211, 153) if done else ((255, 209, 102) if active else (56, 66, 82))
        cv2.rectangle(canvas, (px, py), (px + pill_w, py + 44), bg, -1)
        cv2.rectangle(canvas, (px, py), (px + pill_w, py + 44), border, 2)
        tag = f"OK {reached_phases[key]['t_s']:.1f}s" if done else ("ACTIVE" if active else "WAIT")
        cv2.putText(canvas, title, (px + 10, py + 19), font, 0.44, (240, 244, 248), 1, cv2.LINE_AA)
        cv2.putText(canvas, tag, (px + 10, py + 37), font, 0.40, border, 1, cv2.LINE_AA)

    _draw_xy_minimap(canvas, task, geom, 16, 832, 580, 234, active_target)

    # Bottom-middle split & rally telemetry card (x=610..1268, y=832..1066)
    cv2.rectangle(canvas, (610, 832), (1268, 1066), (26, 32, 42), -1)
    cv2.rectangle(canvas, (610, 832), (1268, 836), (87, 222, 255), -1)
    rally_err = max(_agent_metrics(task, n, agents[n], "rally_hold")["position_error_m"] for n in NAMES)
    any_col = any(agents[n]["collision"] for n in NAMES)
    sep_ok = geom["inter_group_min_lateral_gap_m"] >= c["min_inter_group_lateral_sep_m"]
    safe_ok = geom["min_pair_m"] >= c["min_separation_m"] and geom["downwash_violations"] == 0 and not any_col
    roster_str = "MATCHED (A=D1,D2 L | B=D3,D4 R)" if geom["roster_sides_ok"] else "UNITED / TRANSIT"
    info_lines = [
        ("SPLIT & MERGE TELEMETRY", (87, 222, 255), 0.50, 2),
        (f"Roster: {roster_str}", (52, 211, 153) if geom["roster_sides_ok"] else (226, 232, 240), 0.43, 1),
        (f"Inter-Grp Lat Gap: {geom['inter_group_min_lateral_gap_m']:5.2f}m (>=14.0)  Flank Hold: {flank_hold_s:4.2f}s / {flank_target:.1f}s",
         (52, 211, 153) if sep_ok else (255, 209, 102), 0.43, 1),
        (f"Rally Zone Rejoin Err: {rally_err:5.2f}m  InZone: {'YES' if geom['all_in_rally_zone'] else 'NO'}  Hold: {rally_hold_s:4.2f}s / {hold_target:.1f}s",
         (52, 211, 153) if geom["all_in_rally_zone"] else (203, 213, 225), 0.42, 1),
        (f"Min 3D Sep: {geom['min_pair_m']:.2f}m (>=2.0)  DW Margin: {geom['min_downwash_margin_m']:+.2f}m  Col: {'YES' if any_col else '0'}",
         (52, 211, 153) if safe_ok else (248, 113, 113), 0.43, 1),
    ]
    for idx, (text, col, sc, th) in enumerate(info_lines):
        cv2.putText(canvas, text, (624, 868 + idx * 42), font, sc, col, th, cv2.LINE_AA)

    # Bottom-right summary card (x=1280..1920, y=924..1080)
    cv2.line(canvas, (1280, 924), (1920, 924), (48, 58, 72), 2)
    cv2.rectangle(canvas, (1294, 936), (1906, 1068), (26, 32, 42), -1)
    cv2.rectangle(canvas, (1294, 936), (1906, 940), (52, 211, 153), -1)
    summary = [
        (f"TASK: {task['id']} ({task['level']})  |  {len(reached_phases)}/{len(ALL_MILESTONES)} MILESTONES", (52, 211, 153), 0.48, 2),
        (f"Scene: UnrealZoo Stadium  |  GroupA(L)={list(GROUP_A)} GroupB(R)={list(GROUP_B)}", (203, 213, 225), 0.40, 1),
        (f"Flank Hold: {flank_hold_s:.2f}s  |  Rally Hold: {rally_hold_s:.2f}s  |  4 Drones @ {HZ}Hz", status_color, 0.43, 1),
    ]
    for idx, (text, col, sc, th) in enumerate(summary):
        cv2.putText(canvas, text, (1308, 972 + idx * 38), font, sc, col, th, cv2.LINE_AA)
    return cv2.cvtColor(canvas, cv2.COLOR_BGR2RGB)


def _decode_cam_rgb(api, cam_id):
    raw = api.client.request(f"vget /camera/{cam_id}/lit bmp")
    img = api.decode_bmp(raw)
    if img.shape[0] != 720 or img.shape[1] != 1280:
        img = cv2.resize(img, (1280, 720), interpolation=cv2.INTER_AREA)
    return np.ascontiguousarray(img)


def _read_cam_pose(api, cam_id):
    loc = [float(v) for v in api.client.request(f"vget /camera/{cam_id}/location").split()]
    rot = [float(v) for v in api.client.request(f"vget /camera/{cam_id}/rotation").split()]
    return loc, rot


def _observe_all(api, cam_ids, prev_positions, dt_s, stamp):
    agents = {}
    for name in NAMES:
        loc_cm = [float(v) for v in api.get_obj_location(name)]
        rot_pyr = [float(v) for v in api.get_obj_rotation(name)]
        pos_ned = ue_cm_to_ned(loc_cm)
        if name in prev_positions and dt_s > 0:
            vel_ned = [(pos_ned[i] - prev_positions[name][i]) / dt_s for i in range(3)]
        else:
            vel_ned = [0.0, 0.0, 0.0]
        prev_positions[name] = pos_ned
        quat = euler_to_quat_xyzw(rot_pyr[2], rot_pyr[0], rot_pyr[1])
        cloc_cm, crot_pyr = _read_cam_pose(api, cam_ids[name])
        cquat = euler_to_quat_xyzw(crot_pyr[2], crot_pyr[0], crot_pyr[1])
        agents[name] = {
            "position_world_ned_m": pos_ned,
            "ue_world_cm": loc_cm,
            "velocity_world_ned_mps": vel_ned,
            "quaternion_xyzw": quat,
            "ue_rotation_pyr_deg": rot_pyr,
            "collision": bool(api.get_hit(name)),
            "camera": {
                "position_world_ned_m": ue_cm_to_ned(cloc_cm),
                "quaternion_xyzw": cquat,
                "hfov_deg": HFOV,
                "size_px": [1280, 720],
                "pitch_deg": CAMERA_PITCH_DEG,
                "simulation_timestamp_ns": stamp,
            },
        }
    return agents


def capture_unrealzoo(api, task, work):
    """Spawn 4 scaled drones in UnrealZoo Stadium, fly L1-6 split-merge, and record 6 synchronized streams."""
    episode = work / "episode"
    episode.mkdir(parents=True, exist_ok=True)
    write_json(episode / "task.json", task)

    api.client.request("vset /action/game/pause")
    for cvar in ("r.BloomQuality 0", "r.MotionBlurQuality 0", "r.DepthOfFieldQuality 0", "r.LensFlareQuality 0"):
        api.client.request(f"vrun {cvar}")

    ov_spec = overview_camera_spec(task)
    ov_cm = ov_spec["ue_world_cm"]
    ov_rot = ov_spec["ue_rotation_pyr_deg"]
    api.client.request(f"vset /camera/0/location {ov_cm[0]:.3f} {ov_cm[1]:.3f} {ov_cm[2]:.3f}")
    api.client.request(f"vset /camera/0/rotation {ov_rot[0]:.3f} {ov_rot[1]:.3f} {ov_rot[2]:.3f}")
    api.client.request(f"vset /camera/0/fov {OVERVIEW_HFOV_DEG}")
    api.client.request("vset /action/game/step_ticks 2")

    cam_ids = {}
    for idx, name in enumerate(NAMES):
        start_cm = task["formations"][INITIAL_MILESTONE][name]["ue_world_cm"]
        yaw = task["formations"][INITIAL_MILESTONE][name]["yaw_deg"]
        # Spawn well separated (>= 20 m apart) before scaling 1.0 -> 0.1 so default 687.5 cm hulls never touch.
        temp_spawn_cm = [float(start_cm[0]), float(start_cm[1]), float(start_cm[2] + 2000.0 * (idx + 1))]
        cam_before = api.get_camera_num()
        api.new_obj_fromPath(
            "/Game/Drone_Pack/Drone_Bp/BP_Drone_customized.BP_Drone_customized",
            name,
            temp_spawn_cm,
            [0.0, yaw, 0.0],
        )
        cam_after = api.get_camera_num()
        if cam_after <= cam_before:
            raise RuntimeError(f"Failed to acquire FPV camera for {name}")
        cam_ids[name] = cam_before
        # Rule 2 (#188): MUST scale 0.1 BEFORE moving close & calling nav_update_collision!
        # Move to start_cm BEFORE set_phy(1) so physics does not reject the placement.
        api.set_obj_scale(name, [0.1, 0.1, 0.1])
        api.set_obj_location(name, start_cm)
        api.set_phy(name, 1)
        api.set_random(name, 0)
        api.set_interval(name, 1000)
        nav_res = json.loads(api.client.request(f"vbp {name} nav_update_collision"))
        if nav_res.get("ReturnValue", -1) <= 0:
            raise RuntimeError(f"nav_update_collision failed for {name}: {nav_res}")
        # Visually distinguish GroupA (police blue/white) vs GroupB (baba orange/dark)
        api.client.request(f"vbp {name} set_app {2 if name in GROUP_A else 4}")
        api.set_cam(name, [50, 0, -18], [0, CAMERA_PITCH_DEG, 0])
        api.client.request(f"vset /camera/{cam_ids[name]}/fov {HFOV}")

    # Single tick so drone FPV cameras attach & render without introducing idle yaw drift.
    api.client.request("vset /action/game/step_ticks 1")

    ov_loc_cm, ov_rot_pyr = _read_cam_pose(api, 0)
    overview_meta = {
        "position_world_ned_m": ue_cm_to_ned(ov_loc_cm),
        "ue_world_cm": ov_loc_cm,
        "ue_rotation_pyr_deg": ov_rot_pyr,
        "quaternion_xyzw": euler_to_quat_xyzw(ov_rot_pyr[2], ov_rot_pyr[0], ov_rot_pyr[1]),
        "hfov_deg": OVERVIEW_HFOV_DEG,
        "size_px": [1280, 720],
    }
    write_json(episode / "overview-camera.json", overview_meta)

    zero = 1_000_000_000
    step_ns = round(1_000_000_000 / HZ)
    prev_positions = {}
    frames = []
    reached_phases = {}
    phase_idx = 0
    flank_hold_start_s = None
    best_flank_hold_s = 0.0
    rally_hold_start_s = None
    cmd_phase = "split_flank_entry"
    issued_targets = {}
    max_frames = 750

    def issue_goals(phase_name, *, step_index=0):
        for n in NAMES:
            # Stagger inner drones (Drone2, Drone3) by 0.8s on initial split so outer wings (Drone1, Drone4)
            # pull cleanly ahead and preserve >= 2.5 m separation throughout the lateral divergence.
            if phase_name == "split_flank_entry" and step_index < 8 and n in ("Drone2", "Drone3"):
                continue
            g = task["formations"][phase_name][n]["ue_world_cm"]
            if issued_targets.get(n) != (phase_name, g):
                api.client.request(f"vbp {n} nav_to_goal {g[0]:.2f} {g[1]:.2f} {g[2]:.2f}")
                issued_targets[n] = (phase_name, g)

    with ExitStack() as stack:
        trajectory = stack.enter_context((episode / "trajectory.jsonl").open("w", buffering=1, encoding="utf-8"))
        sinks = {}
        for name, size in STREAM_SIZES.items():
            sinks[name] = VideoSink(episode / "video" / name, *size, nominal_hz=HZ)
            stack.callback(sinks[name].close)

        for index in range(max_frames):
            stamp = zero + index * step_ns
            t = (stamp - zero) / 1e9
            agents = _observe_all(api, cam_ids, prev_positions, STEP, stamp)

            if index == 0:
                initial = {n: _agent_metrics(task, n, agents[n], INITIAL_MILESTONE) for n in NAMES}
                if not all(r["pass"] for r in initial.values()):
                    raise RuntimeError(f"Initial united formation rejected: {initial}")
                reached_phases[INITIAL_MILESTONE] = {"frame": 0, "t_s": 0.0}

            for n in NAMES:
                if agents[n]["collision"]:
                    raise RuntimeError(f"Collision for {n} at t={t:.2f}s")

            if phase_idx < len(PHASE_ORDER):
                pname = PHASE_ORDER[phase_idx]
                pmetrics = {n: _agent_metrics(task, n, agents[n], pname) for n in NAMES}
                if all(m["pass"] for m in pmetrics.values()):
                    reached_phases[pname] = {"frame": index, "t_s": t}
                    phase_idx += 1
                    print(f"Reached milestone {pname} at frame {index} (t={t:.2f}s)", flush=True)

            geom = split_merge_metrics(task, agents)
            c = task["criteria"]
            flank_ok_now = (
                geom["roster_sides_ok"]
                and geom["inter_group_min_lateral_gap_m"] >= c["min_inter_group_lateral_sep_m"]
                and geom["inter_group_center_sep_m"] >= c["min_inter_group_lateral_sep_m"]
                and geom["group_a_intra_dist_m"] <= c["max_intra_group_dist_m"]
                and geom["group_b_intra_dist_m"] <= c["max_intra_group_dist_m"]
            )
            if flank_ok_now:
                if flank_hold_start_s is None:
                    flank_hold_start_s = t
                flank_hold_s = t - flank_hold_start_s
                best_flank_hold_s = max(best_flank_hold_s, flank_hold_s)
            else:
                flank_hold_start_s = None
                flank_hold_s = best_flank_hold_s

            goal_metrics = {n: _agent_metrics(task, n, agents[n], "rally_hold") for n in NAMES}
            rally_ok_now = (
                phase_idx == len(PHASE_ORDER)
                and geom["all_in_rally_zone"]
                and all(m["pass"] for m in goal_metrics.values())
            )
            if rally_ok_now:
                if rally_hold_start_s is None:
                    rally_hold_start_s = t
                rally_hold_s = t - rally_hold_start_s
            else:
                rally_hold_start_s = None
                rally_hold_s = 0.0

            images = {"overview": _decode_cam_rgb(api, 0)}
            for n in NAMES:
                images[n] = _decode_cam_rgb(api, cam_ids[n])
            images["demo"] = demo_view(
                images,
                task,
                agents,
                t,
                reached_phases,
                active_phase=cmd_phase,
                flank_hold_s=flank_hold_s,
                rally_hold_s=rally_hold_s,
            )
            for name, img in images.items():
                sinks[name].add(img.tobytes(), stamp, zero, raw_rgb=True)

            frame = {"frame": index, "simulation_timestamp_ns": stamp, "t_s": t, "agents": agents}
            trajectory.write(json.dumps(frame, allow_nan=False, separators=(",", ":")) + "\n")
            frames.append(frame)

            if index % 40 == 0:
                print(
                    f"Frame {index:3d}  t={t:5.2f}s  phase={cmd_phase}  milestones={len(reached_phases)}/{len(ALL_MILESTONES)}  "
                    f"gap={geom['inter_group_min_lateral_gap_m']:5.2f}m  flank_hold={flank_hold_s:4.2f}s  rally_hold={rally_hold_s:4.2f}s",
                    flush=True,
                )

            if rally_hold_start_s is not None and rally_hold_s >= c["joint_hold_s"] + 0.5:
                break

            # Advance closed-loop nav_to_goal waypoint phase smoothly when drones approach target.
            if cmd_phase == "split_flank_entry":
                issue_goals("split_flank_entry", step_index=index)
                if all(math.dist(agents[n]["position_world_ned_m"], task["formations"]["split_flank_entry"][n]["world_ned_m"]) < 1.3 for n in NAMES):
                    cmd_phase = "split_flank_cruise_end"
            elif cmd_phase == "split_flank_cruise_end":
                issue_goals("split_flank_cruise_end")
                if all(math.dist(agents[n]["position_world_ned_m"], task["formations"]["split_flank_cruise_end"][n]["world_ned_m"]) < 1.3 for n in NAMES):
                    cmd_phase = "rally_zone_rejoin"
            elif cmd_phase == "rally_zone_rejoin":
                issue_goals("rally_zone_rejoin")
                if all(math.dist(agents[n]["position_world_ned_m"], task["formations"]["rally_zone_rejoin"][n]["world_ned_m"]) < 1.2 for n in NAMES):
                    cmd_phase = "rally_hold"
            else:
                issue_goals("rally_hold")

            api.client.request(f"vset /action/game/step_ticks {STEP_TICKS}")

    result = evaluate(task, frames)
    write_json(episode / "success.json", result)
    if not result["success"]:
        raise RuntimeError(f"Episode failed. See {episode / 'success.json'}: {json.dumps(result['checks'])}")
    print(
        f"L1-6 PASS: {len(frames)} frames, duration {result['duration_s']:.2f}s, "
        f"flank_hold {result['flank_split']['max_continuous_hold_s']:.2f}s, "
        f"rally_hold {result['joint_terminal_hold_s']:.2f}s, min_sep {result['min_separation_m']:.2f}m",
        flush=True,
    )
    return {
        "cam_ids": cam_ids,
        "overview_camera": overview_meta,
        "frames": len(frames),
        "duration_s": result["duration_s"],
    }
