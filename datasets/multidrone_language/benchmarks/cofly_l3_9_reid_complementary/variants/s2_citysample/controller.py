"""Closed-loop controller, articulated 3D CitySample vans/tunnel, and 1080p HUD for CoFly-S L3-9 S2."""
from __future__ import annotations

import json
import math
from pathlib import Path
import sys

import cv2
import numpy as np

HERE = Path(__file__).resolve().parent
DATA = HERE.parents[3]
if (DATA / "service").is_dir():
    sys.path.insert(0, str(DATA / "service"))
    try:
        import cosysairsim as air  # noqa: E402
        from image_capture import ImageCapture  # noqa: E402
        from landmark_framing import quaternion, xyz  # noqa: E402
        from runtime import CameraRig, apply_collection_lighting  # noqa: E402
    except Exception:  # pragma: no cover
        air = None
        ImageCapture = None
        CameraRig = None
        apply_collection_lighting = None
        quaternion = xyz = None
else:  # pragma: no cover
    air = None
    ImageCapture = None
    CameraRig = None
    apply_collection_lighting = None
    quaternion = xyz = None

from evaluator import (  # noqa: E402
    NAMES,
    TRUCK_IDS,
    frame_metrics,
    resolve_truth,
    wrap,
)

HZ = 10
STEP = 1.0 / HZ
MAX_SPEED_MPS = 9.0
DEMO_W = 1920
DEMO_H = 1080

STREAM_SIZES = {
    "Drone1": (1280, 720),
    "Drone2": (1280, 720),
    "overview": (1280, 720),
    "demo": (1920, 1080),
}

DRONE_COLORS_BGR = {
    "Drone1": (255, 222, 87),
    "Drone2": (77, 195, 255),
}


def _min_jerk(u):
    u = min(1.0, max(0.0, float(u)))
    return u * u * u * (10.0 - 15.0 * u + 6.0 * u * u)


def _sample_polyline(pts, s_frac):
    s_frac = min(1.0, max(0.0, float(s_frac)))
    if len(pts) == 1:
        return pts[0].copy()
    lens = [float(np.linalg.norm(b - a)) for a, b in zip(pts[:-1], pts[1:])]
    total = sum(lens)
    if total <= 1e-9:
        return pts[-1].copy()
    target = s_frac * total
    acc = 0.0
    for i, seg_len in enumerate(lens):
        if acc + seg_len >= target or i == len(lens) - 1:
            u = min(1.0, max(0.0, (target - acc) / max(1e-9, seg_len)))
            return pts[i] + u * (pts[i + 1] - pts[i])
        acc += seg_len
    return pts[-1].copy()


def truck_states_at(task, t_s, transit_start_s=None):
    yard = task["yard"]
    gz_ned = float(yard["ground_z_ned_m"])
    pre = yard["pre_occlusion"]
    post = yard["post_occlusion"]
    dur = float(yard["transit"]["duration_s"])
    u = 0.0 if transit_start_s is None else min(1.0, max(0.0, (float(t_s) - float(transit_start_s)) / max(1e-6, dur)))
    bx = _min_jerk(u)
    x_now = float(pre["center_x_m"]) + bx * (float(post["center_x_m"]) - float(pre["center_x_m"]))
    lane_u = min(1.0, max(0.0, (u - 0.28) / 0.44))
    by = _min_jerk(lane_u)

    out = {}
    for tid in TRUCK_IDS:
        p0 = pre["trucks"][tid]
        p1 = post["trucks"][tid]
        y_now = float(p0["y_m"]) + by * (float(p1["y_m"]) - float(p0["y_m"]))
        door_open = (p0["door_state"] == "open") if u < 0.50 else (p1["door_state"] == "open")
        out[tid] = {
            "center_ned_m": [x_now, y_now, gz_ned],
            "x_m": x_now,
            "y_m": y_now,
            "lane": p0["lane"] if u < 0.5 else p1["lane"],
            "door_open": bool(door_open),
            "cab_color": p0["cab_color"],
        }
    return out


def reference_poses(task, t_s, *, transit_start_s=None, post_front_reid_t=None, post_rear_pos_t=None):
    yard = task["yard"]
    stn = task["stations"]
    truth = resolve_truth(task)
    dur_t = float(yard["transit"]["duration_s"])
    bypass_y = float(yard["bypass_y_m"])
    bypass_z = float(yard["bypass_z_ned_m"])

    f0_p = np.array(stn["pre_occlusion"]["Drone1"]["world_ned_m"], dtype=float)
    f0_yaw = float(stn["pre_occlusion"]["Drone1"]["yaw_deg"])
    f1_p = np.array(stn["post_occlusion"]["Drone1"]["world_ned_m"], dtype=float)
    f1_yaw = float(stn["post_occlusion"]["Drone1"]["yaw_deg"])

    r0_p = np.array(stn["pre_occlusion"]["Drone2"]["world_ned_m"], dtype=float)
    r0_yaw = float(stn["pre_occlusion"]["Drone2"]["yaw_deg"])
    r1_p = np.array(stn["post_occlusion"]["Drone2"]["world_ned_m"], dtype=float)
    r1_yaw = float(stn["post_occlusion"]["Drone2"]["yaw_deg"])

    if transit_start_s is None:
        return {"Drone1": (f0_p, f0_yaw), "Drone2": (r0_p, r0_yaw)}, "0. SOUTH COMPLEMENTARY OBS"

    dt = float(t_s) - float(transit_start_s)
    f_pts = [
        f0_p,
        np.array([f0_p[0], bypass_y, bypass_z], dtype=float),
        np.array([f1_p[0], bypass_y, bypass_z], dtype=float),
        np.array([f1_p[0], float(yard["dock_center_y_m"]), f1_p[2]], dtype=float),
        f1_p,
    ]
    f_dur = dur_t - 0.5
    if dt <= f_dur:
        f_pos = _sample_polyline(f_pts, _min_jerk(dt / max(1e-6, f_dur)))
        f_yaw = wrap(f0_yaw + _min_jerk(dt / max(1e-6, f_dur)) * wrap(f1_yaw - f0_yaw))
        lbl = "1. FRONT BYPASS & RE-ID"
    else:
        f_pos, f_yaw = f1_p, f1_yaw
        lbl = f"2. FRONT RE-ID LOCKED ({truth['post_target_lane']})"

    if post_front_reid_t is None:
        r_pos, r_yaw = r0_p, r0_yaw
    else:
        dt_r = float(t_s) - float(post_front_reid_t)
        r_dur = 7.0
        r_pts = [
            r0_p,
            np.array([r0_p[0] + 6.0, bypass_y, bypass_z], dtype=float),
            np.array([r1_p[0] - 2.0, bypass_y, bypass_z], dtype=float),
            r1_p,
        ]
        if dt_r <= r_dur:
            r_pos = _sample_polyline(r_pts, _min_jerk(dt_r / r_dur))
            r_yaw = wrap(r0_yaw + _min_jerk(dt_r / r_dur) * wrap(r1_yaw - r0_yaw))
            lbl = "3. REAR REPOSITIONING EAST"
        else:
            r_pos, r_yaw = r1_p, r1_yaw
            lbl = "4. SYNC COMPLEMENTARY HOLD" if post_rear_pos_t is not None else "3. REAR SETTLING"

    return {"Drone1": (f_pos, f_yaw), "Drone2": (r_pos, r_yaw)}, lbl


def setup_cameras(client, task, spawn_origins):
    cam_cfg = task["camera"]
    ov_cfg = task["overview_camera"]
    pitch = math.radians(float(cam_cfg["mount_pitch_deg"]))
    hfov = float(cam_cfg["hfov_deg"])
    for n in NAMES:
        client.simSetCameraPose(
            "0",
            air.Pose(air.Vector3r(), air.Quaternionr(0.0, math.sin(pitch / 2.0), 0.0, math.cos(pitch / 2.0))),
            vehicle_name=n,
        )
        client.simSetCameraFov("0", hfov, vehicle_name=n)
    rig = CameraRig(client, spawn_origins)
    eye, look = ov_cfg["eye_ned_m"], ov_cfg["look_ned_m"]
    dx, dy, dz = (v - p for p, v in zip(eye, look))
    rot = air.euler_to_quaternion(0.0, -math.atan2(dz, math.hypot(dx, dy)), math.atan2(dy, dx))
    anchor = NAMES[0]
    client.simSetCameraPose("overview", air.Pose(air.Vector3r(*(np.array(eye) - np.array(rig.offset))), rot), vehicle_name=anchor)
    client.simSetCameraFov("overview", float(ov_cfg["hfov_deg"]), vehicle_name=anchor)
    return ImageCapture(client, tuple(NAMES), mode="batch")


def read_observations(client, spawn_origins):
    agents = {}
    stamps = []
    for name in NAMES:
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
        raise RuntimeError(f"Unsynchronized drone state: {stamps}")
    return stamps[0], agents


def read_images(capture, task, spawn_origins, agents, stamp):
    _, channels, responses, _, _ = next(capture.groups())
    hfov = float(task["camera"]["hfov_deg"])
    images = {}
    for (name, _), response in zip(channels, responses):
        if response.time_stamp != stamp:
            raise RuntimeError(f"{name} stamp mismatch: {stamp} vs {response.time_stamp}")
        rgb = np.frombuffer(response.image_data_uint8, np.uint8).reshape((response.height, response.width, 3))
        images[name] = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
        if name in agents:
            home = spawn_origins[name]
            agents[name]["camera"] = {
                "position_world_ned_m": [h + p for h, p in zip(home, xyz(response.camera_position))],
                "quaternion_xyzw": quaternion(response.camera_orientation),
                "hfov_deg": hfov,
                "size_px": [response.width, response.height],
                "simulation_timestamp_ns": response.time_stamp,
            }
    return images


def prepare_lighting(client):
    apply_collection_lighting(client, {"scene_id": "citysample", "capture": {}})
    for cmd in ("r.MotionBlurQuality 0", "r.DepthOfFieldQuality 0", "r.LensFlareQuality 0"):
        client.simRunConsoleCommand(cmd)


def command_drones(client, task, agents, t_s, *, transit_start_s=None, post_front_reid_t=None, post_rear_pos_t=None):
    t_query = t_s + 0.5 * STEP
    poses_now, _ = reference_poses(task, t_query, transit_start_s=transit_start_s, post_front_reid_t=post_front_reid_t, post_rear_pos_t=post_rear_pos_t)
    poses_nxt, _ = reference_poses(task, t_query + STEP, transit_start_s=transit_start_s, post_front_reid_t=post_front_reid_t, post_rear_pos_t=post_rear_pos_t)
    for name in NAMES:
        pos = np.array(agents[name]["position_world_ned_m"], dtype=float)
        vel = np.array(agents[name]["velocity_world_ned_mps"], dtype=float)
        tgt_pos, tgt_yaw = poses_now[name]
        nxt_pos, _ = poses_nxt[name]
        tgt_vel = (nxt_pos - tgt_pos) / STEP
        velocity = tgt_vel + 3.00 * (tgt_pos - pos) - 0.35 * (vel - tgt_vel)
        spd = float(np.linalg.norm(velocity))
        if spd > MAX_SPEED_MPS:
            velocity *= MAX_SPEED_MPS / spd
        client.moveByVelocityAsync(
            *map(float, velocity),
            0.4,
            drivetrain=air.DrivetrainType.MaxDegreeOfFreedom,
            yaw_mode=air.YawMode(is_rate=False, yaw_or_rate=float(tgt_yaw)),
            vehicle_name=name,
        )


def _draw_minimap(canvas, task, agents, trucks, x0, y0, w, h):
    cv2.rectangle(canvas, (x0, y0), (x0 + w, y0 + h), (22, 27, 35), -1)
    cv2.rectangle(canvas, (x0, y0), (x0 + w, y0 + h), (52, 62, 78), 1)
    font = cv2.FONT_HERSHEY_SIMPLEX
    cv2.putText(canvas, "CITY AVENUE XY (+N UP, +E ->)", (x0 + 10, y0 + 20), font, 0.36, (176, 188, 204), 1, cv2.LINE_AA)

    pad_l, pad_r, pad_t, pad_b = 16, 16, 28, 12

    def to_px(x_north, y_east):
        u = (y_east - 193.0) / 22.0
        v = (64.0 - x_north) / 60.0
        return int(round(x0 + pad_l + u * (w - pad_l - pad_r))), int(round(y0 + pad_t + v * (h - pad_t - pad_b)))

    bay = task["yard"]["covered_bay"]
    t1 = to_px(bay["x_max_m"], bay["y_min_m"])
    t2 = to_px(bay["x_min_m"], bay["y_max_m"])
    cv2.rectangle(canvas, t1, t2, (58, 66, 82), -1)
    cv2.rectangle(canvas, t1, t2, (148, 163, 184), 2)
    cv2.putText(canvas, "TUNNEL", (t1[0] + 6, (t1[1] + t2[1]) // 2 + 4), font, 0.34, (226, 232, 240), 1, cv2.LINE_AA)

    for tid in TRUCK_IDS:
        st = trucks[tid]
        col = (60, 60, 235) if tid == "red_cab" else (35, 205, 245)
        p1 = to_px(st["x_m"] + 2.4, st["y_m"] - 1.1)
        p2 = to_px(st["x_m"] - 2.4, st["y_m"] + 1.1)
        cv2.rectangle(canvas, p1, p2, col, -1)
        tag = "RED" if tid == "red_cab" else "YEL"
        cv2.putText(canvas, f"{tag}({'O' if st['door_open'] else 'C'})", (p1[0] - 8, p1[1] - 4), font, 0.28, col, 1, cv2.LINE_AA)

    for n in NAMES:
        px, py, _ = agents[n]["position_world_ned_m"]
        pt = to_px(px, py)
        col = DRONE_COLORS_BGR[n]
        cv2.circle(canvas, pt, 5, col, -1, cv2.LINE_AA)
        cv2.putText(canvas, n[-1], (pt[0] + 6, pt[1] + 4), font, 0.38, col, 1, cv2.LINE_AA)


def render_demo_frame(images_bgr, task, agents, trucks, elapsed_s, milestones, *, fm=None, sync_hold_s=0.0):
    if fm is None:
        fm = frame_metrics(task, agents, trucks=trucks)
    canvas = np.full((DEMO_H, DEMO_W, 3), [18, 22, 28], np.uint8)
    font = cv2.FONT_HERSHEY_SIMPLEX
    truth = resolve_truth(task)

    if "sync_complementary_hold" in milestones:
        status_text = f"ALL MILESTONES PASSED  |  RED-VAN RE-ID SYNC {sync_hold_s:.2f}s"
        status_color = (52, 211, 153)
    elif "post_tunnel_rear_positioned" in milestones:
        status_text = f"SYNC HOLD  {sync_hold_s:.2f}s / {task['criteria']['sync_overlap_s']:.1f}s"
        status_color = (52, 211, 153)
    elif "post_tunnel_front_reid" in milestones:
        status_text = f"REAR REPOSITIONING -> {truth['post_target_lane']}"
        status_color = (87, 222, 255)
    elif "tunnel_occlusion_transit" in milestones:
        status_text = "NORTH EXIT -> FRONT RE-ID SCANNING"
        status_color = (255, 209, 102)
    else:
        status_text = "SOUTH PORTAL OBS / TUNNEL TRANSIT"
        status_color = (255, 209, 102)

    cv2.rectangle(canvas, (0, 0), (1920, 44), (26, 32, 42), -1)
    cv2.putText(canvas, "COFLY-S BENCH  |  L3-9 (S2) CITYSAMPLE TUNNEL RE-ID & COMPLEMENTARY VERIFY",
                (20, 30), font, 0.56, (242, 245, 248), 2, cv2.LINE_AA)
    cv2.putText(canvas, status_text, (1040, 30), font, 0.52, status_color, 2, cv2.LINE_AA)
    cv2.putText(canvas, f"t = {elapsed_s:05.2f} s", (1745, 30), font, 0.62, (226, 232, 240), 2, cv2.LINE_AA)

    ov = cv2.resize(images_bgr["overview"], (1260, 709), interpolation=cv2.INTER_AREA)
    canvas[52:761, 16:1276] = ov
    cv2.rectangle(canvas, (16, 52), (1276, 761), (60, 72, 90), 1)
    cv2.putText(canvas, "STATIC PANORAMA: CITYSAMPLE AVENUE TUNNEL & RED/YELLOW VANS", (28, 76),
                font, 0.48, (238, 242, 248), 1, cv2.LINE_AA)

    for idx, n in enumerate(NAMES):
        x0, y0 = 1292, 52 + idx * 362
        tile = cv2.resize(images_bgr[n], (612, 344), interpolation=cv2.INTER_AREA)
        canvas[y0:y0 + 344, x0:x0 + 612] = tile
        col = DRONE_COLORS_BGR[n]
        cv2.rectangle(canvas, (x0, y0), (x0 + 612, y0 + 344), col, 2)
        ag = fm["agents"][n]
        role = "FRONT RE-ID" if idx == 0 else "REAR VERIFY"
        cv2.rectangle(canvas, (x0 + 4, y0 + 4), (x0 + 410, y0 + 32), (18, 22, 28), -1)
        cv2.putText(canvas, f"{n} ({role})  N={ag['x_m']:.1f} E={ag['y_m']:.1f} AGL={ag['agl_m']:.1f}m",
                    (x0 + 10, y0 + 23), font, 0.44, col, 1, cv2.LINE_AA)

    cv2.rectangle(canvas, (16, 774), (1904, 1066), (24, 29, 38), -1)
    cv2.rectangle(canvas, (16, 774), (1904, 1066), (52, 62, 78), 1)

    cv2.putText(canvas, "L3-9 OCCLUSION RE-ID CHECKLIST", (30, 800), font, 0.48, (186, 198, 214), 1, cv2.LINE_AA)
    labels = [
        ("initial_south_observation", "1. South portal complementary obs (Red-cab=Lane-W, OPEN)"),
        ("tunnel_occlusion_transit", "2. Vans traverse opaque tunnel & swap lanes/doors"),
        ("post_tunnel_front_reid", f"3. Front drone re-IDs Red-cab @ {truth['post_target_lane']}"),
        ("post_tunnel_rear_positioned", f"4. Rear drone bypasses to Red-cab rear ({truth['post_target_door'].upper()})"),
        ("sync_complementary_hold", "5. Synchronized dual front/rear hold >= 1.5s"),
    ]
    for i, (mkey, lbl) in enumerate(labels):
        done = mkey in milestones
        y_row = 832 + i * 30
        cv2.circle(canvas, (40, y_row - 5), 6, (52, 211, 153) if done else (75, 85, 99), -1, cv2.LINE_AA)
        cv2.putText(canvas, lbl, (56, y_row), font, 0.43, (236, 244, 240) if done else (150, 162, 178), 1, cv2.LINE_AA)

    cv2.putText(canvas, "LIVE METRICS", (640, 800), font, 0.48, (186, 198, 214), 1, cv2.LINE_AA)
    cards = [
        f"Red Post Lane: {trucks['red_cab']['lane']} (Door: {'OPEN' if trucks['red_cab']['door_open'] else 'CLOSED'})",
        f"Yellow Decoy: {trucks['yellow_cab']['lane']} (Door: {'OPEN' if trucks['yellow_cab']['door_open'] else 'CLOSED'})",
        f"Sync Hold: {sync_hold_s:.2f} / 1.50 s",
        f"Clip Frames: {fm['clip_count']}",
        f"Min Pair Sep: {fm['min_pair_m']:.2f} m",
        f"Min AGL: {fm['min_agl_m']:.2f} m",
    ]
    for i, txt in enumerate(cards):
        cv2.putText(canvas, txt, (640, 834 + i * 32), font, 0.44, (235, 240, 246), 1, cv2.LINE_AA)

    _draw_minimap(canvas, task, agents, trucks, 1060, 782, 380, 276)

    cv2.putText(canvas, "PROMPT", (1460, 800), font, 0.48, (186, 198, 214), 1, cv2.LINE_AA)
    cv2.putText(canvas, "Front re-IDs Red-cab after tunnel,", (1460, 834), font, 0.42, (220, 228, 238), 1, cv2.LINE_AA)
    cv2.putText(canvas, "Rear verifies doors, sync dual hold.", (1460, 860), font, 0.42, (220, 228, 238), 1, cv2.LINE_AA)
    cv2.putText(canvas, "AirSim UE 5.8.3 CitySample  |  2 Drones  |  10 Hz", (1460, 1046), font, 0.40, (148, 163, 184), 1, cv2.LINE_AA)
    return canvas
