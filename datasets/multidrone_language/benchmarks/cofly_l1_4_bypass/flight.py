"""Privileged SimpleFlight controller, synchronized drone sensors, and multi-view episode writer for CoFly-S L1-4."""
from contextlib import ExitStack
import json
import math
import shutil

import cosysairsim as air
import cv2
import numpy as np

from task import (
    BYPASS_SIDE,
    CAMERA_HFOV_DEG,
    CAMERA_PITCH_DEG,
    NAMES,
    PHASE_ORDER,
    body_slot_to_ned,
    evaluate,
    frame_geometry,
    write_json,
)
from city_pier import bypass_center, check_initial_pier_view, draw_pier_route, minimum_jerk, pier_coordinates
from image_capture import ImageCapture
from landmark_framing import quaternion, xyz
from runtime import CameraRig, VideoSink

HZ = 20
STEP = 1.0 / HZ
MAX_SPEED_MPS = 5.0

T_INIT_HOLD = 0.50
T_PATROL = 22.50
T_FINAL_HOLD = 2.40
TOTAL_MOTION_S = T_INIT_HOLD + T_PATROL + T_FINAL_HOLD

STREAM_SIZES = {
    **dict.fromkeys(NAMES, (1280, 720)),
    "overview": (1280, 720),
    "demo": (1920, 1080),
}

def trajectory_state_at(t, task):
    site = task["site"]
    start, goal = site["start_center_ned_m"], site["goal_center_ned_m"]
    if t <= T_INIT_HOLD:
        return list(start), "1. INITIAL FORMATION", "initial_formation"
    if t <= T_INIT_HOLD + T_PATROL:
        blend = minimum_jerk((t - T_INIT_HOLD) / T_PATROL)
        center = bypass_center(site, blend)
        along, _ = pier_coordinates(site, center)
        radius = site["pier"]["radius_m"]
        if along < -radius - 1.0:
            return center, "2. APPROACH BRIDGE PIER", "approach_pier"
        if along < radius:
            return center, "3. PASS BRIDGE PIER ON LEFT", "pass_pier_left"
        if along < site["finish_along_m"]:
            return center, "4. CLEAR BRIDGE PIER", "clear_pier_corridor"
        return center, "5. REACH HOVER AREA", "cross_finish_line_hold"
    return list(goal), "5. TERMINAL HOLD PAST FINISH", "cross_finish_line_hold"


def reference_pose(task, name, t):
    """Smooth 3D NED reference position and fixed departure yaw (deg) for drone `name` at time `t`."""
    center, _, _ = trajectory_state_at(t, task)
    yaw_deg = float(task["site"]["heading_deg"])
    pos = body_slot_to_ned(center, yaw_deg, task["formation"]["slots_body_m"][name])
    return np.array(pos, dtype=float), yaw_deg


def overview_camera_spec(task):
    camera = task["overview_camera"]
    eye, look = camera["eye_ned_m"], camera["look_ned_m"]
    dx, dy, dz = (v - p for p, v in zip(eye, look))
    pitch = -math.atan2(dz, math.hypot(dx, dy))
    yaw = math.atan2(dy, dx)
    cy, sy = math.cos(yaw / 2.0), math.sin(yaw / 2.0)
    cp, sp = math.cos(pitch / 2.0), math.sin(pitch / 2.0)
    return {
        "position_world_ned_m": eye,
        "quaternion_xyzw": [-sy * sp, cy * sp, sy * cp, cy * cp],
        "hfov_deg": camera["hfov_deg"],
        "size_px": camera["size_px"],
    }


def observations(client, spawn_origins):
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
        raise RuntimeError(f"Unsynchronized fleet state: {stamps}")
    return stamps[0], agents


def _drive_to_targets(client, agents, targets, feedforwards, yaw_deg):
    for name, state in agents.items():
        target = targets[name]
        ff = feedforwards[name]
        pos = np.array(state["position_world_ned_m"], dtype=float)
        vel = np.array(state["velocity_world_ned_mps"], dtype=float)
        velocity = ff + 2.20 * (target - pos) - 0.45 * (vel - ff)
        speed = float(np.linalg.norm(velocity))
        if speed > MAX_SPEED_MPS:
            velocity *= MAX_SPEED_MPS / speed
        client.moveByVelocityAsync(
            *map(float, velocity),
            0.4,
            drivetrain=air.DrivetrainType.MaxDegreeOfFreedom,
            yaw_mode=air.YawMode(is_rate=False, yaw_or_rate=float(yaw_deg)),
            vehicle_name=name,
        )
        state["reference_world_ned_m"] = target.tolist()
        state["command_velocity_world_ned_mps"] = velocity.tolist()
        state["command_yaw_deg"] = float(yaw_deg)


def command(client, task, agents, t):
    eps = 0.005
    targets = {}
    feedforwards = {}
    yaw = float(task["site"]["heading_deg"])
    for name in NAMES:
        target, yaw = reference_pose(task, name, t)
        nxt, _ = reference_pose(task, name, t + eps)
        prv, _ = reference_pose(task, name, max(0.0, t - eps))
        denom = (t + eps) - max(0.0, t - eps)
        targets[name] = target
        feedforwards[name] = (nxt - prv) / denom
    _drive_to_targets(client, agents, targets, feedforwards, yaw)


def cameras(client, task, spawn_origins):
    pitch = math.radians(CAMERA_PITCH_DEG)
    for n in NAMES:
        client.simSetCameraPose(
            "0",
            air.Pose(air.Vector3r(), air.Quaternionr(0.0, math.sin(pitch / 2.0), 0.0, math.cos(pitch / 2.0))),
            vehicle_name=n,
        )
        client.simSetCameraFov("0", CAMERA_HFOV_DEG, vehicle_name=n)
    rig = CameraRig(client, spawn_origins)
    spec = overview_camera_spec(task)
    eye = spec["position_world_ned_m"]
    rot = air.Quaternionr(*spec["quaternion_xyzw"])
    client.simSetCameraPose(
        "overview",
        air.Pose(air.Vector3r(*(np.array(eye) - np.array(rig.offset))), rot),
        vehicle_name="Drone1",
    )
    client.simSetCameraFov("overview", spec["hfov_deg"], vehicle_name="Drone1")
    readback = client.simGetCameraInfo("overview", vehicle_name="Drone1")
    overview = {
        "position_world_ned_m": [h + p for h, p in zip(spawn_origins["Drone1"], xyz(readback.pose.position))],
        "quaternion_xyzw": quaternion(readback.pose.orientation),
        "hfov_deg": float(readback.fov),
        "size_px": spec["size_px"],
    }
    for n in NAMES:
        if abs(client.simGetCameraInfo("0", vehicle_name=n).fov - CAMERA_HFOV_DEG) > 0.05:
            raise RuntimeError(f"{n} forward camera does not have configured FOV {CAMERA_HFOV_DEG}")
    return ImageCapture(client, NAMES, mode="batch"), overview


def read_images(capture, spawn_origins, agents, stamp):
    _, channels, responses, _, _ = next(capture.groups())
    images = {}
    for (name, _), response in zip(channels, responses):
        if response.time_stamp != stamp:
            raise RuntimeError(f"{name} state/image stamp mismatch: {stamp} vs. {response.time_stamp}")
        buf = response.image_data_uint8
        images[name] = np.frombuffer(buf, np.uint8).reshape((response.height, response.width, 3))
        if name in agents:
            home = spawn_origins[name]
            agents[name]["camera"] = {
                "position_world_ned_m": [h + p for h, p in zip(home, xyz(response.camera_position))],
                "quaternion_xyzw": quaternion(response.camera_orientation),
                "hfov_deg": CAMERA_HFOV_DEG,
                "size_px": [response.width, response.height],
                "simulation_timestamp_ns": response.time_stamp,
            }
    return images


def demo_view(images, task, agents, elapsed, reached_phases, *, hold_s=0.0, trail_xy=(), active_milestone=""):
    """4-panel 1920x1080 RGB composite: native 720p overview + 3x 480x270 FPVs + live L1-4 HUD."""
    canvas = np.full((1080, 1920, 3), [18, 22, 28], np.uint8)
    font = cv2.FONT_HERSHEY_SIMPLEX
    _, seg_label, traj_ms = trajectory_state_at(elapsed, task)
    banner_ms = active_milestone or traj_ms
    ms_labels = {
        "initial_formation": "1. INITIAL FORMATION",
        "approach_pier": "2. APPROACH PIER CORRIDOR",
        "pass_pier_left": "3. PASS PIER ON LEFT SIDE",
        "clear_pier_corridor": "4. CLEAR PIER CORRIDOR",
        "cross_finish_line_hold": "5. CROSS POST-PIER FINISH LINE",
    }
    seg_label = ms_labels.get(banner_ms, seg_label)
    hold_target = task["criteria"]["joint_hold_s"]
    all_done = len(reached_phases) == len(PHASE_ORDER)
    status_text = (
        f"FINISH LINE HOLD  {hold_s:04.2f}s / {hold_target:.1f}s"
        if (all_done and hold_s > 0.0) else seg_label
    )
    status_color = (52, 211, 153) if (all_done and hold_s > 0.0) else (255, 209, 102)

    # Top header bar (0..44)
    cv2.rectangle(canvas, (0, 0), (1920, 44), (26, 32, 42), -1)
    cv2.putText(canvas, "SWARM-FLOW  |  COFLY-S L1-4 BRIDGE PIER LEFT BYPASS",
                (20, 30), font, 0.68, (242, 245, 248), 2, cv2.LINE_AA)
    cv2.putText(canvas, status_text, (1120, 30), font, 0.62, status_color, 2, cv2.LINE_AA)
    cv2.putText(canvas, f"t = {elapsed:05.2f} s", (1745, 30), font, 0.68, (226, 232, 240), 2, cv2.LINE_AA)

    # Left main panel: native 1280x720 overview (x=0..1280, y=44..764)
    overview_img = images["overview"]
    if overview_img.shape[:2] != (720, 1280):
        overview_img = cv2.resize(overview_img, (1280, 720), interpolation=cv2.INTER_AREA)
    canvas[44:764, 0:1280] = overview_img
    cv2.rectangle(canvas, (14, 56), (520, 88), (18, 22, 28), -1)
    cv2.putText(canvas, "OVERVIEW  /  CITY BRIDGE PIER LEFT BYPASS", (24, 79), font, 0.50,
                (235, 240, 245), 1, cv2.LINE_AA)

    # Right column shows a synchronized camera and telemetry for each drone.
    cv2.line(canvas, (1280, 44), (1280, 1080), (48, 58, 72), 2)
    geom = frame_geometry(task, agents)
    colors = ((87, 222, 255), (52, 211, 153), (255, 209, 102))
    for index, name in enumerate(NAMES):
        role = task["agents"][name]["role"].upper()
        accent = colors[index]
        row_height = 888 // len(NAMES)
        y0 = 44 + index * row_height
        cv2.rectangle(canvas, (1280, y0), (1920, y0 + 26), (26, 32, 42), -1)
        cv2.rectangle(canvas, (1280, y0), (1286, y0 + 26), accent, -1)
        cv2.putText(canvas, f"{name}  /  {role} (FPV {task['camera_mount']['pitch_deg']:.0f}d)", (1296, y0 + 19), font, 0.50, accent, 1, cv2.LINE_AA)
        fpv_height = row_height - 84
        fpv_width = round(fpv_height * 16 / 9)
        left = 1280 + (640 - fpv_width) // 2
        fpv = cv2.resize(images[name], (fpv_width, fpv_height), interpolation=cv2.INTER_AREA)
        canvas[y0 + 26:y0 + 26 + fpv_height, left:left + fpv_width] = fpv

        cv2.rectangle(canvas, (1280, y0 + row_height - 58), (1920, y0 + row_height), (22, 27, 35), -1)
        pos = agents[name]["position_world_ned_m"]
        clr = geom["pier_clearances_m"][name]
        agl = geom["agls_m"][name]
        serr = geom["slot_errors_m"][name]
        spd = geom["speeds_mps"][name]
        fin = geom["past_finish"][name]
        col_flag = agents[name]["collision"]
        strip = [
            (f"X:{pos[0]:6.2f}m", (226, 232, 240)),
            (f"Y:{pos[1]:+5.2f}m", (226, 232, 240)),
            (f"ClrL:{clr:4.2f}m", (52, 211, 153) if clr >= task["criteria"]["min_pier_lateral_clearance_m"] else (248, 113, 113)),
            (f"AGL:{agl:5.2f}m", accent),
            (f"Spd:{spd:4.2f}m/s", (203, 213, 225)),
            (f"Slot:{serr:4.2f}m", (52, 211, 153) if serr <= task["criteria"]["max_slot_error_m"] else (255, 209, 102)),
            (f"Fin:{'CROSSED' if fin else 'RUN'}", (52, 211, 153) if fin else (255, 209, 102)),
            (f"Col:{'YES' if col_flag else '0'}", (248, 113, 113) if col_flag else (52, 211, 153)),
        ]
        for idx, (txt, col) in enumerate(strip):
            cv2.putText(canvas, txt, (1288 + idx % 4 * 158, y0 + row_height - 38 + idx // 4 * 25), font, 0.43, col, 1, cv2.LINE_AA)

    # Bottom-left panel (x=0..1280, y=764..1080): 5-milestone pills + XY mini-map + telemetry card
    cv2.line(canvas, (0, 764), (1280, 764), (48, 58, 72), 2)
    pill_specs = (
        ("initial_formation", "1. INITIAL"),
        ("approach_pier", "2. APPROACH"),
        ("pass_pier_left", "3. LEFT PASS"),
        ("clear_pier_corridor", "4. CLEAR PIER"),
        ("cross_finish_line_hold", "5. FINISH+HOLD"),
    )
    pill_w = 240
    for idx, (key, title) in enumerate(pill_specs):
        px = 18 + idx * (pill_w + 11)
        py = 778
        done = key in reached_phases
        active = (not done) and (banner_ms == key)
        bg = (24, 62, 50) if done else ((58, 48, 24) if active else (26, 32, 42))
        border = (52, 211, 153) if done else ((255, 209, 102) if active else (56, 66, 82))
        cv2.rectangle(canvas, (px, py), (px + pill_w, py + 48), bg, -1)
        cv2.rectangle(canvas, (px, py), (px + pill_w, py + 48), border, 2)
        tag = f"OK {reached_phases[key]['t_s']:.1f}s" if done else ("ACTIVE" if active else "WAIT")
        cv2.putText(canvas, title, (px + 10, py + 21), font, 0.46, (240, 244, 248), 1, cv2.LINE_AA)
        cv2.putText(canvas, tag, (px + 10, py + 40), font, 0.41, border, 1, cv2.LINE_AA)

    draw_pier_route(canvas, task, agents, trail_xy, 18, 838, 460, 226)

    # Telemetry card (x=494..1264, y=838..1064)
    cv2.rectangle(canvas, (494, 838), (1264, 1064), (26, 32, 42), -1)
    cv2.rectangle(canvas, (494, 838), (1264, 842), (87, 222, 255), -1)
    any_col = any(agents[n]["collision"] for n in NAMES)
    side_ok = geom["all_on_left_side"] and geom["min_pier_clearance_m"] >= task["criteria"]["min_pier_lateral_clearance_m"]
    side_status = "LEFT OK" if side_ok else "VIOLATION" if geom["any_in_pier_zone"] else "OUTSIDE PIER ZONE"
    info_lines = [
        ("PIER BYPASS & FORMATION TELEMETRY", (87, 222, 255), 0.56, 2),
        (f"Roadside bridge pier   |   Side Check: {side_status}",
         (248, 113, 113) if side_status == "VIOLATION" else (52, 211, 153), 0.46, 1),
        (f"Min Pier Clr: {geom['min_pier_clearance_m']:4.2f} m (min 2.00 m)   |   AGL: {geom['centroid_agl_m']:4.2f} m   |   X-Track: {geom['centroid_cross_track_m']:4.2f} m",
         (226, 232, 240), 0.45, 1),
        (f"Max Rigid Slot Err: {geom['max_slot_error_m']:4.2f} m (lim 0.85 m)   |   Max Yaw Err: {geom['max_heading_error_deg']:4.1f} deg",
         (226, 232, 240), 0.45, 1),
        (f"Finish Line: {geom['finish_crossed_count']}/{len(NAMES)} Crossed   |   Min Sep: {geom['min_pair_m']:.2f} m   |   Col: {'YES' if any_col else '0'}",
         (52, 211, 153) if (geom["min_pair_m"] >= task["criteria"]["min_separation_m"] and not any_col)
         else (248, 113, 113), 0.46, 1),
    ]
    for idx, (text, col, scale, thick) in enumerate(info_lines):
        cv2.putText(canvas, text, (510, 874 + idx * 41), font, scale, col, thick, cv2.LINE_AA)

    # Bottom-right summary card (x=1280..1920, y=932..1080)
    cv2.line(canvas, (1280, 932), (1920, 932), (48, 58, 72), 2)
    cv2.rectangle(canvas, (1296, 944), (1904, 1066), (26, 32, 42), -1)
    cv2.rectangle(canvas, (1296, 944), (1904, 948), (52, 211, 153), -1)
    summary = [
        (f"TASK: {task['id']} ({task['level']})  |  {len(reached_phases)}/{len(PHASE_ORDER)} MILESTONES PASSED",
         (52, 211, 153), 0.52, 2),
        (f"Heading: {task['site']['heading_deg']:.0f} deg  |  Triangle ({task['criteria']['min_separation_m']:.1f} m min sep)",
         (203, 213, 225), 0.43, 1),
        (f"Finish Hold: {hold_s:.2f}s / {hold_target:.1f}s   |   Bypass Side: {BYPASS_SIDE.upper()}   |   UE 5.8.3",
         status_color, 0.45, 1),
    ]
    for idx, (text, col, scale, thick) in enumerate(summary):
        cv2.putText(canvas, text, (1310, 976 + idx * 36), font, scale, col, thick, cv2.LINE_AA)
    return canvas


def _warmup_to_start(client, task, spawn_origins, sensor):
    """Stabilize the V formation before the first synchronized sample."""
    yaw = float(task["site"]["heading_deg"])
    start_targets = {
        n: np.array(task["milestones"]["initial_formation"][n]["world_ned_m"], dtype=float)
        for n in NAMES
    }
    zeros = {n: np.zeros(3, dtype=float) for n in NAMES}

    for step in range(180):
        stamp, agents = observations(client, spawn_origins)
        _drive_to_targets(client, agents, start_targets, zeros, yaw)
        if step % 20 == 0:
            read_images(sensor, spawn_origins, agents, stamp)
        geom = frame_geometry(task, agents)
        c = task["criteria"]
        start_agl_err = max(abs(a - task["parameters"]["nominal_agl_m"]) for a in geom["agls_m"].values())
        ready = (
            step >= 40
            and geom["max_slot_error_m"] <= 0.22
            and start_agl_err <= 0.25
            and geom["max_speed_mps"] <= 0.12
            and geom["max_heading_error_deg"] <= 5.0
        )
        if ready:
            print(f"Warmup settled at step {step}: slot_err={geom['max_slot_error_m']:.3f}m, spd={geom['max_speed_mps']:.3f}m/s", flush=True)
            return
        client.simContinueForTime(STEP)

    raise RuntimeError(f"Warmup failed to stabilize at initial_formation: {geom}")


def capture(client, task, work, spawn_origins):
    episode = work / "episode"
    episode.mkdir()
    write_json(episode / "task.json", task)
    client.simPause(True)
    client.reset()
    client.simPause(True)
    client.simSetTimeOfDay(False, "", False, 0.0, 0.1, False)
    for setting in ("r.MotionBlurQuality 0", "r.DepthOfFieldQuality 0", "r.LensFlareQuality 0"):
        client.simRunConsoleCommand(setting)

    for name in NAMES:
        client.enableApiControl(True, vehicle_name=name)
        if not client.armDisarm(True, vehicle_name=name):
            raise RuntimeError(f"Failed to arm {name}")

    sensor, overview = cameras(client, task, spawn_origins)
    write_json(episode / "overview-camera.json", overview)
    _warmup_to_start(client, task, spawn_origins, sensor)

    frames = []
    reached_phases = {}
    phase_idx = 0
    hold_since = None
    trail_xy = []
    c = task["criteria"]
    site = task["site"]
    radius = site["pier"]["radius_m"]
    nominal_agl = task["parameters"]["nominal_agl_m"]
    max_frames = int((TOTAL_MOTION_S + 2.5) * HZ)

    with ExitStack() as stack:
        trajectory = stack.enter_context((episode / "trajectory.jsonl").open("w", buffering=1, encoding="utf-8"))
        sinks = {}
        for name, size in STREAM_SIZES.items():
            sinks[name] = VideoSink(episode / "video" / name, *size, nominal_hz=HZ)
            stack.callback(sinks[name].close)

        for index in range(max_frames):
            stamp, agents = observations(client, spawn_origins)
            if not frames:
                zero = stamp
            t = (stamp - zero) / 1e9
            images = read_images(sensor, spawn_origins, agents, stamp)

            geom = frame_geometry(task, agents)
            trail_xy.append(geom["centroid_ned_m"][:2])
            for n in NAMES:
                if agents[n]["collision"]:
                    raise RuntimeError(f"Collision for {n} at t={t:.2f}s: {agents[n]}")

            agl_ok = (c["min_agl_m"] <= geom["min_agl_m"] and geom["max_agl_m"] <= c["max_agl_m"])
            slot_ok = geom["max_slot_error_m"] <= c["max_slot_error_m"]
            spacing_ok = geom["max_spacing_error_m"] <= c["neighbor_spacing_error_m"]
            heading_ok = geom["max_heading_error_deg"] <= c["heading_error_deg"]
            corridor_ok = agl_ok
            pier_left_ok = geom["all_on_left_side"] and geom["min_pier_clearance_m"] >= c["min_pier_lateral_clearance_m"]

            if index == 0:
                check_initial_pier_view(task, agents, images, episode)
                start_agl_err = max(abs(a - nominal_agl) for a in geom["agls_m"].values())
                if not (
                    geom["max_slot_error_m"] <= c["start_slot_error_m"]
                    and start_agl_err <= c["start_agl_error_m"]
                    and geom["max_speed_mps"] <= c["start_speed_mps"]
                    and geom["max_heading_error_deg"] <= c["start_heading_error_deg"]
                ):
                    raise RuntimeError(f"Initial airborne formation rejected: {geom}")
                reached_phases["initial_formation"] = {"frame": index, "t_s": t}
                phase_idx = 1
                print(f"Reached initial_formation at frame {index} (t={t:.2f}s)", flush=True)

            along = geom["centroid_along_m"]
            if phase_idx == 1 and along >= -radius - 2.0 and slot_ok and spacing_ok and heading_ok and corridor_ok and pier_left_ok:
                reached_phases["approach_pier"] = {"frame": index, "t_s": t}
                phase_idx = 2
                print(f"Reached approach_pier at frame {index} (t={t:.2f}s, along={along:.2f}m)", flush=True)

            if phase_idx == 2 and along >= 0.0 and slot_ok and spacing_ok and heading_ok and corridor_ok and pier_left_ok:
                reached_phases["pass_pier_left"] = {"frame": index, "t_s": t}
                phase_idx = 3
                print(f"Reached pass_pier_left at frame {index} (t={t:.2f}s, clr={geom['min_pier_clearance_m']:.2f}m)", flush=True)

            if phase_idx == 3 and geom["all_past_pier"] and slot_ok and spacing_ok and heading_ok and corridor_ok and pier_left_ok:
                reached_phases["clear_pier_corridor"] = {"frame": index, "t_s": t}
                phase_idx = 4
                print(f"Reached clear_pier_corridor at frame {index} (t={t:.2f}s)", flush=True)

            terminal_ok = (
                geom["all_past_finish"]
                and geom["max_slot_error_m"] <= c["hold_slot_error_m"]
                and spacing_ok
                and heading_ok
                and corridor_ok
                and geom["max_speed_mps"] <= c["max_hold_speed_mps"]
            )
            if phase_idx == 4 and terminal_ok:
                reached_phases["cross_finish_line_hold"] = {"frame": index, "t_s": t}
                phase_idx = 5
                print(f"Reached cross_finish_line_hold at frame {index} (t={t:.2f}s)", flush=True)

            hold_since = (hold_since if hold_since is not None else t) if (phase_idx == 5 and terminal_ok) else None
            hold_s = (t - hold_since) if hold_since is not None else 0.0

            active_ms = PHASE_ORDER[phase_idx] if phase_idx < len(PHASE_ORDER) else "cross_finish_line_hold"
            images["demo"] = demo_view(
                images, task, agents, t, reached_phases,
                hold_s=hold_s, trail_xy=trail_xy, active_milestone=active_ms,
            )
            for name, image in images.items():
                sinks[name].add(image.tobytes(), stamp, zero, raw_rgb=True)

            command(client, task, agents, t)
            frame = {"frame": index, "simulation_timestamp_ns": stamp, "t_s": t, "agents": agents}
            trajectory.write(json.dumps(frame, allow_nan=False, separators=(",", ":")) + "\n")
            frames.append(frame)

            if index % 40 == 0:
                print(
                    f"Frame {index:3}  sim {t:5.2f} s  along {along:6.2f} m  "
                    f"clrL {geom['min_pier_clearance_m']:4.2f} m  slot_err {geom['max_slot_error_m']:4.2f} m  "
                    f"fin {geom['finish_crossed_count']}/{len(NAMES)}  hold {hold_s:4.2f} s",
                    flush=True,
                )
            if phase_idx == len(PHASE_ORDER) and hold_since is not None and hold_s >= c["joint_hold_s"] + 0.25:
                break
            client.simContinueForTime(STEP)

    result = evaluate(task, frames)
    write_json(episode / "success.json", result)
    if not result["success"]:
        raise RuntimeError(f"Episode failed. See {episode / 'success.json'}")
    shutil.copy(work / "airsim-settings.json", episode)
    print(
        f"L1-4 PASS: {len(frames)} frames, duration {result['duration_s']:.2f} s, "
        f"min pier clr {result['min_pier_lateral_clearance_m']:.2f} m, "
        f"max slot err {result['max_slot_error_m']:.3f} m, min sep {result['min_separation_m']:.2f} m",
        flush=True,
    )
