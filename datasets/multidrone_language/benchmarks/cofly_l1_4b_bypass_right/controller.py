"""SimpleFlight formation controller and synchronized capture for CoFly-S L1-4b."""
from contextlib import ExitStack
import json
import math

import av
import cosysairsim as air
import cv2
import numpy as np

from evaluator import (
    PHASE_ORDER,
    body_slot_to_ned,
    evaluate,
    frame_geometry,
    load_task_spec,
    write_json,
)
from city_pier import bypass_center, check_initial_pier_view, draw_pier_route, minimum_jerk, pier_coordinates
from image_capture import ImageCapture
from landmark_framing import quaternion, xyz
from runtime import CameraRig, VideoSink

HZ = 20
STEP = 1.0 / HZ
MAX_SPEED_MPS = 7.5

T_INIT_HOLD = 0.50
T_PATROL = 40.0
T_FINAL_HOLD = 2.40
TOTAL_MOTION_S = T_INIT_HOLD + T_PATROL + T_FINAL_HOLD

ACCENTS = ((87, 222, 255), (52, 211, 153), (255, 209, 102), (223, 154, 246))


def trajectory_state_at(t, task):
    site = task["site"]
    if t <= T_INIT_HOLD:
        return site["start_center_ned_m"], "1. INITIAL FORMATION", "initial_formation"
    if t <= T_INIT_HOLD + T_PATROL:
        center = bypass_center(site, minimum_jerk((t - T_INIT_HOLD) / T_PATROL))
        along, _ = pier_coordinates(site, center)
        radius = site["pier"]["radius_m"]
        if along < -radius - 1.0:
            return center, "2. APPROACH THE TREE", "approach_pier"
        if along < radius:
            return center, "3. PASS THE TREE ON THE RIGHT", "pass_pier_right"
        if along < site["finish_along_m"]:
            return center, "4. CLEAR THE TREE", "clear_pier_corridor"
        return center, "5. ENTER HOVER AREA", "cross_finish_line_hold"
    return site["goal_center_ned_m"], "5. TERMINAL HOLD PAST FINISH", "cross_finish_line_hold"


def reference_pose(task, name, t):
    """Smooth 3D NED reference position and fixed departure yaw (deg) for drone `name` at time `t`."""
    center, _, _ = trajectory_state_at(t, task)
    yaw_deg = float(task["site"]["heading_deg"])
    pos = body_slot_to_ned(center, yaw_deg, task["formation"]["slots_body_m"][name])
    return np.array(pos, dtype=float), yaw_deg


def overview_camera_spec(task=None):
    spec = load_task_spec() if task is None else task
    cam = spec["overview_camera"]
    eye = list(cam["eye_ned_m"])
    look = list(cam["look_ned_m"])
    dx, dy, dz = (v - p for p, v in zip(eye, look))
    pitch = -math.atan2(dz, math.hypot(dx, dy))
    yaw = math.atan2(dy, dx)
    cy, sy = math.cos(yaw / 2.0), math.sin(yaw / 2.0)
    cp, sp = math.cos(pitch / 2.0), math.sin(pitch / 2.0)
    return {
        "position_world_ned_m": eye,
        "quaternion_xyzw": [-sy * sp, cy * sp, sy * cp, cy * cp],
        "hfov_deg": float(cam["hfov_deg"]),
        "size_px": list(cam["size_px"]),
    }


def observations(client, spawn_origins):
    agents = {}
    stamps = []
    for name in spawn_origins:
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
        raise RuntimeError(f"Unsynchronized formation state: {stamps}")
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
    targets, feedforwards = {}, {}
    yaw = float(task["site"]["heading_deg"])
    for name in task["formation"]["slots_body_m"]:
        target, yaw = reference_pose(task, name, t)
        nxt, _ = reference_pose(task, name, t + eps)
        prv, _ = reference_pose(task, name, max(0.0, t - eps))
        targets[name] = target
        feedforwards[name] = (nxt - prv) / ((t + eps) - max(0.0, t - eps))
    _drive_to_targets(client, agents, targets, feedforwards, yaw)


def cameras(client, task, spawn_origins):
    pitch_deg = float(task["camera_mount"]["pitch_deg"])
    hfov_deg = float(task["camera_mount"]["hfov_deg"])
    pitch = math.radians(pitch_deg)
    for n in spawn_origins:
        client.simSetCameraPose(
            "0",
            air.Pose(air.Vector3r(), air.Quaternionr(0.0, math.sin(pitch / 2.0), 0.0, math.cos(pitch / 2.0))),
            vehicle_name=n,
        )
        client.simSetCameraFov("0", hfov_deg, vehicle_name=n)
    rig = CameraRig(client, spawn_origins)
    cam = task["overview_camera"]
    eye, look = list(cam["eye_ned_m"]), list(cam["look_ned_m"])
    dx, dy, dz = (v - p for p, v in zip(eye, look))
    rot = air.euler_to_quaternion(0.0, -math.atan2(dz, math.hypot(dx, dy)), math.atan2(dy, dx))
    client.simSetCameraPose(
        "overview",
        air.Pose(air.Vector3r(*(np.array(eye) - np.array(rig.offset))), rot),
        vehicle_name="Drone1",
    )
    client.simSetCameraFov("overview", float(cam["hfov_deg"]), vehicle_name="Drone1")
    readback = client.simGetCameraInfo("overview", vehicle_name="Drone1")
    overview = {
        "position_world_ned_m": [h + p for h, p in zip(spawn_origins["Drone1"], xyz(readback.pose.position))],
        "quaternion_xyzw": quaternion(readback.pose.orientation),
        "hfov_deg": float(readback.fov),
        "size_px": list(cam["size_px"]),
    }
    for n in spawn_origins:
        if abs(client.simGetCameraInfo("0", vehicle_name=n).fov - hfov_deg) > 0.05:
            raise RuntimeError(f"{n} forward camera FOV mismatch")
    return ImageCapture(client, tuple(spawn_origins), mode="batch"), overview


def read_images(capture, task, spawn_origins, agents, stamp):
    hfov_deg = float(task["camera_mount"]["hfov_deg"])
    _, channels, responses, _, _ = next(capture.groups())
    images = {}
    for (name, _), response in zip(channels, responses):
        if response.time_stamp != stamp:
            raise RuntimeError(f"{name} state/image stamp mismatch: {stamp} vs {response.time_stamp}")
        images[name] = np.frombuffer(response.image_data_uint8, np.uint8).reshape((response.height, response.width, 3))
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


def demo_view(images, task, agents, elapsed, reached_phases, *, hold_s=0.0, trail_xy=(), active_milestone=""):
    """Composite the overview and every available FPV stream."""
    canvas = np.full((1080, 1920, 3), [18, 22, 28], np.uint8)
    font = cv2.FONT_HERSHEY_SIMPLEX
    _, seg_label, traj_ms = trajectory_state_at(elapsed, task)
    banner_ms = active_milestone or traj_ms
    ms_labels = {
        "initial_formation": "1. INITIAL FORMATION",
        "approach_pier": "2. APPROACH THE TREE",
        "pass_pier_right": "3. PASS THE TREE ON THE RIGHT",
        "clear_pier_corridor": "4. CLEAR THE TREE",
        "cross_finish_line_hold": "5. CROSS INTO THE OPEN AREA",
    }
    seg_label = ms_labels.get(banner_ms, seg_label)
    hold_target = task["criteria"]["joint_hold_s"]
    all_done = len(reached_phases) == len(PHASE_ORDER)
    status_text = (
        f"FINISH LINE HOLD  {hold_s:04.2f}s / {hold_target:.1f}s"
        if (all_done and hold_s > 0.0) else seg_label
    )
    status_color = (52, 211, 153) if (all_done and hold_s > 0.0) else (255, 209, 102)

    cv2.rectangle(canvas, (0, 0), (1920, 44), (26, 32, 42), -1)
    cv2.putText(canvas, "SWARM-FLOW  |  COFLY-S L1-4b PLAZA TREE RIGHT BYPASS",
                (20, 30), font, 0.68, (242, 245, 248), 2, cv2.LINE_AA)
    cv2.putText(canvas, status_text, (1120, 30), font, 0.62, status_color, 2, cv2.LINE_AA)
    cv2.putText(canvas, f"t = {elapsed:05.2f} s", (1745, 30), font, 0.68, (226, 232, 240), 2, cv2.LINE_AA)

    overview_img = images["overview"]
    if overview_img.shape[:2] != (720, 1280):
        overview_img = cv2.resize(overview_img, (1280, 720), interpolation=cv2.INTER_AREA)
    canvas[44:764, 0:1280] = overview_img
    cv2.rectangle(canvas, (14, 56), (535, 88), (18, 22, 28), -1)
    cv2.putText(canvas, "OVERVIEW  /  PLAZA TREE RIGHT BYPASS", (24, 79), font, 0.50,
                (235, 240, 245), 1, cv2.LINE_AA)

    cv2.line(canvas, (1280, 44), (1280, 1080), (48, 58, 72), 2)
    geom = frame_geometry(task, agents)
    names = tuple(task["formation"]["slots_body_m"])
    row_height = min(340, 888 // len(names))
    first_y = 44 + (888 - row_height * len(names)) // 2
    for index, name in enumerate(names):
        y0 = first_y + index * row_height
        accent = ACCENTS[index % len(ACCENTS)]
        cv2.rectangle(canvas, (1280, y0), (1920, y0 + 26), (26, 32, 42), -1)
        cv2.rectangle(canvas, (1280, y0), (1286, y0 + 26), accent, -1)
        cv2.putText(canvas, f"{name}  FPV", (1296, y0 + 19), font, 0.50, accent, 1, cv2.LINE_AA)
        fpv_height = min(270, row_height - 26)
        fpv_width = round(fpv_height * 16 / 9)
        fpv = cv2.resize(images[name], (fpv_width, fpv_height), interpolation=cv2.INTER_AREA)
        left = 1280 + (480 - fpv_width) // 2
        canvas[y0 + 26:y0 + 26 + fpv_height, left:left + fpv_width] = fpv

        cv2.rectangle(canvas, (1760, y0 + 26), (1920, y0 + row_height), (22, 27, 35), -1)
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
            (f"ClrR:{clr:4.2f}m", (52, 211, 153) if clr >= task["criteria"]["min_pier_lateral_clearance_m"] else (255, 209, 102)),
            (f"AGL:{agl:5.2f}m", accent),
            (f"Spd:{spd:4.2f}m/s", (203, 213, 225)),
            (f"Slot:{serr:4.2f}m", (52, 211, 153) if serr <= 0.55 else (255, 209, 102)),
            (f"Fin:{'CROSSED' if fin else 'RUN'}", (52, 211, 153) if fin else (255, 209, 102)),
            (f"Col:{'YES' if col_flag else '0'}", (248, 113, 113) if col_flag else (52, 211, 153)),
        ]
        for idx, (txt, col) in enumerate(strip):
            cv2.putText(canvas, txt, (1768, y0 + 48 + idx * min(31, (row_height - 52) // len(strip))),
                        font, 0.43, col, 1, cv2.LINE_AA)

    cv2.line(canvas, (0, 764), (1280, 764), (48, 58, 72), 2)
    pill_specs = (
        ("initial_formation", "1. INITIAL"),
        ("approach_pier", "2. APPROACH"),
        ("pass_pier_right", "3. RIGHT PASS"),
        ("clear_pier_corridor", "4. CLEAR TREE"),
        ("cross_finish_line_hold", "5. FINISH+HOLD"),
    )
    pill_w = 240
    for idx, (key, title) in enumerate(pill_specs):
        px, py = 18 + idx * (pill_w + 11), 778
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

    cv2.rectangle(canvas, (494, 838), (1264, 1064), (26, 32, 42), -1)
    cv2.rectangle(canvas, (494, 838), (1264, 842), (87, 222, 255), -1)
    any_col = any(agents[n]["collision"] for n in names)
    in_span = any(geom["in_pier_zone"].values())
    if geom["all_past_pier"]:
        side_label, side_color = "CLEARED RIGHT", (52, 211, 153)
    elif not in_span:
        side_label, side_color = "OUTSIDE TREE ZONE", (226, 232, 240)
    elif geom["all_on_right_side"] and geom["min_pier_clearance_m"] >= task["criteria"]["min_pier_lateral_clearance_m"]:
        side_label, side_color = "RIGHT OK", (52, 211, 153)
    else:
        side_label, side_color = "VIOLATION", (248, 113, 113)
    info_lines = [
        ("TREE RIGHT BYPASS & FORMATION TELEMETRY", (87, 222, 255), 0.56, 2),
        (f"Designated Side: RIGHT OF TREE  |  Side Check: {side_label}",
         side_color, 0.45, 1),
        (f"Min Tree Clr: {geom['min_pier_clearance_m']:4.2f} m (min {task['criteria']['min_pier_lateral_clearance_m']:.2f} m)  |  AGL: {geom['centroid_agl_m']:4.2f} m",
         (226, 232, 240), 0.44, 1),
        (f"Max Rigid Slot Err: {geom['max_slot_error_m']:4.2f} m (lim 0.55 m)  |  Max Yaw Err: {geom['max_heading_error_deg']:4.1f} deg",
         (226, 232, 240), 0.44, 1),
        (f"Finish Line: {geom['finish_crossed_count']}/{len(names)} Crossed  |  Min Sep: {geom['min_pair_m']:.2f} m  |  Col: {'YES' if any_col else '0'}",
         (52, 211, 153) if (geom["min_pair_m"] >= task["criteria"]["min_separation_m"] and not any_col) else (248, 113, 113), 0.45, 1),
    ]
    for idx, (text, col, scale, thick) in enumerate(info_lines):
        cv2.putText(canvas, text, (510, 874 + idx * 41), font, scale, col, thick, cv2.LINE_AA)

    cv2.line(canvas, (1280, 932), (1920, 932), (48, 58, 72), 2)
    cv2.rectangle(canvas, (1296, 944), (1904, 1066), (26, 32, 42), -1)
    cv2.rectangle(canvas, (1296, 944), (1904, 948), (52, 211, 153), -1)
    summary = [
        (f"TASK: {task['id']} ({task['level']})  |  {len(reached_phases)}/{len(PHASE_ORDER)} MILESTONES PASSED",
         (52, 211, 153), 0.52, 2),
        (f"Heading: {task['site']['heading_deg']:.0f} deg ",
         (203, 213, 225), 0.43, 1),
        (f"Finish Hold: {hold_s:.2f}s / {hold_target:.1f}s   |   Bypass Side: RIGHT (-Y)   |   UE 5.8.3",
         status_color, 0.45, 1),
    ]
    for idx, (text, col, scale, thick) in enumerate(summary):
        cv2.putText(canvas, text, (1310, 976 + idx * 36), font, scale, col, thick, cv2.LINE_AA)
    return canvas


def _warmup_to_start(client, task, spawn_origins, sensor):
    yaw = float(task["site"]["heading_deg"])
    start_targets = {n: np.array(task["milestones"]["initial_formation"][n]["world_ned_m"], dtype=float) for n in spawn_origins}
    zeros = {n: np.zeros(3, dtype=float) for n in spawn_origins}

    for step in range(180):
        stamp, agents = observations(client, spawn_origins)
        _drive_to_targets(client, agents, start_targets, zeros, yaw)
        if step % 20 == 0:
            read_images(sensor, task, spawn_origins, agents, stamp)
        geom = frame_geometry(task, agents)
        start_agl_err = max(abs(a - task["parameters"]["nominal_agl_m"]) for a in geom["agls_m"].values())
        if (step >= 40 and geom["max_slot_error_m"] <= 0.22 and start_agl_err <= 0.35
                and geom["max_speed_mps"] <= 0.12 and geom["max_heading_error_deg"] <= 5.0):
            print(f"Warmup settled at step {step}: slot_err={geom['max_slot_error_m']:.3f}m, spd={geom['max_speed_mps']:.3f}m/s", flush=True)
            return
        client.simContinueForTime(STEP)
    raise RuntimeError(f"Warmup failed to stabilize: {geom}")


def _remux_faststart(src_mp4, dst_mp4):
    """Copy the recorded demo stream without depending on a shell executable."""
    with av.open(str(src_mp4)) as source, av.open(str(dst_mp4), "w", options={"movflags": "+faststart"}) as dest:
        video = source.streams.video[0]
        output = dest.add_stream_from_template(video)
        output.time_base = video.time_base
        for packet in source.demux(video):
            if packet.dts is not None:
                packet.stream = output
                dest.mux(packet)


def capture(client, task, work, spawn_origins, out_dir):
    episode = work / "episode"
    episode.mkdir(parents=True, exist_ok=True)
    client.simPause(True)
    client.reset()
    client.simPause(True)
    client.simSetTimeOfDay(False, "", False, 0.0, 0.1, False)
    for cmd in ("r.MotionBlurQuality 0", "r.DepthOfFieldQuality 0", "r.LensFlareQuality 0"):
        client.simRunConsoleCommand(cmd)

    for name in spawn_origins:
        client.enableApiControl(True, vehicle_name=name)
        if not client.armDisarm(True, vehicle_name=name):
            raise RuntimeError(f"Failed to arm {name}")

    sensor, overview = cameras(client, task, spawn_origins)
    write_json(episode / "overview-camera.json", overview)
    _warmup_to_start(client, task, spawn_origins, sensor)

    frames, reached_phases, trail_xy = [], {}, []
    phase_idx, hold_since = 0, None
    c, site = task["criteria"], task["site"]
    radius = site["pier"]["radius_m"]
    nominal_agl = task["parameters"]["nominal_agl_m"]
    max_frames = int((TOTAL_MOTION_S + 2.5) * HZ)

    with ExitStack() as stack:
        sinks = {}
        sizes = dict.fromkeys((*spawn_origins, "overview"), (1280, 720))
        sizes["demo"] = (1920, 1080)
        for name, size in sizes.items():
            sinks[name] = VideoSink(episode / "video" / name, *size, nominal_hz=HZ)
            stack.callback(sinks[name].close)

        for index in range(max_frames):
            stamp, agents = observations(client, spawn_origins)
            if not frames:
                zero = stamp
            t = (stamp - zero) / 1e9
            images = read_images(sensor, task, spawn_origins, agents, stamp)
            geom = frame_geometry(task, agents)
            trail_xy.append(geom["centroid_ned_m"][:2])
            for n in spawn_origins:
                if agents[n]["collision"]:
                    raise RuntimeError(f"Collision for {n} at t={t:.2f}s: {agents[n]}")

            agl_ok = c["min_agl_m"] <= geom["min_agl_m"] and geom["max_agl_m"] <= c["max_agl_m"]
            slot_ok = geom["max_slot_error_m"] <= c["max_slot_error_m"]
            spacing_ok = geom["max_spacing_error_m"] <= c["neighbor_spacing_error_m"]
            heading_ok = geom["max_heading_error_deg"] <= c["heading_error_deg"]
            corridor_ok = agl_ok
            pier_right_clr_ok = geom["all_on_right_side"] and geom["min_pier_clearance_m"] >= c["min_pier_lateral_clearance_m"]

            if index == 0:
                check_initial_pier_view(task, agents, images, episode)
                start_agl_err = max(abs(a - nominal_agl) for a in geom["agls_m"].values())
                if not (geom["max_slot_error_m"] <= c["start_slot_error_m"] and start_agl_err <= c["start_agl_error_m"]
                        and geom["max_speed_mps"] <= c["start_speed_mps"] and geom["max_heading_error_deg"] <= c["start_heading_error_deg"]):
                    raise RuntimeError(f"Initial airborne formation rejected: {geom}")
                reached_phases["initial_formation"] = {"frame": index, "t_s": t}
                phase_idx = 1

            along = geom["centroid_along_m"]
            if phase_idx == 1 and along >= -radius - 2.0 and slot_ok and spacing_ok and heading_ok and corridor_ok and pier_right_clr_ok:
                reached_phases["approach_pier"] = {"frame": index, "t_s": t}
                phase_idx = 2
            if phase_idx == 2 and along >= 0.0 and slot_ok and spacing_ok and heading_ok and corridor_ok and pier_right_clr_ok:
                reached_phases["pass_pier_right"] = {"frame": index, "t_s": t}
                phase_idx = 3
            if phase_idx == 3 and geom["all_past_pier"] and slot_ok and spacing_ok and heading_ok and corridor_ok and geom["all_outside_pier_aabb_right"]:
                reached_phases["clear_pier_corridor"] = {"frame": index, "t_s": t}
                phase_idx = 4

            terminal_ok = (geom["all_past_finish"] and geom["max_slot_error_m"] <= c["hold_slot_error_m"]
                           and spacing_ok and heading_ok and corridor_ok and geom["max_speed_mps"] <= c["max_hold_speed_mps"])
            if phase_idx == 4 and terminal_ok:
                reached_phases["cross_finish_line_hold"] = {"frame": index, "t_s": t}
                phase_idx = 5

            hold_since = (hold_since if hold_since is not None else t) if (phase_idx == 5 and terminal_ok) else None
            hold_s = (t - hold_since) if hold_since is not None else 0.0
            active_ms = PHASE_ORDER[phase_idx] if phase_idx < len(PHASE_ORDER) else "cross_finish_line_hold"
            images["demo"] = demo_view(images, task, agents, t, reached_phases, hold_s=hold_s, trail_xy=trail_xy, active_milestone=active_ms)
            for name, image in images.items():
                sinks[name].add(image.tobytes(), stamp, zero, raw_rgb=True)

            command(client, task, agents, t)
            frames.append({"frame": index, "simulation_timestamp_ns": stamp, "t_s": t, "agents": agents})
            if index % 40 == 0:
                print(f"Frame {index:3}  t={t:5.2f}s  along={along:6.2f}m  clrR={geom['min_pier_clearance_m']:5.2f}m  "
                      f"slot={geom['max_slot_error_m']:4.2f}m  fin={geom['finish_crossed_count']}/{len(spawn_origins)}  "
                      f"hold={hold_s:4.2f}s", flush=True)
            if phase_idx == len(PHASE_ORDER) and hold_since is not None and hold_s >= c["joint_hold_s"] + 0.25:
                break
            client.simContinueForTime(STEP)

    result = evaluate(task, frames)
    if not result["success"]:
        write_json(episode / "failed_metrics.json", result)
        raise RuntimeError(f"Episode failed evaluation: {result['checks']}")

    out_dir.mkdir(parents=True, exist_ok=True)
    write_json(out_dir / "task.json", task)
    write_json(out_dir / "task_spec.json", task)
    write_json(out_dir / "trajectory.json", {"task_id": task["id"], "map": task["map"], "frames": frames})
    (out_dir / "trajectory.jsonl").write_text(
        "".join(json.dumps(frame, separators=(",", ":"), allow_nan=False) + "\n" for frame in frames),
        encoding="utf-8",
    )
    write_json(out_dir / "metrics.json", result)
    _remux_faststart(episode / "video" / "demo" / "video.mp4", out_dir / "demo_video.mp4")
    print(f"L1-4b PASS: {len(frames)} frames, dur={result['duration_s']:.2f}s, "
          f"min_clr={result['min_pier_lateral_clearance_m']:.2f}m, max_slot={result['max_slot_error_m']:.3f}m", flush=True)
    return result
