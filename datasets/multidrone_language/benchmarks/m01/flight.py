"""Privileged SimpleFlight controller, synchronized 3-drone sensors, and 5-stream episode writer for M01."""
from contextlib import ExitStack
import json
import math
from pathlib import Path
import shutil

import cosysairsim as air
import cv2
import numpy as np

from task import (
    NAMES,
    PHASE_ORDER,
    _agent_metrics,
    evaluate,
    formation_shape_metrics,
    local_to_ned,
    ned_to_local,
    write_json,
)
from image_capture import ImageCapture
from landmark_framing import quaternion, wrap, xyz
from runtime import CameraRig, VideoSink

HZ = 12
STEP = 1.0 / HZ
HFOV = 82.0
MAX_SPEED_MPS = 3.5

# (from_phase, to_phase, duration_s, display_label)
SEGMENTS = (
    ("line_ground", "line_ground", 0.50, "GROUND START"),
    ("line_ground", "line_air", 5.50, "1. TAKEOFF 8m"),
    ("line_air", "line_air", 0.80, "1. LINE AIR HOLD"),
    ("line_air", "triangle", 3.20, "2. FORM TRIANGLE"),
    ("triangle", "triangle", 0.80, "2. TRIANGLE HOLD"),
    ("triangle", "triangle_forward", 5.20, "3. FORWARD +8m"),
    ("triangle_forward", "triangle_forward", 0.80, "3. FWD TRIANGLE HOLD"),
    ("triangle_forward", "line_forward", 3.20, "4. RECOVER LINE"),
    ("line_forward", "line_forward", 0.80, "4. LINE FWD HOLD"),
    ("line_forward", "landed_line", 6.00, "5. LAND IN LINE"),
)
TOTAL_MOTION_S = sum(seg[2] for seg in SEGMENTS)
LAND_START_S = TOTAL_MOTION_S - SEGMENTS[-1][2]
ARM_TIME_S = 0.42

STREAM_SIZES = {
    "Drone1": (1280, 720),
    "Drone2": (1280, 720),
    "Drone3": (1280, 720),
    "overview": (1280, 720),
    "demo": (1920, 1080),
}

OVERVIEW_EYE_LOCAL_M = [-15.5, -6.0, 17.5]
OVERVIEW_LOOK_LOCAL_M = [4.8, 0.0, 3.8]
OVERVIEW_HFOV_DEG = 72.0


def _min_jerk(u):
    u = min(1.0, max(0.0, u))
    return u * u * u * (10.0 - 15.0 * u + 6.0 * u * u)


def segment_info(t):
    """Return (from_phase, to_phase, blend, label) at simulation time t."""
    elapsed = 0.0
    for src, dst, dur, label in SEGMENTS:
        if t <= elapsed + dur:
            u = (t - elapsed) / dur if dur > 0 else 1.0
            return src, dst, _min_jerk(u), label
        elapsed += dur
    return "landed_line", "landed_line", 1.0, "5. LANDED HOLD"


def reference(task, name, t):
    """Smooth piecewise minimum-jerk 3D NED reference position for drone `name` at time `t`."""
    src, dst, blend, _ = segment_info(t)
    p0 = np.array(task["formations"][src][name]["world_ned_m"], dtype=float)
    p1 = np.array(task["formations"][dst][name]["world_ned_m"], dtype=float)
    return p0 + blend * (p1 - p0)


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
        raise RuntimeError(f"Unsynchronized 3-drone state: {stamps}")
    return stamps[0], agents


def command(client, task, agents, t, *, armed=True, touching_down=False):
    yaw = float(task["site"]["heading_deg"])
    for name, state in agents.items():
        target = reference(task, name, t)
        if not armed:
            state["reference_world_ned_m"] = target.tolist()
            state["command_velocity_world_ned_mps"] = [0.0, 0.0, 0.0]
            state["command_yaw_deg"] = yaw
            continue
        feedforward = (reference(task, name, t + STEP) - target) / STEP
        pos = np.array(state["position_world_ned_m"], dtype=float)
        vel = np.array(state["velocity_world_ned_mps"], dtype=float)
        delta = target - pos
        velocity = feedforward + 1.25 * delta - 0.35 * (vel - feedforward)
        if touching_down:
            # Gentle downward settle onto the asphalt while holding lateral XY slot.
            agl = ned_to_local(task["site"], state["position_world_ned_m"])[2]
            if agl < 1.2:
                velocity[2] = min(max(velocity[2], 0.35), 0.70)
            else:
                velocity[2] = max(velocity[2], 0.35)
        speed = float(np.linalg.norm(velocity))
        if speed > MAX_SPEED_MPS:
            velocity *= MAX_SPEED_MPS / speed
        client.moveByVelocityAsync(
            *map(float, velocity),
            0.5,
            drivetrain=air.DrivetrainType.MaxDegreeOfFreedom,
            yaw_mode=air.YawMode(is_rate=False, yaw_or_rate=yaw),
            vehicle_name=name,
        )
        state["reference_world_ned_m"] = target.tolist()
        state["command_velocity_world_ned_mps"] = velocity.tolist()
        state["command_yaw_deg"] = yaw


def overview_camera_spec(task):
    eye = local_to_ned(task["site"], OVERVIEW_EYE_LOCAL_M)
    look = local_to_ned(task["site"], OVERVIEW_LOOK_LOCAL_M)
    dx, dy, dz = (v - p for p, v in zip(eye, look))
    pitch = -math.atan2(dz, math.hypot(dx, dy))
    yaw = math.atan2(dy, dx)
    cy, sy = math.cos(yaw / 2.0), math.sin(yaw / 2.0)
    cp, sp = math.cos(pitch / 2.0), math.sin(pitch / 2.0)
    return {
        "position_world_ned_m": eye,
        "quaternion_xyzw": [-sy * sp, cy * sp, sy * cp, cy * cp],
        "hfov_deg": OVERVIEW_HFOV_DEG,
        "size_px": [1280, 720],
        "eye_local_m": list(OVERVIEW_EYE_LOCAL_M),
        "look_local_m": list(OVERVIEW_LOOK_LOCAL_M),
    }


def cameras(client, task, spawn_origins):
    pitch = math.radians(-12.0)
    for n in NAMES:
        client.simSetCameraPose(
            "0",
            air.Pose(air.Vector3r(), air.Quaternionr(0.0, math.sin(pitch / 2.0), 0.0, math.cos(pitch / 2.0))),
            vehicle_name=n,
        )
        client.simSetCameraFov("0", HFOV, vehicle_name=n)
    rig = CameraRig(client, spawn_origins)
    eye = local_to_ned(task["site"], OVERVIEW_EYE_LOCAL_M)
    look = local_to_ned(task["site"], OVERVIEW_LOOK_LOCAL_M)
    dx, dy, dz = (v - p for p, v in zip(eye, look))
    rot = air.euler_to_quaternion(0.0, -math.atan2(dz, math.hypot(dx, dy)), math.atan2(dy, dx))
    client.simSetCameraPose(
        "overview",
        air.Pose(air.Vector3r(*(np.array(eye) - np.array(rig.offset))), rot),
        vehicle_name="Drone1",
    )
    client.simSetCameraFov("overview", OVERVIEW_HFOV_DEG, vehicle_name="Drone1")
    readback = client.simGetCameraInfo("overview", vehicle_name="Drone1")
    overview = {
        "position_world_ned_m": [h + p for h, p in zip(spawn_origins["Drone1"], xyz(readback.pose.position))],
        "quaternion_xyzw": quaternion(readback.pose.orientation),
        "hfov_deg": float(readback.fov),
        "size_px": [1280, 720],
    }
    for n in NAMES:
        if abs(client.simGetCameraInfo("0", vehicle_name=n).fov - HFOV) > 0.05:
            raise RuntimeError(f"{n} forward camera does not have configured FOV {HFOV}")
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
                "hfov_deg": HFOV,
                "size_px": [response.width, response.height],
                "simulation_timestamp_ns": response.time_stamp,
            }
    return images


def _draw_minimap(canvas, task, agents, x0, y0, w, h, active_target):
    """Draw live top-down XY formation mini-map inside the demo HUD."""
    cv2.rectangle(canvas, (x0, y0), (x0 + w, y0 + h), (22, 27, 35), -1)
    cv2.rectangle(canvas, (x0, y0), (x0 + w, y0 + h), (52, 62, 78), 1)
    font = cv2.FONT_HERSHEY_SIMPLEX
    cv2.putText(canvas, "TOP-DOWN XY FORMATION (+X FWD ->)", (x0 + 10, y0 + 20), font, 0.44,
                (176, 188, 204), 1, cv2.LINE_AA)
    # Map dx in [-1.5, 13.0], dy in [-4.5, +4.5]
    pad_l, pad_r, pad_t, pad_b = 20, 20, 32, 16
    scale = min((w - pad_l - pad_r) / 14.5, (h - pad_t - pad_b) / 9.0)
    ox = x0 + pad_l + 1.5 * scale
    oy = y0 + pad_t + 4.5 * scale

    def to_px(dx, dy):
        return int(round(ox + dx * scale)), int(round(oy + dy * scale))

    # Reference corridor grid lines at dx=0, dx=8
    for gx, lbl in ((0.0, "0m"), (8.0, "+8m"), (11.0, "+11m")):
        px, _ = to_px(gx, 0.0)
        cv2.line(canvas, (px, y0 + pad_t), (px, y0 + h - pad_b), (38, 46, 58), 1)
        cv2.putText(canvas, lbl, (px - 10, y0 + h - 4), font, 0.36, (125, 138, 156), 1, cv2.LINE_AA)
    _, py0 = to_px(0.0, 0.0)
    cv2.line(canvas, (x0 + pad_l, py0), (x0 + w - pad_r, py0), (38, 46, 58), 1)

    # Target slots (ghost rings)
    target_pts = []
    for n in NAMES:
        tx, ty, _ = task["formations"][active_target][n]["local_m"]
        pt = to_px(tx, ty)
        target_pts.append(pt)
        cv2.circle(canvas, pt, 7, (95, 108, 128), 1, cv2.LINE_AA)
    if len(target_pts) == 3:
        cv2.polylines(canvas, [np.array(target_pts, dtype=np.int32)], True, (68, 78, 94), 1, cv2.LINE_AA)

    # Live drone positions + polygon
    colors = {"Drone1": (87, 222, 255), "Drone2": (52, 211, 153), "Drone3": (255, 209, 102)}
    live_pts = []
    for n in NAMES:
        lx, ly, _ = ned_to_local(task["site"], agents[n]["position_world_ned_m"])
        pt = to_px(lx, ly)
        live_pts.append(pt)
    cv2.polylines(canvas, [np.array(live_pts, dtype=np.int32)], True, (180, 195, 215), 2, cv2.LINE_AA)
    for n, pt in zip(NAMES, live_pts):
        cv2.circle(canvas, pt, 6, colors[n], -1, cv2.LINE_AA)
        cv2.putText(canvas, n[-1], (pt[0] + 8, pt[1] + 4), font, 0.42, colors[n], 1, cv2.LINE_AA)


def demo_view(images, task, agents, elapsed, reached_phases, hold_s=0.0, phase_label=""):
    """4-panel 1920x1080 RGB composite: native 720p overview + 3x 480x270 FPVs + live M01 HUD."""
    canvas = np.full((1080, 1920, 3), [18, 22, 28], np.uint8)
    font = cv2.FONT_HERSHEY_SIMPLEX
    src, dst, _, seg_label = segment_info(elapsed)
    banner_phase = phase_label or seg_label
    hold_target = task["criteria"]["joint_hold_s"]
    all_done = len(reached_phases) == len(PHASE_ORDER)
    status_text = (f"LANDED HOLD  {hold_s:04.2f}s / {hold_target:.1f}s"
                   if (all_done and hold_s > 0) else banner_phase)
    status_color = (52, 211, 153) if (all_done and hold_s > 0) else (255, 209, 102)

    # Top header bar (0..44)
    cv2.rectangle(canvas, (0, 0), (1920, 44), (26, 32, 42), -1)
    cv2.putText(canvas, "SWARM-FLOW  |  M01 3-DRONE FORMATION BENCHMARK (PRIVILEGED DEMO)",
                (20, 30), font, 0.70, (242, 245, 248), 2, cv2.LINE_AA)
    cv2.putText(canvas, status_text, (1180, 30), font, 0.66, status_color, 2, cv2.LINE_AA)
    cv2.putText(canvas, f"t = {elapsed:05.2f} s", (1745, 30), font, 0.68, (226, 232, 240), 2, cv2.LINE_AA)

    # Left main panel: native 1280x720 overview (x=0..1280, y=44..764)
    overview_img = images["overview"]
    if overview_img.shape[:2] != (720, 1280):
        overview_img = cv2.resize(overview_img, (1280, 720), interpolation=cv2.INTER_AREA)
    canvas[44:764, 0:1280] = overview_img
    cv2.rectangle(canvas, (14, 56), (430, 88), (18, 22, 28), -1)
    cv2.putText(canvas, "OVERVIEW  /  OBLIQUE 3-DRONE TRACKING", (24, 79), font, 0.56, (235, 240, 245), 1, cv2.LINE_AA)

    # Right column: 3 stacked 480x270 FPVs + 160x270 telemetry strips (y=44..932)
    cv2.line(canvas, (1280, 44), (1280, 1080), (48, 58, 72), 2)
    drone_rows = (
        ("Drone1", "LEFT WING", 44, (87, 222, 255)),
        ("Drone2", "CENTER / APEX", 340, (52, 211, 153)),
        ("Drone3", "RIGHT WING", 636, (255, 209, 102)),
    )
    active_target = dst if dst in task["formations"] else "landed_line"
    for name, role, y0, accent in drone_rows:
        cv2.rectangle(canvas, (1280, y0), (1920, y0 + 26), (26, 32, 42), -1)
        cv2.rectangle(canvas, (1280, y0), (1286, y0 + 26), accent, -1)
        cv2.putText(canvas, f"{name}  /  {role}", (1296, y0 + 19), font, 0.52, accent, 1, cv2.LINE_AA)
        fpv = cv2.resize(images[name], (480, 270), interpolation=cv2.INTER_AREA)
        canvas[y0 + 26:y0 + 296, 1280:1760] = fpv
        # Right 160px strip
        cv2.rectangle(canvas, (1760, y0 + 26), (1920, y0 + 296), (22, 27, 35), -1)
        m = _agent_metrics(task, name, agents[name], active_target)
        lx, ly, lagl = m["local_pos_m"]
        strip = [
            (f"dX: {lx:+5.2f}m", (226, 232, 240)),
            (f"dY: {ly:+5.2f}m", (226, 232, 240)),
            (f"AGL:{lagl:5.2f}m", accent),
            (f"Spd:{m['speed_mps']:4.2f}m/s", (203, 213, 225)),
            (f"Err:{m['position_error_m']:4.2f}m", (52, 211, 153) if m["pass"] else (255, 209, 102)),
            (f"Yaw:{m['yaw_deg']:+5.1f}d", (176, 188, 204)),
            (f"Col:{'YES' if (agents[name]['collision'] and lagl > 0.5) else '0'}",
             (248, 113, 113) if (agents[name]["collision"] and lagl > 0.5) else (52, 211, 153)),
        ]
        for idx, (txt, col) in enumerate(strip):
            cv2.putText(canvas, txt, (1768, y0 + 58 + idx * 34), font, 0.46, col, 1, cv2.LINE_AA)

    # Bottom-left panel (x=0..1280, y=764..1080): 5-phase progress bar + mini-map + shape metrics
    cv2.line(canvas, (0, 764), (1280, 764), (48, 58, 72), 2)
    phase_labels = (
        ("line_air", "1. TAKEOFF 8m"),
        ("triangle", "2. TRIANGLE"),
        ("triangle_forward", "3. FWD +8m"),
        ("line_forward", "4. LINE"),
        ("landed_line", "5. LAND"),
    )
    pill_w = 242
    for idx, (key, title) in enumerate(phase_labels):
        px = 18 + idx * (pill_w + 10)
        py = 778
        done = key in reached_phases
        active = (not done) and (dst == key)
        bg = (24, 62, 50) if done else ((58, 48, 24) if active else (26, 32, 42))
        border = (52, 211, 153) if done else ((255, 209, 102) if active else (56, 66, 82))
        cv2.rectangle(canvas, (px, py), (px + pill_w, py + 48), bg, -1)
        cv2.rectangle(canvas, (px, py), (px + pill_w, py + 48), border, 2)
        tag = f"OK {reached_phases[key]['t_s']:.1f}s" if done else ("ACTIVE" if active else "WAIT")
        cv2.putText(canvas, title, (px + 10, py + 21), font, 0.48, (240, 244, 248), 1, cv2.LINE_AA)
        cv2.putText(canvas, tag, (px + 10, py + 40), font, 0.42, border, 1, cv2.LINE_AA)

    _draw_minimap(canvas, task, agents, 18, 838, 520, 226, active_target)

    # Formation geometry metrics card (x=554..1264, y=838..1064)
    cv2.rectangle(canvas, (554, 838), (1264, 1064), (26, 32, 42), -1)
    cv2.rectangle(canvas, (554, 838), (1264, 842), (87, 222, 255), -1)
    shape = formation_shape_metrics(task, agents)
    airborne_col = any(
        agents[n]["collision"] and ned_to_local(task["site"], agents[n]["position_world_ned_m"])[2] > 0.5
        for n in NAMES
    )
    info_lines = [
        ("FORMATION GEOMETRY & SAFETY (PRIVILEGED STATE)", (87, 222, 255), 0.56, 2),
        (f"Mean forward dX: {shape['mean_forward_m']:+5.2f} m (target +8.0 m)   Mean AGL: {shape['mean_agl_m']:4.2f} m (cruise 8.0 m)",
         (226, 232, 240), 0.47, 1),
        (f"Wing span (D3-D1 Y): {shape['wing_span_y_m']:4.2f} m (line 6.0 / tri 3.0)   Apex lead (D2 X): {shape['apex_lead_x_m']:+5.2f} m",
         (226, 232, 240), 0.47, 1),
        (f"Pairwise dists: D1-D2 {shape['pairwise_m']['Drone1-Drone2']:.2f}m  |  "
         f"D2-D3 {shape['pairwise_m']['Drone2-Drone3']:.2f}m  |  D1-D3 {shape['pairwise_m']['Drone1-Drone3']:.2f}m",
         (203, 213, 225), 0.46, 1),
        (f"Min separation: {shape['min_pair_m']:.2f} m (min {task['criteria']['min_separation_m']:.1f} m)   "
         f"Airborne collisions: {'YES' if airborne_col else '0'}",
         (52, 211, 153) if (shape["min_pair_m"] >= task["criteria"]["min_separation_m"] and not airborne_col)
         else (248, 113, 113), 0.48, 1),
    ]
    for idx, (text, col, scale, thick) in enumerate(info_lines):
        cv2.putText(canvas, text, (570, 874 + idx * 41), font, scale, col, thick, cv2.LINE_AA)

    # Bottom-right summary card (x=1280..1920, y=932..1080)
    cv2.line(canvas, (1280, 932), (1920, 932), (48, 58, 72), 2)
    cv2.rectangle(canvas, (1296, 944), (1904, 1066), (26, 32, 42), -1)
    cv2.rectangle(canvas, (1296, 944), (1904, 948), (52, 211, 153), -1)
    site = task["site"]
    summary = [
        (f"TASK: {task['id']}  |  {len(reached_phases)}/{len(PHASE_ORDER)} PHASES PASSED", (52, 211, 153), 0.54, 2),
        (f"Site: {site['site_id']}  Home: ({site['home_xy_ned_m'][0]:.1f}, {site['home_xy_ned_m'][1]:.1f})  Ground Z: {site['ground_z_ned_m']:.2f}m",
         (203, 213, 225), 0.44, 1),
        (f"Terminal landed hold: {hold_s:.2f}s / {hold_target:.1f}s   |   3 Drones  |  CitySample UE 5.8.3",
         status_color, 0.46, 1),
    ]
    for idx, (text, col, scale, thick) in enumerate(summary):
        cv2.putText(canvas, text, (1310, 976 + idx * 36), font, scale, col, thick, cv2.LINE_AA)
    return canvas


def settle_ground(client, spawn_origins):
    """Let unarmed drones rest stably on the loaded road surface using fine 20 ms steps (matching runtime.py)."""
    client.simPause(True)
    client.reset()
    client.simPause(True)
    for name in NAMES:
        client.enableApiControl(True, vehicle_name=name)
        client.armDisarm(False, vehicle_name=name)
    for _ in range(100):
        client.simContinueForTime(0.020)
        client.simPause(True)
    _, agents = observations(client, spawn_origins)
    summary = {
        n: {
            "pos": [round(v, 3) for v in agents[n]["position_world_ned_m"]],
            "spd": round(math.hypot(*agents[n]["velocity_world_ned_mps"]), 3),
        }
        for n in NAMES
    }
    zs = {}
    for name in NAMES:
        p = agents[name]["position_world_ned_m"]
        spd = math.hypot(*agents[name]["velocity_world_ned_mps"])
        if spd > 0.15 or abs(p[2] - spawn_origins[name][2]) > 3.0:
            raise RuntimeError(f"{name} did not settle stably on road surface: {summary}")
        zs[name] = p[2]
    spread = max(zs.values()) - min(zs.values())
    if spread > 0.40:
        raise RuntimeError(f"Ground Z spread too large across 3 drones ({spread:.3f} m): {summary}")
    return sum(zs.values()) / len(zs), zs, agents


def capture(client, task, work, spawn_origins):
    episode = work / "episode"
    episode.mkdir()
    write_json(episode / "task.json", task)
    client.simSetTimeOfDay(False, "", False, 0.0, 0.1, False)
    for setting in ("r.MotionBlurQuality 0", "r.DepthOfFieldQuality 0", "r.LensFlareQuality 0"):
        client.simRunConsoleCommand(setting)
    sensor, overview = cameras(client, task, spawn_origins)
    write_json(episode / "overview-camera.json", overview)
    # Warm up cameras while drones remain stably rested on the road.
    for _ in range(4):
        stamp, agents = observations(client, spawn_origins)
        read_images(sensor, spawn_origins, agents, stamp)
        client.simContinueForTime(STEP)

    frames = []
    reached_phases = {}
    phase_idx = 0
    hold_since = None
    armed = False
    disarmed_for_finish = False
    c = task["criteria"]
    max_frames = int((TOTAL_MOTION_S + 8.0) * HZ)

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

            if index == 0:
                initial = {n: _agent_metrics(task, n, agents[n], "line_ground") for n in NAMES}
                if not all(r["pass"] for r in initial.values()):
                    for n in NAMES:
                        cv2.imwrite(str(work / f"initial-{n}.jpg"), cv2.cvtColor(images[n], cv2.COLOR_RGB2BGR))
                    raise RuntimeError(f"Initial ground formation rejected: {initial}")

            # Check airborne collisions
            for n in NAMES:
                agl = ned_to_local(task["site"], agents[n]["position_world_ned_m"])[2]
                if agents[n]["collision"] and agl > c["ground_contact_margin_m"]:
                    raise RuntimeError(f"Airborne collision for {n} at t={t:.2f}s (agl={agl:.2f}m): {agents[n]}")

            # Track ordered phase checkpoints live
            if phase_idx < len(PHASE_ORDER):
                pname = PHASE_ORDER[phase_idx]
                pmetrics = {n: _agent_metrics(task, n, agents[n], pname) for n in NAMES}
                if all(m["pass"] for m in pmetrics.values()):
                    reached_phases[pname] = {"frame": index, "t_s": t}
                    phase_idx += 1
                    print(f"Reached phase {pname} at frame {index} (t={t:.2f}s)", flush=True)

            landed_metrics = {n: _agent_metrics(task, n, agents[n], "landed_line") for n in NAMES}
            landed_ok = phase_idx == len(PHASE_ORDER) and all(m["pass"] for m in landed_metrics.values())
            hold_since = (hold_since if hold_since is not None else t) if landed_ok else None
            hold_s = (t - hold_since) if hold_since is not None else 0.0

            images["demo"] = demo_view(images, task, agents, t, reached_phases, hold_s=hold_s)
            for name, image in images.items():
                sinks[name].add(image.tobytes(), stamp, zero, raw_rgb=True)

            # Arm right before takeoff; disarm once safely touched down after line_forward
            if not armed and not disarmed_for_finish and t >= ARM_TIME_S:
                for n in NAMES:
                    if not client.armDisarm(True, vehicle_name=n):
                        raise RuntimeError(f"Failed to arm {n}")
                armed = True

            touching_down = (
                armed
                and t >= LAND_START_S + 2.5
                and "line_forward" in reached_phases
            )
            if touching_down:
                all_low = all(
                    ned_to_local(task["site"], agents[n]["position_world_ned_m"])[2] <= 0.25
                    and _agent_metrics(task, n, agents[n], "landed_line")["xy_error_m"] <= 0.45
                    for n in NAMES
                )
                if all_low or (t >= TOTAL_MOTION_S + 1.5 and all(
                    ned_to_local(task["site"], agents[n]["position_world_ned_m"])[2] <= 0.35 for n in NAMES
                )):
                    for n in NAMES:
                        client.armDisarm(False, vehicle_name=n)
                    armed = False
                    disarmed_for_finish = True
                    print(f"Touchdown complete; disarmed all 3 drones at t={t:.2f}s", flush=True)

            command(client, task, agents, t, armed=armed, touching_down=touching_down)
            frame = {"frame": index, "simulation_timestamp_ns": stamp, "t_s": t, "agents": agents}
            trajectory.write(json.dumps(frame, allow_nan=False, separators=(",", ":")) + "\n")
            frames.append(frame)

            if index % 36 == 0:
                print(
                    f"Frame {index:3}  sim {t:5.2f} s  phases {len(reached_phases)}/{len(PHASE_ORDER)}  "
                    f"hold {hold_s:4.2f} s",
                    flush=True,
                )
            if disarmed_for_finish and hold_since is not None and hold_s >= 1.6:
                break
            client.simContinueForTime(STEP)

    result = evaluate(task, frames)
    write_json(episode / "success.json", result)
    if not result["success"]:
        raise RuntimeError(f"Episode failed. See {episode / 'success.json'}")
    shutil.copy(work / "airsim-settings.json", episode)
    print(f"M01 PASS: {len(frames)} frames, duration {result['duration_s']:.2f} s, "
          f"terminal hold {result['joint_terminal_hold_s']:.3f} s, "
          f"min sep {result['min_separation_m']:.2f} m", flush=True)
