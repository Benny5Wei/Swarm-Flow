"""Privileged SimpleFlight controller, UE corridor probe, synchronized 4-drone sensors, and 6-stream writer for L3-4."""
from contextlib import ExitStack
import json
import math
from pathlib import Path
import shutil
import time

import cosysairsim as air
import cv2
import numpy as np

from task import (
    ALL_MILESTONES,
    CORRIDOR_BOUNDS_LOCAL,
    INITIAL_MILESTONE,
    NAMES,
    PHASE_ORDER,
    _agent_metrics,
    evaluate,
    formation_geometry,
    local_to_ned,
    ned_to_local,
    write_json,
)
from image_capture import ImageCapture
from landmark_framing import quaternion, wrap, xyz
from runtime import CameraRig, VideoSink

HZ = 20
STEP = 1.0 / HZ
HFOV = 82.0
CAMERA_PITCH_DEG = -18.0
MAX_SPEED_MPS = 4.8

# (from_phase, to_phase, duration_s, display_label)
SEGMENTS = (
    ("initial_wide_formation", "initial_wide_formation", 0.40, "0. WIDE LINE ABREAST (13.5m @ 8.0m)"),
    ("initial_wide_formation", "corridor_adapt_compress", 9.20, "1. COMPRESS COLUMN + DESCEND 3.0m"),
    ("corridor_adapt_compress", "corridor_adapt_compress", 0.30, "1. COLUMN LOCKED"),
    ("corridor_adapt_compress", "corridor_entry", 5.80, "2. ENTER OVERPASS CORRIDOR"),
    ("corridor_entry", "corridor_throat_pass", 7.60, "3. TRANSIT UNDERPASS (COLUMN)"),
    ("corridor_throat_pass", "corridor_exit", 11.00, "4. CLEAR OVERPASS EXIT"),
    ("corridor_exit", "corridor_exit", 0.30, "4. EXIT CLEAR"),
    ("corridor_exit", "post_corridor_recovery_hold", 8.80, "5. RECOVER WIDE LINE (13.5m @ 8.0m)"),
)
TOTAL_MOTION_S = sum(seg[2] for seg in SEGMENTS)

STREAM_SIZES = {
    "Drone1": (1280, 720),
    "Drone2": (1280, 720),
    "Drone3": (1280, 720),
    "Drone4": (1280, 720),
    "overview": (1280, 720),
    "demo": (1920, 1080),
}

# Placed behind start, slightly right, at AGL 4.8 m (below the 5.5-6.84 m overpass ceiling so drones remain visible inside).
OVERVIEW_EYE_LOCAL_M = [-18.0, 4.0, 4.8]
OVERVIEW_LOOK_LOCAL_M = [38.0, -1.0, 4.8]
OVERVIEW_HFOV_DEG = 84.0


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
    return "post_corridor_recovery_hold", "post_corridor_recovery_hold", 1.0, "5. RECOVERY HOLD"


def reference(task, name, t):
    """Smooth piecewise minimum-jerk 3D NED reference position for drone `name` at time `t`."""
    src, dst, blend, _ = segment_info(t)
    p0 = np.array(task["formations"][src][name]["world_ned_m"], dtype=float)
    p1 = np.array(task["formations"][dst][name]["world_ned_m"], dtype=float)
    return p0 + blend * (p1 - p0)


def ned_to_ue_cm(task, pt_ned_m):
    origin = task["frame"]["ue_origin_cm"]
    return [
        origin[0] + float(pt_ned_m[0]) * 100.0,
        origin[1] + float(pt_ned_m[1]) * 100.0,
        origin[2] - float(pt_ned_m[2]) * 100.0,
    ]


def ue_cm_to_ned(task, pt_ue_cm):
    origin = task["frame"]["ue_origin_cm"]
    return [
        (float(pt_ue_cm[0]) - origin[0]) / 100.0,
        (float(pt_ue_cm[1]) - origin[1]) / 100.0,
        -(float(pt_ue_cm[2]) - origin[2]) / 100.0,
    ]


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
        raise RuntimeError(f"Unsynchronized 4-drone state: {stamps}")
    return stamps[0], agents


def command(client, task, agents, t):
    yaw = float(task["site"]["heading_deg"])
    for name, state in agents.items():
        target = reference(task, name, t)
        if t < 0:
            feedforward = np.zeros(3, dtype=float)
        else:
            feedforward = (reference(task, name, t + STEP) - target) / STEP
        pos = np.array(state["position_world_ned_m"], dtype=float)
        vel = np.array(state["velocity_world_ned_mps"], dtype=float)
        delta = target - pos
        velocity = feedforward + 1.50 * delta - 0.38 * (vel - feedforward)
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
    pitch = math.radians(CAMERA_PITCH_DEG)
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
                "pitch_deg": CAMERA_PITCH_DEG,
                "simulation_timestamp_ns": response.time_stamp,
            }
    return images


def probe_corridor_ue(client, task, work):
    """Run live UE5 raycasts & sphere sweeps verifying overpass blockage and adapted corridor clearance."""
    site = task["site"]
    script = work / "run_corridor_probe.py"
    req_path = work / "corridor_probe_req.json"
    resp_path = work / "corridor_probe_resp.json"
    source_dir = str(Path(__file__).resolve().parent)
    script.write_text(
        f"import sys\nif {source_dir!r} not in sys.path: sys.path.insert(0, {source_dir!r})\n"
        f"from corridor_ue import run_probe\nrun_probe({str(req_path)!r})\n",
        encoding="utf-8",
    )

    ground_pts = [
        ned_to_ue_cm(task, local_to_ned(site, [s, 0.0, 0.0]))
        for s in (4.0, 15.0, 25.0, 41.0, 58.0, 76.0)
    ]
    ceiling_pts = [
        ned_to_ue_cm(task, local_to_ned(site, [s, 0.0, 2.5]))
        for s in (24.0, 26.0, 30.0, 35.0, 41.0, 48.0, 54.0, 58.0)
    ]
    unadapted = {}
    for name in NAMES:
        dy = task["formations"]["initial_wide_formation"][name]["local_m"][1]
        p0 = ned_to_ue_cm(task, local_to_ned(site, [4.0, dy, 8.0]))
        p1 = ned_to_ue_cm(task, local_to_ned(site, [76.0, dy, 8.0]))
        unadapted[name] = [p0, p1]

    # Sample full 3D reference polyline across all 4 drones for sphere sweep safety.
    adapted_segments = []
    sample_times = np.linspace(0.0, TOTAL_MOTION_S, 15)
    for name in NAMES:
        pts = [ned_to_ue_cm(task, reference(task, name, float(t))) for t in sample_times]
        for a, b in zip(pts[:-1], pts[1:]):
            adapted_segments.append([a, b])

    lateral_rays = {"left": [], "right": []}
    for s in (28.0, 41.0, 54.0):
        origin = ned_to_ue_cm(task, local_to_ned(site, [s, 0.0, 3.0]))
        left_end = ned_to_ue_cm(task, local_to_ned(site, [s, -16.0, 3.0]))
        right_end = ned_to_ue_cm(task, local_to_ned(site, [s, 16.0, 3.0]))
        lateral_rays["left"].append([origin, left_end])
        lateral_rays["right"].append([origin, right_end])

    write_json(req_path, {
        "response": str(resp_path),
        "ignore_pawns": list(NAMES),
        "sweep_radius_cm": 80.0,
        "ground_probe_ue_cm": ground_pts,
        "ceiling_probe_ue_cm": ceiling_pts,
        "unadapted_wide_sweeps_ue_cm": unadapted,
        "adapted_route_segments_ue_cm": adapted_segments,
        "lateral_wall_rays_ue_cm": lateral_rays,
    })
    resp_path.unlink(missing_ok=True)
    if not client.simRunConsoleCommand(f'py "{script}"'):
        raise RuntimeError("UE refused corridor geometry probe")
    deadline = time.monotonic() + 30.0
    while time.monotonic() < deadline:
        if resp_path.is_file():
            break
        time.sleep(0.1)
    if not resp_path.is_file():
        raise TimeoutError("UE corridor geometry probe timed out")
    raw = json.loads(resp_path.read_text(encoding="utf-8"))
    if "error" in raw:
        raise RuntimeError(raw["error"])

    ground_z_vals = [ue_cm_to_ned(task, h["impact_ue_cm"])[2] for h in raw["ground_samples"] if h]
    ceiling_agls = [
        site["ground_z_ned_m"] - ue_cm_to_ned(task, h["impact_ue_cm"])[2]
        for h in raw["ceiling_samples"] if h
    ]
    blocked_unadapted = {k: v for k, v in raw["unadapted_wide_sweeps"].items() if v is not None}
    adapted_hits = [s for s in raw["adapted_route_sweeps"] if s["hit"] is not None]
    if len(blocked_unadapted) != len(NAMES):
        raise RuntimeError(f"Expected all 4 unadapted wide slots to be blocked by overpass: {raw['unadapted_wide_sweeps']}")
    if adapted_hits:
        raise RuntimeError(f"Adapted corridor route hit UE geometry: {adapted_hits[:3]}")

    return {
        "ground_z_ned_samples_m": [round(z, 3) for z in ground_z_vals],
        "mean_ground_z_ned_m": round(sum(ground_z_vals) / len(ground_z_vals), 4) if ground_z_vals else None,
        "ceiling_agl_samples_m": [round(z, 3) for z in ceiling_agls],
        "min_measured_ceiling_agl_m": round(min(ceiling_agls), 3) if ceiling_agls else None,
        "unadapted_wide_8m_blocked": {
            n: {
                "actor": v["actor"],
                "impact_local_m": [round(x, 2) for x in ned_to_local(site, ue_cm_to_ned(task, v["impact_ue_cm"]))],
            }
            for n, v in blocked_unadapted.items()
        },
        "adapted_route_sweep_hits": len(adapted_hits),
        "lateral_wall_hits": {
            side: [
                {
                    "actor": h["actor"],
                    "local_m": [round(x, 2) for x in ned_to_local(site, ue_cm_to_ned(task, h["impact_ue_cm"]))],
                } if h else None
                for h in hits
            ]
            for side, hits in raw["lateral_wall_samples"].items()
        },
    }


def _draw_xy_xz_maps(canvas, task, agents, geom, x0, y0, w, h, active_target):
    """Draw dual live Top-Down XY + Side-Profile XZ corridor telemetry panels."""
    font = cv2.FONT_HERSHEY_SIMPLEX
    half_w = (w - 10) // 2
    panels = (
        (x0, y0, half_w, h, "TOP-DOWN XY CORRIDOR (+S FWD ->)"),
        (x0 + half_w + 10, y0, w - half_w - 10, h, "SIDE PROFILE XZ (OVERPASS CEILING)"),
    )
    corr = task["corridor"]
    colors = {
        "Drone1": (87, 222, 255),
        "Drone2": (52, 211, 153),
        "Drone3": (255, 209, 102),
        "Drone4": (244, 114, 182),
    }

    # Left panel: XY (s in [-6, 82], right in [-11, 11])
    px0, py0, pw, ph, title = panels[0]
    cv2.rectangle(canvas, (px0, py0), (px0 + pw, py0 + ph), (22, 27, 35), -1)
    cv2.rectangle(canvas, (px0, py0), (px0 + pw, py0 + ph), (52, 62, 78), 1)
    cv2.putText(canvas, title, (px0 + 8, py0 + 18), font, 0.40, (176, 188, 204), 1, cv2.LINE_AA)
    scale_x = (pw - 24) / 88.0
    scale_y = (ph - 36) / 22.0

    def to_xy(s, r):
        return int(round(px0 + 12 + (s + 6.0) * scale_x)), int(round(py0 + 26 + (r + 11.0) * scale_y))

    # Draw overpass footprint & safe walls
    c_x1, c_y1 = to_xy(corr["entry_forward_m"], -corr["safe_half_width_m"])
    c_x2, c_y2 = to_xy(corr["exit_forward_m"], corr["safe_half_width_m"])
    cv2.rectangle(canvas, (c_x1, c_y1), (c_x2, c_y2), (38, 52, 68), -1)
    cv2.rectangle(canvas, (c_x1, c_y1), (c_x2, c_y2), (245, 158, 11), 1)
    for n in NAMES:
        tx, ty, _ = task["formations"][active_target][n]["local_m"]
        cv2.circle(canvas, to_xy(tx, ty), 5, (90, 102, 120), 1, cv2.LINE_AA)
    for n in NAMES:
        lx, ly, _ = geom["local_by_drone"][n]
        pt = to_xy(lx, ly)
        cv2.circle(canvas, pt, 5, colors[n], -1, cv2.LINE_AA)
        cv2.putText(canvas, n[-1], (pt[0] + 6, pt[1] + 4), font, 0.36, colors[n], 1, cv2.LINE_AA)

    # Right panel: XZ (s in [-6, 82], agl in [0, 11.5])
    qx0, qy0, qw, qh, title2 = panels[1]
    cv2.rectangle(canvas, (qx0, qy0), (qx0 + qw, qy0 + qh), (22, 27, 35), -1)
    cv2.rectangle(canvas, (qx0, qy0), (qx0 + qw, qy0 + qh), (52, 62, 78), 1)
    cv2.putText(canvas, title2, (qx0 + 8, qy0 + 18), font, 0.40, (176, 188, 204), 1, cv2.LINE_AA)
    sx2 = (qw - 24) / 88.0
    sz2 = (qh - 36) / 11.5

    def to_xz(s, agl):
        return int(round(qx0 + 12 + (s + 6.0) * sx2)), int(round(qy0 + qh - 10 - agl * sz2))

    # Ground line & overpass concrete block (AGL 5.5..9.9 m across entry..exit)
    g1, g2 = to_xz(-6.0, 0.0), to_xz(82.0, 0.0)
    cv2.line(canvas, g1, g2, (72, 84, 98), 1)
    b1 = to_xz(corr["entry_forward_m"], corr["parapet_top_agl_m"])
    b2 = to_xz(corr["exit_forward_m"], corr["girder_ceiling_agl_m"])
    cv2.rectangle(canvas, b1, b2, (95, 62, 52), -1)
    cv2.rectangle(canvas, b1, b2, (248, 113, 113), 1)
    cv2.putText(canvas, "BRIDGE", (b1[0] + 10, (b1[1] + b2[1]) // 2 + 4), font, 0.36, (254, 202, 202), 1, cv2.LINE_AA)
    for n in NAMES:
        lx, _, lagl = geom["local_by_drone"][n]
        pt = to_xz(lx, lagl)
        cv2.circle(canvas, pt, 5, colors[n], -1, cv2.LINE_AA)
        cv2.putText(canvas, n[-1], (pt[0] + 6, pt[1] + 4), font, 0.36, colors[n], 1, cv2.LINE_AA)


def demo_view(images, task, agents, elapsed, reached_phases, hold_s=0.0):
    """1920x1080 composite: native 720p overview + 4 FPVs + live XY/XZ corridor HUD."""
    canvas = np.full((1080, 1920, 3), [18, 22, 28], np.uint8)
    font = cv2.FONT_HERSHEY_SIMPLEX
    src, dst, _, seg_label = segment_info(elapsed)
    hold_target = task["criteria"]["joint_hold_s"]
    all_done = len(reached_phases) == len(ALL_MILESTONES)
    status_text = (
        f"RECOVERY HOLD  {hold_s:04.2f}s / {hold_target:.1f}s"
        if (all_done and hold_s > 0) else seg_label
    )
    status_color = (52, 211, 153) if (all_done and hold_s > 0) else (255, 209, 102)

    # Top header bar (0..44)
    cv2.rectangle(canvas, (0, 0), (1920, 44), (26, 32, 42), -1)
    cv2.putText(canvas, "SWARM-FLOW  |  L3-4 3D CORRIDOR-CONSTRAINED TRAVERSAL (PRIVILEGED DEMO)",
                (20, 30), font, 0.68, (242, 245, 248), 2, cv2.LINE_AA)
    cv2.putText(canvas, status_text, (1120, 30), font, 0.60, status_color, 2, cv2.LINE_AA)
    cv2.putText(canvas, f"t = {elapsed:05.2f} s", (1750, 30), font, 0.66, (226, 232, 240), 2, cv2.LINE_AA)

    # Left main panel: native 1280x720 overview (x=0..1280, y=44..764)
    overview_img = images["overview"]
    if overview_img.shape[:2] != (720, 1280):
        overview_img = cv2.resize(overview_img, (1280, 720), interpolation=cv2.INTER_AREA)
    canvas[44:764, 0:1280] = overview_img
    cv2.rectangle(canvas, (14, 56), (480, 88), (18, 22, 28), -1)
    cv2.putText(canvas, "OVERVIEW  /  FREEWAY OVERPASS CORRIDOR", (24, 79), font, 0.54, (235, 240, 245), 1, cv2.LINE_AA)

    # Right column: 4 stacked 352x198 FPVs + 288px telemetry strips (y=44..924, 220px per drone)
    cv2.line(canvas, (1280, 44), (1280, 1080), (48, 58, 72), 2)
    drone_rows = (
        ("Drone1", "LEAD / LEFT", (87, 222, 255)),
        ("Drone2", "2ND / INNER-L", (52, 211, 153)),
        ("Drone3", "3RD / INNER-R", (255, 209, 102)),
        ("Drone4", "TAIL / RIGHT", (244, 114, 182)),
    )
    active_target = dst if dst in task["formations"] else "post_corridor_recovery_hold"
    for idx, (name, role, accent) in enumerate(drone_rows):
        y0 = 44 + idx * 220
        cv2.rectangle(canvas, (1280, y0), (1920, y0 + 22), (26, 32, 42), -1)
        cv2.rectangle(canvas, (1280, y0), (1286, y0 + 22), accent, -1)
        cv2.putText(canvas, f"{name}  /  {role}", (1294, y0 + 16), font, 0.46, accent, 1, cv2.LINE_AA)
        fpv = cv2.resize(images[name], (352, 198), interpolation=cv2.INTER_AREA)
        canvas[y0 + 22:y0 + 220, 1280:1632] = fpv
        cv2.rectangle(canvas, (1632, y0 + 22), (1920, y0 + 220), (22, 27, 35), -1)
        m = _agent_metrics(task, name, agents[name], active_target)
        lx, ly, lagl = m["local_pos_m"]
        strip = [
            (f"Fwd S: {lx:+6.2f} m", (226, 232, 240)),
            (f"Lat R: {ly:+6.2f} m", (226, 232, 240)),
            (f"AGL Z: {lagl:6.2f} m", accent),
            (f"Speed: {m['speed_mps']:5.2f} m/s", (203, 213, 225)),
            (f"Slot Err: {m['position_error_m']:4.2f} m", (52, 211, 153) if m["pass"] else (255, 209, 102)),
            (f"Col: {'YES' if agents[name]['collision'] else '0'}  Yaw:{m['yaw_deg']:+5.1f}",
             (248, 113, 113) if agents[name]["collision"] else (176, 188, 204)),
        ]
        for row_i, (txt, col) in enumerate(strip):
            cv2.putText(canvas, txt, (1642, y0 + 48 + row_i * 28), font, 0.44, col, 1, cv2.LINE_AA)

    # Bottom-left panel (x=0..1280, y=764..1080): 6-milestone pills + XY/XZ maps + safety card
    cv2.line(canvas, (0, 764), (1280, 764), (48, 58, 72), 2)
    pill_defs = (
        ("initial_wide_formation", "0. WIDE"),
        ("corridor_adapt_compress", "1. COMPRESS"),
        ("corridor_entry", "2. ENTRY"),
        ("corridor_throat_pass", "3. THROAT"),
        ("corridor_exit", "4. EXIT"),
        ("post_corridor_recovery_hold", "5. RECOVER"),
    )
    pill_w = 202
    for idx, (key, title) in enumerate(pill_defs):
        px = 16 + idx * (pill_w + 8)
        py = 776
        done = key in reached_phases
        active = (not done) and (dst == key)
        bg = (24, 62, 50) if done else ((58, 48, 24) if active else (26, 32, 42))
        border = (52, 211, 153) if done else ((255, 209, 102) if active else (56, 66, 82))
        cv2.rectangle(canvas, (px, py), (px + pill_w, py + 44), bg, -1)
        cv2.rectangle(canvas, (px, py), (px + pill_w, py + 44), border, 2)
        tag = f"OK {reached_phases[key]['t_s']:.1f}s" if done else ("ACTIVE" if active else "WAIT")
        cv2.putText(canvas, title, (px + 8, py + 19), font, 0.44, (240, 244, 248), 1, cv2.LINE_AA)
        cv2.putText(canvas, tag, (px + 8, py + 37), font, 0.40, border, 1, cv2.LINE_AA)

    geom = formation_geometry(task, agents)
    _draw_xy_xz_maps(canvas, task, agents, geom, 16, 832, 660, 234, active_target)

    # Bottom-middle safety & corridor card (x=690..1268, y=832..1066)
    cv2.rectangle(canvas, (690, 832), (1268, 1066), (26, 32, 42), -1)
    cv2.rectangle(canvas, (690, 832), (1268, 836), (87, 222, 255), -1)
    corr = task["corridor"]
    in_corr = any(corr["entry_forward_m"] <= geom["local_by_drone"][n][0] <= corr["exit_forward_m"] for n in NAMES)
    ceil_clr = corr["girder_ceiling_agl_m"] - geom["max_agl_m"]
    wall_clr = corr["physical_half_width_m"] - geom["max_abs_right_m"]
    any_col = any(agents[n]["collision"] for n in NAMES)
    safe_ok = (
        geom["min_pair_m"] >= task["criteria"]["min_separation_m"]
        and geom["downwash_violations"] == 0
        and not any_col
    )
    info_lines = [
        ("CORRIDOR & FORMATION TELEMETRY", (87, 222, 255), 0.52, 2),
        (f"Span Y: {geom['lateral_span_m']:5.2f}m (wide 13.5 / col 0)   Len X: {geom['longitudinal_span_m']:5.2f}m",
         (226, 232, 240), 0.44, 1),
        (f"AGL: [{geom['min_agl_m']:.2f}, {geom['max_agl_m']:.2f}]m   Girder Clr: {ceil_clr:+.2f}m   Wall Clr: {wall_clr:+.2f}m",
         (52, 211, 153) if (not in_corr or ceil_clr >= 1.0) else (248, 113, 113), 0.43, 1),
        (f"Order D1>D2>D3>D4 min gap: {geom['min_order_gap_m']:+.2f}m   In Corridor: {'YES' if in_corr else 'NO'}",
         (203, 213, 225), 0.44, 1),
        (f"Min Sep: {geom['min_pair_m']:.2f}m (>=2.0)  DW Margin: {geom['min_downwash_margin_m']:+.2f}m  Col: {'YES' if any_col else '0'}",
         (52, 211, 153) if safe_ok else (248, 113, 113), 0.44, 1),
    ]
    for idx, (text, col, sc, th) in enumerate(info_lines):
        cv2.putText(canvas, text, (704, 868 + idx * 42), font, sc, col, th, cv2.LINE_AA)

    # Bottom-right summary card (x=1280..1920, y=924..1080)
    cv2.line(canvas, (1280, 924), (1920, 924), (48, 58, 72), 2)
    cv2.rectangle(canvas, (1294, 936), (1906, 1068), (26, 32, 42), -1)
    cv2.rectangle(canvas, (1294, 936), (1906, 940), (52, 211, 153), -1)
    summary = [
        (f"TASK: {task['id']} ({task['level']})  |  {len(reached_phases)}/{len(ALL_MILESTONES)} MILESTONES", (52, 211, 153), 0.50, 2),
        (f"Site: {task['site']['site_id']}  |  Corridor s=[23.5, 59.0]m, Z<=5.5m", (203, 213, 225), 0.42, 1),
        (f"Recovery Hold: {hold_s:.2f}s / {hold_target:.1f}s  |  4 Drones @ 20Hz  |  Cam -18d", status_color, 0.44, 1),
    ]
    for idx, (text, col, sc, th) in enumerate(summary):
        cv2.putText(canvas, text, (1308, 972 + idx * 38), font, sc, col, th, cv2.LINE_AA)
    return canvas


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

    # Settle airborne starting slots and warm up all 5 cameras before Frame 0.
    for step in range(36):
        stamp, agents = observations(client, spawn_origins)
        command(client, task, agents, -2.0)
        if step in (0, 12, 24, 35):
            read_images(sensor, spawn_origins, agents, stamp)
        client.simContinueForTime(STEP)

    corridor_probe = probe_corridor_ue(client, task, work)
    print(
        f"UE corridor probe: ceiling min={corridor_probe['min_measured_ceiling_agl_m']}m, "
        f"unadapted blocked={len(corridor_probe['unadapted_wide_8m_blocked'])}/4, "
        f"adapted hits={corridor_probe['adapted_route_sweep_hits']}",
        flush=True,
    )

    frames = []
    reached_phases = {}
    phase_idx = 0
    hold_since = None
    max_frames = int((TOTAL_MOTION_S + 6.0) * HZ)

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
                initial = {n: _agent_metrics(task, n, agents[n], INITIAL_MILESTONE) for n in NAMES}
                if not all(r["pass"] for r in initial.values()):
                    for n in NAMES:
                        cv2.imwrite(str(work / f"initial-{n}.jpg"), cv2.cvtColor(images[n], cv2.COLOR_RGB2BGR))
                    raise RuntimeError(f"Initial wide formation rejected: {initial}")
                reached_phases[INITIAL_MILESTONE] = {"frame": 0, "t_s": 0.0}

            for n in NAMES:
                if agents[n]["collision"]:
                    raise RuntimeError(f"Collision for {n} at t={t:.2f}s: {agents[n]}")

            if phase_idx < len(PHASE_ORDER):
                pname = PHASE_ORDER[phase_idx]
                pmetrics = {n: _agent_metrics(task, n, agents[n], pname) for n in NAMES}
                if all(m["pass"] for m in pmetrics.values()):
                    reached_phases[pname] = {"frame": index, "t_s": t}
                    phase_idx += 1
                    print(f"Reached milestone {pname} at frame {index} (t={t:.2f}s)", flush=True)

            geom = formation_geometry(task, agents)
            goal_metrics = {n: _agent_metrics(task, n, agents[n], "post_corridor_recovery_hold") for n in NAMES}
            wide_ok = (
                geom["lateral_span_m"] >= task["criteria"]["min_wide_span_m"]
                and geom["min_agl_m"] >= task["criteria"]["min_wide_alt_agl_m"]
            )
            hold_ok = phase_idx == len(PHASE_ORDER) and all(m["pass"] for m in goal_metrics.values()) and wide_ok
            hold_since = (hold_since if hold_since is not None else t) if hold_ok else None
            hold_s = (t - hold_since) if hold_since is not None else 0.0

            images["demo"] = demo_view(images, task, agents, t, reached_phases, hold_s=hold_s)
            for name, image in images.items():
                sinks[name].add(image.tobytes(), stamp, zero, raw_rgb=True)

            command(client, task, agents, t)
            frame = {"frame": index, "simulation_timestamp_ns": stamp, "t_s": t, "agents": agents}
            trajectory.write(json.dumps(frame, allow_nan=False, separators=(",", ":")) + "\n")
            frames.append(frame)

            if index % 80 == 0:
                print(
                    f"Frame {index:4}  sim {t:5.2f}s  milestones {len(reached_phases)}/{len(ALL_MILESTONES)}  "
                    f"span {geom['lateral_span_m']:5.2f}m  agl {geom['mean_agl_m']:4.2f}m  hold {hold_s:4.2f}s",
                    flush=True,
                )
            if hold_since is not None and hold_s >= task["criteria"]["joint_hold_s"] + 0.5:
                break
            client.simContinueForTime(STEP)

    result = evaluate(task, frames)
    write_json(episode / "success.json", result)
    if not result["success"]:
        raise RuntimeError(f"Episode failed. See {episode / 'success.json'}")
    shutil.copy(work / "airsim-settings.json", episode)
    print(
        f"L3-4 PASS: {len(frames)} frames, duration {result['duration_s']:.2f}s, "
        f"hold {result['joint_terminal_hold_s']:.3f}s, min_sep {result['min_separation_m']:.2f}m, "
        f"min_dw {result['min_downwash_margin_m']:.2f}m",
        flush=True,
    )
    return corridor_probe
