"""Privileged SimpleFlight controller, UE pier/corridor probe, and 5-stream episode writer for L1-2."""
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
    CAMERA_HFOV_DEG,
    CAMERA_PITCH_DEG,
    CRUISE_AGL_M,
    INITIAL_RADIAL_DIST_M,
    MILESTONE_ORDER,
    NAMES,
    PIER_LOCAL_M,
    RETREAT_INCREMENT_M,
    TERMINAL_RADIAL_DIST_M,
    UE_ORIGIN_CM,
    body_slot_to_ned,
    evaluate,
    frame_geometry,
    local_to_ned,
    ned_to_local,
    radial_center_ned,
    write_json,
)
from image_capture import ImageCapture
from landmark_framing import quaternion, wrap, xyz
from runtime import CameraRig, VideoSink

HZ = 20
STEP = 1.0 / HZ
MAX_SPEED_MPS = 4.2

T_INIT_HOLD = 0.60
T_RETREAT = 11.50
T_FINAL_HOLD = 3.20
TOTAL_MOTION_S = T_INIT_HOLD + T_RETREAT + T_FINAL_HOLD

STREAM_SIZES = {
    "Drone1": (1280, 720),
    "Drone2": (1280, 720),
    "Drone3": (1280, 720),
    "overview": (1280, 720),
    "demo": (1920, 1080),
}

# Elevated overview inside the open parking-lot corridor, clear of avenue streetlamps (right ~ 7.5 m) and right facade.
OVERVIEW_EYE_LOCAL_M = [-15.0, 18.0, 7.5]
OVERVIEW_LOOK_LOCAL_M = [10.0, 13.72, 3.5]
OVERVIEW_HFOV_DEG = 82.0

UE_SITE_PROBE_SRC = r'''
import json, math, traceback
from pathlib import Path
import unreal as u

def vec(v):
    return [float(v.x), float(v.y), float(v.z)]

def run(req_path):
    req = json.loads(Path(req_path).read_text(encoding="utf-8"))
    try:
        w = u.find_object(None, "/Game/Map/Big_City_LVL.Big_City_LVL")
        if w is None:
            raise RuntimeError("Could not find Big_City_LVL")
        pawns = u.GameplayStatics.get_all_actors_of_class(w, u.Pawn)
        own = [p for p in pawns if p.get_name() in req["ignore_pawns"]]
        origin = req["ue_origin_cm"]
        hx, hy = req["home_xy"]
        gz = req["gz"]
        rad = math.radians(req["heading_deg"])
        cf, sf = math.cos(rad), math.sin(rad)

        def loc_to_ue(fwd, right, agl):
            wx = hx + fwd * cf - right * sf
            wy = hy + fwd * sf + right * cf
            wz = gz - agl
            return u.Vector(origin[0] + wx * 100.0, origin[1] + wy * 100.0, origin[2] - wz * 100.0)

        def line_trace(a, b):
            h = u.SystemLibrary.line_trace_single(
                w, a, b, u.TraceTypeQuery.ECC_VISIBILITY, True, own, u.DrawDebugTrace.NONE, False
            )
            if not h:
                return None
            d = h.to_dict()
            act = d.get("hit_actor")
            ip = d["impact_point"]
            return {
                "actor": act.get_actor_label() if act else None,
                "ned": [(ip.x - origin[0]) / 100.0, (ip.y - origin[1]) / 100.0, -(ip.z - origin[2]) / 100.0],
            }

        def sphere_trace(a, b, radius_cm):
            h = u.SystemLibrary.sphere_trace_single(
                w, a, b, float(radius_cm), u.TraceTypeQuery.ECC_VISIBILITY, True, own, u.DrawDebugTrace.NONE, False
            )
            if not h:
                return None
            d = h.to_dict()
            act = d.get("hit_actor")
            ip = d["impact_point"]
            return {
                "actor": act.get_actor_label() if act else None,
                "ned": [(ip.x - origin[0]) / 100.0, (ip.y - origin[1]) / 100.0, -(ip.z - origin[2]) / 100.0],
            }

        ps, pr = req["pier_local_sr"]
        pier_radial = []
        for deg in range(0, 360, 45):
            ar = math.radians(deg)
            h = line_trace(loc_to_ue(ps + 4.0 * math.cos(ar), pr + 4.0 * math.sin(ar), 3.5),
                           loc_to_ue(ps, pr, 3.5))
            pier_radial.append({"deg": deg, "hit": h})

        ground_zs = []
        for s in (-4.0, 0.0, 4.0, 8.0, 12.0, 15.0):
            for r in (pr - 2.2, pr, pr + 2.2):
                hg = line_trace(loc_to_ue(s, r, 10.0), loc_to_ue(s, r, -2.0))
                if hg:
                    ground_zs.append(hg["ned"][2])
        mean_gz = sum(ground_zs) / len(ground_zs)

        corridor_hits = []
        for r in (pr - 2.2, pr, pr + 2.2):
            hc = sphere_trace(loc_to_ue(-3.5, r, req["cruise_agl_m"]),
                              loc_to_ue(15.5, r, req["cruise_agl_m"]), 100.0)
            if hc:
                corridor_hits.append({"right": r, "hit": hc})

        eye_s, eye_r, eye_z = req["overview_eye_local"]
        overview_los_hits = []
        for pt_name, (ls, lr, lz) in (("start", (13.03, pr, 3.5)), ("end", (-1.97, pr, 3.5)), ("pier", (ps - 1.4, pr, 3.5))):
            hl = line_trace(loc_to_ue(eye_s, eye_r, eye_z), loc_to_ue(ls, lr, lz))
            if hl and pt_name != "pier":
                overview_los_hits.append({"target": pt_name, "hit": hl})

        ans = {
            "stamp": req["stamp"],
            "pier_radial_hits": pier_radial,
            "ground_z_samples": len(ground_zs),
            "measured_ground_z_ned_m": mean_gz,
            "corridor_hits": corridor_hits,
            "overview_los_hits": overview_los_hits,
        }
    except Exception:
        ans = {"stamp": req["stamp"], "error": traceback.format_exc()}
    p = Path(req["response"])
    tmp = p.with_suffix(".tmp")
    tmp.write_text(json.dumps(ans, indent=2), encoding="utf-8")
    tmp.replace(p)
'''


def _min_jerk(u):
    u = min(1.0, max(0.0, u))
    return u * u * u * (10.0 - 15.0 * u + 6.0 * u * u)


def trajectory_state_at(t):
    """Return (radial_dist_m, segment_label, active_milestone) at simulation time t."""
    if t <= T_INIT_HOLD:
        return INITIAL_RADIAL_DIST_M, f"0. INITIAL LINE ABREAST ({INITIAL_RADIAL_DIST_M:.1f}m)", "initial_formation"
    t1 = T_INIT_HOLD + T_RETREAT
    if t <= t1:
        blend = _min_jerk((t - T_INIT_HOLD) / T_RETREAT)
        d = INITIAL_RADIAL_DIST_M + blend * RETREAT_INCREMENT_M
        inc = d - INITIAL_RADIAL_DIST_M
        ms = "radial_retreat_progress" if inc < 0.96 * RETREAT_INCREMENT_M else "retreat_distance_reached"
        return d, f"1. RADIAL RETREAT (+{inc:04.1f}m / +{RETREAT_INCREMENT_M:.1f}m)", ms
    return TERMINAL_RADIAL_DIST_M, f"2. TERMINAL HOLD ({TERMINAL_RADIAL_DIST_M:.1f}m)", "terminal_retreat_hold"


def reference_pose(task, name, t):
    """Smooth 3D NED reference position and pier-facing yaw (deg) for drone `name` at time `t`."""
    d, _, _ = trajectory_state_at(t)
    target_2d = task["target"]["target_2d_ned_m"]
    u_retreat = task["site"]["retreat_unit_xy"]
    ground_z = task["site"]["ground_z_ned_m"]
    agl_m = task["parameters"]["cruise_agl_m"]
    yaw_deg = float(task["site"]["heading_deg"])
    center = radial_center_ned(target_2d, u_retreat, ground_z, d, agl_m=agl_m)
    pos = body_slot_to_ned(center, yaw_deg, task["formation"]["slots_body_m"][name])
    return np.array(pos, dtype=float), yaw_deg


def reference(task, name, t):
    pos, _ = reference_pose(task, name, t)
    return pos


def probe_site_ue(client, task, work):
    """Run live UE ray/sphere trace verifying bridge pier, ground height, and retreat corridor."""
    mod = work / "ue_site_probe_mod.py"
    runner = work / "ue_site_probe_run.py"
    req_path = work / "ue_site_probe_req.json"
    res_path = work / "ue_site_probe_res.json"
    mod.write_text(UE_SITE_PROBE_SRC, encoding="utf-8")
    runner.write_text(
        f"import sys\nsys.path.insert(0, {str(work)!r})\nfrom ue_site_probe_mod import run\nrun({str(req_path)!r})\n",
        encoding="utf-8",
    )
    write_json(req_path, {
        "stamp": 1,
        "response": str(res_path),
        "ue_origin_cm": UE_ORIGIN_CM,
        "home_xy": task["site"]["home_xy_ned_m"],
        "gz": task["site"]["ground_z_ned_m"],
        "heading_deg": task["site"]["heading_deg"],
        "pier_local_sr": PIER_LOCAL_M[:2],
        "cruise_agl_m": CRUISE_AGL_M,
        "overview_eye_local": OVERVIEW_EYE_LOCAL_M,
        "ignore_pawns": list(NAMES),
    })
    if not client.simRunConsoleCommand(f'py "{runner}"'):
        raise RuntimeError("UE rejected L1-2 site clearance probe")
    deadline = time.monotonic() + 30.0
    while time.monotonic() < deadline:
        if res_path.is_file():
            res = json.loads(res_path.read_text(encoding="utf-8"))
            if res.get("stamp") == 1:
                break
        time.sleep(0.05)
    else:
        raise TimeoutError("UE L1-2 site probe timed out")
    if "error" in res:
        raise RuntimeError(f"UE L1-2 site probe failed: {res['error']}")
    if sum(1 for row in res["pier_radial_hits"] if row["hit"] is not None) < 6:
        raise RuntimeError(f"Bridge pier geometry incomplete: {res['pier_radial_hits']}")
    if res["corridor_hits"]:
        raise RuntimeError(f"Retreat corridor obstructed: {res['corridor_hits']}")
    if res["overview_los_hits"]:
        raise RuntimeError(f"Overview camera line of sight obstructed: {res['overview_los_hits']}")
    return res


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


def command(client, task, agents, t):
    eps = 0.005
    for name, state in agents.items():
        target, yaw = reference_pose(task, name, t)
        nxt, _ = reference_pose(task, name, t + eps)
        prv, _ = reference_pose(task, name, max(0.0, t - eps))
        denom = (t + eps) - max(0.0, t - eps)
        feedforward = (nxt - prv) / denom if denom > 0 else np.zeros(3, dtype=float)
        pos = np.array(state["position_world_ned_m"], dtype=float)
        vel = np.array(state["velocity_world_ned_mps"], dtype=float)
        delta = target - pos
        velocity = feedforward + 2.00 * delta - 0.30 * (vel - feedforward)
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
        client.simSetCameraFov("0", CAMERA_HFOV_DEG, vehicle_name=n)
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
                "mount_pitch_deg": CAMERA_PITCH_DEG,
                "hfov_deg": CAMERA_HFOV_DEG,
                "size_px": [response.width, response.height],
                "simulation_timestamp_ns": response.time_stamp,
            }
    return images


def _draw_retreat_minimap(canvas, task, agents, trail_xy, x0, y0, w, h):
    """Draw live top-down XY radial retreat corridor, bridge pier, axis line, and 3-drone formation."""
    cv2.rectangle(canvas, (x0, y0), (x0 + w, y0 + h), (22, 27, 35), -1)
    cv2.rectangle(canvas, (x0, y0), (x0 + w, y0 + h), (52, 62, 78), 1)
    font = cv2.FONT_HERSHEY_SIMPLEX
    cv2.putText(canvas, "TOP-DOWN XY RADIAL RETREAT (PIER -> INIT -> -15m)", (x0 + 10, y0 + 19), font, 0.41,
                (176, 188, 204), 1, cv2.LINE_AA)

    pad_l, pad_r, pad_t, pad_b = 18, 18, 28, 16
    # Site local s in [-5.0, +26.0] (31 m) horizontal on minimap; right in [8.5, 19.0] (10.5 m) vertical.
    pr = PIER_LOCAL_M[1]
    scale = min((w - pad_l - pad_r) / 31.0, (h - pad_t - pad_b) / 10.5)
    ox = x0 + pad_l + 5.0 * scale
    oy = y0 + pad_t + 5.25 * scale

    def to_px(ls, lr):
        return int(round(ox + ls * scale)), int(round(oy + (lr - pr) * scale))

    for ls, lbl in ((-1.97, "GOAL -15m"), (13.03, "INIT 10m"), (23.03, "PIER")):
        px, _ = to_px(ls, pr)
        cv2.line(canvas, (px, y0 + pad_t), (px, y0 + h - pad_b), (38, 46, 58), 1)
        cv2.putText(canvas, lbl, (px - 24, y0 + h - 4), font, 0.34, (125, 138, 156), 1, cv2.LINE_AA)

    # Radial axis ray from pier through initial & terminal centers
    p_pier = to_px(23.03, pr)
    p_end = to_px(-3.5, pr)
    cv2.line(canvas, p_pier, p_end, (87, 222, 255), 1, cv2.LINE_AA)

    # Concentric standoff arcs at 10m and 25m
    cv2.circle(canvas, p_pier, int(round(INITIAL_RADIAL_DIST_M * scale)), (72, 84, 102), 1, cv2.LINE_AA)
    cv2.circle(canvas, p_pier, int(round(TERMINAL_RADIAL_DIST_M * scale)), (72, 84, 102), 1, cv2.LINE_AA)

    # Bridge pier cylinder footprint
    pier_r_px = max(6, int(round(task["target"]["pier_radius_m"] * scale)))
    cv2.circle(canvas, p_pier, pier_r_px, (239, 68, 68), -1, cv2.LINE_AA)
    cv2.circle(canvas, p_pier, pier_r_px + 2, (254, 202, 202), 1, cv2.LINE_AA)

    # Centroid trail
    if len(trail_xy) >= 2:
        pts = []
        for wx, wy in trail_xy:
            ls, lr, _ = ned_to_local(task["site"], [wx, wy, 0.0])
            pts.append(to_px(ls, lr))
        cv2.polylines(canvas, [np.array(pts, dtype=np.int32)], False, (56, 189, 248), 2, cv2.LINE_AA)

    # Live 3-drone formation
    colors = {"Drone1": (87, 222, 255), "Drone2": (52, 211, 153), "Drone3": (255, 209, 102)}
    live_pts = []
    for n in NAMES:
        ls, lr, _ = ned_to_local(task["site"], agents[n]["position_world_ned_m"])
        live_pts.append(to_px(ls, lr))
    cv2.polylines(canvas, [np.array(live_pts, dtype=np.int32)], False, (203, 213, 225), 2, cv2.LINE_AA)
    for n, pt in zip(NAMES, live_pts):
        cv2.circle(canvas, pt, 5, colors[n], -1, cv2.LINE_AA)
        cv2.putText(canvas, n[-1], (pt[0] + 7, pt[1] + 4), font, 0.39, colors[n], 1, cv2.LINE_AA)


def demo_view(images, task, agents, elapsed, reached_milestones, *,
              initial_dist_m=None, retreat_unit_xy=None, hold_s=0.0, trail_xy=(), active_milestone=""):
    """4-panel 1920x1080 RGB composite: native 720p overview + 3x 480x270 FPVs + live L1-2 HUD."""
    canvas = np.full((1080, 1920, 3), [18, 22, 28], np.uint8)
    font = cv2.FONT_HERSHEY_SIMPLEX
    geom = frame_geometry(task, agents, initial_dist_m=initial_dist_m, retreat_unit_xy=retreat_unit_xy)
    _, seg_label, traj_ms = trajectory_state_at(elapsed)
    banner_ms = active_milestone or traj_ms
    hold_target = task["criteria"]["joint_hold_s"]
    all_done = len(reached_milestones) == len(MILESTONE_ORDER)
    if all_done and hold_s > 0.0:
        status_text = f"HOLD PASSED  {hold_s:04.2f}s / {hold_target:.1f}s"
        status_color = (52, 211, 153)
    elif "retreat_distance_reached" in reached_milestones and hold_s > 0.0:
        status_text = f"TERMINAL HOLD  {hold_s:04.2f}s / {hold_target:.1f}s"
        status_color = (52, 211, 153)
    elif traj_ms in ("radial_retreat_progress", "retreat_distance_reached"):
        status_text = f"1. RADIAL RETREAT (+{geom['retreat_increment_m']:04.1f}m / +{RETREAT_INCREMENT_M:.1f}m)"
        status_color = (255, 209, 102)
    else:
        status_text = seg_label
        status_color = (255, 209, 102)

    # Top header bar (0..44)
    cv2.rectangle(canvas, (0, 0), (1920, 44), (26, 32, 42), -1)
    cv2.putText(canvas, "COFLY-S BENCH  |  L1-2 BRIDGE PIER RADIAL RETREAT (3-DRONE LINE ABREAST)",
                (20, 30), font, 0.66, (242, 245, 248), 2, cv2.LINE_AA)
    cv2.putText(canvas, status_text, (1175, 30), font, 0.62, status_color, 2, cv2.LINE_AA)
    cv2.putText(canvas, f"t = {elapsed:05.2f} s", (1745, 30), font, 0.66, (226, 232, 240), 2, cv2.LINE_AA)

    # Left main panel: native 1280x720 overview (x=0..1280, y=44..764)
    overview_img = images["overview"]
    if overview_img.shape[:2] != (720, 1280):
        overview_img = cv2.resize(overview_img, (1280, 720), interpolation=cv2.INTER_AREA)
    canvas[44:764, 0:1280] = overview_img
    cv2.rectangle(canvas, (14, 56), (485, 88), (18, 22, 28), -1)
    cv2.putText(canvas, "OVERVIEW  /  BRIDGE PIER RADIAL RETREAT", (24, 79), font, 0.54,
                (235, 240, 245), 1, cv2.LINE_AA)

    # Right column: 3 stacked 480x270 FPVs + 160x270 telemetry strips (y=44..932)
    cv2.line(canvas, (1280, 44), (1280, 1080), (48, 58, 72), 2)
    t2d = task["target"]["target_2d_ned_m"]
    drone_rows = (
        ("Drone1", "LEFT WING", 44, (87, 222, 255)),
        ("Drone2", "CENTER", 340, (52, 211, 153)),
        ("Drone3", "RIGHT WING", 636, (255, 209, 102)),
    )
    for name, role, y0, accent in drone_rows:
        cv2.rectangle(canvas, (1280, y0), (1920, y0 + 26), (26, 32, 42), -1)
        cv2.rectangle(canvas, (1280, y0), (1286, y0 + 26), accent, -1)
        cv2.putText(canvas, f"{name}  /  {role} (FPV {int(CAMERA_PITCH_DEG)}d)", (1296, y0 + 19),
                    font, 0.50, accent, 1, cv2.LINE_AA)
        fpv = cv2.resize(images[name], (480, 270), interpolation=cv2.INTER_AREA)
        canvas[y0 + 26:y0 + 296, 1280:1760] = fpv

        cv2.rectangle(canvas, (1760, y0 + 26), (1920, y0 + 296), (22, 27, 35), -1)
        pos = agents[name]["position_world_ned_m"]
        d_pier = math.hypot(pos[0] - t2d[0], pos[1] - t2d[1])
        agl = geom["agls_m"][name]
        serr = geom["slot_errors_m"][name]
        yerr = geom["heading_errors_deg"][name]
        spd = geom["speeds_mps"][name]
        seen = geom["target_in_frame"][name]
        col_flag = agents[name]["collision"] and agl > task["criteria"]["ground_contact_margin_m"]
        strip = [
            (f"D_pier:{d_pier:5.2f}m", (226, 232, 240)),
            (f"AGL:{agl:5.2f}m", accent),
            (f"Spd:{spd:4.2f}m/s", (203, 213, 225)),
            (f"Slot:{serr:4.2f}m", (52, 211, 153) if serr <= 0.45 else (255, 209, 102)),
            (f"YawE:{yerr:4.1f}d", (52, 211, 153) if yerr <= 12.0 else (255, 209, 102)),
            (f"Pier:{'IN' if seen else 'OUT'}", (52, 211, 153) if seen else (248, 113, 113)),
            (f"Col:{'YES' if col_flag else '0'}", (248, 113, 113) if col_flag else (52, 211, 153)),
        ]
        for idx, (txt, col) in enumerate(strip):
            cv2.putText(canvas, txt, (1768, y0 + 58 + idx * 34), font, 0.44, col, 1, cv2.LINE_AA)

    # Bottom-left panel (x=0..1280, y=764..1080): 4 milestones + XY mini-map + retreat telemetry
    cv2.line(canvas, (0, 764), (1280, 764), (48, 58, 72), 2)
    pill_specs = (
        ("initial_formation", "1. INITIAL (10.0m)"),
        ("radial_retreat_progress", "2. RADIAL RETREAT"),
        ("retreat_distance_reached", "3. TARGET (+15.0m)"),
        ("terminal_retreat_hold", "4. HOLD (2.0s)"),
    )
    pill_w = 298
    for idx, (key, title) in enumerate(pill_specs):
        px = 18 + idx * (pill_w + 14)
        py = 778
        done = key in reached_milestones
        active = (not done) and (banner_ms == key)
        bg = (24, 62, 50) if done else ((58, 48, 24) if active else (26, 32, 42))
        border = (52, 211, 153) if done else ((255, 209, 102) if active else (56, 66, 82))
        cv2.rectangle(canvas, (px, py), (px + pill_w, py + 48), bg, -1)
        cv2.rectangle(canvas, (px, py), (px + pill_w, py + 48), border, 2)
        tag = f"OK {reached_milestones[key]['t_s']:.2f}s" if done else ("ACTIVE" if active else "WAIT")
        cv2.putText(canvas, title, (px + 10, py + 21), font, 0.46, (240, 244, 248), 1, cv2.LINE_AA)
        cv2.putText(canvas, tag, (px + 10, py + 40), font, 0.41, border, 1, cv2.LINE_AA)

    _draw_retreat_minimap(canvas, task, agents, trail_xy, 18, 838, 480, 226)

    # Telemetry card (x=514..1264, y=838..1064)
    cv2.rectangle(canvas, (514, 838), (1264, 1064), (26, 32, 42), -1)
    cv2.rectangle(canvas, (514, 838), (1264, 842), (87, 222, 255), -1)
    airborne_col = any(
        agents[n]["collision"] and geom["agls_m"][n] > task["criteria"]["ground_contact_margin_m"]
        for n in NAMES
    )
    info_lines = [
        ("RADIAL RETREAT & FORMATION TELEMETRY (OBSERVED)", (87, 222, 255), 0.54, 2),
        (f"Pier Dist: {geom['radial_dist_m']:5.2f} m  |  Delta d: {geom['retreat_increment_m']:+5.2f} / +{RETREAT_INCREMENT_M:.1f} m",
         (226, 232, 240), 0.46, 1),
        (f"Cross-Track Axis Err: {geom['cross_track_error_m']:4.2f} m (<=0.45)  |  3D Axis Err: {geom['axis_deviation_3d_m']:4.2f} m",
         (52, 211, 153) if geom["cross_track_error_m"] <= 0.45 else (248, 113, 113), 0.45, 1),
        (f"Slot Err: {geom['max_slot_error_m']:4.2f} m (<=0.45)  |  D1-D2 {geom['pairwise_m']['Drone1-Drone2']:.2f}m  D2-D3 {geom['pairwise_m']['Drone2-Drone3']:.2f}m",
         (226, 232, 240), 0.44, 1),
        (f"Min Sep: {geom['min_pair_m']:.2f} m (>=2.0)  |  Pier in 3 FPVs: {'YES' if geom['all_target_in_frame'] else 'NO'}  |  Col: {'YES' if airborne_col else '0'}",
         (52, 211, 153) if (geom["min_pair_m"] >= 2.0 and not airborne_col) else (248, 113, 113), 0.44, 1),
    ]
    for idx, (text, col, scale, thick) in enumerate(info_lines):
        cv2.putText(canvas, text, (530, 874 + idx * 41), font, scale, col, thick, cv2.LINE_AA)

    # Bottom-right summary card (x=1280..1920, y=932..1080)
    cv2.line(canvas, (1280, 932), (1920, 932), (48, 58, 72), 2)
    cv2.rectangle(canvas, (1296, 944), (1904, 1066), (26, 32, 42), -1)
    cv2.rectangle(canvas, (1296, 944), (1904, 948), (52, 211, 153), -1)
    summary = [
        (f"TASK: {task['id']} (L1)  |  {len(reached_milestones)}/{len(MILESTONE_ORDER)} MILESTONES PASSED",
         (52, 211, 153), 0.52, 2),
        (f"Target: {task['target']['label']} ({t2d[0]:.2f}, {t2d[1]:.2f})  |  Gnd Z: {task['site']['ground_z_ned_m']:.2f}m",
         (203, 213, 225), 0.43, 1),
        (f"Terminal Hold: {hold_s:.2f}s / {hold_target:.1f}s  |  3 Drones Line Abreast  |  UE 5.8.3",
         status_color, 0.45, 1),
    ]
    for idx, (text, col, scale, thick) in enumerate(summary):
        cv2.putText(canvas, text, (1310, 976 + idx * 36), font, scale, col, thick, cv2.LINE_AA)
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

    # Settle airborne initial formation and warm up all 4 camera pipelines before Frame 0.
    for step in range(36):
        stamp, agents = observations(client, spawn_origins)
        command(client, task, agents, 0.0)
        if step in (0, 12, 24, 35):
            read_images(sensor, spawn_origins, agents, stamp)
        client.simContinueForTime(STEP)

    site_probe = probe_site_ue(client, task, work)
    write_json(episode / "scene_probe.json", site_probe)

    frames = []
    reached_milestones = {}
    trail_xy = []
    cur_hold_start_ns = None
    d0_live = None
    u_retreat_live = None
    target_2d = task["target"]["target_2d_ned_m"]
    c = task["criteria"]
    target_delta = task["parameters"]["retreat_increment_m"]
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
                c0_xy = [sum(agents[n]["position_world_ned_m"][k] for n in NAMES) / len(NAMES) for k in range(2)]
                d0_live = math.hypot(c0_xy[0] - target_2d[0], c0_xy[1] - target_2d[1])
                u_retreat_live = [(c0_xy[0] - target_2d[0]) / d0_live, (c0_xy[1] - target_2d[1]) / d0_live]
            t = (stamp - zero) / 1e9
            images = read_images(sensor, spawn_origins, agents, stamp)

            for n in NAMES:
                if agents[n]["collision"]:
                    raise RuntimeError(f"Collision for {n} at t={t:.2f}s: {agents[n]}")

            geom = frame_geometry(task, agents, initial_dist_m=d0_live, retreat_unit_xy=u_retreat_live)
            trail_xy.append(geom["centroid_ned_m"][:2])

            axis_ok = (
                geom["cross_track_error_m"] <= c["max_cross_track_error_m"]
                and geom["max_agl_error_m"] <= c["max_alt_error_m"]
                and geom["axis_deviation_3d_m"] <= c["max_axis_deviation_3d_m"]
            )
            form_ok = (
                geom["max_slot_error_m"] <= c["max_slot_error_m"]
                and geom["max_spacing_error_m"] <= c["max_spacing_error_m"]
                and geom["max_heading_error_deg"] <= c["heading_error_deg"]
            )
            dist_reached_now = (
                abs(geom["retreat_increment_m"] - target_delta) <= c["retreat_dist_error_m"]
                and abs(geom["retreat_along_axis_m"] - target_delta) <= c["retreat_dist_error_m"]
            )

            if index == 0:
                if (
                    abs(d0_live - task["parameters"]["initial_radial_dist_m"]) > c["initial_dist_error_m"]
                    or geom["max_slot_error_m"] > c["initial_slot_error_m"]
                    or geom["max_agl_error_m"] > c["initial_agl_error_m"]
                    or geom["max_speed_mps"] > c["initial_speed_mps"]
                ):
                    for n in NAMES:
                        cv2.imwrite(str(work / f"initial-{n}.jpg"), cv2.cvtColor(images[n], cv2.COLOR_RGB2BGR))
                    raise RuntimeError(f"Initial formation rejected at frame 0: {geom}")
                reached_milestones["initial_formation"] = {"frame": 0, "t_s": 0.0}

            if "initial_formation" in reached_milestones and "radial_retreat_progress" not in reached_milestones:
                if geom["retreat_along_axis_m"] >= c["progress_halfway_m"] and axis_ok and form_ok:
                    reached_milestones["radial_retreat_progress"] = {"frame": index, "t_s": t}

            if "radial_retreat_progress" in reached_milestones and "retreat_distance_reached" not in reached_milestones:
                if dist_reached_now and axis_ok and form_ok:
                    reached_milestones["retreat_distance_reached"] = {"frame": index, "t_s": t}

            hold_s = 0.0
            if (
                "retreat_distance_reached" in reached_milestones
                and dist_reached_now
                and axis_ok
                and form_ok
                and geom["max_speed_mps"] <= c["max_hold_speed_mps"]
            ):
                if cur_hold_start_ns is None:
                    cur_hold_start_ns = stamp
                hold_s = (stamp - cur_hold_start_ns) / 1e9
                if "terminal_retreat_hold" not in reached_milestones and hold_s >= c["joint_hold_s"]:
                    reached_milestones["terminal_retreat_hold"] = {"frame": index, "t_s": t}
            else:
                cur_hold_start_ns = None

            images["demo"] = demo_view(
                images,
                task,
                agents,
                t,
                reached_milestones,
                initial_dist_m=d0_live,
                retreat_unit_xy=u_retreat_live,
                hold_s=hold_s,
                trail_xy=trail_xy,
                active_milestone=trajectory_state_at(t)[2],
            )
            for name, image in images.items():
                sinks[name].add(image.tobytes(), stamp, zero, raw_rgb=True)

            command(client, task, agents, t)
            record = {"frame": index, "simulation_timestamp_ns": stamp, "t_s": t, "agents": agents}
            frames.append(record)
            trajectory.write(json.dumps(record, ensure_ascii=False, allow_nan=False) + "\n")

            if "terminal_retreat_hold" in reached_milestones and hold_s >= c["joint_hold_s"] + 0.40:
                break
            client.simContinueForTime(STEP)

    result = evaluate(task, frames)
    write_json(episode / "success.json", result)
    if not result["success"]:
        failed = episode.parent / "failed-episode"
        if failed.exists():
            shutil.rmtree(failed)
        episode.rename(failed)
        raise RuntimeError(f"Episode failed scoring: {json.dumps(result, ensure_ascii=False)}")
    return site_probe
