"""Closed-loop SimpleFlight controller, 3D beacon spawner, 4-drone sensor capture, and 1080p HUD for CoFly-S L2-7."""
from contextlib import ExitStack
import json
import math
from pathlib import Path
import subprocess
import sys
import time

try:
    import cosysairsim as air
except ImportError:  # Offline evaluation/test environment without AirSim
    air = None

import cv2
import numpy as np

from evaluator import (
    BENCH_DIR,
    DATA,
    NAMES,
    PHASE_ORDER,
    body_slot_to_ned,
    evaluate,
    frame_geometry,
    load_task_spec,
    write_json,
)

_SERVICE_DIR = DATA / "service"
if _SERVICE_DIR.is_dir() and str(_SERVICE_DIR) not in sys.path:
    sys.path.insert(0, str(_SERVICE_DIR))

try:
    from image_capture import ImageCapture  # noqa: E402
    from runtime import CameraRig, VideoSink  # noqa: E402
except ImportError:
    ImageCapture = None
    CameraRig = None
    VideoSink = None

from landmark_framing import quaternion, xyz  # noqa: E402

HZ = 20
STEP = 1.0 / HZ
MAX_SPEED_MPS = 8.0

# Piecewise timeline (seconds)
T_INIT_HOLD = 0.60
T_PRE_FAULT_CRUISE = 5.00
T_PRE_FAULT_SETTLE = 0.60
T_DROP_S = T_INIT_HOLD + T_PRE_FAULT_CRUISE + T_PRE_FAULT_SETTLE  # 6.20 s
T_RECONFIG = 4.40
T_ARCH_APPROACH = 2.80
T_ARCH_HOLD = 2.60
T_GOAL_TRANSIT = 8.50
T_GOAL_HOLD = 3.00
TOTAL_MOTION_S = T_DROP_S + T_RECONFIG + T_ARCH_APPROACH + T_ARCH_HOLD + T_GOAL_TRANSIT + T_GOAL_HOLD

# Safe corridor-exit timeline for the nominal dropout drone after T_DROP_S
T_PARK_CLIMB_DELAY = 0.15
T_PARK_EXIT_DUR = 4.20

STREAM_SIZES = {
    "Drone1": (1280, 720),
    "Drone2": (1280, 720),
    "Drone3": (1280, 720),
    "Drone4": (1280, 720),
    "overview": (1280, 720),
    "demo": (1920, 1080),
}

DRONE_COLORS_RGB = {
    "Drone1": (87, 222, 255),   # Cyan-Blue (Lead / Arch Takeover)
    "Drone2": (52, 211, 153),   # Emerald (Left Wing)
    "Drone3": (255, 209, 102),  # Amber (Right Wing)
    "Drone4": (248, 113, 113),  # Coral-Red (Nominal Dropout)
}

UE_PAINT_BEACONS_SOURCE = r'''
import json, traceback
from pathlib import Path
import unreal as u

def run(req_path):
    req = json.loads(Path(req_path).read_text())
    try:
        w = u.find_object(None, "/Game/SwarmFlow/Field/Canyon.Canyon")
        if not w:
            raise RuntimeError("Canyon world not loaded")

        def make_mat(candidates, rgb):
            for path in candidates:
                try:
                    mat = u.load_asset(path)
                    if mat:
                        return mat, path
                except Exception:
                    pass
            base = u.load_asset("/Engine/BasicShapes/BasicShapeMaterial")
            if base:
                dyn = u.MaterialLibrary.create_dynamic_material_instance(w, base)
                if dyn:
                    col = u.LinearColor(*rgb, 1.0)
                    dyn.set_vector_parameter_value("Color", col)
                    dyn.set_vector_parameter_value("BaseColor", col)
                    return dyn, f"DynamicBasicShape({rgb})"
            raise RuntimeError("No material available")

        m_base, base_src = make_mat([], [0.12, 0.13, 0.15])
        m_yellow, yellow_src = make_mat([], [0.98, 0.80, 0.04])
        m_red, red_src = make_mat(
            ["/Game/SwarmFlow/Field/Materials/M_SignalRed", "/Game/SceneDressing/SpawnJunctionPair/M_JunctionRed"],
            [0.94, 0.10, 0.04],
        )

        painted = {}
        targets = set(req["actors"])
        for a in u.GameplayStatics.get_all_actors_of_class(w, u.Actor):
            nm = a.get_name()
            lbl = a.get_actor_label() if hasattr(a, "get_actor_label") else ""
            tags = [str(t) for t in getattr(a, "tags", [])]
            hit = next((t for t in targets if t in {nm, lbl, *tags}), None)
            if not hit:
                continue
            smcs = list(a.get_components_by_class(u.StaticMeshComponent))
            if not smcs:
                continue
            if "Head" in hit:
                smcs[0].set_material(0, m_red)
                painted[hit] = red_src
            elif "Pylon" in hit or "Band" in hit:
                smcs[0].set_material(0, m_yellow)
                painted[hit] = yellow_src
            else:
                smcs[0].set_material(0, m_base)
                painted[hit] = base_src

        ans = {"stamp": req["stamp"], "painted": painted}
    except Exception:
        ans = {"stamp": req["stamp"], "error": traceback.format_exc()}
    p = Path(req["response"])
    tmp = p.with_suffix(".tmp")
    tmp.write_text(json.dumps(ans, indent=2))
    tmp.replace(p)
'''


def _run_ue_python(client, work, tag, source, payload, timeout_s=30.0):
    mod = work / f"{tag}_mod.py"
    runner = work / f"{tag}_run.py"
    req_path = work / f"{tag}_req.json"
    res_path = work / f"{tag}_res.json"
    res_path.unlink(missing_ok=True)
    mod.write_text(source, encoding="utf-8")
    runner.write_text(
        f"import sys\nsys.path.insert(0, {str(work)!r})\nfrom {tag}_mod import run\nrun({str(req_path)!r})\n",
        encoding="utf-8",
    )
    req_data = dict(payload)
    req_data["stamp"] = int(time.time() * 1000)
    req_data["response"] = str(res_path)
    write_json(req_path, req_data)
    if not client.simRunConsoleCommand(f'py "{runner}"'):
        raise RuntimeError(f"UE rejected python command for {tag}")
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        if res_path.is_file():
            res = json.loads(res_path.read_text(encoding="utf-8"))
            if res.get("stamp") == req_data["stamp"]:
                break
        time.sleep(0.05)
    else:
        raise TimeoutError(f"UE python command {tag} timed out")
    if "error" in res:
        raise RuntimeError(f"UE {tag} error: {res['error']}")
    return res


def spawn_flanking_beacons(client, task, work):
    """Spawn two high-contrast 3D red-yellow beacon towers flanking the upstream StoneArch approach."""
    assets = set(client.simListAssets())
    asset_name = next((a for a in ("DynamicBlockBeacon", "1M_Cube", "Cube") if a in assets), None)
    if asset_name is None:
        raise RuntimeError(f"No cube/beacon static mesh asset found in AirSim registry (sample: {sorted(assets)[:15]})")

    existing = set(client.simListSceneObjects())
    for b_id in ("Beacon_Right", "Beacon_Left"):
        for cand in task["landmarks"][b_id]["actor_names"]:
            if cand in existing:
                client.simDestroyObject(cand)

    spawned = []
    q_id = air.Quaternionr(0.0, 0.0, 0.0, 1.0)
    for b_id, tag in (("Beacon_Right", "R"), ("Beacon_Left", "L")):
        lm = task["landmarks"][b_id]
        bx, by = float(lm["world_ned_m"][0]), float(lm["world_ned_m"][1])
        gz = float(lm["ground_z_ned_m"])
        parts = (
            (f"L2_7_Beacon_{tag}_Base", [bx, by, gz - 0.10], [1.80, 1.80, 1.20]),
            (f"L2_7_Beacon_{tag}_Pylon", [bx, by, gz - 2.80], [0.90, 0.90, 4.20]),
            (f"L2_7_Beacon_{tag}_Head", [bx, by, gz - 5.65], [1.50, 1.50, 1.50]),
            (f"L2_7_Beacon_{tag}_Band", [bx, by, gz - 5.65], [1.62, 1.62, 0.36]),
        )
        for actor_name, pos_ned, scale_m in parts:
            pose = air.Pose(air.Vector3r(*pos_ned), q_id)
            actual = client.simSpawnObject(actor_name, asset_name, pose, air.Vector3r(*scale_m), False, False)
            if not actual:
                raise RuntimeError(f"Failed to spawn 3D beacon part {actor_name} with asset {asset_name}")
            spawned.append(actual)

    paint_res = _run_ue_python(client, work, "ue_paint_beacons", UE_PAINT_BEACONS_SOURCE, {"actors": spawned})
    print(f"Spawned & painted 3D flanking beacons: {paint_res.get('painted', {})}", flush=True)
    return {"actors": spawned, "painted": paint_res.get("painted", {})}


def _min_jerk(u):
    u = min(1.0, max(0.0, float(u)))
    return u * u * u * (10.0 - 15.0 * u + 6.0 * u * u)


def _lerp_vec(a, b, u):
    s = _min_jerk(u)
    return np.array([a[k] + s * (b[k] - a[k]) for k in range(3)], dtype=float)


def trajectory_phase_at(t, task=None):
    """Return (active_milestone_key, banner_label) at simulation time t."""
    t_drop = T_DROP_S if task is None else float(task["dropout"]["t_drop_s"])
    t_rec = t_drop + T_RECONFIG
    t_arch_arr = t_rec + T_ARCH_APPROACH
    t_arch_end = t_arch_arr + T_ARCH_HOLD
    t_goal_arr = t_arch_end + T_GOAL_TRANSIT
    if t <= T_INIT_HOLD:
        return "initial_diamond_formation", "1. 4-DRONE DIAMOND INITIAL"
    if t < t_drop:
        return "pre_fault_beacons_inspected", "2. INSPECT FLANKING BEACONS"
    if t < t_drop + 0.8:
        return "dropout_triggered", "3. RUNTIME DROPOUT & SAFE EXIT"
    if t <= t_rec:
        return "triangle_reconfig_converged", "4. SWITCH TO 3-DRONE TRIANGLE"
    if t <= t_arch_arr:
        return "arch_takeover_hold", "5. APPROACH STONE ARCH"
    if t <= t_arch_end:
        return "arch_takeover_hold", "5. STONE ARCH TAKEOVER INSPECT"
    if t <= t_goal_arr:
        return "downstream_triangle_hold", "6. TRANSIT STONE ARCH TO GOAL"
    return "downstream_triangle_hold", "6. DOWNSTREAM TRIANGLE HOVER"


def reference_pose(task, name, t):
    """Smooth causal 3D NED reference position and fixed yaw (deg) for drone `name` at time `t`."""
    site = task["site"]
    heading = float(site["heading_deg"])
    d4_slots = task["formations"]["diamond_4"]["slots_body_m"]
    tri_slots = task["formations"]["triangle_3"]["slots_body_m"]
    drop_cfg = task["dropout"]
    nominal_drop = drop_cfg["nominal_agent"]
    t_drop = float(drop_cfg["t_drop_s"])

    p_start = body_slot_to_ned(site["start_center_ned_m"], heading, d4_slots[name])
    p_pre = body_slot_to_ned(site["pre_fault_center_ned_m"], heading, d4_slots[name])

    if t <= T_INIT_HOLD:
        return np.array(p_start, dtype=float), heading
    if t <= T_INIT_HOLD + T_PRE_FAULT_CRUISE:
        return _lerp_vec(p_start, p_pre, (t - T_INIT_HOLD) / T_PRE_FAULT_CRUISE), heading
    if t < t_drop:
        return np.array(p_pre, dtype=float), heading

    if name == nominal_drop:
        park_pos = list(drop_cfg["nominal_safe_exit_ned_m"])
        dt = t - t_drop
        if dt <= T_PARK_CLIMB_DELAY:
            return np.array(p_pre, dtype=float), heading
        u = min(1.0, max(0.0, (dt - T_PARK_CLIMB_DELAY) / T_PARK_EXIT_DUR))
        uz = _min_jerk(min(1.0, u / 0.60))
        uxy = _min_jerk(u)
        return np.array([
            p_pre[0] + uxy * (park_pos[0] - p_pre[0]),
            p_pre[1] + uxy * (park_pos[1] - p_pre[1]),
            p_pre[2] + uz * (park_pos[2] - p_pre[2]),
        ], dtype=float), heading

    p_rec = body_slot_to_ned(site["reconfig_center_ned_m"], heading, tri_slots[name])
    p_arch = body_slot_to_ned(site["arch_inspect_center_ned_m"], heading, tri_slots[name])
    p_goal = body_slot_to_ned(site["goal_center_ned_m"], heading, tri_slots[name])

    t_rec = t_drop + T_RECONFIG
    t_arch_arr = t_rec + T_ARCH_APPROACH
    t_arch_end = t_arch_arr + T_ARCH_HOLD
    t_goal_arr = t_arch_end + T_GOAL_TRANSIT

    if t <= t_rec:
        return _lerp_vec(p_pre, p_rec, (t - t_drop) / T_RECONFIG), heading
    if t <= t_arch_arr:
        return _lerp_vec(p_rec, p_arch, (t - t_rec) / T_ARCH_APPROACH), heading
    if t <= t_arch_end:
        return np.array(p_arch, dtype=float), heading
    if t <= t_goal_arr:
        return _lerp_vec(p_arch, p_goal, (t - t_arch_end) / T_GOAL_TRANSIT), heading
    return np.array(p_goal, dtype=float), heading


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


def _drive_to_targets(client, agents, targets, feedforwards, yaw_deg):
    for name, state in agents.items():
        target = targets[name]
        ff = feedforwards[name]
        pos = np.array(state["position_world_ned_m"], dtype=float)
        vel = np.array(state["velocity_world_ned_mps"], dtype=float)
        velocity = ff + 2.35 * (target - pos) - 0.55 * (vel - ff)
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
    for name in NAMES:
        target, yaw = reference_pose(task, name, t)
        nxt, _ = reference_pose(task, name, t + eps)
        prv, _ = reference_pose(task, name, max(0.0, t - eps))
        targets[name] = target
        feedforwards[name] = (nxt - prv) / ((t + eps) - max(0.0, t - eps))
    _drive_to_targets(client, agents, targets, feedforwards, yaw)


def cameras(client, task, spawn_origins):
    cam_cfg = task["camera_mount"]
    pitch = math.radians(float(cam_cfg["pitch_deg"]))
    hfov = float(cam_cfg["hfov_deg"])
    for n in NAMES:
        client.simSetCameraPose(
            "0",
            air.Pose(air.Vector3r(), air.Quaternionr(0.0, math.sin(pitch / 2.0), 0.0, math.cos(pitch / 2.0))),
            vehicle_name=n,
        )
        client.simSetCameraFov("0", hfov, vehicle_name=n)
    rig = CameraRig(client, spawn_origins)
    ov_cfg = task["overview_camera"]
    eye, look = list(ov_cfg["eye_ned_m"]), list(ov_cfg["look_ned_m"])
    dx, dy, dz = (v - p for p, v in zip(eye, look))
    rot = air.euler_to_quaternion(0.0, -math.atan2(dz, math.hypot(dx, dy)), math.atan2(dy, dx))
    client.simSetCameraPose(
        "overview",
        air.Pose(air.Vector3r(*(np.array(eye) - np.array(rig.offset))), rot),
        vehicle_name="Drone1",
    )
    client.simSetCameraFov("overview", float(ov_cfg["hfov_deg"]), vehicle_name="Drone1")
    readback = client.simGetCameraInfo("overview", vehicle_name="Drone1")
    overview = {
        "position_world_ned_m": [h + p for h, p in zip(spawn_origins["Drone1"], xyz(readback.pose.position))],
        "quaternion_xyzw": quaternion(readback.pose.orientation),
        "hfov_deg": float(readback.fov),
        "size_px": list(ov_cfg["size_px"]),
    }
    for n in NAMES:
        if abs(client.simGetCameraInfo("0", vehicle_name=n).fov - hfov) > 0.05:
            raise RuntimeError(f"{n} forward camera FOV mismatch")
    return ImageCapture(client, NAMES, mode="batch"), overview


def read_images(capture, task, spawn_origins, agents, stamp):
    hfov = float(task["camera_mount"]["hfov_deg"])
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
                "hfov_deg": hfov,
                "size_px": [response.width, response.height],
                "simulation_timestamp_ns": response.time_stamp,
            }
    return images


def _draw_canyon_minimap(canvas, task, agents, trails, dropout_agent, x0, y0, w, h):
    """Top-down XY Canyon riverbed + Beacons + StoneArch map (-X -> right, +Y up)."""
    cv2.rectangle(canvas, (x0, y0), (x0 + w, y0 + h), (22, 27, 35), -1)
    cv2.rectangle(canvas, (x0, y0), (x0 + w, y0 + h), (52, 62, 78), 1)
    font = cv2.FONT_HERSHEY_SIMPLEX
    cv2.putText(canvas, "TOP-DOWN CANYON MAP (-X -> RIGHT, +Y UP)", (x0 + 10, y0 + 18),
                font, 0.37, (176, 188, 204), 1, cv2.LINE_AA)

    x_hi, x_lo = 92.0, 20.0
    y_lo, y_hi = -5.5, 20.5
    pad_l, pad_r, pad_t, pad_b = 14, 14, 24, 12
    scale = min((w - pad_l - pad_r) / (x_hi - x_lo), (h - pad_t - pad_b) / (y_hi - y_lo))
    ox = x0 + 0.5 * (w - (x_hi - x_lo) * scale)
    oy = y0 + pad_t + 0.5 * (h - pad_t - pad_b - (y_hi - y_lo) * scale)

    def to_px(wx, wy):
        return int(round(ox + (x_hi - wx) * scale)), int(round(oy + (y_hi - wy) * scale))

    # Active corridor dashed band
    c1, c2 = to_px(88.0, 8.5), to_px(20.0, -3.5)
    cv2.rectangle(canvas, c1, c2, (34, 42, 54), 1)

    # StoneArch span
    a1, a2 = to_px(53.7, 8.5), to_px(41.7, -3.5)
    cv2.rectangle(canvas, a1, a2, (62, 42, 34), -1)
    cv2.rectangle(canvas, a1, a2, (234, 148, 96), 2)
    ac = to_px(48.0, -3.0)
    cv2.putText(canvas, "STONE ARCH", (ac[0] - 32, ac[1] + 12), font, 0.33, (253, 186, 116), 1, cv2.LINE_AA)

    # Flanking Red-Yellow beacons
    for b_id, tag in (("Beacon_Right", "B-R"), ("Beacon_Left", "B-L")):
        bp = to_px(*task["landmarks"][b_id]["world_ned_m"][:2])
        cv2.circle(canvas, bp, 6, (250, 204, 21), -1, cv2.LINE_AA)
        cv2.circle(canvas, bp, 6, (239, 68, 68), 2, cv2.LINE_AA)
        cv2.putText(canvas, tag, (bp[0] + 7, bp[1] + 4), font, 0.33, (253, 224, 71), 1, cv2.LINE_AA)

    # Goal downstream zone
    gp = to_px(*task["site"]["goal_center_ned_m"][:2])
    cv2.circle(canvas, gp, 5, (110, 231, 183), 2, cv2.LINE_AA)
    cv2.putText(canvas, "GOAL", (gp[0] + 6, gp[1] - 4), font, 0.33, (110, 231, 183), 1, cv2.LINE_AA)

    for n in NAMES:
        pts_list = trails.get(n, [])
        if len(pts_list) >= 2:
            arr = np.array([to_px(px, py) for px, py in pts_list], dtype=np.int32)
            cv2.polylines(canvas, [arr], False, DRONE_COLORS_RGB[n], 2, cv2.LINE_AA)

    for n in NAMES:
        pt = to_px(*agents[n]["position_world_ned_m"][:2])
        col = (248, 113, 113) if (dropout_agent == n) else DRONE_COLORS_RGB[n]
        cv2.circle(canvas, pt, 5, col, -1, cv2.LINE_AA)
        cv2.putText(canvas, n[-1], (pt[0] + 6, pt[1] + 4), font, 0.36, col, 1, cv2.LINE_AA)


def demo_view(images, task, agents, elapsed, reached_phases, *, arch_hold_s=0.0, goal_hold_s=0.0,
              trails=None, active_milestone="", dropout_agent=None, beacons_seen=None):
    """4-drone 1920x1080 RGB composite: 720p overview + 4 FPVs + L2-7 canyon HUD."""
    canvas = np.full((1080, 1920, 3), [18, 22, 28], np.uint8)
    font = cv2.FONT_HERSHEY_SIMPLEX
    traj_ms, seg_label = trajectory_phase_at(elapsed, task)
    banner_ms = active_milestone or traj_ms
    ms_labels = {
        "initial_diamond_formation": "1. 4-DRONE DIAMOND INITIAL",
        "pre_fault_beacons_inspected": "2. INSPECT FLANKING BEACONS",
        "dropout_triggered": "3. RUNTIME DROPOUT & SAFE EXIT",
        "triangle_reconfig_converged": "4. SWITCH TO 3-DRONE TRIANGLE",
        "arch_takeover_hold": "5. TAKEOVER INSPECT STONE ARCH",
        "downstream_triangle_hold": "6. ARCH TRANSIT & GOAL HOVER",
    }
    seg_label = ms_labels.get(banner_ms, seg_label)
    goal_target = task["criteria"]["joint_hold_s"]
    all_done = len(reached_phases) == len(PHASE_ORDER)
    status_text = (
        f"DOWNSTREAM TRIANGLE HOLD  {goal_hold_s:04.2f}s / {goal_target:.1f}s"
        if (all_done and goal_hold_s > 0.0) else seg_label
    )
    status_color = (52, 211, 153) if (all_done and goal_hold_s > 0.0) else (255, 209, 102)

    # Top header (0..44)
    cv2.rectangle(canvas, (0, 0), (1920, 44), (26, 32, 42), -1)
    cv2.putText(canvas, "SWARM-FLOW  |  COFLY-S L2-7 DROPOUT & TAKEOVER (CANYON BEACONS + ARCH)",
                (18, 30), font, 0.60, (242, 245, 248), 2, cv2.LINE_AA)
    cv2.putText(canvas, status_text, (1070, 30), font, 0.55, status_color, 2, cv2.LINE_AA)
    cv2.putText(canvas, f"t = {elapsed:05.2f} s", (1750, 30), font, 0.64, (226, 232, 240), 2, cv2.LINE_AA)

    # Top-left 1280x720 overview
    ov = images["overview"]
    if ov.shape[:2] != (720, 1280):
        ov = cv2.resize(ov, (1280, 720), interpolation=cv2.INTER_AREA)
    canvas[44:764, 0:1280] = ov
    cv2.rectangle(canvas, (14, 56), (640, 88), (18, 22, 28), -1)
    cv2.putText(canvas, "OVERVIEW  /  FLANKING RED-YELLOW BEACONS + STONE ARCH",
                (24, 79), font, 0.45, (235, 240, 245), 1, cv2.LINE_AA)

    # Right column: 4 FPVs + telemetry
    cv2.line(canvas, (1280, 44), (1280, 1080), (48, 58, 72), 2)
    active_names = tuple(n for n in NAMES if n != dropout_agent) if dropout_agent else NAMES[:3]
    geom = frame_geometry(task, agents, dropout_agent=dropout_agent, active_names=active_names)
    tri = geom["triangle"]
    nom_drop = task["dropout"]["nominal_agent"]

    for idx, name in enumerate(NAMES):
        y0 = 44 + idx * 220
        is_drop = (dropout_agent == name)
        accent = (248, 113, 113) if is_drop else DRONE_COLORS_RGB[name]
        role = "EXITED CORRIDOR" if is_drop else ("DROPOUT NODE" if (dropout_agent is None and name == nom_drop) else "ACTIVE")
        cv2.rectangle(canvas, (1280, y0), (1920, y0 + 22), (26, 32, 42), -1)
        cv2.rectangle(canvas, (1280, y0), (1286, y0 + 22), accent, -1)
        cv2.putText(canvas, f"{name}  |  {role}", (1294, y0 + 16), font, 0.43, accent, 1, cv2.LINE_AA)

        fpv = cv2.resize(images[name], (352, 198), interpolation=cv2.INTER_AREA)
        canvas[y0 + 22:y0 + 220, 1280:1632] = fpv
        cv2.rectangle(canvas, (1632, y0 + 22), (1920, y0 + 220), (22, 27, 35), -1)
        pos = agents[name]["position_world_ned_m"]
        agl = geom["agls_m"][name]
        spd = geom["speeds_mps"][name]
        col_flag = agents[name]["collision"]
        if is_drop:
            extra = f"CorrY: {pos[1]:+5.2f}m (EXIT)"
            extra_col = (52, 211, 153)
        elif name in geom["triangle_slot_errors_m"]:
            extra = f"TriRatio: {tri['edge_ratio']:4.2f}"
            extra_col = (52, 211, 153) if tri["geom_ok"] else (255, 209, 102)
        else:
            extra = f"D4Err: {geom['max_diamond_slot_error_m']:4.2f}m"
            extra_col = (226, 232, 240)
        strip = [
            (f"X:{pos[0]:6.2f}m  Y:{pos[1]:+6.2f}m", (226, 232, 240)),
            (f"AGL:{agl:5.2f}m  Spd:{spd:4.2f}m/s", accent),
            (extra, extra_col),
            (f"Col:{'YES' if col_flag else '0'}  Status:{'EXIT' if is_drop else 'ACT'}",
             (248, 113, 113) if col_flag else (52, 211, 153)),
        ]
        for r_i, (txt, col) in enumerate(strip):
            cv2.putText(canvas, txt, (1642, y0 + 56 + r_i * 40), font, 0.42, col, 1, cv2.LINE_AA)

    # Bottom-left (x=0..1280, y=764..1080): 6 milestone pills + minimap + telemetry card
    cv2.line(canvas, (0, 764), (1280, 764), (48, 58, 72), 2)
    pill_defs = (
        ("initial_diamond_formation", "1. DIAMOND"),
        ("pre_fault_beacons_inspected", "2. BEACONS"),
        ("dropout_triggered", "3. DROPOUT"),
        ("triangle_reconfig_converged", "4. TRIANGLE"),
        ("arch_takeover_hold", "5. ARCH HOLD"),
        ("downstream_triangle_hold", "6. GOAL HOLD"),
    )
    pill_w = 198
    for idx, (key, title) in enumerate(pill_defs):
        px = 16 + idx * (pill_w + 12)
        py = 776
        done = key in reached_phases
        active = (not done) and (banner_ms == key)
        bg = (24, 62, 50) if done else ((58, 48, 24) if active else (26, 32, 42))
        border = (52, 211, 153) if done else ((255, 209, 102) if active else (56, 66, 82))
        cv2.rectangle(canvas, (px, py), (px + pill_w, py + 44), bg, -1)
        cv2.rectangle(canvas, (px, py), (px + pill_w, py + 44), border, 2)
        tag = f"OK {reached_phases[key]['t_s']:.1f}s" if done else ("ACTIVE" if active else "WAIT")
        cv2.putText(canvas, title, (px + 8, py + 19), font, 0.42, (240, 244, 248), 1, cv2.LINE_AA)
        cv2.putText(canvas, tag, (px + 8, py + 37), font, 0.39, border, 1, cv2.LINE_AA)

    _draw_canyon_minimap(canvas, task, agents, trails or {}, dropout_agent, 16, 832, 520, 234)

    cv2.rectangle(canvas, (550, 832), (1268, 1066), (26, 32, 42), -1)
    cv2.rectangle(canvas, (550, 832), (1268, 836), (87, 222, 255), -1)
    any_col = any(agents[n]["collision"] for n in NAMES)
    rec_info = reached_phases.get("triangle_reconfig_converged")
    rec_txt = f"{rec_info['reconfig_latency_s']:.2f}s / {task['criteria']['reconfig_deadline_s']:.1f}s" if rec_info else "pending"
    b_seen = beacons_seen or {}
    b_txt = f"R:{'OK' if b_seen.get('Beacon_Right') else '..'}  L:{'OK' if b_seen.get('Beacon_Left') else '..'}"
    info_lines = [
        ("DROPOUT, TRIANGLE RECONFIG & LANDMARK TAKEOVER", (87, 222, 255), 0.49, 2),
        (f"Beacons: {b_txt}  |  Dropout: {dropout_agent or 'ARMED'}  |  Reconfig: {rec_txt}",
         (52, 211, 153) if dropout_agent else (226, 232, 240), 0.40, 1),
        (f"Arch Takeover Dist: {geom['arch_takeover_dist_m']:4.2f}m  |  Arch Hold: {arch_hold_s:4.2f}/{task['criteria']['arch_hold_s']:.1f}s",
         (52, 211, 153) if arch_hold_s >= 1.0 else (255, 209, 102), 0.41, 1),
        (f"Tri Edges: {[round(e, 2) for e in tri['edges_m']]}  |  GoalHold: {goal_hold_s:4.2f}/{goal_target:.1f}s",
         (226, 232, 240), 0.39, 1),
        (f"Min 3D Sep: {geom['min_pair_m']:.2f}m (>=2.0)  |  AGL: {geom['min_agl_m']:.2f}..{geom['max_agl_m']:.2f}m  |  Col: {'YES' if any_col else '0'}",
         (52, 211, 153) if (geom["min_pair_m"] >= 2.0 and not any_col) else (248, 113, 113), 0.41, 1),
    ]
    for idx, (text, col, sc, th) in enumerate(info_lines):
        cv2.putText(canvas, text, (564, 868 + idx * 42), font, sc, col, th, cv2.LINE_AA)

    # Bottom-right summary card (x=1280..1920, y=924..1080)
    cv2.line(canvas, (1280, 924), (1920, 924), (48, 58, 72), 2)
    cv2.rectangle(canvas, (1294, 936), (1906, 1068), (26, 32, 42), -1)
    cv2.rectangle(canvas, (1294, 936), (1906, 940), (52, 211, 153), -1)
    summary = [
        (f"TASK: {task['id']} ({task['level']})  |  {len(reached_phases)}/{len(PHASE_ORDER)} MILESTONES",
         (52, 211, 153), 0.48, 2),
        (f"Map: Canyon (UE 5.8.3)  |  Beacons + StoneArch Takeover @ {HZ} Hz",
         (203, 213, 225), 0.40, 1),
        (f"Arch Hold: {arch_hold_s:.2f}s  |  Goal Hold: {goal_hold_s:.2f}s / {goal_target:.1f}s",
         status_color, 0.42, 1),
    ]
    for idx, (text, col, sc, th) in enumerate(summary):
        cv2.putText(canvas, text, (1308, 972 + idx * 38), font, sc, col, th, cv2.LINE_AA)
    return canvas


def _encode_demo_under_limit(src_mp4, dst_mp4, max_bytes=24 * 1024 * 1024):
    """Copy-remux with +faststart, or re-encode slightly higher CRF if exceeding max_bytes."""
    tmp = dst_mp4.with_suffix(".faststart.tmp.mp4")
    subprocess.run(
        ["ffmpeg", "-y", "-hide_banner", "-loglevel", "error", "-i", str(src_mp4),
         "-c", "copy", "-movflags", "+faststart", str(tmp)],
        check=True,
    )
    if tmp.stat().st_size <= max_bytes:
        tmp.replace(dst_mp4)
        return
    tmp.unlink(missing_ok=True)
    for crf in ("18", "20", "22"):
        subprocess.run(
            ["ffmpeg", "-y", "-hide_banner", "-loglevel", "error", "-i", str(src_mp4),
             "-c:v", "libx264", "-preset", "slow", "-crf", crf, "-pix_fmt", "yuv420p",
             "-movflags", "+faststart", str(tmp)],
            check=True,
        )
        if tmp.stat().st_size <= max_bytes:
            tmp.replace(dst_mp4)
            return
    tmp.replace(dst_mp4)


def _warmup_to_start(client, task, spawn_origins, sensor):
    yaw = float(task["site"]["heading_deg"])
    target_z = float(task["parameters"]["flight_z_ned_m"])
    start_center = task["site"]["start_center_ned_m"]
    d4_slots = task["formations"]["diamond_4"]["slots_body_m"]
    start_targets = {
        n: np.array(body_slot_to_ned(start_center, yaw, d4_slots[n]), dtype=float)
        for n in NAMES
    }
    zeros = {n: np.zeros(3, dtype=float) for n in NAMES}

    lift_targets = {
        n: np.array([spawn_origins[n][0], spawn_origins[n][1], target_z], dtype=float)
        for n in NAMES
    }
    for step in range(55):
        stamp, agents = observations(client, spawn_origins)
        _drive_to_targets(client, agents, lift_targets, zeros, yaw)
        if step in (0, 25, 54):
            read_images(sensor, task, spawn_origins, agents, stamp)
        client.simContinueForTime(STEP)

    for step in range(180):
        stamp, agents = observations(client, spawn_origins)
        _drive_to_targets(client, agents, start_targets, zeros, yaw)
        if step % 20 == 0:
            read_images(sensor, task, spawn_origins, agents, stamp)
        geom = frame_geometry(task, agents)
        start_agl_err = max(abs(a - task["parameters"]["nominal_agl_m"]) for a in geom["agls_m"].values())
        ready = (
            step >= 40
            and geom["max_diamond_slot_error_m"] <= 0.24
            and start_agl_err <= 0.40
            and geom["max_speed_mps"] <= 0.16
            and geom["max_heading_error_deg"] <= 5.0
        )
        if ready:
            print(
                f"Warmup settled at step {step}: slot_err={geom['max_diamond_slot_error_m']:.3f}m, "
                f"spd={geom['max_speed_mps']:.3f}m/s",
                flush=True,
            )
            return
        client.simContinueForTime(STEP)

    raise RuntimeError(f"Warmup failed to stabilize at initial_diamond_formation: {geom}")


def capture(client, task, work, spawn_origins, *, out_dir=BENCH_DIR):
    """Execute live UE 5.8.3 recording, evaluate trajectory, and publish deliverables."""
    episode = work / "episode"
    episode.mkdir(parents=True, exist_ok=True)
    write_json(episode / "task_spec.json", task)

    client.simPause(True)
    client.reset()
    client.simPause(True)
    spawn_flanking_beacons(client, task, work)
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
    trails = {n: [] for n in NAMES}
    c = task["criteria"]
    drop_cfg = task["dropout"]
    nominal_drop = drop_cfg["nominal_agent"]
    t_drop = float(drop_cfg["t_drop_s"])
    nominal_agl = float(task["parameters"]["nominal_agl_m"])
    max_frames = int((TOTAL_MOTION_S + 2.5) * HZ)

    beacons_seen = {"Beacon_Right": False, "Beacon_Left": False}
    reconfig_hold_since = None
    dropout_logged = False
    dropout_t_s = None
    arch_hold_since = None
    goal_hold_since = None

    with ExitStack() as stack:
        sinks = {}
        for name, size in STREAM_SIZES.items():
            sinks[name] = VideoSink(episode / "video" / name, *size, nominal_hz=HZ)
            stack.callback(sinks[name].close)

        for index in range(max_frames):
            stamp, agents = observations(client, spawn_origins)
            if not frames:
                zero = stamp
            t = (stamp - zero) / 1e9
            images = read_images(sensor, task, spawn_origins, agents, stamp)
            active_now = tuple(n for n in NAMES if n != nominal_drop) if dropout_logged else NAMES[:3]
            geom = frame_geometry(
                task,
                agents,
                dropout_agent=nominal_drop if dropout_logged else None,
                active_names=active_now,
            )

            for n in NAMES:
                trails[n].append(agents[n]["position_world_ned_m"][:2])
                if agents[n]["collision"]:
                    raise RuntimeError(f"Collision for {n} at t={t:.2f}s: {agents[n]}")

            agl_ok = c["min_agl_m"] <= geom["min_agl_m"] and geom["max_agl_m"] <= c["max_agl_m"]
            active_agl_ok = c["min_agl_m"] <= geom["active_min_agl_m"] and geom["active_max_agl_m"] <= c["max_agl_m"]

            if index == 0:
                start_agl_err = max(abs(a - nominal_agl) for a in geom["agls_m"].values())
                if not (
                    geom["max_diamond_slot_error_m"] <= c["start_slot_error_m"]
                    and start_agl_err <= c["start_agl_error_m"]
                    and geom["max_speed_mps"] <= c["start_speed_mps"]
                    and geom["max_heading_error_deg"] <= c["start_heading_error_deg"]
                ):
                    raise RuntimeError(f"Initial diamond formation rejected: {geom}")
                reached_phases["initial_diamond_formation"] = {"frame": index, "t_s": t}
                phase_idx = 1

            if phase_idx == 1:
                for b_id in ("Beacon_Right", "Beacon_Left"):
                    if geom["beacons"][b_id]["inspected_now"]:
                        beacons_seen[b_id] = True
                if beacons_seen["Beacon_Right"] and beacons_seen["Beacon_Left"] and agl_ok:
                    reached_phases["pre_fault_beacons_inspected"] = {"frame": index, "t_s": t}
                    phase_idx = 2

            frame_events = []
            if (not dropout_logged) and t >= t_drop - 1e-6:
                dropout_logged = True
                dropout_t_s = t
                ev = {
                    "event_type": "logical_node_dropout",
                    "agent": nominal_drop,
                    "reason": "simulated_propulsion_fault_mid_mission",
                    "t_s": t,
                    "frame": index,
                    "simulation_timestamp_ns": stamp,
                    "position_world_ned_m": list(agents[nominal_drop]["position_world_ned_m"]),
                }
                frame_events.append(ev)
                if phase_idx == 2:
                    reached_phases["dropout_triggered"] = {"frame": index, "t_s": t}
                    phase_idx = 3
                print(f"Logged runtime dropout_event for {nominal_drop} at frame {index} (t={t:.2f}s)", flush=True)

            tri_ok = (
                geom["triangle"]["geom_ok"]
                and geom["max_active_heading_error_deg"] <= c["triangle_heading_error_deg"]
                and active_agl_ok
            )
            if (
                phase_idx == 3
                and dropout_t_s is not None
                and tri_ok
                and geom["max_active_speed_mps"] <= c["triangle_reconfig_max_speed_mps"]
                and geom["min_dropout_to_active_m"] >= c["dropout_min_active_clearance_m"]
            ):
                reconfig_hold_since = t if reconfig_hold_since is None else reconfig_hold_since
                if t - reconfig_hold_since >= c["triangle_reconfig_hold_s"]:
                    reached_phases["triangle_reconfig_converged"] = {
                        "frame": index,
                        "t_s": t,
                        "reconfig_latency_s": t - dropout_t_s,
                    }
                    phase_idx = 4
                    print(f"Triangle reconfig converged at frame {index} (latency={t - dropout_t_s:.2f}s)", flush=True)
            elif phase_idx == 3:
                reconfig_hold_since = None

            arch_hold_s = 0.0
            if phase_idx == 4 and tri_ok and geom["arch_active_inspectors"] and geom["max_active_speed_mps"] <= c["arch_hold_max_speed_mps"]:
                arch_hold_since = t if arch_hold_since is None else arch_hold_since
                arch_hold_s = t - arch_hold_since
                if arch_hold_s >= c["arch_hold_s"]:
                    reached_phases["arch_takeover_hold"] = {"frame": index, "t_s": t, "arch_hold_s": arch_hold_s}
                    phase_idx = 5
                    print(f"Reached arch_takeover_hold at frame {index} (t={t:.2f}s)", flush=True)
            elif phase_idx == 4:
                arch_hold_since = None

            goal_hold_s = 0.0
            ds_x_max = float(c["downstream_max_x_ned_m"])
            ds_y0, ds_y1 = c["downstream_y_range_ned_m"]
            in_ds = all(
                agents[n]["position_world_ned_m"][0] <= ds_x_max
                and ds_y0 <= agents[n]["position_world_ned_m"][1] <= ds_y1
                for n in active_now
            )
            goal_ok = (
                phase_idx >= 5
                and tri_ok
                and in_ds
                and geom["max_active_heading_error_deg"] <= c["goal_heading_error_deg"]
                and geom["max_active_speed_mps"] <= c["goal_hold_max_speed_mps"]
            )
            if phase_idx >= 5 and goal_ok:
                goal_hold_since = t if goal_hold_since is None else goal_hold_since
                goal_hold_s = t - goal_hold_since
                if phase_idx == 5 and goal_hold_s >= c["joint_hold_s"]:
                    reached_phases["downstream_triangle_hold"] = {"frame": index, "t_s": t, "goal_hold_s": goal_hold_s}
                    phase_idx = 6
                    print(f"Reached downstream_triangle_hold at frame {index} (t={t:.2f}s)", flush=True)
            elif phase_idx >= 5:
                goal_hold_since = None

            active_ms = PHASE_ORDER[phase_idx] if phase_idx < len(PHASE_ORDER) else "downstream_triangle_hold"
            images["demo"] = demo_view(
                images, task, agents, t, reached_phases,
                arch_hold_s=arch_hold_s, goal_hold_s=goal_hold_s,
                trails=trails, active_milestone=active_ms,
                dropout_agent=nominal_drop if dropout_logged else None,
                beacons_seen=beacons_seen,
            )
            for name, image in images.items():
                sinks[name].add(image.tobytes(), stamp, zero, raw_rgb=True)

            command(client, task, agents, t)
            frame_rec = {"frame": index, "simulation_timestamp_ns": stamp, "t_s": t, "agents": agents}
            if frame_events:
                frame_rec["events"] = frame_events
                frame_rec["dropout_event"] = frame_events[0]
            frames.append(frame_rec)

            if index % 40 == 0:
                print(
                    f"Frame {index:3}  t={t:5.2f}s  triOK={geom['triangle']['geom_ok']}  "
                    f"archDist={geom['arch_takeover_dist_m']:5.2f}m  sep={geom['min_pair_m']:.2f}m",
                    flush=True,
                )
            if phase_idx == len(PHASE_ORDER) and goal_hold_since is not None and goal_hold_s >= c["joint_hold_s"] + 0.50:
                break
            client.simContinueForTime(STEP)

    result = evaluate(task, frames)
    if not result["success"]:
        write_json(out_dir / "failed_metrics.json", result)
        raise RuntimeError(f"Episode failed evaluation: {result['checks']}")

    out_dir.mkdir(parents=True, exist_ok=True)
    write_json(out_dir / "task_spec.json", task)
    write_json(out_dir / "trajectory.json", {
        "task_id": task["id"],
        "map": task["map"],
        "dropout_event": result["dropout_event"],
        "frames": frames,
    })
    write_json(out_dir / "metrics.json", result)
    _encode_demo_under_limit(episode / "video" / "demo" / "video.mp4", out_dir / "demo_video.mp4")
    print(
        f"L2-7 PASS: {len(frames)} frames, dur={result['duration_s']:.2f}s, "
        f"reconfig={result['reconfig_latency_s']:.2f}s, arch_hold={result['arch_hold_s']:.2f}s, "
        f"goal_hold={result['goal_hold_s']:.2f}s, min_sep={result['min_separation_m']:.2f}m",
        flush=True,
    )
    return result
