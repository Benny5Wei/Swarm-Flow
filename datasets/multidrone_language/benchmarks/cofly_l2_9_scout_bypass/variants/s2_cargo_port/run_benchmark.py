"""Launch UnrealZoo ContainerYard_Night (UE 5.7), probe clearances, record L2-9 S2, and export deliverables."""
from __future__ import annotations

import argparse
import tempfile
from collections import deque
from contextlib import contextmanager
import json
import math
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time

import cv2
import numpy as np

HERE = Path(__file__).resolve().parent
BENCH_ROOT = HERE.parents[5]
sys.path.insert(0, str(HERE))

from controller import (  # noqa: E402
    DEMO_H,
    DEMO_W,
    DemoVideoWriter,
    HZ,
    LANE_ENTRY_LATERAL_MARGIN_M,
    LANE_ENTRY_TRACKING_LENGTH_M,
    STEP,
    STEP_TICKS,
    T_INIT_HOLD,
    T_SCOUT_REPORT_NOMINAL,
    command_drones,
    motion_duration_s,
    native_lane_entry,
    post_recon_time_s,
    reference_pose,
    render_demo_frame,
    step_wait,
)
from evaluator import (  # noqa: E402
    NAMES,
    SCOUT,
    euler_zyx_to_quat,
    evaluate,
    frame_geometry,
    make_task,
    ned_m_to_ue_cm,
    rotate_yard_point,
    rotate_yard_yaw,
    scoring_agents,
    ue_cm_to_ned_m,
    verify_barrier_metadata,
    write_json,
)

DEFAULT_RUNTIME_DIR = BENCH_ROOT / "downloads/unrealzoo/UnrealZoo_UE5_7_Linux_v3.1.5"
sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "cofly_l1_4_bypass"))
from port_survey import layout_candidates, measure_port_candidate, staging_stack_frame
from unrealzoo_bypass_survey import route_ground


DEFAULT_UZ_ROOT = BENCH_ROOT / "downloads/unrealzoo"
DEFAULT_VULKAN_DEPS = "/usr/local/lib/python3.11/dist-packages/isaacsim/extscache/omni.gpu_foundation-0.0.0+69cbf6ad.lx64.r.cp311/bin/deps"
DRONE_ASSET_PATH = "/Game/Drone_Pack/Drone_Bp/BP_Drone_customized.BP_Drone_customized"
DEFAULT_MOUNT_CM = (0.0, 40.0, 0.0)


def _ensure_uz_packages(uz_root: Path):
    for rel in ("runtime-packages", "unrealzoo-gym"):
        p = uz_root / rel
        if p.is_dir() and str(p) not in sys.path:
            sys.path.insert(0, str(p))
    from gym_unrealcv.envs.agent.character import Character_API  # noqa: E402
    return Character_API


@contextmanager
def owned_unrealzoo_port(
    *,
    runtime_dir: Path,
    uz_packages: Path,
    work_dir: Path,
    port: int,
    graphics_adapter: int,
    startup_timeout: float,
):
    Character_API = _ensure_uz_packages(uz_packages)
    work_dir.mkdir(parents=True, exist_ok=False)
    app = "UnrealZoo_UE5_7"
    bin_rel = Path(app, "Binaries/Linux")
    (work_dir / bin_rel).mkdir(parents=True)
    for rel in (
        Path("Engine"),
        Path(app, "Content"),
        Path(app, "Plugins"),
        bin_rel / "libmujoco.so.3.9.0",
        bin_rel / "mujoco_plugin",
    ):
        src = runtime_dir / rel
        if src.exists():
            (work_dir / rel).symlink_to(src)
    exe = work_dir / bin_rel / app
    shutil.copyfile(runtime_dir / bin_rel / app, exe)
    exe.chmod(0o700)
    (exe.parent / "unrealcv.ini").write_text(
        f"[UnrealCV.Core]\nPort={port}\nWidth=1280\nHeight=720\nFOV=86\n"
        "DisableSKMAnnotation=true\nEnableInput=true\nEnableRightEye=false\n",
        encoding="utf-8",
    )

    env = os.environ.copy()
    if Path(DEFAULT_VULKAN_DEPS).is_dir():
        env["LD_LIBRARY_PATH"] = f"{DEFAULT_VULKAN_DEPS}:{env.get('LD_LIBRARY_PATH', '')}"
    log_path = work_dir / "ue.log"
    cmd = [
        str(exe),
        app,
        "ContainerYard_Night",
        "-RenderOffScreen",
        f"-graphicsadapter={graphics_adapter}",
        "-ResX=1280",
        "-ResY=720",
        "-nosplash",
        "-nosound",
        "-ExecCmds=r.DynamicGlobalIlluminationMethod 0,r.ReflectionMethod 0,r.Shadow.Virtual.Enable 0",
        "-ini:Engine:[/Script/Engine.Engine]:bUseFixedFrameRate=True,[/Script/Engine.Engine]:FixedFrameRate=60.0",
        f"-abslog={log_path}",
    ]
    print(f"Launching UnrealZoo ContainerYard_Night on port={port}, gpu={graphics_adapter} in {work_dir}", flush=True)
    proc = subprocess.Popen(cmd, cwd=str(work_dir), env=env, stdout=subprocess.DEVNULL, stderr=subprocess.STDOUT)
    api = None
    try:
        deadline = time.monotonic() + startup_timeout
        while time.monotonic() < deadline:
            if proc.poll() is not None:
                tail = log_path.read_text(errors="ignore")[-2000:] if log_path.is_file() else ""
                raise RuntimeError(f"UE exited prematurely ({proc.returncode}):\n{tail}")
            if log_path.is_file():
                txt = log_path.read_text(errors="ignore")
                if f"Start listening on {port}" in txt and "Sampling complete" in txt:
                    break
            time.sleep(0.3)
        else:
            raise TimeoutError(f"UnrealZoo timed out after {startup_timeout}s")
        time.sleep(0.8)
        api = Character_API(port=port, ip="127.0.0.1", resolution=(1280, 720), comm_mode="tcp")
        api.check_connection()
        yield api
    finally:
        if api is not None:
            try:
                api.client.disconnect()
            except Exception:
                pass
        if proc.poll() is None:
            proc.terminate()
            try:
                proc.wait(timeout=15)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait()


def _parse_floats(text, expected=3):
    parts = str(text).strip().split()
    if len(parts) < expected:
        raise RuntimeError(f"Unexpected numeric response: {text!r}")
    return [float(parts[i]) for i in range(expected)]


def _parse_hit(text):
    return bool(int(json.loads(str(text)).get("Hit", 0))) if "{" in str(text) else ("true" in str(text).lower())


@contextmanager
def native_collision_probe(api, name):
    client = api.client
    park = f"vset /object/{name}/location 3000.0 2000.0 5000.0"
    api.new_obj_fromPath(DRONE_ASSET_PATH, name, [3000.0, 2000.0, 5000.0], [0.0, 0.0, 0.0])
    try:
        client.request(f"vset /object/{name}/scale 0.1 0.1 0.1")
        client.request(f"vbp {name} set_random 0")
        client.request(f"vbp {name} set_interval 1000")
        client.request(f"vbp {name} set_phy 1")
        step_wait(client, 2)
        for _ in range(3):
            response = str(client.request(f"vbp {name} nav_update_collision")).strip()
            if response.startswith("{"):
                radius = json.loads(response).get("ReturnValue")
                if radius and float(radius) > 0.0:
                    break
            step_wait(client, 2)
        else:
            raise RuntimeError(f"Collision body did not initialize for {name}: {response!r}")
        def hit(point, yaw=None):
            expected = ned_m_to_ue_cm(point)
            x, y, z = expected
            if yaw is not None:
                client.request(f"vset /object/{name}/rotation 0.0 {yaw:.2f} 0.0")
                client.request(f"vbp {name} set_rotation {yaw - 180.0:.2f}")
            client.request(f"vset /object/{name}/location {x:.2f} {y:.2f} {z:.2f}")
            client.request(f"vbp {name} set_move 0 0 0 0")
            step_wait(client, 2)
            actual = _parse_floats(client.request(f"vget /object/{name}/location"))
            response = str(client.request(f"vbp {name} get_hit")).strip()
            if response.startswith("{"):
                collide = bool(int(json.loads(response)["Hit"]))
            elif response.lower() in ("true", "false", "1", "0"):
                collide = response.lower() in ("true", "1")
            else:
                raise RuntimeError(f"Missing collision readback for {name} at {point}: {response!r}")
            client.request(park)
            step_wait(client, 2)
            if not collide and math.dist(actual, expected) > 15.0:
                raise RuntimeError(f"Collision probe did not reach {point}: {ue_cm_to_ned_m(actual)}")
            return collide

        yield hit
    finally:
        client.request(park)
        client.request(f"vset /object/{name}/destroy")
        step_wait(client, 2)


class StagingPathCollision(RuntimeError):
    def __init__(self, name, t, point):
        super().__init__(f"Path collision during staging at {name}_t{t:.1f} NED={point}")
        self.drone = name


def probe_corridor_and_paths(api, task, hit, evidence):
    client = api.client
    client.request("vset /action/game/pause")

    pts = []
    for t in np.arange(0.0, motion_duration_s(task) + 0.1, 0.5):
        for n in NAMES:
            pos_ned, yaw = reference_pose(task, n, float(t))
            point = list(map(float, rotate_yard_point(task, pos_ned)))
            pts.append((n, t, point, rotate_yard_yaw(task, yaw)))

    # The scene camera may still occupy the last drone's first-frame position.
    camera_before = _parse_floats(client.request("vget /camera/0/location"))
    overview = rotate_yard_point(task, task["overview_camera"]["eye_ned_m"])
    x, y, z = ned_m_to_ue_cm(overview)
    client.request(f"vset /camera/0/location {x:.3f} {y:.3f} {z:.3f}")
    step_wait(client, 2)
    camera_after = _parse_floats(client.request("vget /camera/0/location"))
    camera_ned = ue_cm_to_ned_m(camera_after)
    camera_clearance = min(math.dist(camera_ned, point) for _, _, point, _ in pts)
    evidence["path_probe_camera"] = {
        "before_world_ned_m": ue_cm_to_ned_m(camera_before),
        "parked_world_ned_m": camera_ned,
        "minimum_distance_to_path_m": camera_clearance,
    }
    if math.dist(camera_after, (x, y, z)) > 15.0 or camera_clearance < 5.0:
        raise RuntimeError(f"Survey camera did not clear the native flight path: {evidence['path_probe_camera']}")

    for name, t, ned, yaw in pts:
        if hit(ned, yaw):
            if t <= T_INIT_HOLD:
                raise StagingPathCollision(name, t, ned)
            raise RuntimeError(f"Path collision at {name}_t{t:.1f} NED={ned}")
    if "native_rejoin_turn_y_ned_m" in task["site"]:
        x, y, z = native_lane_entry(task)
        yaw = rotate_yard_yaw(task, task["site"]["heading_deg"])
        entry_samples = 0
        for forward in np.linspace(0.0, LANE_ENTRY_TRACKING_LENGTH_M, 11):
            for side in (-LANE_ENTRY_LATERAL_MARGIN_M, LANE_ENTRY_LATERAL_MARGIN_M):
                ned = [float(v) for v in rotate_yard_point(task, [x + side, y - forward, z])]
                if hit(ned, yaw):
                    raise RuntimeError(f"Native lane entry lacks lateral tracking margin at world NED={ned}")
                entry_samples += 1
        evidence["entry_tracking_clearance"] = {
            "samples": entry_samples, "lateral_margin_m": LANE_ENTRY_LATERAL_MARGIN_M,
        }
    print(f"ContainerYard_Night path clearance probe OK ({len(pts)} pts)", flush=True)
    floor_points = (point for i, (_, _, point, _) in enumerate(pts) if i // len(NAMES) % 3 == 0)
    unique = list(dict.fromkeys(tuple(round(v, 2) for v in point) for point in floor_points))
    floors = route_ground(client, unique, step_wait)
    limits = task["criteria"]
    for pose, floor in zip(unique, floors, strict=True):
        if not limits["min_agl_m"] <= floor - pose[2] <= limits["max_agl_m"]:
            raise ValueError(f"Native surface fails route AGL limits at {pose}: ground={floor}")


def setup_scene(api, task):
    client = api.client
    client.request("vset /action/game/pause")
    for cvar in ("r.BloomQuality 0", "r.MotionBlurQuality 0", "r.DepthOfFieldQuality 0", "r.LensFlareQuality 0"):
        client.request(f"vrun {cvar}")

    ov = task["overview_camera"]
    ex, ey, ez = ned_m_to_ue_cm(rotate_yard_point(task, ov["eye_ned_m"]))
    p, y, r = ov["rotation_pyr_deg"]
    y = rotate_yard_yaw(task, y)
    client.request(f"vset /camera/0/location {ex} {ey} {ez}")
    client.request(f"vset /camera/0/rotation {p} {y} {r}")
    client.request(f"vset /camera/0/fov {ov['hfov_deg']}")

    cam_cfg = task["camera"]
    mount_yaws = dict.fromkeys(NAMES, 90.0)
    spawn_origins_ue = {}
    for idx, name in enumerate(NAMES):
        pos_ned, yaw = reference_pose(task, name, 0.0)
        ue_cm = ned_m_to_ue_cm(rotate_yard_point(task, pos_ned))
        yaw = rotate_yard_yaw(task, yaw)
        spawn_origins_ue[name] = ue_cm
        tmp_ue = [ue_cm[0], ue_cm[1], ue_cm[2] + 1500.0 + 400.0 * idx]
        api.new_obj_fromPath(DRONE_ASSET_PATH, name, tmp_ue, [0.0, yaw, 0.0])
        client.request(f"vset /object/{name}/scale 0.1 0.1 0.1")
        client.request(f"vset /object/{name}/location {ue_cm[0]} {ue_cm[1]} {ue_cm[2]}")
        client.request(f"vbp {name} set_random 0")
        client.request(f"vbp {name} set_interval 1000")
        client.request(f"vbp {name} set_phy 1")
        client.request(f"vbp {name} set_rotation {yaw - 180.0:.2f}")
        col_res = json.loads(client.request(f"vbp {name} nav_update_collision"))
        if float(col_res.get("ReturnValue", -1)) <= 0:
            raise RuntimeError(f"Invalid collision radius for {name}: {col_res}")
        client.request(f"vbp {name} set_move 0 0 0 0")
        client.request(f"vbp {name} set_app {0 if name == SCOUT else idx}")

    for _ in range(4):
        step_wait(client, STEP_TICKS)

    for name in NAMES:
        ue_cm = spawn_origins_ue[name]
        _, yaw = reference_pose(task, name, 0.0)
        yaw = rotate_yard_yaw(task, yaw)
        client.request(f"vset /object/{name}/location {ue_cm[0]} {ue_cm[1]} {ue_cm[2]}")
        client.request(f"vbp {name} set_rotation {yaw - 180.0:.2f}")
        client.request(f"vbp {name} set_cam 0 40 0 0 {cam_cfg['mount_pitch_deg']:.1f} 90.0")
        if _parse_hit(client.request(f"vbp {name} get_hit")):
            raise RuntimeError(f"{name} hit obstacle during staging settle")

    cam_tokens = str(client.request("vget /cameras")).strip().split()
    cam_ids = {"overview": 0}
    for name in NAMES:
        matched = [idx for idx, tok in enumerate(cam_tokens) if f"CID-{name}-" in tok]
        if not matched:
            raise RuntimeError(f"Camera not found for {name} in {cam_tokens}")
        cam_ids[name] = matched[0]
        client.request(f"vset /camera/{cam_ids[name]}/fov {cam_cfg['hfov_deg']}")

    for _ in range(2):
        step_wait(client, 2)
        for cid in cam_ids.values():
            client.request(f"vget /camera/{cid}/lit bmp", timeout=30)

    for name in NAMES:
        ue_cm = spawn_origins_ue[name]
        _, yaw = reference_pose(task, name, 0.0)
        yaw = rotate_yard_yaw(task, yaw)
        cam_rot = _parse_floats(client.request(f"vget /camera/{cam_ids[name]}/rotation"), 3)
        cam_yaw_err = ((yaw - cam_rot[1] + 180.0) % 360.0) - 180.0
        if abs(cam_yaw_err) > 5.0:
            mount_yaws[name] += cam_yaw_err
            client.request(f"vbp {name} set_cam 0 40 0 0 {cam_cfg['mount_pitch_deg']:.1f} {mount_yaws[name]:.2f}")
            step_wait(client, 1)
            client.request(f"vget /camera/{cam_ids[name]}/lit bmp", timeout=30)
        client.request(f"vset /object/{name}/location {ue_cm[0]} {ue_cm[1]} {ue_cm[2]}")
        client.request(f"vbp {name} set_rotation {yaw - 180.0:.2f}")
        client.request(f"vbp {name} set_move 0 0 0 0")
    step_wait(client, 2)
    return cam_ids, mount_yaws


def recenter_mounted_eye(client, task, name, cid, mount_yaw, evidence):
    pitch = task["camera"]["mount_pitch_deg"]
    start, yaw = reference_pose(task, name, 0.0)
    world_yaw = math.radians(rotate_yard_yaw(task, yaw))
    eye_ue = np.asarray(ned_m_to_ue_cm(rotate_yard_point(task, start)))
    # Leave the lens just ahead of the airframe while keeping the surveyed perspective.
    eye_ue += [30.0 * math.cos(world_yaw), 30.0 * math.sin(world_yaw), 0.0]

    def place(offset):
        x, y, z = offset
        client.request(f"vbp {name} set_cam {x:.2f} {y:.2f} {z:.2f} 0 {pitch:.2f} {mount_yaw:.2f}")
        step_wait(client, 3)
        return np.asarray(_parse_floats(client.request(f"vget /camera/{cid}/location")))

    default = np.asarray(DEFAULT_MOUNT_CM)
    original = place(default)
    airframe = _parse_floats(client.request(f"vget /object/{name}/location"))
    sample = 60.0
    response = np.column_stack([(place(default + axis * sample) - original) / sample for axis in np.eye(3)])
    move, _, _, _ = np.linalg.lstsq(response, eye_ue - original, rcond=0.02)
    predicted_error = np.linalg.norm(original + response @ move - eye_ue)
    evidence.update(
        original_world_ned_m=ue_cm_to_ned_m(original), target_world_ned_m=ue_cm_to_ned_m(eye_ue),
        airframe_world_ned_m=ue_cm_to_ned_m(airframe), predicted_error_m=float(predicted_error / 100.0),
    )
    if predicted_error > 30.0 or np.linalg.norm(move) > 3500.0:
        place(default)
        evidence["rejection"] = "Mounted offset could not reach the verified eye position"
        return
    offset = default + move
    actual = place(offset)
    error = math.dist(actual, eye_ue)
    evidence.update(requested_mount_local_cm=offset.tolist(), actual_world_ned_m=ue_cm_to_ned_m(actual),
                    error_m=error / 100.0)
    if error > 30.0:
        place(default)
        evidence["rejection"] = "Mounted eye did not settle at the verified position"


def validate_mounted_staging(client, task, cam_ids, mount_yaws, survey, evidence_dir):
    nominal_fov = task["camera"]["hfov_deg"]
    fovs = [nominal_fov, nominal_fov] + [value for value in (114.0, 120.0, 126.0, 132.0) if value > nominal_fov]
    attempts = survey["mounted_camera_trials"] = {}
    calibrations = survey["mounted_eye_calibrations"] = {}
    accepted = {}
    for name in NAMES:
        cid = cam_ids[name]
        readings = attempts[name] = []
        for index, fov in enumerate(fovs):
            if index == 1:
                calibration = calibrations[name] = {}
                recenter_mounted_eye(client, task, name, cid, mount_yaws[name], calibration)
                if "rejection" in calibration:
                    continue
            client.request(f"vset /camera/{cid}/fov {fov}")
            step_wait(client, 2)
            actual_fov = float(client.request(f"vget /camera/{cid}/fov"))
            pose_ue = _parse_floats(client.request(f"vget /camera/{cid}/location"))
            rotation = _parse_floats(client.request(f"vget /camera/{cid}/rotation"))
            preview = evidence_dir / f"{name}-attempt-{index:02d}.png"
            trial = {"camera_id": cid, "requested_hfov_deg": fov, "hfov_deg": actual_fov,
                     "position_world_ned_m": ue_cm_to_ned_m(pose_ue), "rotation_pyr_deg": rotation,
                     "image": preview.name, "mask": preview.with_stem(preview.stem + "-mask").name}
            readings.append(trial)
            try:
                visibility = staging_stack_frame(client, name, survey["target_colors_bgr"], preview, camera=cid)
                if abs(actual_fov - fov) > 1.0:
                    raise ValueError(f"Mounted camera {cid} reports {actual_fov:.1f}° for requested {fov:.1f}°")
            except ValueError as error:
                trial["rejection"] = str(error)
                continue
            accepted[name] = {**visibility, "hfov_deg": actual_fov}
            break
        else:
            raise ValueError(f"{name} has no valid mounted first frame: {readings[-1]['rejection']}")
    task["camera"]["mounted_hfov_deg"] = {name: reading["hfov_deg"] for name, reading in accepted.items()}
    return accepted


def read_observations(api, task, cam_ids, stamp_ns, prev_pos_ned, dt_s):
    client = api.client
    cam_cfg = task["camera"]
    agents = {}
    for name in NAMES:
        loc_ue = _parse_floats(client.request(f"vget /object/{name}/location"), 3)
        rot_pyr = _parse_floats(client.request(f"vget /object/{name}/rotation"), 3)
        hit = _parse_hit(client.request(f"vbp {name} get_hit"))
        cid = cam_ids[name]
        cam_loc_ue = _parse_floats(client.request(f"vget /camera/{cid}/location"), 3)
        cam_rot_pyr = _parse_floats(client.request(f"vget /camera/{cid}/rotation"), 3)
        pos_ned = ue_cm_to_ned_m(loc_ue)
        vel_ned = (
            [(pos_ned[k] - prev_pos_ned[name][k]) / dt_s for k in range(3)]
            if name in prev_pos_ned and dt_s > 0
            else [0.0, 0.0, 0.0]
        )
        agents[name] = {
            "position_world_ned_m": pos_ned,
            "position_ue_cm": loc_ue,
            "velocity_world_ned_mps": vel_ned,
            "quaternion_xyzw": euler_zyx_to_quat(rot_pyr[2], rot_pyr[0], rot_pyr[1]),
            "yaw_deg": rot_pyr[1],
            "landed_state": 1,
            "collision": hit,
            "camera": {
                "position_world_ned_m": ue_cm_to_ned_m(cam_loc_ue),
                "quaternion_xyzw": euler_zyx_to_quat(cam_rot_pyr[2], cam_rot_pyr[0], cam_rot_pyr[1]),
                "hfov_deg": float(client.request(f"vget /camera/{cid}/fov")),
                "size_px": list(cam_cfg["size_px"]),
                "pitch_deg": cam_rot_pyr[0],
                "simulation_timestamp_ns": stamp_ns,
            },
        }
    return agents


def read_images_bgr(api, cam_ids):
    images = {}
    for key in ("overview", *NAMES):
        cid = cam_ids[key]
        raw = api.client.request(f"vget /camera/{cid}/lit bmp", timeout=30)
        images[key] = api.decoder.decode_img(raw, "bmp", False)
    return images


def run_episode(api, task, output_dir, survey):
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    cam_ids, mount_yaws = setup_scene(api, task)
    try:
        survey["initial_visibility"] = validate_mounted_staging(
            api.client, task, cam_ids, mount_yaws, survey, output_dir.parent / "mounted-staging")
    finally:
        write_json(output_dir / "scene.json", survey)
    for name, image in read_images_bgr(api, cam_ids).items():
        cv2.imwrite(str(output_dir / f"initial_{name}.jpg"), image)
    write_json(output_dir / "task_spec.json", task)

    c = task["criteria"]
    open_side = task["parameters"]["open_side"]
    blocked_side = task["parameters"]["blocked_side"]
    frames = []
    milestones = {}
    trails = {n: [] for n in NAMES}
    prev_pos_ned = {}
    staging_origins = None
    los_since_s = None
    los_confirmed = False
    report_emitted = False
    report_time = None
    hold_since_s = None
    hold_s = 0.0

    zero_ns = 1_000_000_000_000
    step_ns = round(STEP * 1e9)
    planned_report_s = post_recon_time_s(task, T_SCOUT_REPORT_NOMINAL)
    max_frames = int(round((motion_duration_s(task) + 2.5) * HZ)) + 1

    video_path = output_dir / "demo_video.mp4"
    writer = DemoVideoWriter(video_path, width=DEMO_W, height=DEMO_H, nominal_hz=HZ)
    traj_payload = {
        "task_id": task["task_id"],
        "parent_task_id": task["parent_task_id"],
        "map": task["map"],
        "scene_id": task["scene_id"],
        "hz": HZ,
        "frames": frames,
    }
    try:
        for index in range(max_frames):
            stamp_ns = zero_ns + index * step_ns
            t_s = index * STEP
            observed = read_observations(api, task, cam_ids, stamp_ns, prev_pos_ned, STEP)
            agents = scoring_agents(task, observed)
            if staging_origins is None:
                staging_origins = {n: list(agents[n]["position_world_ned_m"]) for n in NAMES}
            fm = frame_geometry(task, agents, staging_origins=staging_origins)

            for n in NAMES:
                trails[n].append(list(agents[n]["position_world_ned_m"]))

            if index == 0:
                milestones["initial_staging"] = {"frame": 0, "t_s": 0.0}

            scout_has_los = (fm["scout_los"][blocked_side] if task["site"].get("follower_starts_ned_m")
                             else fm["scout_has_any_los"])
            if scout_has_los:
                los_since_s = t_s if los_since_s is None else los_since_s
                if not los_confirmed and (t_s - los_since_s) >= c["vantage_hold_s"] - 1e-9:
                    los_confirmed = True
                    milestones["scout_los_vantage"] = {"frame": index, "t_s": t_s}
            elif not los_confirmed:
                los_since_s = None

            scout_report = None
            if los_confirmed and (not report_emitted) and t_s >= planned_report_s - 1e-6:
                report_emitted = True
                report_time = t_s
                scout_report = {
                    "event": "scout_report",
                    "reporter": SCOUT,
                    "open_side": open_side,
                    "blocked_side": blocked_side,
                    "scout_pos_ned_m": list(observed[SCOUT]["position_world_ned_m"]),
                    "timestamp_ns": stamp_ns,
                    "t_s": t_s,
                }

            if "scout_los_vantage" in milestones and "causal_departure" not in milestones:
                if report_emitted and fm["max_follower_staging_drift_m"] > c["staging_hold_radius_m"]:
                    milestones["causal_departure"] = {"frame": index, "t_s": t_s}
            if "causal_departure" in milestones and "open_side_bypass" not in milestones:
                if all(agents[n]["position_world_ned_m"][1] <= task["site"]["pier"]["center_ned_m"][1] for n in NAMES):
                    milestones["open_side_bypass"] = {"frame": index, "t_s": t_s}
            if "open_side_bypass" in milestones and fm["all_past_pier_downstream"] and fm["max_speed_mps"] <= c["max_hold_speed_mps"]:
                hold_since_s = t_s if hold_since_s is None else hold_since_s
                hold_s = t_s - hold_since_s
                if "downstream_rejoin_hold" not in milestones and hold_s >= c["joint_hold_s"]:
                    milestones["downstream_rejoin_hold"] = {"frame": index, "t_s": t_s}
            elif "open_side_bypass" in milestones:
                hold_since_s = None
                hold_s = 0.0

            clean_agents = {}
            for n in NAMES:
                a = observed[n]
                clean_agents[n] = {
                    "position_world_ned_m": a["position_world_ned_m"],
                    "velocity_world_ned_mps": a["velocity_world_ned_mps"],
                    "quaternion_xyzw": a["quaternion_xyzw"],
                    "landed_state": a["landed_state"],
                    "collision": a["collision"],
                    "camera": a["camera"],
                }
            rec = {"frame": index, "simulation_timestamp_ns": stamp_ns, "t_s": t_s, "agents": clean_agents}
            if scout_report is not None:
                rec["events"] = [scout_report]
                rec["scout_report"] = scout_report
            frames.append(rec)
            prev_pos_ned = {n: list(observed[n]["position_world_ned_m"]) for n in NAMES}
            for name in NAMES:
                if observed[name]["collision"]:
                    pos = observed[name]["position_world_ned_m"]
                    raise RuntimeError(f"Collision for {name} at t={t_s:.2f}s world NED={pos}")

            images_bgr = read_images_bgr(api, cam_ids)
            command_drones(api.client, task, agents, t_s, report_time)
            demo_bgr = render_demo_frame(
                images_bgr, task, agents, t_s, milestones,
                fm=fm, report_emitted=report_emitted, hold_s=hold_s, trails=trails,
            )
            writer.add_bgr(demo_bgr, stamp_ns, zero_ns)

            if index % 30 == 0:
                print(f"Frame {index:3d} t={t_s:5.2f}s ms={len(milestones)}/5 sep={fm['min_pair_m']:.2f}m", flush=True)
            if "downstream_rejoin_hold" in milestones and hold_s >= c["joint_hold_s"] + 0.5:
                break
            step_wait(api.client, STEP_TICKS)
    finally:
        try:
            writer.close()
        finally:
            write_json(output_dir / "trajectory.json", traj_payload)
    result = evaluate(task, frames)
    write_json(output_dir / "metrics.json", result)
    if not result["success"]:
        raise RuntimeError(f"Episode failed evaluation: {json.dumps(result, ensure_ascii=False)}")
    print(f"L2-9 S2 PASS: {len(frames)} frames, dur={result['duration_s']:.2f}s, causal_lead={result['causal_timing']['causal_lead_s']:.2f}s", flush=True)
    return result


def native_channel_survey(api, settings, diagnostics):
    client = api.client
    client.request("vset /action/game/pause")
    names = [name for name in str(client.request("vget /objects", timeout=30)).split()
             if name.startswith("SM_Container12m")]
    actors = {}
    for index in range(0, len(names), 64):
        batch = names[index:index + 64]
        poses = client.request([f"vget /object/{name}/location" for name in batch], timeout=30)
        actors.update({name: ue_cm_to_ned_m(_parse_floats(pose)) for name, pose in zip(batch, poses, strict=True)})
    attempts = []
    pending = deque((layout, None) for layout in layout_candidates(settings))
    while pending:
        layout, staging_nudge = pending.popleft()
        x, y, side, rotation, height, lane_shift = layout
        preview_dir = diagnostics.parent / f"staging-preview-{len(attempts):02d}"
        trial = {"stack_xy_world_ned_m": [x, y], "open_side": side, "route_rotation_deg": rotation,
                 "requested_agl_m": height, "open_lane_shift_m": lane_shift, "depth_rays": []}
        if staging_nudge:
            name, lateral_m, back_m = staging_nudge
            trial["staging_nudge"] = {"drone": name, "lateral_m": lateral_m, "back_m": back_m}
        attempts.append(trial)
        try:
            with native_collision_probe(api, f"ProbePortCandidate{len(attempts):02d}") as staging_hit:
                task = measure_port_candidate(client, x, y, side, rotation, height, actors, trial, lane_shift=lane_shift,
                                              open_half_width=settings.get("open_lane_probe_half_width_m", 3.5),
                                              preview_dir=preview_dir, staging_hit=staging_hit, staging_nudge=staging_nudge)
                valid, check = verify_barrier_metadata(task)
                if not valid:
                    raise ValueError(f"native obstruction has insufficient dimensions: {check}")
                write_json(diagnostics.parent / f"candidate-{len(attempts) - 1:02d}-task_spec.json", task)
                probe_corridor_and_paths(api, task, staging_hit, trial)
        except StagingPathCollision as error:
            trial["rejection"] = str(error)
            write_json(diagnostics, {"attempts": attempts})
            if staging_nudge is None:
                # Change the footprint after a full-path contact, even if the first placement probe missed it.
                options = ((-0.65, 1.4), (0.70, 1.6), (-0.65, 2.3), (0.70, 2.3))
                pending.extendleft((layout, (error.drone, lateral, back)) for lateral, back in reversed(options))
            continue
        except (ValueError, RuntimeError) as error:
            trial["rejection"] = str(error)
            write_json(diagnostics, {"attempts": attempts})
            continue
        write_json(diagnostics, {"attempts": attempts})
        return task, trial
    raise ValueError(f"No original red stack has a verified closed flank and usable route: {diagnostics}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--work-dir", type=Path)
    parser.add_argument("--runtime-dir", type=Path, default=DEFAULT_RUNTIME_DIR)
    parser.add_argument("--uz-packages", type=Path, default=DEFAULT_UZ_ROOT)
    parser.add_argument("--port", type=int, default=9249)
    parser.add_argument("--graphics-adapter", type=int, default=4)
    parser.add_argument("--startup-timeout", type=float, default=180)
    parser.add_argument("--survey-only", action="store_true")
    args = parser.parse_args()
    output = args.output_dir.resolve()
    if output.exists():
        parser.error(f"Run directory already exists: {output}")
    output.parent.mkdir(parents=True, exist_ok=True)
    stage = Path(tempfile.mkdtemp(prefix=".cofly-l29-s2-", dir=output.parent))
    settings = make_task()["native_port_survey"]
    work = (args.work_dir or stage / "runtime").resolve()
    print(f"Capture workspace: {stage}", flush=True)
    with owned_unrealzoo_port(
        runtime_dir=args.runtime_dir.resolve(), uz_packages=args.uz_packages.resolve(), work_dir=work,
        port=args.port, graphics_adapter=args.graphics_adapter, startup_timeout=args.startup_timeout,
    ) as api:
        task, survey = native_channel_survey(api, settings, stage / "corridor-depth.json")
        result = stage / "episode"
        result.mkdir()
        write_json(result / "task_spec.json", task)
        write_json(result / "scene.json", survey)
        if not args.survey_only:
            run_episode(api, task, result, survey)
    result.rename(output)


if __name__ == "__main__":
    main()
