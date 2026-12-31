"""Launch isolated UnrealZoo StonePineForest on CFS GPU, record L1-4b S2, evaluate, and export deliverables."""
from __future__ import annotations

import argparse
from contextlib import contextmanager
import json
import math
import os
from pathlib import Path
import shutil
import subprocess
import sys
from statistics import mean
import tempfile
import time

import av
import cv2

from controller import (
    DEMO_H,
    DEMO_W,
    HZ,
    STEP,
    STEP_TICKS,
    TOTAL_MOTION_S,
    DemoVideoWriter,
    _parse_floats,
    _parse_hit,
    command_fleet,
    overview_camera_spec,
    render_demo_frame,
    step_wait,
)
from evaluator import (
    PHASE_ORDER,
    euler_zyx_to_quat,
    evaluate,
    frame_geometry,
    load_task_spec,
    load_trajectory,
    make_task,
    ned_m_to_ue_cm,
    ue_cm_to_ned_m,
    wrap,
    write_json,
)

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[2] / "cofly_l1_4_bypass"))
from unrealzoo_bypass_survey import actors_near, aim_initial_pitch, choose_clearance_route, measure_landmark, visible_native_farmhouse
DEFAULT_UZ_ROOT = HERE.parents[5] / "downloads" / "unrealzoo"
DEFAULT_PORT = 9214
DEFAULT_RUNTIME_DIR = DEFAULT_UZ_ROOT / "UnrealZoo_UE5_7_Linux_v3.1.5"
VULKAN_DEPS_CANDIDATES = (
    "/opt/env_isaacsim51/lib/python3.11/site-packages/isaacsim/extscache/omni.gpu_foundation-0.0.0+69cbf6ad.lx64.r.cp311/bin/deps",
    "/usr/local/lib/python3.11/dist-packages/isaacsim/extscache/omni.gpu_foundation-0.0.0+69cbf6ad.lx64.r.cp311/bin/deps",
)
DRONE_ASSET_PATH = "/Game/Drone_Pack/Drone_Bp/BP_Drone_customized.BP_Drone_customized"


def _wait_unrealzoo_ready(proc, log_path: Path, port: int, timeout_s: float) -> None:
    deadline = time.monotonic() + timeout_s
    port_token = f"Start listening on {port}"
    while time.monotonic() < deadline:
        if proc.poll() is not None:
            tail = log_path.read_text(errors="ignore")[-2000:] if log_path.is_file() else ""
            raise RuntimeError(f"UnrealZoo exited early ({proc.returncode}):\n{tail}")
        if log_path.is_file():
            txt = log_path.read_text(errors="ignore")
            if port_token in txt and "Sampling complete" in txt:
                return
        time.sleep(0.3)
    raise TimeoutError(f"UnrealZoo StonePineForest did not become ready within {timeout_s}s")


@contextmanager
def owned_unrealzoo_scene(
    *,
    runtime_dir: Path = DEFAULT_RUNTIME_DIR,
    uz_packages: Path = DEFAULT_UZ_ROOT,
    work_dir: Path = Path("/tmp/uz_l1b_l1_4b_fs"),
    port: int = 9214,
    graphics_adapter: int = 4,
    startup_timeout: float = 180.0,
):
    work_dir = Path(work_dir)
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
        (work_dir / rel).symlink_to(runtime_dir / rel)

    executable = work_dir / bin_rel / app
    shutil.copyfile(runtime_dir / bin_rel / app, executable)
    executable.chmod(0o700)
    (executable.parent / "unrealcv.ini").write_text(
        f"[UnrealCV.Core]\nPort={port}\nWidth=1280\nHeight=720\nFOV=86\n"
        "DisableSKMAnnotation=true\nEnableInput=true\nEnableRightEye=false\n",
        encoding="utf-8",
    )

    env = os.environ.copy()
    ld_extra = [p for p in VULKAN_DEPS_CANDIDATES if Path(p).is_dir()]
    if ld_extra:
        ld_prev = env.get("LD_LIBRARY_PATH", "")
        env["LD_LIBRARY_PATH"] = ":".join(ld_extra + ([ld_prev] if ld_prev else []))

    log_path = work_dir / "ue.log"
    cmd = [
        str(executable),
        app,
        "StonePineForest",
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
    print(f"Launching UnrealZoo StonePineForest on port={port}, gpu={graphics_adapter} in {work_dir}", flush=True)
    proc = subprocess.Popen(cmd, cwd=str(work_dir), env=env, stdout=subprocess.DEVNULL, stderr=subprocess.STDOUT)

    for pkg in (uz_packages / "runtime-packages", uz_packages / "unrealzoo-gym"):
        if pkg.is_dir() and str(pkg) not in sys.path:
            sys.path.insert(0, str(pkg))
    from gym_unrealcv.envs.agent.character import Character_API

    api = None
    try:
        _wait_unrealzoo_ready(proc, log_path, port, startup_timeout)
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


def verify_mp4_stream(mp4_path: Path, expected_frames: int, expected_size: tuple[int, int]) -> None:
    count = 0
    with av.open(str(mp4_path)) as container:
        for frame in container.decode(video=0):
            if (frame.width, frame.height) != expected_size:
                raise RuntimeError(f"{mp4_path}: unexpected resolution {(frame.width, frame.height)}")
            count += 1
    if count != expected_frames:
        raise RuntimeError(f"{mp4_path}: expected {expected_frames} frames, decoded {count}")


def setup_scene(api, task: dict) -> dict[str, int]:
    names = tuple(task["formation"]["slots_body_m"])
    client = api.client
    client.request("vset /action/game/pause")
    for cvar in ("r.BloomQuality 0", "r.MotionBlurQuality 0", "r.DepthOfFieldQuality 0", "r.LensFlareQuality 0"):
        client.request(f"vrun {cvar}")

    ov_spec = overview_camera_spec(task)
    ex, ey, ez = ned_m_to_ue_cm(ov_spec["position_world_ned_m"])
    client.request(f"vset /camera/0/location {ex} {ey} {ez}")
    client.request(f"vset /camera/0/rotation {ov_spec['pitch_deg']:.3f} {ov_spec['yaw_deg']:.3f} 0.0")
    client.request(f"vset /camera/0/fov {ov_spec['hfov_deg']}")

    init_slots = task["milestones"]["initial_formation"]
    cam_cfg = task["camera_mount"]
    yaw = float(task["site"]["heading_deg"])

    for idx, name in enumerate(names):
        ue_cm = ned_m_to_ue_cm(init_slots[name]["world_ned_m"])
        tmp_ue = [ue_cm[0], ue_cm[1], ue_cm[2] + 150.0 * idx]
        api.new_obj_fromPath(DRONE_ASSET_PATH, name, tmp_ue, [0.0, yaw, 0.0])
        client.request(f"vset /object/{name}/scale 0.1 0.1 0.1")
        client.request(f"vset /object/{name}/location {ue_cm[0]} {ue_cm[1]} {ue_cm[2]}")
        client.request(f"vset /object/{name}/rotation 0.0 {yaw:.2f} 0.0")
        client.request(f"vbp {name} set_phy 1")
        client.request(f"vbp {name} set_random 0")
        client.request(f"vbp {name} set_interval 1000")
        col_res = json.loads(client.request(f"vbp {name} nav_update_collision"))
        if float(col_res.get("ReturnValue", -1)) <= 0:
            raise RuntimeError(f"Invalid collision radius for {name}: {col_res}")
        client.request(f"vbp {name} set_move 0 0 0 0")
        client.request(f"vbp {name} set_app {idx % 4}")

    for _ in range(6):
        step_wait(client, STEP_TICKS)

    for name in names:
        ue_cm = ned_m_to_ue_cm(init_slots[name]["world_ned_m"])
        client.request(f"vset /object/{name}/location {ue_cm[0]} {ue_cm[1]} {ue_cm[2]}")
        client.request(f"vset /object/{name}/rotation 0.0 {yaw:.2f} 0.0")
        client.request(f"vbp {name} set_cam 0 40 0 0 {cam_cfg['pitch_deg']:.1f} 90.0")
        if _parse_hit(client.request(f"vbp {name} get_hit")):
            raise RuntimeError(f"{name} hit obstacle during staging settle")

    cam_tokens = str(client.request("vget /cameras")).strip().split()
    cam_ids = {"overview": 0}
    for name in names:
        matched = [idx for idx, tok in enumerate(cam_tokens) if f"CID-{name}-" in tok]
        if not matched:
            raise RuntimeError(f"Camera not found for {name} in {cam_tokens}")
        cam_ids[name] = matched[0]
        client.request(f"vset /camera/{cam_ids[name]}/fov {cam_cfg['hfov_deg']}")

    for _ in range(2):
        step_wait(client, 2)
        for cid in cam_ids.values():
            client.request(f"vget /camera/{cid}/lit bmp", timeout=30)

    landmark = task["site"]["landmark"]
    target = [*landmark["center_ned_m"], mean(landmark["bounds_z_ned_m"])]
    viewpoints = {}
    for name in names:
        ue_cm = ned_m_to_ue_cm(init_slots[name]["world_ned_m"])
        client.request(f"vset /object/{name}/location {ue_cm[0]} {ue_cm[1]} {ue_cm[2]}")
        client.request(f"vset /object/{name}/rotation 0.0 {yaw:.2f} 0.0")
        client.request(f"vbp {name} set_move 0 0 0 0")
        camera = cam_ids[name]
        camera_position = ue_cm_to_ned_m(_parse_floats(client.request(f"vget /camera/{camera}/location"), 3))
        dx, dy, dz = [goal - position for goal, position in zip(target, camera_position)]
        target_yaw = math.degrees(math.atan2(dy, dx))
        target_pitch = -math.degrees(math.atan2(dz, math.hypot(dx, dy)))

        def read_camera_rotation():
            step_wait(client, 2)
            client.request(f"vget /camera/{camera}/lit bmp", timeout=30)
            return _parse_floats(client.request(f"vget /camera/{camera}/rotation"), 3)

        baseline = read_camera_rotation()
        client.request(f"vbp {name} set_cam 0 40 0 0 {cam_cfg['pitch_deg'] + 6.0:.2f} 97.0")
        perturbed = read_camera_rotation()
        pitch_per_degree = wrap(perturbed[0] - baseline[0]) / 6.0
        yaw_per_degree = wrap(perturbed[1] - baseline[1]) / 7.0
        if min(abs(pitch_per_degree), abs(yaw_per_degree)) >= 0.2:
            mount_pitch = cam_cfg["pitch_deg"] + wrap(target_pitch - baseline[0]) / pitch_per_degree
            mount_yaw = 90.0 + wrap(target_yaw - baseline[1]) / yaw_per_degree
            if abs(mount_pitch) <= 90.0 and abs(mount_yaw - 90.0) <= 90.0:
                client.request(f"vbp {name} set_cam 0 40 0 0 {mount_pitch:.2f} {mount_yaw:.2f}")
        actual = read_camera_rotation()
        if max(abs(wrap(target_pitch - actual[0])), abs(wrap(target_yaw - actual[1]))) > 4.0:
            client.request(f"vset /camera/{camera}/rotation {target_pitch:.2f} {target_yaw:.2f} 0.0")
            actual = read_camera_rotation()
        viewpoints[name] = {"target_pitch_deg": target_pitch, "target_yaw_deg": target_yaw, "before_pyr_deg": baseline,
                            "calibration_pyr_deg": perturbed, "settled_pyr_deg": actual, "position_ned_m": camera_position}
    task["initial_viewpoints"] = viewpoints
    step_wait(client, 2)
    return cam_ids


def read_observations(api, task: dict, cam_ids: dict, stamp_ns: int, prev_pos_ned: dict, dt_s: float) -> dict:
    client = api.client
    cam_cfg = task["camera_mount"]
    agents = {}
    for name in tuple(task["formation"]["slots_body_m"]):
        loc_ue = _parse_floats(client.request(f"vget /object/{name}/location"), 3)
        rot_pyr = _parse_floats(client.request(f"vget /object/{name}/rotation"), 3)
        hit = _parse_hit(client.request(f"vbp {name} get_hit"))
        cid = cam_ids[name]
        cam_loc_ue = _parse_floats(client.request(f"vget /camera/{cid}/location"), 3)
        cam_rot_pyr = _parse_floats(client.request(f"vget /camera/{cid}/rotation"), 3)

        pos_ned = ue_cm_to_ned_m(loc_ue)
        vel_ned = [(pos_ned[k] - prev_pos_ned[name][k]) / dt_s for k in range(3)] if (name in prev_pos_ned and dt_s > 0) else [0.0, 0.0, 0.0]

        agents[name] = {
            "position_world_ned_m": pos_ned,
            "position_ue_cm": loc_ue,
            "velocity_world_ned_mps": vel_ned,
            "quaternion_xyzw": euler_zyx_to_quat(rot_pyr[2], rot_pyr[0], rot_pyr[1]),
            "yaw_deg": rot_pyr[1],
            "collision": hit,
            "camera": {
                "position_world_ned_m": ue_cm_to_ned_m(cam_loc_ue),
                "quaternion_xyzw": euler_zyx_to_quat(cam_rot_pyr[2], cam_rot_pyr[0], cam_rot_pyr[1]),
                "hfov_deg": float(cam_cfg["hfov_deg"]),
                "size_px": list(cam_cfg["size_px"]),
                "simulation_timestamp_ns": stamp_ns,
            },
        }
    return agents


def read_images_bgr(api, cam_ids: dict) -> dict:
    images = {}
    for key in cam_ids:
        raw = api.client.request(f"vget /camera/{cam_ids[key]}/lit bmp", timeout=30)
        images[key] = api.decoder.decode_img(raw, "bmp", False)
    return images


def settle_start_heading(api, task, cam_ids):
    heading = task["site"]["heading_deg"]
    previous = {}
    readings = []
    for frame in range(100):
        agents = read_observations(api, task, cam_ids, 1_000_000_000_000 + round(frame * STEP * 1e9), previous, STEP)
        previous = {name: row["position_world_ned_m"] for name, row in agents.items()}
        yaws = {name: row["yaw_deg"] for name, row in agents.items()}
        readings.append(yaws)
        if (all(abs(wrap(value - heading)) <= 3.0 for value in yaws.values())
                and all(math.hypot(*row["velocity_world_ned_mps"]) <= task["criteria"]["start_speed_mps"] for row in agents.values())):
            break
        command_fleet(api.client, task, agents, 0.0)
        step_wait(api.client, STEP_TICKS)
    for name in tuple(task["formation"]["slots_body_m"]):
        api.client.request(f"vbp {name} set_move 0 0 0 0")
    return readings


def record_episode(api, task: dict, output_dir: Path) -> tuple[list[dict], dict]:
    names = tuple(task["formation"]["slots_body_m"])
    output_dir.mkdir(parents=True, exist_ok=True)
    cam_ids = setup_scene(api, task)
    write_json(output_dir / "initial_viewpoints.json", task["initial_viewpoints"])
    alignment = settle_start_heading(api, task, cam_ids)
    images = read_images_bgr(api, cam_ids)
    visibility = {}
    attempts = {}
    landmark = task["site"]["landmark"]
    heading = task["site"]["heading_deg"]
    for name in names:
        camera = cam_ids[name]
        view = task["initial_viewpoints"][name]
        logs = []
        for correction in (None, -25.0, -34.0, 0.0, 10.0, -16.4, 25.0):
            pitch, yaw = view["target_pitch_deg"], view["target_yaw_deg"]
            if correction is not None:
                result = api.client.request(f"vset /camera/{camera}/rotation {pitch:.2f} {yaw + correction:.2f} 0.0")
                if "error" in str(result).lower():
                    logs.append({"yaw_correction_deg": correction, "camera_error": str(result)})
                    continue
                raw = api.client.request(f"vget /camera/{camera}/lit bmp", timeout=30)
                images[name] = api.decoder.decode_img(raw, "bmp", False)
            try:
                evidence = visible_native_farmhouse(api.client, {name: camera}, {name: images[name]}, landmark)
            except ValueError as error:
                logs.append({"yaw_correction_deg": correction, "framing_error": str(error)})
                if correction is not None:
                    cv2.imwrite(str(output_dir / f"initial_probe_{name}_{correction:+.1f}.jpg"), images[name])
                continue
            actual = _parse_floats(api.client.request(f"vget /camera/{camera}/rotation"), 3)
            visibility[name] = {**evidence[name], "camera_rotation_at_capture_pyr_deg": actual}
            logs.append({"yaw_correction_deg": correction, "accepted": True, "camera_rotation_pyr_deg": actual})
            break
        attempts[name] = logs
    staged = read_observations(api, task, cam_ids, 1_000_000_000_000, {}, STEP)
    body_yaws = {name: observation["yaw_deg"] for name, observation in staged.items()}
    if any(abs(wrap(yaw - heading)) > task["criteria"]["start_heading_error_deg"] for yaw in body_yaws.values()):
        alignment.extend(settle_start_heading(api, task, cam_ids))
        body_yaws = alignment[-1]
        images = read_images_bgr(api, cam_ids)
        for name in names:
            try:
                evidence = visible_native_farmhouse(api.client, {name: cam_ids[name]}, {name: images[name]}, landmark)
                actual = _parse_floats(api.client.request(f"vget /camera/{cam_ids[name]}/rotation"), 3)
                visibility[name] = {**evidence[name], "camera_rotation_at_capture_pyr_deg": actual}
            except ValueError as error:
                visibility.pop(name, None)
                attempts[name].append({"after_heading_alignment_error": str(error)})
    write_json(output_dir / "initial_body_heading.json", {"expected_yaw_deg": heading, "observed_yaw_deg": body_yaws,
                                                          "alignment_readback_yaw_deg": alignment})
    for name, image in images.items():
        if not cv2.imwrite(str(output_dir / f"initial_{name}.jpg"), image):
            raise OSError(f"Cannot write the initial view for {name}")
    write_json(output_dir / "initial_view_trials.json", attempts)
    if set(visibility) != set(names):
        raise ValueError(f"Cannot obtain a full surveyed farmhouse view for {set(names) - set(visibility)}; see initial_view_trials.json")
    if any(abs(wrap(yaw - heading)) > task["criteria"]["start_heading_error_deg"] for yaw in body_yaws.values()):
        raise ValueError(f"Farmhouse framing changed the vehicle headings: {body_yaws}")
    write_json(output_dir / "initial_visibility.json", visibility)

    c = task["criteria"]
    frames = []
    reached_phases = {}
    phase_idx = 0
    hold_since = None
    prev_pos_ned = {}
    trail_xy = []

    zero_ns = 1_000_000_000_000
    step_ns = round(STEP * 1e9)
    max_frames = int((TOTAL_MOTION_S + 3.0) * HZ)

    video_path = output_dir / "demo_video.mp4"
    writer = DemoVideoWriter(video_path, width=DEMO_W, height=DEMO_H, nominal_hz=HZ)
    try:
        for idx in range(max_frames):
            stamp_ns = zero_ns + idx * step_ns
            t = idx * STEP
            agents = read_observations(api, task, cam_ids, stamp_ns, prev_pos_ned, STEP)
            prev_pos_ned = {n: list(agents[n]["position_world_ned_m"]) for n in names}
            for n in names:
                if agents[n]["collision"] and (task["site"]["ground_z_ned_m"] - agents[n]["position_world_ned_m"][2]) > c["ground_contact_margin_m"]:
                    raise RuntimeError(f"Airborne collision for {n} at t={t:.2f}s")

            images_bgr = images if idx == 0 else read_images_bgr(api, cam_ids)
            geom = frame_geometry(task, agents)
            trail_xy.append(geom["centroid_ned_m"][:2])

            agl_ok = c["min_agl_m"] <= geom["min_agl_m"] and geom["max_agl_m"] <= c["max_agl_m"]
            slot_ok = geom["max_slot_error_m"] <= c["max_slot_error_m"]
            heading_ok = geom["max_heading_error_deg"] <= c["heading_error_deg"]
            right_clr_ok = geom["all_on_right_side"] and geom["min_lateral_clearance_m"] >= c["min_lateral_clearance_m"]

            if idx == 0:
                if not (agl_ok and geom["max_slot_error_m"] <= c["start_slot_error_m"] and geom["max_speed_mps"] <= c["start_speed_mps"]):
                    raise RuntimeError(f"Initial V-formation rejected: {geom}")
                reached_phases["initial_formation"] = {"frame": idx, "t_s": t}
                phase_idx = 1

            c_along = geom["centroid_along_m"]
            if phase_idx == 1 and c_along >= geom["along_lo_m"] - 2.0 and slot_ok and heading_ok and agl_ok and right_clr_ok:
                reached_phases["approach_landmark"] = {"frame": idx, "t_s": t}
                phase_idx = 2
            if phase_idx == 2 and c_along >= geom["along_center_m"] and slot_ok and heading_ok and agl_ok and right_clr_ok:
                reached_phases["pass_landmark_right"] = {"frame": idx, "t_s": t}
                phase_idx = 3
            if phase_idx == 3 and geom["all_past_landmark"] and slot_ok and heading_ok and agl_ok and geom["all_outside_aabb_right"]:
                reached_phases["clear_landmark_corridor"] = {"frame": idx, "t_s": t}
                phase_idx = 4

            terminal_ok = geom["all_past_finish"] and geom["max_slot_error_m"] <= c["hold_slot_error_m"] and heading_ok and agl_ok and geom["max_speed_mps"] <= c["max_hold_speed_mps"]
            if phase_idx == 4 and terminal_ok:
                reached_phases["cross_finish_line_hold"] = {"frame": idx, "t_s": t}
                phase_idx = 5

            hold_since = (hold_since if hold_since is not None else t) if (phase_idx == len(PHASE_ORDER) and terminal_ok) else None
            hold_s = (t - hold_since) if hold_since is not None else 0.0

            demo_bgr = render_demo_frame(
                images_bgr, task, agents, t, reached_phases,
                hold_s=hold_s, trail_xy=tuple(trail_xy),
            )
            writer.add_bgr(demo_bgr, stamp_ns, zero_ns)

            command_fleet(api.client, task, agents, t)
            frames.append({"frame": idx, "simulation_timestamp_ns": stamp_ns, "t_s": t, "agents": agents})
            if idx % 30 == 0:
                print(
                    f"Frame {idx:3d}  t={t:5.2f}s  ms={len(reached_phases)}/5  "
                    f"clrR={geom['min_lateral_clearance_m']:.2f}m  slot_err={geom['max_slot_error_m']:.3f}m",
                    flush=True,
                )
            if phase_idx == len(PHASE_ORDER) and hold_since is not None and hold_s >= c["joint_hold_s"] + 0.40:
                break
            step_wait(api.client, STEP_TICKS)
    finally:
        writer.close()

    metrics = evaluate(task, frames)
    write_json(output_dir / "metrics.json", metrics)
    write_json(output_dir / "trajectory.json", {
        "task_id": task["task_id"],
        "task_slug": task["task_slug"],
        "scene_id": task["scene_id"],
        "map": task["map"],
        "hz": HZ,
        "frames": frames,
    })
    if not metrics["success"]:
        raise RuntimeError(f"Episode failed evaluation: {json.dumps(metrics, ensure_ascii=False)}")
    verify_mp4_stream(video_path, len(frames), (DEMO_W, DEMO_H))
    return frames, metrics


def survey_site(client, spec):
    site = spec["site"]
    landmark = site["landmark"]
    expected = landmark["actor_name"]
    actors = actors_near(client, f"^{expected}$", landmark["center_ned_m"], 6.0)
    if len(actors) != 1:
        raise ValueError(f"Expected the existing farmhouse {expected}: {actors}")
    result = measure_landmark(client, actors, step_wait)
    x0, x1 = result["bounds_x_ned_m"]
    y0, y1 = result["bounds_y_ned_m"]
    if not (4.0 < x1 - x0 < 19.0 and 4.0 < y1 - y0 < 19.0):
        raise ValueError(f"Unexpected farmhouse extent: {result}")
    cx, cy = mean((x0, x1)), mean((y0, y1))
    z = spec["parameters"]["flight_z_ned_m"]
    right = y1 + 4.5
    site.update(
        start_center_ned_m=[x0 - 26.0, cy + 1.2, z], approach_center_ned_m=[x0 - 5.5, right, z],
        abreast_center_ned_m=[cx, right, z], clear_pier_center_ned_m=[x1 + 5.5, right, z],
        goal_center_ned_m=[x1 + 13.0, right, z],
    )
    landmark.update(center_ned_m=[cx, cy], bounds_x_ned_m=[x0, x1], bounds_y_ned_m=[y0, y1],
                    bounds_z_ned_m=[result["top_z_ned_m"], site["ground_z_ned_m"]], right_edge_y_ned_m=y1)
    return spec, result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--spec", type=Path, default=HERE / "task_spec.json")
    parser.add_argument("--work-dir", type=Path)
    parser.add_argument("--runtime-dir", type=Path, default=DEFAULT_RUNTIME_DIR)
    parser.add_argument("--uz-packages", type=Path, default=DEFAULT_UZ_ROOT)
    parser.add_argument("--graphics-adapter", type=int, default=4)
    parser.add_argument("--port", type=int, default=DEFAULT_PORT)
    parser.add_argument("--startup-timeout", type=float, default=180.0)
    parser.add_argument("--offline-verify", action="store_true")
    args = parser.parse_args()
    output = args.output_dir.resolve()

    if args.offline_verify:
        frozen = load_task_spec(output / "task_spec.json")
        frames = load_trajectory(output / "trajectory.json")
        metrics = evaluate(frozen, frames)
        verify_mp4_stream(output / "demo_video.mp4", len(frames), (DEMO_W, DEMO_H))
        print(json.dumps(metrics, ensure_ascii=False, indent=2))
        raise SystemExit(0 if metrics["success"] else 1)

    if output.exists():
        parser.error(f"Run already exists: {output}")
    output.parent.mkdir(parents=True, exist_ok=True)
    staging = Path(tempfile.mkdtemp(prefix=f".{HERE.name}-", dir=output.parent))
    work = (args.work_dir or staging / "runtime").resolve()
    print(f"Capture workspace: {staging}, simulator log: {work / 'ue.log'}", flush=True)
    with owned_unrealzoo_scene(
        runtime_dir=args.runtime_dir.resolve(), uz_packages=args.uz_packages.resolve(), work_dir=work,
        port=args.port, graphics_adapter=args.graphics_adapter, startup_timeout=args.startup_timeout,
    ) as api:
        client = api.client
        client.request("vset /action/game/pause")
        spec, survey = survey_site(client, load_task_spec(args.spec))
        site = spec["site"]
        start, approach = site["start_center_ned_m"], site["approach_center_ned_m"]
        z = start[2]
        candidates = []
        clear_key = "clear_landmark_center_ned_m" if spec["scene_id"] == "arctic" else "clear_pier_center_ned_m"
        route_keys = ("approach_center_ned_m", "abreast_center_ned_m", clear_key, "goal_center_ned_m")
        side = -1.0 if spec["scene_id"] == "arctic" else 1.0
        for offset in (0.0, 3.0, 6.0, 9.0):
            for start_shift in (0.0, -6.0, 4.0):
                row = {
                    "start_center_ned_m": [start[0] + start_shift, start[1] + side * offset * 0.6, z],
                }
                for key in route_keys:
                    row[key] = [site[key][0], site[key][1] + side * offset, z]
                if approach[0] - row["start_center_ned_m"][0] >= 6.0:
                    candidates.append(row)
        task, clearance = choose_clearance_route(client, spec, candidates, step_wait,
                                                staging / "route-depth-survey.json", make_task)
        task["camera_mount"]["pitch_deg"] = aim_initial_pitch(task)
        survey["terrain_clearance"] = clearance
        destination = staging / "episode"
        destination.mkdir()
        write_json(destination / "task_spec.json", task)
        write_json(destination / "scene.json", {"site": task["site"], "map": task["map"], "landmark_survey": survey})
        _, metrics = record_episode(api, task, destination)
    destination.rename(output)
    print(f"Published {output} with {metrics['frames']} frames", flush=True)


if __name__ == "__main__":
    main()
