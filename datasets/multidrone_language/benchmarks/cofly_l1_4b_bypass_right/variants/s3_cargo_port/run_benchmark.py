"""Launch isolated UnrealZoo ContainerYard_Night on CFS GPU, record L1-4b S3, evaluate, and export deliverables."""
from __future__ import annotations

import argparse
from contextlib import contextmanager
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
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
    reference_pose,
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
from unrealzoo_bypass_survey import actors_near, actor_colors, initial_visibility, route_ground
DEFAULT_UZ_ROOT = HERE.parents[5] / "downloads" / "unrealzoo"
DEFAULT_PORT = 9216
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
    raise TimeoutError(f"UnrealZoo ContainerYard_Night did not become ready within {timeout_s}s")


@contextmanager
def owned_unrealzoo_scene(
    *,
    runtime_dir: Path = DEFAULT_RUNTIME_DIR,
    uz_packages: Path = DEFAULT_UZ_ROOT,
    work_dir: Path = Path("/tmp/uz_l1b_l1_4b_cp"),
    port: int = 9216,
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
        tmp_ue = [ue_cm[0], ue_cm[1], ue_cm[2] + 1500.0 + 400.0 * idx]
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

    for name in names:
        ue_cm = ned_m_to_ue_cm(init_slots[name]["world_ned_m"])
        cam_rot = _parse_floats(client.request(f"vget /camera/{cam_ids[name]}/rotation"), 3)
        cam_yaw_err = wrap(yaw - cam_rot[1])
        if abs(cam_yaw_err) > 5.0:
            client.request(f"vbp {name} set_cam 0 40 0 0 {cam_cfg['pitch_deg']:.1f} {90.0 + cam_yaw_err:.2f}")
            step_wait(client, 1)
            client.request(f"vget /camera/{cam_ids[name]}/lit bmp", timeout=30)
        client.request(f"vset /object/{name}/location {ue_cm[0]} {ue_cm[1]} {ue_cm[2]}")
        client.request(f"vset /object/{name}/rotation 0.0 {yaw:.2f} 0.0")
        client.request(f"vbp {name} set_move 0 0 0 0")
    step_wait(client, 1)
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


def record_episode(api, task: dict, output_dir: Path, colors) -> tuple[list[dict], dict]:
    names = tuple(task["formation"]["slots_body_m"])
    output_dir.mkdir(parents=True, exist_ok=True)
    cam_ids = setup_scene(api, task)
    for name, image in read_images_bgr(api, cam_ids).items():
        if not cv2.imwrite(str(output_dir / f"initial_{name}.jpg"), image):
            raise OSError(f"Cannot write the initial view for {name}")
    visibility = initial_visibility(api.client, cam_ids, colors)
    write_json(output_dir / "initial_visibility.json", visibility)

    c = task["criteria"]
    frames = []
    reached_phases = {}
    phase_idx = 0
    hold_since = None
    turned_at_stack = False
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
                    write_json(output_dir / "collision.json", {
                        "time_s": t, "drone": n, "agents": agents, "nominal_position_ned_m": reference_pose(task, n, t)[0].tolist(),
                    })
                    write_json(output_dir / "partial_trajectory.json", {"frames": frames})
                    raise RuntimeError(f"Airborne collision for {n} at t={t:.2f}s, position={agents[n]['position_world_ned_m']}")

            images_bgr = read_images_bgr(api, cam_ids)
            geom = frame_geometry(task, agents)
            trail_xy.append(geom["centroid_ned_m"][:2])

            agl_ok = c["min_agl_m"] <= geom["min_agl_m"] and geom["max_agl_m"] <= c["max_agl_m"]
            slot_ok = geom["max_slot_error_m"] <= c["max_slot_error_m"]
            heading_ok = geom["max_heading_error_deg"] <= c["heading_error_deg"]
            right_clr_ok = geom["all_on_right_side"] and geom["min_lateral_clearance_m"] >= c["min_lateral_clearance_m"]

            if idx == 0:
                if not (agl_ok and geom["max_slot_error_m"] <= c["start_slot_error_m"] and geom["max_speed_mps"] <= c["start_speed_mps"]):
                    raise RuntimeError(f"Initial column formation rejected: {geom}")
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

            if any(geom["in_clr_span"].values()) and geom["min_heading_error_deg"] >= c["min_departed_heading_deg"]:
                turned_at_stack = True
            heading_restored = geom["max_heading_error_deg"] <= c["restored_heading_error_deg"]
            if phase_idx == 4 and geom["all_past_finish"] and turned_at_stack and heading_restored:
                reached_phases["restore_initial_heading"] = {"frame": idx, "t_s": t}
                phase_idx = 5

            terminal_ok = heading_restored and geom["all_past_finish"] and geom["max_slot_error_m"] <= c["hold_slot_error_m"] and heading_ok and agl_ok and geom["max_speed_mps"] <= c["max_hold_speed_mps"]
            if phase_idx == 5 and terminal_ok:
                reached_phases["cross_finish_line_hold"] = {"frame": idx, "t_s": t}
                phase_idx = 6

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
                    f"Frame {idx:3d}  t={t:5.2f}s  ms={len(reached_phases)}/{len(PHASE_ORDER)}  "
                    f"clrR={geom['min_lateral_clearance_m']:.2f}m  slot_err={geom['max_slot_error_m']:.3f}m",
                    flush=True,
                )
            if phase_idx == len(PHASE_ORDER) and hold_since is not None and hold_s >= c["joint_hold_s"] + 0.40:
                break
            step_wait(api.client, STEP_TICKS)
    finally:
        writer.close()

    metrics = evaluate(task, frames)
    if not metrics["success"]:
        raise RuntimeError(f"Episode failed evaluation: {json.dumps(metrics, ensure_ascii=False)}")
    write_json(output_dir / "metrics.json", metrics)
    write_json(output_dir / "trajectory.json", {
        "task_id": task["task_id"],
        "task_slug": task["task_slug"],
        "scene_id": task["scene_id"],
        "map": task["map"],
        "hz": HZ,
        "frames": frames,
    })
    verify_mp4_stream(video_path, len(frames), (DEMO_W, DEMO_H))
    return frames, metrics


def probe_fleet_route(api, task, diagnostics):
    """Use the native drone collision hull at close intervals along every formation path."""
    client = api.client
    site = task["site"]
    name = "BypassClearanceProbe"
    stow = [4000.0, -5000.0, 5000.0]
    api.new_obj_fromPath(DRONE_ASSET_PATH, name, stow, [0.0, 180.0, 0.0])
    client.request(f"vset /object/{name}/scale 0.1 0.1 0.1")
    client.request(f"vbp {name} set_random 0")
    client.request(f"vbp {name} set_interval 1000")
    client.request(f"vbp {name} set_phy 1")
    radius = json.loads(client.request(f"vbp {name} nav_update_collision"))["ReturnValue"]
    if radius <= 0:
        raise RuntimeError(f"Invalid route probe collision hull: {radius}")

    surveyed_y = site["approach_center_ned_m"][1]
    rows = []
    try:
        for y in (surveyed_y, -15.5, -14.5, -16.0, -13.0):
            for k in ("approach_center_ned_m", "abreast_center_ned_m", "clear_pier_center_ned_m", "goal_center_ned_m"):
                site[k][1] = y
            site["channel_curve"]["y_upstream_ned_m"] = y
            site["channel_curve"]["y_downstream_ned_m"] = y
            collision = None
            for i in range(round(TOTAL_MOTION_S / 0.1) + 1):
                for drone in tuple(task["formation"]["slots_body_m"]):
                    t = i * 0.1
                    pos, yaw = reference_pose(task, drone, t)
                    x, py, z = ned_m_to_ue_cm(pos)
                    client.request(f"vset /object/{name}/rotation 0 {yaw:.3f} 0.0")
                    client.request(f"vset /object/{name}/location {x:.3f} {py:.3f} {z:.3f}")
                    client.request(f"vbp {name} set_move 0 0 0 0")
                    step_wait(client, 1)
                    raw = client.request(f"vbp {name} get_hit")
                    if _parse_hit(raw):
                        collision = {"drone": drone, "time_s": t, "position_ned_m": pos.tolist(), "hit": str(raw)}
                        break
                if collision:
                    break
            rows.append({"lane_y_ned_m": y, "collision": collision, "sample_spacing_s": 0.1})
            write_json(diagnostics, {"collision_radius_ue_cm": radius, "lanes": rows})
            if collision is None:
                return make_task(spec=task), rows
            client.request(f"vset /object/{name}/location {stow[0]} {stow[1]} {stow[2]}")
            client.request(f"vbp {name} set_move 0 0 0 0")
            step_wait(client, 2)
    finally:
        client.request(f"vset /object/{name}/destroy")
    raise ValueError(f"Every surveyed route intersects a native obstacle: {diagnostics}")


def survey_site(client, spec):
    landmark = spec["site"]["landmark"]
    x0, x1 = landmark["bounds_x_ned_m"]
    y0, y1 = landmark["bounds_y_ned_m"]
    candidates = actors_near(client, "^SM_Container12m", landmark["center_ned_m"], 13.0)
    names = [name for name, (x, y, z) in candidates
             if x0 <= x / 100.0 <= x1 and abs(y / 100.0 + 0.5) < 0.15 and z >= 0.0]
    if not names:
        raise ValueError(f"No container mesh at the surveyed stack: {candidates}")
    return spec, {"actors": names, "colors_bgr": actor_colors(client, names),
                  "bounds_x_ned_m": [x0, x1], "bounds_y_ned_m": [y0, y1]}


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
        task = make_task(spec=spec)
        task, clearance_paths = probe_fleet_route(api, task, staging / "fleet-collision-probe.json")
        survey["fleet_collision_probe"] = clearance_paths
        sample_poses = [pose["world_ned_m"] for phase in task["milestones"].values() for pose in phase.values()]
        ground = route_ground(client, sample_poses, step_wait)
        survey["ground_z_ned_m"] = ground
        destination = staging / "episode"
        destination.mkdir()
        write_json(destination / "task_spec.json", task)
        write_json(destination / "scene.json", {"site": task["site"], "map": task["map"], "landmark_survey": survey})
        _, metrics = record_episode(api, task, destination, survey["colors_bgr"])
    destination.rename(output)
    print(f"Published {output} with {metrics['frames']} frames", flush=True)


if __name__ == "__main__":
    main()
