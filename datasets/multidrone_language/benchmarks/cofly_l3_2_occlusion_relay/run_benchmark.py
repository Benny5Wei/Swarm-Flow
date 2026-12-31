"""Launch isolated UnrealZoo ContainerYard_Night on CFS GPU, execute L3-2, and save deliverables."""
import argparse
from contextlib import contextmanager
import json
import math
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time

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
    command_drones,
    render_demo_frame,
    spawn_l3_2_props,
    step_wait,
    update_occluder_ue,
)
from evaluator import (
    NAMES,
    euler_zyx_to_quat,
    evaluate,
    frame_metrics,
    infer_roles,
    load_task_spec,
    ue_cm_to_ned_m,
    write_json,
)

DEFAULT_BENCH_DIR = Path(__file__).resolve().parent
DEFAULT_UZ_ROOT = DEFAULT_BENCH_DIR.parents[3] / "downloads" / "unrealzoo"
DEFAULT_RUNTIME_DIR = DEFAULT_UZ_ROOT / "UnrealZoo_UE5_7_Linux_v3.1.5"
VULKAN_DEPS_CANDIDATES = (
    "/usr/local/lib/python3.11/dist-packages/isaacsim/extscache/"
    "omni.gpu_foundation-0.0.0+69cbf6ad.lx64.r.cp311/bin/deps",
    "/opt/env_isaacsim51/lib/python3.11/site-packages/isaacsim/extscache/"
    "omni.gpu_foundation-0.0.0+69cbf6ad.lx64.r.cp311/bin/deps",
)
DRONE_ASSET_PATH = "/Game/Drone_Pack/Drone_Bp/BP_Drone_customized.BP_Drone_customized"


def _wait_unrealzoo_ready(proc, log_path, port, timeout_s):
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
def owned_unrealzoo_cargoport(
    *,
    runtime_dir=DEFAULT_RUNTIME_DIR,
    uz_packages=DEFAULT_UZ_ROOT,
    work_dir=Path("/tmp/uz_l3_2"),
    port=9132,
    graphics_adapter=0,
    startup_timeout=180.0,
):
    """Create isolated UnrealZoo runtime, launch ContainerYard_Night, and connect Character_API."""
    work_dir = Path(work_dir)
    if work_dir.exists():
        shutil.rmtree(work_dir)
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
    ld_prev = env.get("LD_LIBRARY_PATH", "")
    deps_dirs = [p for p in VULKAN_DEPS_CANDIDATES if Path(p).is_dir()]
    if deps_dirs:
        joined = ":".join(deps_dirs)
        env["LD_LIBRARY_PATH"] = f"{joined}:{ld_prev}" if ld_prev else joined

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


def setup_scene(api, task):
    """Pause UE, spawn BackupWindow_Frame & MovingContainer_Occluder, configure overview & 3 scaled drones."""
    client = api.client
    client.request("vset /action/game/pause")
    for cvar in ("r.BloomQuality 0", "r.MotionBlurQuality 0", "r.DepthOfFieldQuality 0", "r.LensFlareQuality 0"):
        client.request(f"vrun {cvar}")

    spawn_l3_2_props(client, task)

    ov = task["overview_camera"]
    ex, ey, ez = ov["ue_cm"]
    p, y, r = ov["rotation_pyr_deg"]
    client.request(f"vset /camera/0/location {ex} {ey} {ez}")
    client.request(f"vset /camera/0/rotation {p} {y} {r}")
    client.request(f"vset /camera/0/fov {ov['hfov_deg']}")

    cam_cfg = task["camera"]
    spawn_origins_ue = {}
    app_map = {"Drone1": 0, "Drone2": 1, "Drone3": 2}
    for idx, name in enumerate(NAMES):
        stg = task["phases"]["staging"][name]
        ue_cm = list(stg["ue_cm"])
        spawn_origins_ue[name] = ue_cm
        # Spawn well separated high above BackupWindow_Frame before scaling 0.1 and positioning
        tmp_ue = [ue_cm[0], ue_cm[1], ue_cm[2] + 1800.0 + 400.0 * idx]
        yaw = float(stg["yaw_deg"])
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
        client.request(f"vbp {name} set_app {app_map[name]}")

    for _ in range(4):
        step_wait(client, STEP_TICKS)

    for name in NAMES:
        ue_cm = spawn_origins_ue[name]
        yaw = float(task["phases"]["staging"][name]["yaw_deg"])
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
        step_wait(client, 1)
        for cid in cam_ids.values():
            client.request(f"vget /camera/{cid}/lit bmp", timeout=30)

    for name in NAMES:
        ue_cm = spawn_origins_ue[name]
        yaw = float(task["phases"]["staging"][name]["yaw_deg"])
        cam_rot = _parse_floats(client.request(f"vget /camera/{cam_ids[name]}/rotation"), 3)
        cam_yaw_err = ((yaw - cam_rot[1] + 180.0) % 360.0) - 180.0
        if abs(cam_yaw_err) > 5.0:
            client.request(f"vbp {name} set_cam 0 40 0 0 {cam_cfg['mount_pitch_deg']:.1f} {90.0 + cam_yaw_err:.2f}")
            step_wait(client, 1)
            client.request(f"vget /camera/{cam_ids[name]}/lit bmp", timeout=30)
        client.request(f"vset /object/{name}/location {ue_cm[0]} {ue_cm[1]} {ue_cm[2]}")
        client.request(f"vbp {name} set_rotation {yaw - 180.0:.2f}")
        client.request(f"vbp {name} set_move 0 0 0 0")
    step_wait(client, 1)
    for name in NAMES:
        print(
            f"Setup {name} rot={client.request(f'vget /object/{name}/rotation')} "
            f"cam={client.request(f'vget /camera/{cam_ids[name]}/rotation')}",
            flush=True,
        )
    return cam_ids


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
        if name in prev_pos_ned and dt_s > 0:
            vel_ned = [(pos_ned[k] - prev_pos_ned[name][k]) / dt_s for k in range(3)]
        else:
            vel_ned = [0.0, 0.0, 0.0]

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
                "pitch_deg": cam_rot_pyr[0],
                "simulation_timestamp_ns": stamp_ns,
            },
        }

    occ_actor = task["occluder"]["actor_name"]
    occ_loc_ue = _parse_floats(client.request(f"vget /object/{occ_actor}/location"), 3)
    occluder_pose = {
        "center_ned_m": ue_cm_to_ned_m(occ_loc_ue),
        "center_ue_cm": occ_loc_ue,
        "size_m": list(task["occluder"]["size_m"]),
        "yaw_deg": 0.0,
    }
    return agents, occluder_pose


def read_images_bgr(api, cam_ids):
    """Capture synchronized BGR frames using required UnrealCV BMP decoder."""
    images = {}
    for key in ("overview", *NAMES):
        cid = cam_ids[key]
        raw = api.client.request(f"vget /camera/{cid}/lit bmp", timeout=30)
        img = api.decoder.decode_img(raw, "bmp", False)
        images[key] = img
    return images


def run_episode(api, task, output_dir):
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    cam_ids = setup_scene(api, task)

    c = task["criteria"]
    frames = []
    milestones = {}
    phase_state = {}
    roles = None

    occ_pos0 = None
    overlap_start_s = None
    final_hold_start_s = None
    dual_occ_frames = 0
    obs_gap_frames = 0
    prev_pos_ned = {}

    zero_ns = 1_000_000_000_000
    step_ns = round(STEP * 1e9)
    max_frames = int((TOTAL_MOTION_S + 8.0) * HZ)

    video_path = output_dir / "demo_video.mp4"
    writer = DemoVideoWriter(video_path, width=DEMO_W, height=DEMO_H, nominal_hz=HZ)
    try:
        for index in range(max_frames):
            stamp_ns = zero_ns + index * step_ns
            t_s = index * STEP
            agents, occluder_pose = read_observations(api, task, cam_ids, stamp_ns, prev_pos_ned, STEP)
            prev_pos_ned = {n: list(agents[n]["position_world_ned_m"]) for n in NAMES}
            images_bgr = read_images_bgr(api, cam_ids)

            for n in NAMES:
                if agents[n]["collision"]:
                    raise RuntimeError(f"Collision reported for {n} at t={t_s:.2f}s")

            if roles is None:
                roles = infer_roles(task, agents)
            fm = frame_metrics(task, agents, occluder_pose=occluder_pose, roles=roles)
            if fm["dual_occupancy_now"]:
                dual_occ_frames += 1
            if not fm["any_clear_los"]:
                obs_gap_frames += 1

            if occ_pos0 is None:
                occ_pos0 = list(occluder_pose["center_ned_m"])
            elif "motion_start_t" not in phase_state and math.dist(occluder_pose["center_ned_m"], occ_pos0) >= 0.25:
                phase_state["motion_start_t"] = t_s
                print(f"Detected MovingContainer_Occluder motion onset at t={t_s:.2f}s", flush=True)

            if index == 0:
                init_ok = (
                    fm["primary_steady"]
                    and fm["agents"][roles["backup_occupant"]]["dist_backup_m"] <= c["slot_pos_tol_m"]
                    and not fm["agents"][roles["incoming_relief"]]["in_backup_window"]
                )
                if not init_ok:
                    raise RuntimeError(f"Initial staging rejected: {fm['agents']}")
                milestones["initial_watch_and_window_occupied"] = {"frame": 0, "t_s": 0.0}
                print(f"Reached initial_watch_and_window_occupied at t={t_s:.2f}s", flush=True)

            if (
                "motion_start_t" in phase_state
                and "occluder_advancing_and_window_vacated" not in milestones
                and fm["backup_vacated_window"]
            ):
                phase_state["vacated_t"] = t_s
                milestones["occluder_advancing_and_window_vacated"] = {"frame": index, "t_s": t_s}
                print(f"Reached occluder_advancing_and_window_vacated at t={t_s:.2f}s", flush=True)

            if (
                "occluder_advancing_and_window_vacated" in milestones
                and "approach_ready_t" not in phase_state
            ):
                app_pt = task["phases"]["backup_approach"][roles["incoming_relief"]]["world_ned_m"]
                r_ag = agents[roles["incoming_relief"]]
                if (
                    math.dist(r_ag["position_world_ned_m"], app_pt) <= 1.0
                    and fm["agents"][roles["incoming_relief"]]["speed_mps"] <= 1.2
                ):
                    phase_state["approach_ready_t"] = t_s
                    print(f"Relief aligned outside NE window at t={t_s:.2f}s", flush=True)

            if (
                "occluder_advancing_and_window_vacated" in milestones
                and "relief_entered_window_slot" not in milestones
                and fm["relief_steady"]
            ):
                milestones["relief_entered_window_slot"] = {"frame": index, "t_s": t_s}
                print(f"Reached relief_entered_window_slot at t={t_s:.2f}s", flush=True)

            overlap_hold_s = 0.0
            if "relief_entered_window_slot" in milestones and "overlap_relay_hold_complete" not in milestones:
                if fm["primary_steady"] and fm["relief_steady"]:
                    if overlap_start_s is None:
                        overlap_start_s = t_s
                    overlap_hold_s = t_s - overlap_start_s
                    if overlap_hold_s >= c["min_overlap_hold_s"]:
                        phase_state["overlap_t"] = t_s
                        milestones["overlap_relay_hold_complete"] = {"frame": index, "t_s": t_s}
                        print(f"Reached overlap_relay_hold_complete at t={t_s:.2f}s", flush=True)
                else:
                    overlap_start_s = None
            elif "overlap_relay_hold_complete" in milestones:
                overlap_hold_s = c["min_overlap_hold_s"]

            final_hold_s = 0.0
            if (
                "overlap_relay_hold_complete" in milestones
                and fm["primary_retreat_dist_m"] >= c["min_retreat_distance_m"]
                and fm["relief_steady"]
                and fm["agents"][roles["outgoing_primary"]]["speed_mps"] <= c["max_hold_speed_mps"]
                and fm["agents"][roles["backup_occupant"]]["speed_mps"] <= c["max_hold_speed_mps"]
            ):
                if final_hold_start_s is None:
                    final_hold_start_s = t_s
                final_hold_s = t_s - final_hold_start_s
                if (
                    "primary_retreated_before_occlusion_final_hold" not in milestones
                    and final_hold_s >= c["min_final_hold_s"]
                    and fm["primary_slot_occluded"]
                ):
                    milestones["primary_retreated_before_occlusion_final_hold"] = {"frame": index, "t_s": t_s}
                    print(f"Reached primary_retreated_before_occlusion_final_hold at t={t_s:.2f}s", flush=True)
            else:
                final_hold_start_s = None

            demo_bgr = render_demo_frame(
                images_bgr,
                task,
                agents,
                t_s,
                milestones,
                fm=fm,
                occluder_pose=occluder_pose,
                overlap_hold_s=overlap_hold_s,
                final_hold_s=final_hold_s,
                dual_occ_frames=dual_occ_frames,
                obs_gap_frames=obs_gap_frames,
                phase_state=phase_state,
            )
            writer.add_bgr(demo_bgr, stamp_ns, zero_ns)

            command_drones(api.client, task, agents, t_s, phase_state=phase_state)
            update_occluder_ue(api.client, task, t_s + STEP)
            frames.append({
                "frame": index,
                "simulation_timestamp_ns": stamp_ns,
                "t_s": t_s,
                "occluder_pose": occluder_pose,
                "agents": agents,
            })

            if index % 20 == 0:
                print(
                    f"Frame {index:3d}  t={t_s:5.2f}s  milestones={len(milestones)}/{len(task['milestone_order'])}  "
                    f"occ_y={occluder_pose['center_ned_m'][1]:5.2f}m  pri_occ={fm['primary_slot_occluded']}  "
                    f"sep={fm['min_pair_m']:4.2f}m  dual={dual_occ_frames}  gap={obs_gap_frames}",
                    flush=True,
                )

            if "primary_retreated_before_occlusion_final_hold" in milestones and final_hold_s >= c["min_final_hold_s"] + 0.4:
                break
            step_wait(api.client, STEP_TICKS)
    finally:
        writer.close()

    traj_payload = {
        "task_id": task["task_id"],
        "map": task["map"],
        "scene_id": task["scene_id"],
        "hz": HZ,
        "frames": frames,
    }
    write_json(output_dir / "trajectory.json", traj_payload)
    result = evaluate(task, frames)
    write_json(output_dir / "metrics.json", result)
    if not result["success"]:
        raise RuntimeError(f"Episode failed evaluation: {json.dumps(result, ensure_ascii=False)}")
    print(
        f"L3-2 PASS: {len(frames)} frames, duration={result['duration_s']:.2f}s, "
        f"dual_occ={result['dual_occupancy_frames']}, obs_gap={result['observation_gap_frames']}, "
        f"overlap={result['overlap_hold_s']:.2f}s, pri_cleared={result['t_primary_cleared_s']:.2f}s, "
        f"pri_occluded={result['t_primary_occluded_s']:.2f}s, min_sep={result['min_separation_m']:.2f}m",
        flush=True,
    )
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_BENCH_DIR)
    parser.add_argument("--spec", type=Path, default=DEFAULT_BENCH_DIR / "task_spec.json")
    parser.add_argument("--work-dir", type=Path, default=Path("/tmp/uz_l3_2"))
    parser.add_argument("--runtime-dir", type=Path, default=DEFAULT_RUNTIME_DIR)
    parser.add_argument("--uz-packages", type=Path, default=DEFAULT_UZ_ROOT)
    parser.add_argument("--port", type=int, default=9132)
    parser.add_argument("--graphics-adapter", type=int, default=0)
    parser.add_argument("--startup-timeout", type=float, default=180.0)
    parser.add_argument("--keep-work", action="store_true")
    args = parser.parse_args()

    task = load_task_spec(args.spec)
    if args.work_dir.exists() or args.output_dir.exists():
        parser.error("Use fresh --work-dir and --output-dir paths")
    try:
        with owned_unrealzoo_cargoport(
            runtime_dir=args.runtime_dir,
            uz_packages=args.uz_packages,
            work_dir=args.work_dir,
            port=args.port,
            graphics_adapter=args.graphics_adapter,
            startup_timeout=args.startup_timeout,
        ) as api:
            sys.path.insert(0, str(Path(__file__).resolve().parents[0]))
            from run_native_relay import run_uz
            run_uz(api, task, args.output_dir)
    finally:
        if not args.keep_work and args.work_dir.exists():
            shutil.rmtree(args.work_dir, ignore_errors=True)


if __name__ == "__main__":
    main()
