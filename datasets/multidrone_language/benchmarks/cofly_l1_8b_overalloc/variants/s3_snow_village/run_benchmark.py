"""Launch isolated UnrealZoo PostSoviet_Village on assigned CFS GPU, probe landmarks, execute L1-8b S3, and save deliverables."""
import argparse
from contextlib import contextmanager
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time

from controller import (
    DEFAULT_ACTIVE_ASSIGNMENT,
    DEMO_H,
    DEMO_W,
    HZ,
    STEP,
    STEP_TICKS,
    TOTAL_MOTION_S,
    DemoVideoWriter,
    OverallocDispatchPlanner,
    _parse_floats,
    _parse_hit,
    command_drones,
    render_demo_frame,
    step_wait,
)
from evaluator import (
    NAMES,
    TARGET_NAMES,
    euler_zyx_to_quat,
    evaluate,
    frame_metrics,
    load_task_spec,
    ned_m_to_ue_cm,
    ue_cm_to_ned_m,
    write_json,
)

DEFAULT_BENCH_DIR = Path(__file__).resolve().parent
DEFAULT_UZ_ROOT = DEFAULT_BENCH_DIR.parents[5] / "downloads" / "unrealzoo"
DEFAULT_RUNTIME_DIR = DEFAULT_UZ_ROOT / "UnrealZoo_UE5_7_Linux_v3.1.5"
DEFAULT_VULKAN_DEPS = (
    "/usr/local/lib/python3.11/dist-packages/isaacsim/extscache/"
    "omni.gpu_foundation-0.0.0+69cbf6ad.lx64.r.cp311/bin/deps"
)
ALT_VULKAN_DEPS = (
    "/opt/env_isaacsim51/lib/python3.11/site-packages/isaacsim/extscache/"
    "omni.gpu_foundation-0.0.0+69cbf6ad.lx64.r.cp311/bin/deps"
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
    raise TimeoutError(f"UnrealZoo PostSoviet_Village did not become ready within {timeout_s}s")


@contextmanager
def owned_unrealzoo_snow_village(
    *,
    runtime_dir=DEFAULT_RUNTIME_DIR,
    uz_packages=DEFAULT_UZ_ROOT,
    work_dir=Path("/tmp/uz_l1d_s3_snow"),
    port=9232,
    graphics_adapter=2,
    startup_timeout=180.0,
):
    """Create isolated UnrealZoo runtime, launch PostSoviet_Village, and connect Character_API."""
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
    for dep in (DEFAULT_VULKAN_DEPS, ALT_VULKAN_DEPS):
        if Path(dep).is_dir():
            ld_prev = env.get("LD_LIBRARY_PATH", "")
            if dep not in ld_prev:
                env["LD_LIBRARY_PATH"] = f"{dep}:{ld_prev}" if ld_prev else dep
            break

    log_path = work_dir / "ue.log"
    cmd = [
        str(executable),
        app,
        "PostSoviet_Village",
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
    print(f"Launching UnrealZoo PostSoviet_Village on port={port}, gpu={graphics_adapter} in {work_dir}", flush=True)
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


def probe_scene_geometry(api, task):
    """Verify PostSoviet_Village staging/standoff/route waypoints are clear."""
    client = api.client
    client.request("vset /action/game/pause")

    def _spawn_probe(pname, pt_ned):
        ue = ned_m_to_ue_cm(pt_ned)
        api.new_obj_fromPath(DRONE_ASSET_PATH, pname, [-157500.0, -122400.0, 6600.0], [0.0, 0.0, 0.0])
        client.request(f"vset /object/{pname}/scale 0.1 0.1 0.1")
        client.request(f"vbp {pname} set_random 0")
        client.request(f"vbp {pname} set_interval 1000")
        client.request(f"vbp {pname} set_phy 1")
        client.request(f"vbp {pname} nav_update_collision")
        client.request(f"vbp {pname} set_move 0 0 0 0")
        step_wait(client, 2)
        client.request(f"vset /object/{pname}/location {ue[0]} {ue[1]} {ue[2]}")
        step_wait(client, 2)

    def _destroy_probe(pname):
        client.request(f"vset /object/{pname}/location -157500.0 -122400.0 9500.0")
        client.request(f"vset /object/{pname}/destroy")

    clear_pts = [task["phases"]["staging"][n]["world_ned_m"] for n in NAMES]
    for tname in TARGET_NAMES:
        tspec = task["targets"][tname]
        clear_pts.append(tspec["nominal_standoff_ned_m"])
        clear_pts.extend(tspec.get("route_waypoints_ned_m", ()))

    pname = "ProbeClear"
    _spawn_probe(pname, clear_pts[0])
    try:
        for pt in clear_pts:
            ue = ned_m_to_ue_cm(pt)
            client.request(f"vset /object/{pname}/location {ue[0]} {ue[1]} {ue[2]}")
            step_wait(client, 2)
            if _parse_hit(client.request(f"vbp {pname} get_hit")):
                raise RuntimeError(f"Waypoint obstructed in PostSoviet_Village at NED {pt}")
    finally:
        _destroy_probe(pname)


def setup_scene(api, task, planner):
    """Pause UE, configure overview & 5 scaled drones at unified lake pad, verify clean staging."""
    client = api.client
    client.request("vset /action/game/pause")
    for cvar in ("r.BloomQuality 0", "r.MotionBlurQuality 0", "r.DepthOfFieldQuality 0", "r.LensFlareQuality 0"):
        client.request(f"vrun {cvar}")

    ov = task["overview_camera"]
    ex, ey, ez = ov["ue_cm"]
    p, y, r = ov["rotation_pyr_deg"]
    client.request(f"vset /camera/0/location {ex} {ey} {ez}")
    client.request(f"vset /camera/0/rotation {p} {y} {r}")
    client.request(f"vset /camera/0/fov {ov['hfov_deg']}")

    cam_cfg = task["camera"]
    spawn_origins_ue = {}
    for idx, name in enumerate(NAMES):
        stg = task["phases"]["staging"][name]
        ue_cm = list(stg["ue_cm"])
        spawn_origins_ue[name] = ue_cm
        tmp_ue = [ue_cm[0], ue_cm[1], ue_cm[2] + 1500.0 + 350.0 * idx]
        yaw = float(stg["yaw_deg"])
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
        client.request(f"vbp {name} set_app {0 if name in planner.drone_to_target else 2}")

    for _ in range(6):
        step_wait(client, STEP_TICKS)

    for name in NAMES:
        ue_cm = spawn_origins_ue[name]
        yaw = float(task["phases"]["staging"][name]["yaw_deg"])
        client.request(f"vset /object/{name}/location {ue_cm[0]} {ue_cm[1]} {ue_cm[2]}")
        client.request(f"vset /object/{name}/rotation 0.0 {yaw:.2f} 0.0")
        client.request(f"vbp {name} set_move 0 0 0 0")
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
        body_rot = _parse_floats(client.request(f"vget /object/{name}/rotation"), 3)
        cam_rot = _parse_floats(client.request(f"vget /camera/{cam_ids[name]}/rotation"), 3)
        cam_yaw_err = ((body_rot[1] - cam_rot[1] + 180.0) % 360.0) - 180.0
        if abs(cam_yaw_err) > 2.0:
            client.request(f"vbp {name} set_cam 0 40 0 0 {cam_cfg['mount_pitch_deg']:.1f} {90.0 + cam_yaw_err:.2f}")
            step_wait(client, 2)
            client.request(f"vget /camera/{cam_ids[name]}/lit bmp", timeout=30)
            body_rot = _parse_floats(client.request(f"vget /object/{name}/rotation"), 3)
            cam_rot = _parse_floats(client.request(f"vget /camera/{cam_ids[name]}/rotation"), 3)
            cam_yaw_err = ((body_rot[1] - cam_rot[1] + 180.0) % 360.0) - 180.0
        if abs(cam_yaw_err) > 5.0:
            raise RuntimeError(
                f"{name} camera yaw misaligned with body yaw: body={body_rot[1]:.2f}, cam={cam_rot[1]:.2f}"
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
    return agents


def read_images_bgr(api, cam_ids):
    images = {}
    for key in ("overview", *NAMES):
        cid = cam_ids[key]
        raw = api.client.request(f"vget /camera/{cid}/lit bmp", timeout=30)
        images[key] = api.decoder.decode_img(raw, "bmp", False)
    return images


def run_episode(api, task, output_dir, *, active_assignment=None):
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    planner = OverallocDispatchPlanner(task, active_assignment=active_assignment)
    probe_scene_geometry(api, task)
    cam_ids = setup_scene(api, task, planner)

    c = task["criteria"]
    frames = []
    milestones = {}
    trails = {n: [] for n in NAMES}
    joint_hold_start_s = None
    prev_pos_ned = {}

    zero_ns = 1_000_000_000_000
    step_ns = round(STEP * 1e9)
    max_frames = int((TOTAL_MOTION_S + 2.5) * HZ)

    video_path = output_dir / "demo_video.mp4"
    writer = DemoVideoWriter(video_path, width=DEMO_W, height=DEMO_H, nominal_hz=HZ)
    try:
        for index in range(max_frames):
            stamp_ns = zero_ns + index * step_ns
            t_s = index * STEP
            agents = read_observations(api, task, cam_ids, stamp_ns, prev_pos_ned, STEP)
            prev_pos_ned = {n: list(agents[n]["position_world_ned_m"]) for n in NAMES}
            for n in NAMES:
                trails[n].append(list(agents[n]["position_world_ned_m"]))
            images_bgr = read_images_bgr(api, cam_ids)

            for n in NAMES:
                if agents[n]["collision"]:
                    raise RuntimeError(f"Collision reported for {n} at t={t_s:.2f}s")

            fm = frame_metrics(task, agents)
            if index == 0:
                if not (fm["all_in_staging_zone"] and fm["max_speed_mps"] <= c["start_max_speed_mps"]):
                    raise RuntimeError(f"Initial staging rejected: {fm['agents']}")
                milestones["initial_staging"] = {"frame": 0, "t_s": 0.0}
                print(f"Reached initial_staging at t={t_s:.2f}s", flush=True)

            active_drones = tuple(planner.target_to_drone.values())
            surplus_drones = planner.surplus_drones
            surplus_ok = all(
                fm["agents"][n]["in_staging_zone"] and fm["agents"][n]["never_approaches_targets"]
                for n in surplus_drones
            )
            if "initial_staging" in milestones and "dispatch_and_standby" not in milestones:
                if surplus_ok and all(fm["agents"][n]["staging_xy_dist_m"] >= c["min_dispatch_away_m"] for n in active_drones):
                    milestones["dispatch_and_standby"] = {"frame": index, "t_s": t_s}
                    print(f"Reached dispatch_and_standby at t={t_s:.2f}s", flush=True)

            all_on_station = (
                fm["max_concurrency_observed"] <= c["max_concurrency_per_target"]
                and all(fm["agent_target"][planner.target_to_drone[t]][t]["on_station"] for t in TARGET_NAMES)
                and surplus_ok
            )
            if "dispatch_and_standby" in milestones and "targets_occupied" not in milestones and all_on_station:
                milestones["targets_occupied"] = {"frame": index, "t_s": t_s}
                print(f"Reached targets_occupied at t={t_s:.2f}s", flush=True)

            joint_hold_s = 0.0
            all_steady = (
                "targets_occupied" in milestones
                and fm["max_concurrency_observed"] <= c["max_concurrency_per_target"]
                and all(fm["agent_target"][planner.target_to_drone[t]][t]["steady"] for t in TARGET_NAMES)
                and surplus_ok
                and all(fm["agents"][n]["speed_mps"] <= c["max_hold_speed_mps"] for n in surplus_drones)
            )
            if all_steady:
                if joint_hold_start_s is None:
                    joint_hold_start_s = t_s
                joint_hold_s = t_s - joint_hold_start_s
                if "inspection_complete" not in milestones and joint_hold_s >= c["inspection_hold_s"]:
                    milestones["inspection_complete"] = {"frame": index, "t_s": t_s}
                    print(f"Reached inspection_complete at t={t_s:.2f}s", flush=True)
            else:
                joint_hold_start_s = None

            demo_bgr = render_demo_frame(
                images_bgr,
                task,
                agents,
                t_s,
                milestones,
                fm=fm,
                joint_hold_s=joint_hold_s,
                trails=trails,
                planner=planner,
            )
            writer.add_bgr(demo_bgr, stamp_ns, zero_ns)

            command_drones(api.client, planner, agents, t_s)
            frames.append({"frame": index, "simulation_timestamp_ns": stamp_ns, "t_s": t_s, "agents": agents})

            if index % 30 == 0:
                print(
                    f"Frame {index:3d}  t={t_s:5.2f}s  milestones={len(milestones)}/{len(task['milestone_order'])}  "
                    f"sep={fm['min_pair_m']:4.2f}m  spd={fm['max_speed_mps']:4.2f}m/s",
                    flush=True,
                )

            if "inspection_complete" in milestones and joint_hold_s >= c["inspection_hold_s"] + 1.0:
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
        f"L1-8b S3 PASS: {len(frames)} frames, duration={result['duration_s']:.2f}s, "
        f"joint_hold={result['joint_hold_s']:.2f}s, min_sep={result['min_separation_m']:.2f}m",
        flush=True,
    )
    return result


def _parse_assignment(raw):
    if not raw:
        return dict(DEFAULT_ACTIVE_ASSIGNMENT)
    parts = [p.strip() for p in raw.split(",") if p.strip()]
    if len(parts) != 3:
        raise ValueError(f"--active-drones requires 3 comma-separated names, got {raw!r}")
    return dict(zip(TARGET_NAMES, parts))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_BENCH_DIR)
    parser.add_argument("--spec", type=Path, default=DEFAULT_BENCH_DIR / "task_spec.json")
    parser.add_argument("--work-dir", type=Path, default=Path("/tmp/uz_l1d_s3_snow"))
    parser.add_argument("--runtime-dir", type=Path, default=DEFAULT_RUNTIME_DIR)
    parser.add_argument("--uz-packages", type=Path, default=DEFAULT_UZ_ROOT)
    parser.add_argument("--port", type=int, default=9232)
    parser.add_argument("--graphics-adapter", type=int, default=2)
    parser.add_argument("--startup-timeout", type=float, default=180.0)
    parser.add_argument("--active-drones", type=str, default="", help="Comma-separated 3 drones for Target1,Target2,Target3")
    parser.add_argument("--keep-work", action="store_true")
    args = parser.parse_args()

    task = load_task_spec(args.spec)
    assign = _parse_assignment(args.active_drones)
    try:
        with owned_unrealzoo_snow_village(
            runtime_dir=args.runtime_dir,
            uz_packages=args.uz_packages,
            work_dir=args.work_dir,
            port=args.port,
            graphics_adapter=args.graphics_adapter,
            startup_timeout=args.startup_timeout,
        ) as api:
            run_episode(api, task, args.output_dir, active_assignment=assign)
    finally:
        if not args.keep_work and args.work_dir.exists():
            shutil.rmtree(args.work_dir, ignore_errors=True)


if __name__ == "__main__":
    main()
