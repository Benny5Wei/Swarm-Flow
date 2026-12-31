"""Launch isolated UnrealZoo Map_ChemicalPlant_1 on assigned CFS GPU, probe landmarks, execute L1-8a S2, and save deliverables."""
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
    DEMO_H,
    DEMO_W,
    HZ,
    STEP,
    STEP_TICKS,
    DemoVideoWriter,
    _parse_floats,
    _parse_hit,
    build_batch_schedule,
    command_drones,
    render_demo_frame,
    segment_state,
    step_wait,
    total_motion_duration,
)
from evaluator import (
    NAMES,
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
    raise TimeoutError(f"UnrealZoo Map_ChemicalPlant_1 did not become ready within {timeout_s}s")


@contextmanager
def owned_unrealzoo_industrial_plant(
    *,
    runtime_dir=DEFAULT_RUNTIME_DIR,
    uz_packages=DEFAULT_UZ_ROOT,
    work_dir=Path("/tmp/uz_l1d_s2_plant"),
    port=9234,
    graphics_adapter=2,
    startup_timeout=180.0,
):
    """Create isolated UnrealZoo runtime, launch Map_ChemicalPlant_1, and connect Character_API."""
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
        "Map_ChemicalPlant_1",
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
    print(f"Launching UnrealZoo Map_ChemicalPlant_1 on port={port}, gpu={graphics_adapter} in {work_dir}", flush=True)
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
    """Verify Map_ChemicalPlant_1 staging/standoff/bypass waypoints are unobstructed."""
    client = api.client
    client.request("vset /action/game/pause")

    def _spawn_probe(pname, pt_ned):
        api.new_obj_fromPath(DRONE_ASSET_PATH, pname, [2000.0, -9000.0, -10800.0], [0.0, 0.0, 0.0])
        client.request(f"vset /object/{pname}/scale 0.1 0.1 0.1")
        client.request(f"vbp {pname} set_random 0")
        client.request(f"vbp {pname} set_interval 1000")
        client.request(f"vbp {pname} set_phy 1")
        client.request(f"vbp {pname} nav_update_collision")
        client.request(f"vbp {pname} set_move 0 0 0 0")
        step_wait(client, 2)
        ue = ned_m_to_ue_cm(pt_ned)
        client.request(f"vset /object/{pname}/location {ue[0]} {ue[1]} {ue[2]}")
        step_wait(client, 2)

    def _destroy_probe(pname):
        client.request(f"vset /object/{pname}/location 2000.0 -9000.0 -8000.0")
        client.request(f"vset /object/{pname}/destroy")

    clear_pts = [task["phases"]["staging"][n]["world_ned_m"] for n in NAMES]
    for st in task["stations"].values():
        clear_pts.append(st["nominal_standoff_ned_m"])
    clear_pts.extend([[-25.0, -25.0, 92.0], [68.0, -45.0, 98.0], [48.0, -77.0, 98.0], [15.0, -83.0, 110.0], [25.0, -77.0, 110.0], [83.0, -16.0, 98.0], [-3.44, -76.5, 92.0], [15.6, 5.5, 92.0]])

    pname = "ProbeClear"
    _spawn_probe(pname, clear_pts[0])
    try:
        for pt in clear_pts:
            ue = ned_m_to_ue_cm(pt)
            client.request(f"vset /object/{pname}/location {ue[0]} {ue[1]} {ue[2]}")
            step_wait(client, 2)
            if _parse_hit(client.request(f"vbp {pname} get_hit")):
                raise RuntimeError(f"Waypoint obstructed in Map_ChemicalPlant_1 at NED {pt}")
    finally:
        _destroy_probe(pname)


def setup_scene(api, task):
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
        client.request(f"vbp {name} set_rotation {yaw - 180.0:.2f}")
        client.request(f"vbp {name} set_random 0")
        client.request(f"vbp {name} set_interval 1000")
        col_res = json.loads(client.request(f"vbp {name} nav_update_collision"))
        if float(col_res.get("ReturnValue", -1)) <= 0:
            raise RuntimeError(f"Invalid collision radius for {name}: {col_res}")
        client.request(f"vbp {name} set_move 0 0 0 0")
        client.request(f"vbp {name} set_app {idx}")

    for _ in range(6):
        step_wait(client, STEP_TICKS)

    for name in NAMES:
        ue_cm = spawn_origins_ue[name]
        yaw = float(task["phases"]["staging"][name]["yaw_deg"])
        client.request(f"vset /object/{name}/location {ue_cm[0]} {ue_cm[1]} {ue_cm[2]}")
        client.request(f"vbp {name} set_rotation {yaw - 180.0:.2f}")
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


def run_episode(api, task, output_dir):
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    probe_scene_geometry(api, task)
    cam_ids = setup_scene(api, task)

    c = task["criteria"]
    schedule = build_batch_schedule(task)
    total_s = total_motion_duration(schedule)
    station_ids = list(task["stations"])
    frames = []
    milestones_reached = {}
    active_hold_start_ns = {n: {tid: None for tid in station_ids} for n in NAMES}
    best_hold_s = {tid: 0.0 for tid in station_ids}
    station_verified = {}
    max_concurrency_seen = 0
    trails = {n: [] for n in NAMES}
    prev_pos_ned = {}

    zero_ns = 1_000_000_000_000
    step_ns = round(STEP * 1e9)
    max_frames = int((total_s + 2.5) * HZ)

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
            max_concurrency_seen = max(max_concurrency_seen, fm["max_concurrency"])
            if index == 0:
                if not (fm["all_in_staging_zone"] and fm["max_speed_mps"] <= c["start_max_speed_mps"]):
                    raise RuntimeError(f"Initial staging rejected: {fm['agents']}")
                milestones_reached["initial_ready"] = {"frame": 0, "t_s": 0.0}
                print(f"Reached initial_ready at t={t_s:.2f}s", flush=True)

            cur_hold_s = {tid: best_hold_s[tid] for tid in station_ids}
            for name in NAMES:
                insp = fm["inspecting_by_agent"][name]
                for tid in station_ids:
                    if insp == tid:
                        if active_hold_start_ns[name][tid] is None:
                            active_hold_start_ns[name][tid] = stamp_ns
                        dur = (stamp_ns - active_hold_start_ns[name][tid]) / 1e9
                        cur_hold_s[tid] = max(cur_hold_s[tid], dur)
                        best_hold_s[tid] = max(best_hold_s[tid], dur)
                        if dur >= c["required_hold_s"] and tid not in station_verified:
                            station_verified[tid] = {"frame": index, "t_s": t_s, "agent": name, "hold_s": dur}
                            print(f"Station {tid} verified by {name} at t={t_s:.2f}s", flush=True)
                    else:
                        active_hold_start_ns[name][tid] = None

            if "initial_ready" in milestones_reached and "batch1_dispatched_and_inspected" not in milestones_reached:
                if len(station_verified) >= 2:
                    milestones_reached["batch1_dispatched_and_inspected"] = {"frame": index, "t_s": t_s}
                    print(f"Reached batch1_dispatched_and_inspected at t={t_s:.2f}s", flush=True)

            if (
                "batch1_dispatched_and_inspected" in milestones_reached
                and "batch2_reassigned_and_inspected" not in milestones_reached
                and len(station_verified) >= c["required_station_count"]
            ):
                milestones_reached["batch2_reassigned_and_inspected"] = {"frame": index, "t_s": t_s}
                print(f"Reached batch2_reassigned_and_inspected at t={t_s:.2f}s", flush=True)

            if (
                "batch2_reassigned_and_inspected" in milestones_reached
                and "all_stations_verified_within_deadline" not in milestones_reached
                and len(station_verified) >= c["required_station_count"]
                and t_s <= c["deadline_s"]
            ):
                milestones_reached["all_stations_verified_within_deadline"] = {"frame": index, "t_s": t_s}
                print(f"Reached all_stations_verified_within_deadline at t={t_s:.2f}s", flush=True)

            sched_info = {n: segment_state(schedule, n, t_s)[2:] for n in NAMES}
            demo_bgr = render_demo_frame(
                images_bgr,
                task,
                agents,
                t_s,
                milestones_reached,
                fm,
                cur_hold_s,
                station_verified,
                trails,
                sched_info,
                max_concurrency_seen,
            )
            writer.add_bgr(demo_bgr, stamp_ns, zero_ns)

            command_drones(api.client, schedule, agents, t_s)
            frames.append({"frame": index, "simulation_timestamp_ns": stamp_ns, "t_s": t_s, "agents": agents})

            if index % 30 == 0:
                print(
                    f"Frame {index:3d}  t={t_s:5.2f}s  verified={len(station_verified)}/4  "
                    f"conc={max_concurrency_seen}/1  sep={fm['min_pair_m']:4.2f}m",
                    flush=True,
                )

            if (
                "all_stations_verified_within_deadline" in milestones_reached
                and t_s >= milestones_reached["all_stations_verified_within_deadline"]["t_s"] + 1.0
            ):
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
        f"L1-8a S2 PASS: {len(frames)} frames, completion={result['completion_t_s']:.2f}s, "
        f"max_conc={result['max_concurrency_observed']}, min_sep={result['min_separation_m']:.2f}m",
        flush=True,
    )
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_BENCH_DIR)
    parser.add_argument("--spec", type=Path, default=DEFAULT_BENCH_DIR / "task_spec.json")
    parser.add_argument("--work-dir", type=Path, default=Path("/tmp/uz_l1d_s2_plant"))
    parser.add_argument("--runtime-dir", type=Path, default=DEFAULT_RUNTIME_DIR)
    parser.add_argument("--uz-packages", type=Path, default=DEFAULT_UZ_ROOT)
    parser.add_argument("--port", type=int, default=9234)
    parser.add_argument("--graphics-adapter", type=int, default=2)
    parser.add_argument("--startup-timeout", type=float, default=180.0)
    parser.add_argument("--keep-work", action="store_true")
    args = parser.parse_args()

    task = load_task_spec(args.spec)
    try:
        with owned_unrealzoo_industrial_plant(
            runtime_dir=args.runtime_dir,
            uz_packages=args.uz_packages,
            work_dir=args.work_dir,
            port=args.port,
            graphics_adapter=args.graphics_adapter,
            startup_timeout=args.startup_timeout,
        ) as api:
            run_episode(api, task, args.output_dir)
    finally:
        if not args.keep_work and args.work_dir.exists():
            shutil.rmtree(args.work_dir, ignore_errors=True)


if __name__ == "__main__":
    main()
