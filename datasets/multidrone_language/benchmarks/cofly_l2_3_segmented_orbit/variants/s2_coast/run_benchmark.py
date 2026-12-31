"""Launch isolated UnrealZoo Map_ChemicalPlant_1 on CFS GPU 0, execute L2-3 (S2 tank), and save deliverables."""
import argparse
from contextlib import contextmanager
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time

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
    command_drones,
    render_demo_frame,
    reference_pose,
    step_wait,
)
from evaluator import (
    NAMES,
    add_arc_interval,
    build_task_manifest,
    euler_zyx_to_quat,
    evaluate,
    frame_geometry,
    load_spec,
    merge_circle_intervals,
    ned_m_to_ue_cm,
    ue_cm_to_ned_m,
    wrap_deg,
    write_json,
)

DEFAULT_BENCH_DIR = Path(__file__).resolve().parent
DEFAULT_UZ_ROOT = DEFAULT_BENCH_DIR.parents[5] / "downloads" / "unrealzoo"
DEFAULT_RUNTIME_DIR = DEFAULT_UZ_ROOT / "UnrealZoo_UE5_7_Linux_v3.1.5"
DEFAULT_VULKAN_DEPS = (
    "/usr/local/lib/python3.11/dist-packages/isaacsim/extscache/"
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
    raise TimeoutError(f"UnrealZoo did not become ready within {timeout_s}s")


@contextmanager
def owned_unrealzoo_scene(
    *,
    runtime_dir=DEFAULT_RUNTIME_DIR,
    uz_packages=DEFAULT_UZ_ROOT,
    work_dir=Path("/tmp/uz_l2a_l2_3_s2"),
    port=9245,
    graphics_adapter=0,
    map_name="Map_ChemicalPlant_1",
    startup_timeout=180.0,
):
    """Create isolated /tmp runtime, launch UnrealZoo map, and connect Character_API."""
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
    env["LD_LIBRARY_PATH"] = f"{DEFAULT_VULKAN_DEPS}:{ld_prev}" if ld_prev else DEFAULT_VULKAN_DEPS

    log_path = work_dir / "ue.log"
    cmd = [
        str(executable),
        app,
        map_name,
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
    print(f"Launching UnrealZoo {map_name} on port={port}, gpu={graphics_adapter} in {work_dir}", flush=True)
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
    """Pause UE, configure overview & 3 scaled drones, verify clean collision-free staging."""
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

    cam_cfg = task["camera_mount"]
    app_map = {"Drone1": 0, "Drone2": 2, "Drone3": 4}
    spawn_origins_ue = {}
    for idx, name in enumerate(NAMES):
        stg = task["agents"][name]["start"]
        ue_cm = ned_m_to_ue_cm(stg["world_ned_m"])
        spawn_origins_ue[name] = ue_cm
        tmp_ue = [ue_cm[0], ue_cm[1], ue_cm[2] + 1500.0 + 400.0 * idx]
        yaw = float(stg["yaw_deg"])
        api.new_obj_fromPath(DRONE_ASSET_PATH, name, tmp_ue, [0.0, yaw, 0.0])
        client.request(f"vset /object/{name}/scale 0.1 0.1 0.1")
        client.request(f"vset /object/{name}/location {ue_cm[0]} {ue_cm[1]} {ue_cm[2]}")
        rot_cmd = ((yaw - 180.0 + 180.0) % 360.0) - 180.0
        client.request(f"vbp {name} set_rotation {rot_cmd:.2f}")
        client.request(f"vbp {name} set_phy 1")
        client.request(f"vbp {name} set_random 0")
        client.request(f"vbp {name} set_interval 1000")
        col_res = json.loads(client.request(f"vbp {name} nav_update_collision"))
        if float(col_res.get("ReturnValue", -1)) <= 0:
            raise RuntimeError(f"Invalid collision radius for {name}: {col_res}")
        client.request(f"vbp {name} set_move 0 0 0 0")
        client.request(f"vbp {name} set_app {app_map[name]}")

    for _ in range(6):
        step_wait(client, STEP_TICKS)

    for name in NAMES:
        ue_cm = spawn_origins_ue[name]
        yaw = float(task["agents"][name]["start"]["yaw_deg"])
        client.request(f"vset /object/{name}/location {ue_cm[0]} {ue_cm[1]} {ue_cm[2]}")
        rot_cmd = ((yaw - 180.0 + 180.0) % 360.0) - 180.0
        client.request(f"vbp {name} set_rotation {rot_cmd:.2f}")
        client.request(f"vbp {name} set_cam 0 40 0 0 {cam_cfg['pitch_deg']:.1f} 90.0")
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
        yaw = float(task["agents"][name]["start"]["yaw_deg"])
        cam_rot = _parse_floats(client.request(f"vget /camera/{cam_ids[name]}/rotation"), 3)
        cam_yaw_err = ((yaw - cam_rot[1] + 180.0) % 360.0) - 180.0
        if abs(cam_yaw_err) > 5.0:
            client.request(f"vbp {name} set_cam 0 40 0 0 {cam_cfg['pitch_deg']:.1f} {90.0 + cam_yaw_err:.2f}")
            step_wait(client, 2)
            client.request(f"vget /camera/{cam_ids[name]}/lit bmp", timeout=30)
        client.request(f"vset /object/{name}/location {ue_cm[0]} {ue_cm[1]} {ue_cm[2]}")
        rot_cmd = ((yaw - 180.0 + 180.0) % 360.0) - 180.0
        client.request(f"vbp {name} set_rotation {rot_cmd:.2f}")
        client.request(f"vbp {name} set_move 0 0 0 0")
    step_wait(client, 2)
    d1_cid = cam_ids["Drone1"]
    print(
        f"Setup pose Drone1 rot={client.request('vget /object/Drone1/rotation')} "
        f"cam={client.request(f'vget /camera/{d1_cid}/rotation')}",
        flush=True,
    )
    return cam_ids


def read_observations(api, task, cam_ids, stamp_ns, prev_pos_ned, dt_s):
    client = api.client
    cam_cfg = task["camera_mount"]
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
    """Capture synchronized BGR frames using required UnrealCV BMP decoder."""
    images = {}
    for key in ("overview", *NAMES):
        cid = cam_ids[key]
        raw = api.client.request(f"vget /camera/{cid}/lit bmp", timeout=30)
        img = api.decoder.decode_img(raw, "bmp", False)
        images[key] = img
    return images


def check_route(api, task):
    client = api.client
    client.request("vset /action/game/pause")
    actor = task["target"]["actor_name"]
    if actor not in str(client.request("vget /objects")).split():
        raise RuntimeError(f"Tank actor not found: {actor}")
    name = "SegmentedRouteProbe"
    api.new_obj_fromPath(DRONE_ASSET_PATH, name, ned_m_to_ue_cm(task["overview_camera"]["position_world_ned_m"]), [0, 0, 0])
    client.request(f"vset /object/{name}/scale 0.1 0.1 0.1")
    client.request(f"vbp {name} set_phy 1")
    client.request(f"vbp {name} set_random 0")
    client.request(f"vbp {name} set_interval 1000")
    client.request(f"vbp {name} nav_update_collision")
    try:
        for drone in NAMES:
            for k in range(143):
                p, _ = reference_pose(task, drone, k * TOTAL_MOTION_S / 142)
                x, y, z = ned_m_to_ue_cm(p)
                client.request(f"vset /object/{name}/location {x} {y} {z}")
                step_wait(client, 2)
                if _parse_hit(client.request(f"vbp {name} get_hit")):
                    raise RuntimeError(f"{drone} route obstructed at {p}")
    finally:
        client.request(f"vset /object/{name}/destroy")


def run_episode(api, task, output_dir):
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    check_route(api, task)
    cam_ids = setup_scene(api, task)

    c = task["criteria"]
    orbit_sign = 1.0 if task["parameters"]["orbit_direction"] == "clockwise" else -1.0
    frames = []
    reached_phases = {}
    phase_idx = 0
    arrived = False
    prev_az = {}
    cum_deg = dict.fromkeys(NAMES, 0.0)
    swept_intervals = []
    per_drone_intervals = {n: [] for n in NAMES}
    hold_since = None
    trails_xy = {n: [] for n in NAMES}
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
            images_bgr = read_images_bgr(api, cam_ids)

            geom = frame_geometry(task, agents)
            if index == 0:
                for name, img in images_bgr.items():
                    cv2.imwrite(str(output_dir / f"first_{name}.png"), img)
                write_json(output_dir / "scene.json", {"map": task["map"], "target": task["target"], "route_probe_passed": True})
                if not geom["all_target_in_frame"]:
                    raise RuntimeError("Surveyed tank is outside a first FPV frame")
            for n in NAMES:
                trails_xy[n].append(agents[n]["position_world_ned_m"][:2])
                if agents[n]["collision"] and geom["agls_m"][n] > c["ground_contact_margin_m"]:
                    raise RuntimeError(f"Airborne collision for {n} at t={t_s:.2f}s")

            if index == 0:
                if min(geom["radii_m"].values()) < c["min_staging_radius_m"]:
                    raise RuntimeError(f"Initial staging rejected: {geom['radii_m']}")
                reached_phases["initial_staging"] = {"frame": 0, "t_s": 0.0}
                phase_idx = 1
                print(f"Reached initial_staging at t={t_s:.2f}s", flush=True)

            if not arrived:
                if all(abs(geom["radii_m"][n] - task["parameters"]["orbit_radius_m"]) <= c["entry_radius_error_m"]
                       and geom["speeds_mps"][n] <= c["entry_speed_mps"]
                       and geom["heading_errors_deg"][n] <= c["heading_error_deg"]
                       for n in NAMES):
                    arrived = True
                    prev_az = dict(geom["azimuths_deg"])
                    reached_phases["sector_start_arrival"] = {"frame": index, "t_s": t_s}
                    phase_idx = 2
                    print(f"Reached sector_start_arrival at t={t_s:.2f}s", flush=True)
            else:
                for n in NAMES:
                    step_az = wrap_deg(geom["azimuths_deg"][n] - prev_az[n])
                    signed_step = orbit_sign * step_az
                    cum_deg[n] += signed_step
                    if signed_step > 0:
                        add_arc_interval(swept_intervals, prev_az[n], orbit_sign * signed_step)
                        add_arc_interval(per_drone_intervals[n], prev_az[n], orbit_sign * signed_step)
                    prev_az[n] = geom["azimuths_deg"][n]

            _, covered_deg, _, gap_deg = merge_circle_intervals(swept_intervals)
            min_arc = min(cum_deg.values())
            if phase_idx == 2 and min_arc >= 60.0:
                reached_phases["arc_mid_sweep"] = {"frame": index, "t_s": t_s}
                phase_idx = 3
                print(f"Reached arc_mid_sweep at t={t_s:.2f}s", flush=True)

            all_arcs_ok = min_arc >= c["min_arc_deg"] and gap_deg <= c["max_uncovered_gap_deg"]
            hold_ok_now = arrived and all_arcs_ok and all(
                geom["speeds_mps"][n] <= c["max_hold_speed_mps"]
                and geom["heading_errors_deg"][n] <= c["heading_error_deg"]
                for n in NAMES
            )
            if hold_ok_now:
                if hold_since is None:
                    hold_since = stamp_ns
                hold_s = (stamp_ns - hold_since) / 1e9
            else:
                hold_since = None
                hold_s = 0.0

            if phase_idx == 3 and all_arcs_ok:
                reached_phases["full_coverage_and_hold"] = {"frame": index, "t_s": t_s}
                phase_idx = 4
                print(f"Reached full_coverage_and_hold at t={t_s:.2f}s (cov={covered_deg:.2f}d)", flush=True)

            active_ms = task["phase_order"][min(phase_idx, len(task["phase_order"]) - 1)]
            demo_bgr = render_demo_frame(
                images_bgr, task, agents, t_s, reached_phases,
                cum_deg=cum_deg, per_drone_intervals=per_drone_intervals,
                covered_deg=covered_deg, gap_deg=gap_deg, hold_s=hold_s,
                trails_xy=trails_xy, active_milestone=active_ms,
            )
            writer.add_bgr(demo_bgr, stamp_ns, zero_ns)
            command_drones(api.client, task, agents, t_s)
            frames.append({"frame": index, "simulation_timestamp_ns": stamp_ns, "t_s": t_s, "agents": agents})

            if index % 40 == 0:
                print(
                    f"Frame {index:3d}  t={t_s:5.2f}s  cov={covered_deg:5.1f}d  gap={gap_deg:5.1f}d  "
                    f"sep={geom['min_pair_m']:4.2f}m",
                    flush=True,
                )

            if phase_idx == 4 and hold_s >= c["joint_hold_s"] + 0.35:
                break
            step_wait(api.client, STEP_TICKS)
    finally:
        writer.close()

    write_json(output_dir / "trajectory.json", {
        "task_id": task["task_id"],
        "map": task["map"],
        "scene_id": task["scene_id"],
        "hz": HZ,
        "frames": frames,
    })
    res = evaluate(task, frames)
    write_json(output_dir / "metrics.json", res)
    if not res["success"]:
        raise RuntimeError(f"Episode failed evaluation: {json.dumps(res, ensure_ascii=False)}")
    print(
        f"L2-3 ({task['scene_id']}) PASS: {len(frames)} frames, duration={res['duration_s']:.2f}s, "
        f"coverage={res['covered_union_deg']:.2f} deg (gap={res['uncovered_gap_deg']:.4f} deg), "
        f"min_sep={res['min_separation_m']:.2f}m",
        flush=True,
    )
    return res


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--spec", type=Path, default=DEFAULT_BENCH_DIR / "task_spec.json")
    parser.add_argument("--work-dir", type=Path, default=Path("/tmp/uz_l2a_l2_3_s2"))
    parser.add_argument("--runtime-dir", type=Path, default=DEFAULT_RUNTIME_DIR)
    parser.add_argument("--uz-packages", type=Path, default=DEFAULT_UZ_ROOT)
    parser.add_argument("--port", type=int, default=9245)
    parser.add_argument("--graphics-adapter", type=int, default=0)
    parser.add_argument("--startup-timeout", type=float, default=180.0)
    parser.add_argument("--keep-work", action="store_true")
    args = parser.parse_args()

    task = build_task_manifest(load_spec(args.spec))
    try:
        with owned_unrealzoo_scene(
            runtime_dir=args.runtime_dir,
            uz_packages=args.uz_packages,
            work_dir=args.work_dir,
            port=args.port,
            graphics_adapter=args.graphics_adapter,
            map_name=task["map"],
            startup_timeout=args.startup_timeout,
        ) as api:
            run_episode(api, task, args.output_dir)
    finally:
        if not args.keep_work and args.work_dir.exists():
            shutil.rmtree(args.work_dir, ignore_errors=True)


if __name__ == "__main__":
    main()
