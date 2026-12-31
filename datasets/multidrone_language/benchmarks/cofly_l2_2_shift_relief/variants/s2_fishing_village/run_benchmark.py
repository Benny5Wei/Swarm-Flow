"""Launch isolated UnrealZoo Cabin_Lake on CFS GPU 0, execute L2-2 (S2 Fishing Village), and save deliverables."""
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

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

from cofly_l2_2_shift_relief.variants.s2_fishing_village.controller import (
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
from cofly_l2_2_shift_relief.variants.s2_fishing_village.evaluator import (
    GROUP_A,
    GROUP_B,
    MILESTONE_ORDER,
    NAMES,
    euler_zyx_to_quat,
    evaluate,
    frame_geometry,
    load_task_spec,
    ue_cm_to_ned_m,
    ned_m_to_ue_cm,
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
    work_dir=Path("/tmp/uz_l2a_l2_2_s2"),
    port=9243,
    graphics_adapter=0,
    map_name="Cabin_Lake",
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
    """Pause UE, configure overview & 4 scaled drones, verify clean collision-free staging."""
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
        stg = task["agents"][name]["start"]
        ue_cm = list(stg["ue_cm"])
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
        client.request(f"vbp {name} set_app {0 if name in GROUP_A else 2}")

    for _ in range(6):
        step_wait(client, STEP_TICKS)

    for name in NAMES:
        ue_cm = spawn_origins_ue[name]
        yaw = float(task["agents"][name]["start"]["yaw_deg"])
        client.request(f"vset /object/{name}/location {ue_cm[0]} {ue_cm[1]} {ue_cm[2]}")
        rot_cmd = ((yaw - 180.0 + 180.0) % 360.0) - 180.0
        client.request(f"vbp {name} set_rotation {rot_cmd:.2f}")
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
        yaw = float(task["agents"][name]["start"]["yaw_deg"])
        cam_rot = _parse_floats(client.request(f"vget /camera/{cam_ids[name]}/rotation"), 3)
        cam_yaw_err = ((yaw - cam_rot[1] + 180.0) % 360.0) - 180.0
        if abs(cam_yaw_err) > 5.0:
            client.request(f"vbp {name} set_cam 0 40 0 0 {cam_cfg['mount_pitch_deg']:.1f} {90.0 + cam_yaw_err:.2f}")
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
    """Capture synchronized BGR frames using required UnrealCV BMP decoder."""
    images = {}
    for key in ("overview", *NAMES):
        cid = cam_ids[key]
        raw = api.client.request(f"vget /camera/{cid}/lit bmp", timeout=30)
        img = api.decoder.decode_img(raw, "bmp", False)
        images[key] = img
    return images


def probe_departure(api, task):
    client = api.client
    client.request("vset /action/game/pause")
    name = "HandoverRouteProbe"
    api.new_obj_fromPath(DRONE_ASSET_PATH, name, task["overview_camera"]["ue_cm"], [0, 0, 0])
    client.request(f"vset /object/{name}/scale 0.1 0.1 0.1")
    client.request(f"vbp {name} set_phy 1")
    client.request(f"vbp {name} set_random 0")
    client.request(f"vbp {name} set_interval 1000")
    client.request(f"vbp {name} nav_update_collision")
    try:
        for vehicle in NAMES:
            for k in range(161):
                p, _ = reference_pose(task, vehicle, k * TOTAL_MOTION_S / 160)
                x, y, z = ned_m_to_ue_cm(p)
                client.request(f"vset /object/{name}/location {x} {y} {z}")
                step_wait(client, 2)
                if _parse_hit(client.request(f"vbp {name} get_hit")):
                    raise RuntimeError(f"{vehicle} handover route obstructed at {p.tolist()}")
    finally:
        client.request(f"vset /object/{name}/destroy")


def run_episode(api, task, output_dir):
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    probe_departure(api, task)
    cam_ids = setup_scene(api, task)

    c = task["criteria"]
    frames = []
    milestones = {}
    obs_gap_frames = 0
    overlap_start_ns = None
    best_overlap_s = 0.0
    t_overlap_complete = None
    post_retreat_b_start_ns = None
    best_post_retreat_b_hold_s = 0.0
    terminal_a_start_ns = None
    best_terminal_a_hold_s = 0.0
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

            for n in NAMES:
                trails_xy[n].append(agents[n]["position_world_ned_m"][:2])
                if agents[n]["collision"]:
                    raise RuntimeError(f"Collision reported for {n} at t={t_s:.2f}s")

            geom = frame_geometry(task, agents)
            if not (geom["on_watch_a"] or geom["on_watch_b"]):
                obs_gap_frames += 1

            if index == 0:
                for name, image in images_bgr.items():
                    cv2.imwrite(str(output_dir / f"first_{name}.png"), image)
                write_json(output_dir / "scene.json", {"map": task["map"], "target": task["target"], "departure": task["departure"], "route_probed": True})
                r_min = float(c.get("watch_min_radial_dist_m", 10.0))
                r_max = float(c.get("watch_max_radial_dist_m", 20.0))
                a_in_band = all(r_min <= geom["radial_dists_m"][n] <= r_max for n in GROUP_A)
                b_min_r = min(geom["radial_dists_m"][n] for n in GROUP_B)
                start_ok = (
                    a_in_band
                    and geom["max_speed_a_mps"] <= c["initial_watch_speed_mps"]
                    and geom["max_heading_error_a_deg"] <= c["watch_heading_tol_deg"]
                    and geom["all_in_frame_a"]
                    and geom["min_inter_group_m"] >= c["initial_b_outside_watch_min_dist_m"]
                    and b_min_r >= c["initial_b_min_radial_dist_m"]
                )
                if not start_ok:
                    raise RuntimeError(f"Initial watch/staging rejected: {geom}")
                milestones["initial_watch_and_staging"] = {"frame": 0, "t_s": 0.0}
                print(f"Reached initial_watch_and_staging at t={t_s:.2f}s", flush=True)

            if geom["on_watch_b"] and "initial_watch_and_staging" in milestones and "relief_arrived" not in milestones:
                milestones["relief_arrived"] = {"frame": index, "t_s": t_s}
                print(f"Reached relief_arrived at t={t_s:.2f}s", flush=True)

            overlap_s = 0.0
            if geom["on_watch_a"] and geom["on_watch_b"]:
                if overlap_start_ns is None:
                    overlap_start_ns = stamp_ns
                overlap_s = (stamp_ns - overlap_start_ns) / 1e9
                best_overlap_s = max(best_overlap_s, overlap_s)
                if overlap_s >= c["min_overlap_hold_s"] and t_overlap_complete is None:
                    t_overlap_complete = t_s
                    if "relief_arrived" in milestones and "overlap_handover_hold" not in milestones:
                        milestones["overlap_handover_hold"] = {"frame": index, "t_s": t_s}
                        print(f"Reached overlap_handover_hold at t={t_s:.2f}s", flush=True)
            else:
                overlap_start_ns = None

            axis_ok = (
                geom["cross_track_error_m"] <= c["max_cross_track_error_m"]
                and geom["vertical_axis_error_m"] <= c["max_alt_error_m"]
                and geom["axis_deviation_3d_m"] <= c["max_axis_deviation_3d_m"]
            )
            form_a_ok = (
                geom["max_slot_error_a_m"] <= c["max_formation_slot_error_m"]
                and geom["spacing_error_a_m"] <= c["max_formation_spacing_error_m"]
                and geom["max_forward_yaw_error_deg"] <= c["heading_error_deg"]
            )
            retreat_now = (
                geom["retreat_increment_m"] >= c["min_retreat_increment_m"]
                and geom["departure_goal"]
            )
            if (
                "overlap_handover_hold" in milestones
                and "outgoing_forward_departure" not in milestones
                and retreat_now
                and axis_ok
                and form_a_ok
                and geom["on_watch_b"]
            ):
                milestones["outgoing_forward_departure"] = {"frame": index, "t_s": t_s}
                print(f"Reached outgoing_forward_departure at t={t_s:.2f}s (+{geom['retreat_increment_m']:.2f}m)", flush=True)

            b_hold_s = 0.0
            if "outgoing_forward_departure" in milestones and geom["on_watch_b"] and geom["max_speed_b_mps"] <= c["max_hold_speed_mps"]:
                if post_retreat_b_start_ns is None:
                    post_retreat_b_start_ns = stamp_ns
                b_hold_s = (stamp_ns - post_retreat_b_start_ns) / 1e9
                best_post_retreat_b_hold_s = max(best_post_retreat_b_hold_s, b_hold_s)
            else:
                post_retreat_b_start_ns = None

            if (
                "outgoing_forward_departure" in milestones
                and retreat_now
                and axis_ok
                and form_a_ok
                and geom["max_speed_a_mps"] <= c["max_hold_speed_mps"]
                and geom["on_watch_b"]
            ):
                if terminal_a_start_ns is None:
                    terminal_a_start_ns = stamp_ns
                a_hold_s = (stamp_ns - terminal_a_start_ns) / 1e9
                best_terminal_a_hold_s = max(best_terminal_a_hold_s, a_hold_s)
            else:
                terminal_a_start_ns = None

            if (
                "outgoing_forward_departure" in milestones
                and "relief_steady_watch_hold" not in milestones
                and best_post_retreat_b_hold_s >= c["min_final_hold_s"]
                and best_terminal_a_hold_s >= c["min_final_hold_s"]
            ):
                milestones["relief_steady_watch_hold"] = {"frame": index, "t_s": t_s}
                print(f"Reached relief_steady_watch_hold at t={t_s:.2f}s", flush=True)

            demo_bgr = render_demo_frame(
                images_bgr,
                task,
                agents,
                t_s,
                milestones,
                geom=geom,
                overlap_s=overlap_s,
                best_overlap_s=best_overlap_s,
                post_retreat_b_hold_s=b_hold_s,
                obs_gap_frames=obs_gap_frames,
                trails_xy=trails_xy,
            )
            writer.add_bgr(demo_bgr, stamp_ns, zero_ns)

            command_drones(api.client, task, agents, t_s)
            frames.append({"frame": index, "simulation_timestamp_ns": stamp_ns, "t_s": t_s, "agents": agents})

            if index % 30 == 0:
                print(
                    f"Frame {index:3d}  t={t_s:5.2f}s  ms={len(milestones)}/{len(MILESTONE_ORDER)}  "
                    f"gap={obs_gap_frames}  ret={geom['retreat_increment_m']:+5.2f}m  sep={geom['min_pair_m']:4.2f}m",
                    flush=True,
                )

            if (
                "relief_steady_watch_hold" in milestones
                and best_post_retreat_b_hold_s >= c["min_final_hold_s"] + 0.4
                and best_terminal_a_hold_s >= c["min_final_hold_s"] + 0.4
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
        f"L2-2 ({task['scene_id']}) PASS: {len(frames)} frames, duration={result['duration_s']:.2f}s, "
        f"gap={result['observation_gap_frames']}, overlap={result['max_overlap_hold_s']:.2f}s, "
        f"retreat={result['final_retreat_increment_m']:.2f}m, min_sep={result['min_separation_m']:.2f}m",
        flush=True,
    )
    return result


def main(default_spec=DEFAULT_BENCH_DIR / "task_spec.json"):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--spec", type=Path, default=default_spec)
    parser.add_argument("--work-dir", type=Path, default=Path("/tmp/uz_l2a_l2_2_s2"))
    parser.add_argument("--runtime-dir", type=Path, default=DEFAULT_RUNTIME_DIR)
    parser.add_argument("--uz-packages", type=Path, default=DEFAULT_UZ_ROOT)
    parser.add_argument("--port", type=int, default=9243)
    parser.add_argument("--graphics-adapter", type=int, default=0)
    parser.add_argument("--startup-timeout", type=float, default=180.0)
    parser.add_argument("--keep-work", action="store_true")
    args = parser.parse_args()

    task = load_task_spec(args.spec)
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
