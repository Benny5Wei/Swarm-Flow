"""Launch isolated UnrealZoo Cabin_Lake on CFS GPU, probe clearance, record L1-6 S3 deliverables."""
import argparse
from contextlib import contextmanager
import io
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time

import cv2
import numpy as np

from controller import (
    DEMO_H,
    DEMO_W,
    HZ,
    STEP,
    STEP_TICKS,
    T_TOTAL_S,
    DemoVideoWriter,
    _parse_floats,
    _parse_hit,
    command_drones,
    overview_camera_spec,
    reference_pose,
    render_demo_frame,
    step_wait,
)
from evaluator import (
    ALL_MILESTONES,
    BENCH_DIR,
    FLEET_COUNTS,
    _abreast_metrics,
    euler_to_quat_xyzw,
    evaluate,
    load_task_spec,
    ned_to_local,
    ned_to_ue_cm,
    split_merge_metrics,
    ue_cm_to_ned,
    write_json,
)

DEFAULT_UZ_ROOT = Path(__file__).resolve().parents[6] / "downloads" / "unrealzoo"
DEFAULT_RUNTIME_DIR = DEFAULT_UZ_ROOT / "UnrealZoo_UE5_7_Linux_v3.1.5"
DEFAULT_VULKAN_DEPS = (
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
    raise TimeoutError(f"UnrealZoo Cabin_Lake did not become ready within {timeout_s}s")


@contextmanager
def owned_unrealzoo_lake(
    *,
    runtime_dir=DEFAULT_RUNTIME_DIR,
    uz_packages=DEFAULT_UZ_ROOT,
    work_dir=Path("/tmp/uz_l1c_l16_s3"),
    port=9224,
    graphics_adapter=1,
    startup_timeout=180.0,
):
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
    if Path(DEFAULT_VULKAN_DEPS).is_dir() and not Path("/usr/lib/x86_64-linux-gnu/libvulkan.so.1").is_file():
        ld_prev = env.get("LD_LIBRARY_PATH", "")
        env["LD_LIBRARY_PATH"] = f"{DEFAULT_VULKAN_DEPS}:{ld_prev}" if ld_prev else DEFAULT_VULKAN_DEPS

    log_path = work_dir / "ue.log"
    cmd = [
        str(executable),
        app,
        "Cabin_Lake",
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
    print(f"Launching UnrealZoo Cabin_Lake on port={port}, gpu={graphics_adapter} in {work_dir}", flush=True)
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


def probe_lagoon_clearance(client, task):
    client.request("vset /camera/0/rotation -89 0 0")
    client.request("vset /camera/0/fov 90")
    fz_ue = float(task["parameters"]["flight_z_ue_cm"])
    min_clr = 999.0
    for phase_k in ("initial_united_formation", "split_flank_entry", "split_flank_cruise_end", "rally_hold"):
        for n in task["agents"]:
            ue = task["formations"][phase_k][n]["ue_world_cm"]
            client.request(f"vset /camera/0/location {ue[0]} {ue[1]} 4000.0")
            step_wait(client, 1)
            raw = client.request("vget /camera/0/depth npy", timeout=30)
            arr = np.load(io.BytesIO(raw))
            gz = 4000.0 - float(arr[arr.shape[0] // 2, arr.shape[1] // 2])
            clr = (fz_ue - gz) / 100.0
            min_clr = min(min_clr, clr)
            if clr < 2.2:
                raise RuntimeError(f"Low clearance at {phase_k}/{n} ({ue[0]}, {ue[1]}): {clr:.2f}m (gz={gz:.1f}cm)")
    print(f"Cabin_Lake L1-6 S3 probe OK: min clearance={min_clr:.2f}m", flush=True)


def setup_scene(api, task):
    client = api.client
    client.request("vset /action/game/pause")
    for cvar in ("r.BloomQuality 0", "r.MotionBlurQuality 0", "r.DepthOfFieldQuality 0", "r.LensFlareQuality 0"):
        client.request(f"vrun {cvar}")
    step_wait(client, 2)
    probe_lagoon_clearance(client, task)

    ov = overview_camera_spec(task)
    ex, ey, ez = ov["ue_cm"]
    p, y, r = ov["rotation_pyr_deg"]
    client.request(f"vset /camera/0/location {ex} {ey} {ez}")
    client.request(f"vset /camera/0/rotation {p} {y} {r}")
    client.request(f"vset /camera/0/fov {ov['hfov_deg']}")

    cam_cfg = task["camera_config"]
    heading = float(task["site"]["heading_deg"])
    spawn_origins_ue = {}
    for idx, name in enumerate(task["agents"]):
        ue_cm = list(task["agents"][name]["start"]["ue_world_cm"])
        spawn_origins_ue[name] = ue_cm
        tmp_ue = [ue_cm[0], ue_cm[1], ue_cm[2] + 1200.0 + 300.0 * idx]
        api.new_obj_fromPath(DRONE_ASSET_PATH, name, tmp_ue, [0.0, heading, 0.0])
        client.request(f"vset /object/{name}/scale 0.1 0.1 0.1")
        client.request(f"vset /object/{name}/location {ue_cm[0]} {ue_cm[1]} {ue_cm[2]}")
        client.request(f"vbp {name} set_random 0")
        client.request(f"vbp {name} set_interval 1000")
        client.request(f"vbp {name} set_phy 1")
        client.request(f"vbp {name} set_rotation {heading - 180.0:.2f}")
        col_res = json.loads(client.request(f"vbp {name} nav_update_collision"))
        if float(col_res.get("ReturnValue", -1)) <= 0:
            raise RuntimeError(f"Invalid collision radius for {name}: {col_res}")
        client.request(f"vbp {name} set_move 0 0 0 0")
        client.request(f"vbp {name} set_app {idx % 3}")

    for _ in range(4):
        step_wait(client, STEP_TICKS)

    for name in task["agents"]:
        ue_cm = spawn_origins_ue[name]
        client.request(f"vset /object/{name}/location {ue_cm[0]} {ue_cm[1]} {ue_cm[2]}")
        client.request(f"vbp {name} set_rotation {heading - 180.0:.2f}")
        client.request(f"vbp {name} set_cam 0 40 0 0 {cam_cfg['pitch_deg']:.1f} 90.0")
        if _parse_hit(client.request(f"vbp {name} get_hit")):
            raise RuntimeError(f"{name} hit obstacle during staging")

    cam_tokens = str(client.request("vget /cameras")).strip().split()
    cam_ids = {"overview": 0}
    for name in task["agents"]:
        matched = [idx for idx, tok in enumerate(cam_tokens) if f"CID-{name}-" in tok]
        if not matched:
            raise RuntimeError(f"Camera not found for {name} in {cam_tokens}")
        cam_ids[name] = matched[0]
        client.request(f"vset /camera/{cam_ids[name]}/fov {cam_cfg['hfov_deg']}")

    for _ in range(2):
        step_wait(client, 2)
        for cid in cam_ids.values():
            client.request(f"vget /camera/{cid}/lit bmp", timeout=30)

    for name in task["agents"]:
        ue_cm = spawn_origins_ue[name]
        cam_rot = _parse_floats(client.request(f"vget /camera/{cam_ids[name]}/rotation"), 3)
        cam_yaw_err = ((heading - cam_rot[1] + 180.0) % 360.0) - 180.0
        if abs(cam_yaw_err) > 5.0:
            client.request(f"vbp {name} set_cam 0 40 0 0 {cam_cfg['pitch_deg']:.1f} {90.0 + cam_yaw_err:.2f}")
            step_wait(client, 2)
            client.request(f"vget /camera/{cam_ids[name]}/lit bmp", timeout=30)
        client.request(f"vset /object/{name}/location {ue_cm[0]} {ue_cm[1]} {ue_cm[2]}")
        client.request(f"vbp {name} set_rotation {heading - 180.0:.2f}")
        client.request(f"vbp {name} set_move 0 0 0 0")
    step_wait(client, 2)
    return cam_ids


def read_observations(api, task, cam_ids, stamp_ns, prev_pos_ned, dt_s):
    client = api.client
    cam_cfg = task["camera_config"]
    agents = {}
    for name in task["agents"]:
        loc_ue = _parse_floats(client.request(f"vget /object/{name}/location"), 3)
        rot_pyr = _parse_floats(client.request(f"vget /object/{name}/rotation"), 3)
        hit = _parse_hit(client.request(f"vbp {name} get_hit"))
        cid = cam_ids[name]
        cam_loc_ue = _parse_floats(client.request(f"vget /camera/{cid}/location"), 3)
        cam_rot_pyr = _parse_floats(client.request(f"vget /camera/{cid}/rotation"), 3)
        pos_ned = ue_cm_to_ned(loc_ue)
        vel_ned = (
            [(pos_ned[k] - prev_pos_ned[name][k]) / dt_s for k in range(3)]
            if (name in prev_pos_ned and dt_s > 0)
            else [0.0, 0.0, 0.0]
        )
        agents[name] = {
            "position_world_ned_m": pos_ned,
            "position_ue_cm": loc_ue,
            "velocity_world_ned_mps": vel_ned,
            "quaternion_xyzw": euler_to_quat_xyzw(rot_pyr[2], rot_pyr[0], rot_pyr[1]),
            "yaw_deg": rot_pyr[1],
            "collision": hit,
            "camera": {
                "position_world_ned_m": ue_cm_to_ned(cam_loc_ue),
                "quaternion_xyzw": euler_to_quat_xyzw(cam_rot_pyr[2], cam_rot_pyr[0], cam_rot_pyr[1]),
                "hfov_deg": float(cam_cfg["hfov_deg"]),
                "size_px": list(cam_cfg["size_px"]),
                "pitch_deg": cam_rot_pyr[0],
                "simulation_timestamp_ns": stamp_ns,
            },
        }
    return agents


def read_images_bgr(api, cam_ids):
    images = {}
    for key in cam_ids:
        raw = api.client.request(f"vget /camera/{cam_ids[key]}/lit bmp", timeout=30)
        images[key] = api.decoder.decode_img(raw, "bmp", False)
    return images


def run_episode(api, task, output_dir, *, keyframe_dir=None):
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    if keyframe_dir is not None:
        Path(keyframe_dir).mkdir(parents=True, exist_ok=True)

    cam_ids = setup_scene(api, task)
    c = task["criteria"]
    tc = task["track_corridor"]
    frames = []
    milestones = {}
    trails = {n: [] for n in task["agents"]}
    prev_pos_ned = {}
    hold_since_s = None
    flank_start_s = None
    flank_start_fwd = None
    flank_part = None
    max_flank_hold = 0.0
    max_flank_adv = 0.0

    zero_ns = 1_000_000_000_000
    step_ns = round(STEP * 1e9)
    max_frames = int(round(T_TOTAL_S * HZ)) + 1

    video_path = output_dir / "demo_video.mp4"
    writer = DemoVideoWriter(video_path, width=DEMO_W, height=DEMO_H, nominal_hz=HZ)
    try:
        for index in range(max_frames):
            stamp_ns = zero_ns + index * step_ns
            t_s = index * STEP
            agents = read_observations(api, task, cam_ids, stamp_ns, prev_pos_ned, STEP)
            prev_pos_ned = {n: list(agents[n]["position_world_ned_m"]) for n in task["agents"]}
            images_bgr = read_images_bgr(api, cam_ids)

            for n in task["agents"]:
                if agents[n]["collision"]:
                    raise RuntimeError(f"Collision for {n} at t={t_s:.2f}s")
                trails[n].append(ned_to_local(task["site"], agents[n]["position_world_ned_m"])[:2])

            geom = split_merge_metrics(task, agents)
            loc = geom["local_by_drone"]
            if index == 0:
                milestones["initial_united_formation"] = {"t_s": 0.0}
            flank_now = (
                geom["roster_sides_ok"]
                and geom["inter_group_min_lateral_gap_m"] >= c["min_inter_group_lateral_sep_m"]
                and geom["group_a_intra_dist_m"] <= c["max_intra_group_dist_m"]
                and geom["group_b_intra_dist_m"] <= c["max_intra_group_dist_m"]
            )
            if flank_now:
                part = (geom["left_pair"], geom["right_pair"])
                if flank_start_s is None or flank_part != part:
                    flank_start_s = t_s
                    flank_start_fwd = geom["mean_forward_m"]
                    flank_part = part
                max_flank_hold = max(max_flank_hold, t_s - flank_start_s)
                max_flank_adv = max(max_flank_adv, geom["mean_forward_m"] - flank_start_fwd)
                if "split_flank_entry" not in milestones and geom["mean_forward_m"] >= 4.0:
                    milestones["split_flank_entry"] = {"t_s": t_s}
                if (
                    "split_flank_entry" in milestones
                    and "split_flank_cruise_end" not in milestones
                    and max_flank_hold >= c["min_flank_hold_s"]
                    and max_flank_adv >= c["min_flank_advance_m"]
                    and geom["mean_forward_m"] >= tc["center_circle_forward_m"] + 1.0
                ):
                    milestones["split_flank_cruise_end"] = {"t_s": t_s}
            else:
                flank_start_s = None
                flank_part = None

            if "split_flank_cruise_end" in milestones and "rally_zone_rejoin" not in milestones:
                if geom["all_in_rally_zone"] and _abreast_metrics(task, agents, loc)["pass"]:
                    milestones["rally_zone_rejoin"] = {"t_s": t_s}

            hold_s = 0.0
            if "rally_zone_rejoin" in milestones and geom["all_in_rally_zone"] and _abreast_metrics(task, agents, loc, check_speed_limit=c["max_hold_speed_mps"])["pass"]:
                if hold_since_s is None:
                    hold_since_s = t_s
                hold_s = t_s - hold_since_s
                if hold_s >= c["joint_hold_s"] and "rally_hold" not in milestones:
                    milestones["rally_hold"] = {"t_s": hold_since_s}
            else:
                hold_since_s = None

            demo_bgr = render_demo_frame(images_bgr, task, agents, t_s, milestones, trails=trails, hold_s=hold_s)
            writer.add_bgr(demo_bgr, stamp_ns, zero_ns)

            if keyframe_dir is not None and index in (0, 50, 90, 150, 190, max_frames - 1):
                cv2.imwrite(str(Path(keyframe_dir) / f"kf_{index:03d}.png"), demo_bgr)

            command_drones(api.client, task, agents, t_s)
            frames.append({
                "frame": index,
                "simulation_timestamp_ns": stamp_ns,
                "t_s": t_s,
                "agents": agents,
            })

            if index % 30 == 0:
                print(f"Frame {index:3d} t={t_s:5.2f}s fwd={geom['mean_forward_m']:5.2f}m gap={geom['inter_group_min_lateral_gap_m']:5.2f}m", flush=True)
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
    result = evaluate(task, traj_payload)
    write_json(output_dir / "metrics.json", result)
    if not result["success"]:
        raise RuntimeError(f"Episode failed evaluation: {json.dumps(result, ensure_ascii=False)}")
    print(f"L1-6 S3 PASS: {len(frames)} frames, hold={result['joint_terminal_hold_s']:.2f}s", flush=True)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=BENCH_DIR)
    parser.add_argument("--spec", type=Path)
    parser.add_argument("--drone-count", type=int, choices=FLEET_COUNTS)
    parser.add_argument("--work-dir", type=Path, default=Path("/tmp/uz_l1c_l16_s3"))
    parser.add_argument("--runtime-dir", type=Path, default=DEFAULT_RUNTIME_DIR)
    parser.add_argument("--uz-packages", type=Path, default=DEFAULT_UZ_ROOT)
    parser.add_argument("--port", type=int, default=9224)
    parser.add_argument("--graphics-adapter", type=int, default=1)
    parser.add_argument("--startup-timeout", type=float, default=180.0)
    parser.add_argument("--keyframe-dir", type=Path, default=None)
    parser.add_argument("--keep-work", action="store_true")
    args = parser.parse_args()

    task = load_task_spec(args.spec, args.drone_count)
    output_spec = args.output_dir / "task_spec.json"
    if output_spec.exists() and load_task_spec(output_spec) != task:
        parser.error("The output directory contains a different fleet configuration")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    if not output_spec.exists():
        write_json(output_spec, task)
    try:
        with owned_unrealzoo_lake(
            runtime_dir=args.runtime_dir,
            uz_packages=args.uz_packages,
            work_dir=args.work_dir,
            port=args.port,
            graphics_adapter=args.graphics_adapter,
            startup_timeout=args.startup_timeout,
        ) as api:
            run_episode(api, task, args.output_dir, keyframe_dir=args.keyframe_dir)
    finally:
        if not args.keep_work and args.work_dir.exists():
            shutil.rmtree(args.work_dir, ignore_errors=True)


if __name__ == "__main__":
    main()
