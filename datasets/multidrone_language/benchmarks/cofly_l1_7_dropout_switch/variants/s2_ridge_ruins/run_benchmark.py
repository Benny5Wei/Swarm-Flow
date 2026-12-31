"""Launch isolated UnrealZoo AncientRuins on CFS GPU, probe clearance, record L1-7 S2 deliverables."""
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
    DemoVideoWriter,
    _parse_floats,
    _parse_hit,
    command_drones,
    overview_camera_spec,
    render_demo_frame,
    step_wait,
    total_motion_s,
)
from evaluator import (
    BENCH_DIR,
    NAMES,
    _derive_initial_diamond_ref,
    _diamond_rigidity_metrics,
    evaluate,
    load_task_spec,
    ned_m_to_ue_cm,
    ned_to_local,
    triangle_geometry_metrics,
    ue_cm_to_ned_m,
    write_json,
    yaw_quat,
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
    raise TimeoutError(f"UnrealZoo AncientRuins did not become ready within {timeout_s}s")


@contextmanager
def owned_unrealzoo_ruins(
    *,
    runtime_dir=DEFAULT_RUNTIME_DIR,
    uz_packages=DEFAULT_UZ_ROOT,
    work_dir=Path("/tmp/uz_l1c_l17_s2"),
    port=9223,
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
        "AncientRuins",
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
    print(f"Launching UnrealZoo AncientRuins on port={port}, gpu={graphics_adapter} in {work_dir}", flush=True)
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


def probe_ridge_clearance(client, task):
    client.request("vset /camera/0/rotation -89 0 0")
    client.request("vset /camera/0/fov 90")
    min_clr = 999.0
    for xm in range(-96, -80, 4):
        for ym in (6.0, 10.55, 15.0):
            client.request(f"vset /camera/0/location {xm * 100.0} {ym * 100.0} -17000.0")
            step_wait(client, 1)
            raw = client.request("vget /camera/0/depth npy", timeout=30)
            arr = np.load(io.BytesIO(raw))
            gz = -17000.0 - float(arr[arr.shape[0] // 2, arr.shape[1] // 2])
            park_z_ue = float(task["dropout"]["park_station"]["ue_cm"][2])
            clr = (park_z_ue - gz) / 100.0
            min_clr = min(min_clr, clr)
            if clr < 2.0:
                raise RuntimeError(f"Low clearance at ({xm}, {ym}): {clr:.2f}m above gz={gz:.1f}cm")
    print(f"AncientRuins L1-7 S2 probe OK: min park clearance={min_clr:.2f}m", flush=True)


def setup_scene(api, task):
    client = api.client
    client.request("vset /action/game/pause")
    for cvar in ("r.BloomQuality 0", "r.MotionBlurQuality 0", "r.DepthOfFieldQuality 0", "r.LensFlareQuality 0"):
        client.request(f"vrun {cvar}")
    step_wait(client, 2)
    probe_ridge_clearance(client, task)

    ov = overview_camera_spec(task)
    ex, ey, ez = ov["ue_cm"]
    p, y, r = ov["rotation_pyr_deg"]
    client.request(f"vset /camera/0/location {ex} {ey} {ez}")
    client.request(f"vset /camera/0/rotation {p} {y} {r}")
    client.request(f"vset /camera/0/fov {ov['hfov_deg']}")

    cam_cfg = task["camera_mount"]
    heading = float(task["site"]["heading_deg"])
    spawn_origins_ue = {}
    for idx, name in enumerate(NAMES):
        ue_cm = list(task["agents"][name]["start"]["ue_cm"])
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
        client.request(f"vbp {name} set_app {1 if name == task['dropout']['agent'] else (idx % 3)}")

    for _ in range(4):
        step_wait(client, STEP_TICKS)

    for name in NAMES:
        ue_cm = spawn_origins_ue[name]
        client.request(f"vset /object/{name}/location {ue_cm[0]} {ue_cm[1]} {ue_cm[2]}")
        client.request(f"vbp {name} set_rotation {heading - 180.0:.2f}")
        client.request(f"vbp {name} set_cam 0 40 0 0 {cam_cfg['pitch_deg']:.1f} 90.0")
        if _parse_hit(client.request(f"vbp {name} get_hit")):
            raise RuntimeError(f"{name} hit obstacle during staging")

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
        vel_ned = (
            [(pos_ned[k] - prev_pos_ned[name][k]) / dt_s for k in range(3)]
            if (name in prev_pos_ned and dt_s > 0)
            else [0.0, 0.0, 0.0]
        )
        agents[name] = {
            "position_world_ned_m": pos_ned,
            "position_ue_cm": loc_ue,
            "velocity_world_ned_mps": vel_ned,
            "quaternion_xyzw": yaw_quat(rot_pyr[1], rot_pyr[0]),
            "yaw_deg": rot_pyr[1],
            "collision": hit,
            "camera": {
                "position_world_ned_m": ue_cm_to_ned_m(cam_loc_ue),
                "quaternion_xyzw": yaw_quat(cam_rot_pyr[1], cam_rot_pyr[0]),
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
    site = task["site"]
    drop_agent = task["dropout"]["agent"]
    active_names = tuple(n for n in NAMES if n != drop_agent)
    t_drop = float(task["dropout"]["t_drop_s"])

    frames = []
    milestones = {}
    trails = {n: [] for n in NAMES}
    prev_pos_ned = {}
    ref0 = None
    fault_centroid_xy = [0.0, 0.0]
    hold_since_s = None

    zero_ns = 1_000_000_000_000
    step_ns = round(STEP * 1e9)
    max_frames = int(round(total_motion_s(task) * HZ)) + 1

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
                if agents[n]["collision"]:
                    raise RuntimeError(f"Collision for {n} at t={t_s:.2f}s")
                trails[n].append(ned_to_local(site, agents[n]["position_world_ned_m"])[:2])

            if index == 0:
                ref0 = _derive_initial_diamond_ref(site, agents)
                milestones["initial_diamond_formation"] = {"t_s": 0.0}
            elif t_s < t_drop:
                locs = {n: ned_to_local(site, agents[n]["position_world_ned_m"]) for n in NAMES}
                fault_centroid_xy = [sum(locs[n][0] for n in NAMES) / 4.0, sum(locs[n][1] for n in NAMES) / 4.0]
                if "pre_fault_diamond_cruise" not in milestones:
                    m1 = _diamond_rigidity_metrics(
                        task, agents, ref0["offsets_local_m"], ref0["active_agl_m"],
                        slot_tol=c["pre_fault_slot_error_m"], heading_tol=c["start_heading_error_deg"], speed_tol=2.5,
                    )
                    if m1["pass"] and (fault_centroid_xy[0] - ref0["start_fwd_m"]) >= c["pre_fault_min_forward_m"]:
                        milestones["pre_fault_diamond_cruise"] = {"t_s": t_s}

            tri_m = None
            hold_s = 0.0
            if t_s >= t_drop:
                d_loc = ned_to_local(site, agents[drop_agent]["position_world_ned_m"])
                vert_exit = ref0["active_agl_m"] - d_loc[2]
                if "dropout_triggered" not in milestones and vert_exit >= 0.5:
                    milestones["dropout_triggered"] = {"t_s": t_drop}
                tri_m = triangle_geometry_metrics(
                    task, agents, active_names,
                    active_agl_m=ref0["active_agl_m"],
                    fault_centroid_xy_local=fault_centroid_xy,
                    start_fwd_m=ref0["start_fwd_m"],
                )
                if "dropout_triggered" in milestones and "triangle_reconfig_converged" not in milestones:
                    if tri_m["pass"] and vert_exit >= c["dropout_min_vertical_exit_m"]:
                        milestones["triangle_reconfig_converged"] = {"t_s": t_s}
                if "triangle_reconfig_converged" in milestones and tri_m["pass"]:
                    if hold_since_s is None:
                        hold_since_s = t_s
                    hold_s = t_s - hold_since_s
                    if hold_s >= c["joint_hold_s"] and "triangle_steady_hold" not in milestones:
                        milestones["triangle_steady_hold"] = {"t_s": hold_since_s}
                else:
                    hold_since_s = None

            demo_bgr = render_demo_frame(
                images_bgr, task, agents, t_s, milestones, trails=trails, tri_metrics=tri_m, hold_s=hold_s
            )
            writer.add_bgr(demo_bgr, stamp_ns, zero_ns)

            if keyframe_dir is not None and index in (0, 40, 65, 110, max_frames - 1):
                cv2.imwrite(str(Path(keyframe_dir) / f"kf_{index:03d}.png"), demo_bgr)

            command_drones(api.client, task, agents, t_s)
            frames.append({
                "frame": index,
                "simulation_timestamp_ns": stamp_ns,
                "t_s": t_s,
                "agents": agents,
            })

            if index % 30 == 0:
                print(f"Frame {index:3d} t={t_s:5.2f}s milestones={len(milestones)}/5", flush=True)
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
    print(f"L1-7 S2 PASS: {len(frames)} frames, reconfig={result['reconfig_latency_s']:.2f}s, hold={result['joint_hold_s']:.2f}s", flush=True)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=BENCH_DIR)
    parser.add_argument("--spec", type=Path, default=BENCH_DIR / "task_spec.json")
    parser.add_argument("--work-dir", type=Path, default=Path("/tmp/uz_l1c_l17_s2"))
    parser.add_argument("--runtime-dir", type=Path, default=DEFAULT_RUNTIME_DIR)
    parser.add_argument("--uz-packages", type=Path, default=DEFAULT_UZ_ROOT)
    parser.add_argument("--port", type=int, default=9223)
    parser.add_argument("--graphics-adapter", type=int, default=1)
    parser.add_argument("--startup-timeout", type=float, default=180.0)
    parser.add_argument("--keyframe-dir", type=Path, default=None)
    parser.add_argument("--keep-work", action="store_true")
    args = parser.parse_args()

    task = load_task_spec(args.spec)
    try:
        with owned_unrealzoo_ruins(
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
