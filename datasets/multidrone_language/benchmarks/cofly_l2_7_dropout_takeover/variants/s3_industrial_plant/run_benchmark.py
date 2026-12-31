"""Launch isolated UnrealZoo Map_ChemicalPlant_1 on assigned CFS GPU, execute L2-7 S3, and save deliverables."""
import argparse
from contextlib import contextmanager
import io
import json
import math
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time

import numpy as np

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
    reference_pose,
    render_demo_frame,
    step_wait,
)
from evaluator import (
    NAMES,
    euler_zyx_to_quat,
    evaluate,
    frame_geometry,
    load_task_spec,
    ned_m_to_ue_cm,
    ue_cm_to_ned_m,
    write_json,
)

from cofly_l2_7_dropout_takeover.motor_loss import MotorLoss, PAWN_GROUND_CLEARANCE_M, survey_landing_surface

DEFAULT_BENCH_DIR = Path(__file__).resolve().parent
DEFAULT_UZ_ROOT = DEFAULT_BENCH_DIR.parents[5] / "downloads" / "unrealzoo"
DEFAULT_RUNTIME_DIR = DEFAULT_UZ_ROOT / "UnrealZoo_UE5_7_Linux_v3.1.5"
DEFAULT_VULKAN_DEPS = (
    "/usr/local/lib/python3.11/dist-packages/isaacsim/extscache/"
    "omni.gpu_foundation-0.0.0+69cbf6ad.lx64.r.cp311/bin/deps"
    if Path(
        "/usr/local/lib/python3.11/dist-packages/isaacsim/extscache/"
        "omni.gpu_foundation-0.0.0+69cbf6ad.lx64.r.cp311/bin/deps"
    ).is_dir()
    else "/opt/env_isaacsim51/lib/python3.11/site-packages/isaacsim/extscache/"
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
def owned_unrealzoo_plant(
    *,
    runtime_dir=DEFAULT_RUNTIME_DIR,
    uz_packages=DEFAULT_UZ_ROOT,
    work_dir=Path("/tmp/uz_l2c_l2_7_s3"),
    port=9262,
    graphics_adapter=6,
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
    if Path(DEFAULT_VULKAN_DEPS).is_dir():
        ld_prev = env.get("LD_LIBRARY_PATH", "")
        env["LD_LIBRARY_PATH"] = f"{DEFAULT_VULKAN_DEPS}:{ld_prev}" if ld_prev else DEFAULT_VULKAN_DEPS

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


def probe_corridor_and_terrain(api, task):
    client = api.client
    client.request("vset /action/game/pause")
    client.request("vset /camera/0/rotation -89 0 0")
    client.request("vset /camera/0/fov 90")

    pts = []
    for t in (0.0, 3.0, 5.8, 10.0, 14.0, 18.0, 22.0):
        for n in NAMES:
            pos_ned, _ = reference_pose(task, n, t)
            pts.append((f"t{t:.1f}_{n}", pos_ned.tolist()))
    min_agl = 999.0
    for tag, ned in pts:
        ue = ned_m_to_ue_cm(ned)
        probe_z = ue[2] + 50.0
        client.request(f"vset /camera/0/location {ue[0]} {ue[1]} {probe_z}")
        step_wait(client, 1)
        raw = client.request("vget /camera/0/depth npy")
        arr = np.load(io.BytesIO(raw))
        d_cm = float(arr[arr.shape[0] // 2, arr.shape[1] // 2])
        surface_z_cm = probe_z - d_cm
        agl_m = (ue[2] - surface_z_cm) / 100.0
        min_agl = min(min_agl, agl_m)
        if agl_m < 2.2:
            raise RuntimeError(f"Low terrain clearance at {tag} NED={ned}: agl={agl_m:.2f}m")

    for label in ("Beacon_Left", "Beacon_Right"):
        target = task["landmarks"][label]
        measured = ue_cm_to_ned_m(_parse_floats(client.request(f"vget /object/{target['actor_label']}/location")))
        expected = target["actor_origin_ned_m"]
        if math.dist(measured, expected) > 0.5:
            raise RuntimeError(f"Native pipe support {target['actor_label']} missing at surveyed location: {measured}")
        delta = [m - e for m,e in zip(measured, expected)]
        target["world_ned_m"] = [v + d for v,d in zip(target["world_ned_m"],delta)]
        target["anchor_samples_ned_m"] = [[v+d for v,d in zip(pt,delta)] for pt in target["anchor_samples_ned_m"]]
    fault = task["dropout"]
    pos, _ = reference_pose(task,fault["nominal_agent"],fault["t_drop_s"])
    # The moving pawn can lag its reference position at the last approach tick.
    samples = []
    for dy in np.linspace(-1.1,0.6,6):
        point = [pos[0],pos[1]+dy,pos[2]]
        samples.append([*point[:2],survey_landing_surface(client,point,lambda: step_wait(client,2))])
    fault["ground_samples_ned_m"] = samples
    print(f"ChemicalPlant terrain probe OK ({len(pts)} pts): min_agl={min_agl:.2f}m", flush=True)


def setup_scene(api, task):
    client = api.client
    client.request("vset /action/game/pause")
    for cvar in ("r.BloomQuality 0", "r.MotionBlurQuality 0", "r.DepthOfFieldQuality 0", "r.LensFlareQuality 0"):
        client.request(f"vrun {cvar}")

    probe_corridor_and_terrain(api, task)

    ov = task["overview_camera"]
    ex, ey, ez = ov["ue_cm"]
    p, y, r = ov["rotation_pyr_deg"]
    client.request(f"vset /camera/0/location {ex} {ey} {ez}")
    client.request(f"vset /camera/0/rotation {p} {y} {r}")
    client.request(f"vset /camera/0/fov {ov['hfov_deg']}")

    cam_cfg = task["camera"]
    spawn_origins_ue = {}
    for idx, name in enumerate(NAMES):
        pos_ned, yaw = reference_pose(task, name, 0.0)
        ue_cm = ned_m_to_ue_cm(pos_ned.tolist())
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
        client.request(f"vbp {name} set_app {idx % 3}")

    for _ in range(4):
        step_wait(client, STEP_TICKS)

    for name in NAMES:
        ue_cm = spawn_origins_ue[name]
        _, yaw = reference_pose(task, name, 0.0)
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
        cam_rot = _parse_floats(client.request(f"vget /camera/{cam_ids[name]}/rotation"), 3)
        cam_yaw_err = ((yaw - cam_rot[1] + 180.0) % 360.0) - 180.0
        if abs(cam_yaw_err) > 5.0:
            client.request(f"vbp {name} set_cam 0 40 0 0 {cam_cfg['mount_pitch_deg']:.1f} {90.0 + cam_yaw_err:.2f}")
            step_wait(client, 1)
            client.request(f"vget /camera/{cam_ids[name]}/lit bmp", timeout=30)
        client.request(f"vset /object/{name}/location {ue_cm[0]} {ue_cm[1]} {ue_cm[2]}")
        client.request(f"vbp {name} set_rotation {yaw - 180.0:.2f}")
        client.request(f"vbp {name} set_move 0 0 0 0")
    step_wait(client, 2)
    return cam_ids


def read_observations(api, task, cam_ids, stamp_ns, prev_pos_ned, dt_s, fault):
    client = api.client
    cam_cfg = task["camera"]
    agents = {}
    for name in NAMES:
        loc_ue = _parse_floats(client.request(f"vget /object/{name}/location"), 3)
        rot_pyr = _parse_floats(client.request(f"vget /object/{name}/rotation"), 3)
        hit = _parse_hit(client.request(f"vbp {name} get_hit"))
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
            "landed_state": 1,
            "collision": hit,
        }
        if fault is not None and name == fault.agent:
            agents[name]["camera_lost"] = True
            if fault.ground_z - pos_ned[2] <= PAWN_GROUND_CLEARANCE_M + 0.05:
                agents[name]["landed_state"] = 0
            continue
        cid = cam_ids[name]
        cam_loc_ue = _parse_floats(client.request(f"vget /camera/{cid}/location"), 3)
        cam_rot_pyr = _parse_floats(client.request(f"vget /camera/{cid}/rotation"), 3)
        agents[name]["camera"] = {
            "position_world_ned_m": ue_cm_to_ned_m(cam_loc_ue),
            "quaternion_xyzw": euler_zyx_to_quat(cam_rot_pyr[2], cam_rot_pyr[0], cam_rot_pyr[1]),
            "hfov_deg": float(cam_cfg["hfov_deg"]),
            "size_px": list(cam_cfg["size_px"]),
            "pitch_deg": cam_rot_pyr[0],
            "simulation_timestamp_ns": stamp_ns,
        }
    return agents


def read_images_bgr(api, cam_ids, failed_agent):
    images = {}
    for key in ("overview", *NAMES):
        if key == failed_agent:
            images[key] = np.zeros_like(images["overview"])
            continue
        cid = cam_ids[key]
        raw = api.client.request(f"vget /camera/{cid}/lit bmp", timeout=30)
        images[key] = api.decoder.decode_img(raw, "bmp", False)
    return images


def run_episode(api, task, output_dir):
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    cam_ids = setup_scene(api, task)

    c = task["criteria"]
    drop_cfg = task["dropout"]
    nom_drop = drop_cfg["nominal_agent"]
    t_drop = float(drop_cfg["t_drop_s"])

    frames = []
    milestones = {}
    trails = {n: [] for n in NAMES}
    prev_pos_ned = {}
    fault = None
    dropout_triggered = False
    reconfig_since = None
    reconfig_latency_s = None
    gate_since = None
    goal_since = None
    observed_supports = set()
    gate_hold_s = 0.0
    goal_hold_s = 0.0

    zero_ns = 1_000_000_000_000
    step_ns = round(STEP * 1e9)
    max_frames = int(round((TOTAL_MOTION_S + 2.0) * HZ)) + 1

    video_path = output_dir / "demo_video.mp4"
    writer = DemoVideoWriter(video_path, width=DEMO_W, height=DEMO_H, nominal_hz=HZ)
    try:
        for index in range(max_frames):
            stamp_ns = zero_ns + index * step_ns
            t_s = index * STEP
            agents = read_observations(api, task, cam_ids, stamp_ns, prev_pos_ned, STEP, fault)
            events = None
            if fault is None and t_s >= t_drop - 1e-6:
                pos = agents[nom_drop]["position_world_ned_m"]
                ground = min(task["dropout"]["ground_samples_ned_m"],key=lambda row: math.dist(pos[:2],row[:2]))
                if math.dist(pos[:2],ground[:2]) > 0.7:
                    raise RuntimeError(f"Loss-of-lift point {pos} is outside the measured native landing area")
                fault = MotorLoss(api.client,nom_drop,pos,t_s,ground_z=ground[2])
                dropout_triggered = True
                del agents[nom_drop]["camera"]
                agents[nom_drop]["camera_lost"] = True
                events = [{
                    "event_type": "logical_node_dropout",
                    "mechanism": "simulator_power_loss",
                    "agent": nom_drop,
                    "t_s": t_s,
                    "frame": index,
                    "simulation_timestamp_ns": stamp_ns,
                }]
            prev_pos_ned = {n: list(agents[n]["position_world_ned_m"]) for n in NAMES}
            for n in NAMES:
                trails[n].append(list(agents[n]["position_world_ned_m"]))
            images_bgr = read_images_bgr(api, cam_ids, fault.agent if fault else None)

            for n in NAMES:
                if agents[n]["collision"]:
                    raise RuntimeError(f"Collision reported for {n} at t={t_s:.2f}s pos={agents[n]['position_world_ned_m']}")

            active_drop = nom_drop if dropout_triggered else None
            fm = frame_geometry(task, agents, dropout_agent=active_drop)

            if index == 0:
                milestones["initial_diamond_formation"] = {"frame": 0, "t_s": 0.0}
            observed_supports.update(label for label, info in fm["beacons"].items() if info["inspected_now"])
            if not dropout_triggered and "pre_fault_beacons_inspected" not in milestones:
                milestones["pre_fault_beacons_inspected"] = {"frame": index, "t_s": t_s}
            if events is not None:
                milestones["dropout_triggered"] = {"frame": index, "t_s": t_s}
            if dropout_triggered and "triangle_reconfig_converged" not in milestones:
                if fm["triangle"]["geom_ok"] and fm["max_active_speed_mps"] <= c["triangle_reconfig_max_speed_mps"]:
                    reconfig_since = t_s if reconfig_since is None else reconfig_since
                    if t_s - reconfig_since >= c["triangle_reconfig_hold_s"]:
                        reconfig_latency_s = t_s - t_drop
                        milestones["triangle_reconfig_converged"] = {"frame": index, "t_s": t_s}
                else:
                    reconfig_since = None
            if "triangle_reconfig_converged" in milestones and "gate_takeover_hold" not in milestones:
                if fm["triangle"]["geom_ok"] and fm["gate_active_inspectors"] and fm["max_active_speed_mps"] <= c["gate_hold_max_speed_mps"]:
                    gate_since = t_s if gate_since is None else gate_since
                    gate_hold_s = t_s - gate_since
                    if gate_hold_s >= c["gate_hold_s"] and len(observed_supports) == 2:
                        milestones["gate_takeover_hold"] = {"frame": index, "t_s": t_s}
                else:
                    gate_since = None
            if "gate_takeover_hold" in milestones:
                in_ds = all(
                    agents[n]["position_world_ned_m"][1] >= c["downstream_min_y_ned_m"]
                    for n in NAMES if n != nom_drop
                )
                if fm["triangle"]["geom_ok"] and in_ds and fm["max_active_speed_mps"] <= c["goal_hold_max_speed_mps"]:
                    goal_since = t_s if goal_since is None else goal_since
                    goal_hold_s = t_s - goal_since
                    if "downstream_triangle_hold" not in milestones and goal_hold_s >= c["joint_hold_s"]:
                        milestones["downstream_triangle_hold"] = {"frame": index, "t_s": t_s}
                else:
                    goal_since = None

            demo_bgr = render_demo_frame(
                images_bgr,
                task,
                agents,
                t_s,
                milestones,
                fm=fm,
                dropout_agent=active_drop,
                reconfig_latency_s=reconfig_latency_s,
                gate_hold_s=gate_hold_s,
                goal_hold_s=goal_hold_s,
                trails=trails,
            )
            writer.add_bgr(demo_bgr, stamp_ns, zero_ns)

            rec = {"frame": index, "simulation_timestamp_ns": stamp_ns, "t_s": t_s, "agents": agents}
            if events:
                rec["events"] = events
                rec["dropout_event"] = events[0]
            frames.append(rec)

            command_drones(api.client, task, agents, t_s, active_drop)
            if fault is not None:
                fault.advance(t_s + STEP)
            if index % 30 == 0:
                print(
                    f"Frame {index:3d} t={t_s:5.2f}s ms={len(milestones)}/6 "
                    f"sep={fm['min_pair_m']:.2f}m agl={fm['min_agl_m']:.2f}m",
                    flush=True,
                )
            if "downstream_triangle_hold" in milestones and goal_hold_s >= c["joint_hold_s"] + 0.5:
                break
            step_wait(api.client, STEP_TICKS)
    finally:
        writer.close()

    traj_payload = {
        "task_id": task["task_id"],
        "parent_task_id": task["parent_task_id"],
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
        f"L2-7 S3 PASS: {len(frames)} frames, dur={result['duration_s']:.2f}s, "
        f"reconf={result['reconfig_latency_s']:.2f}s, min_sep={result['min_separation_m']:.2f}m",
        flush=True,
    )
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_BENCH_DIR)
    parser.add_argument("--spec", type=Path, default=DEFAULT_BENCH_DIR / "task_spec.json")
    parser.add_argument("--work-dir", type=Path, default=Path("/tmp/uz_l2c_l2_7_s3"))
    parser.add_argument("--runtime-dir", type=Path, default=DEFAULT_RUNTIME_DIR)
    parser.add_argument("--uz-packages", type=Path, default=DEFAULT_UZ_ROOT)
    parser.add_argument("--port", type=int, default=9262)
    parser.add_argument("--graphics-adapter", type=int, default=6)
    parser.add_argument("--startup-timeout", type=float, default=180.0)
    parser.add_argument("--keep-work", action="store_true")
    args = parser.parse_args()

    task = load_task_spec(args.spec)
    try:
        with owned_unrealzoo_plant(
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
