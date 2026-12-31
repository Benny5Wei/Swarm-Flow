"""Launch isolated UnrealZoo Pyramid on CFS GPU 4, execute L2-15 S3, and save deliverables."""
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
import time

import numpy as np

from controller import (
    HZ,
    STEP,
    STEP_TICKS,
    SWEEP_START_S,
    T_DROP_S,
    TOTAL_END_S,
    DemoVideoWriter,
    _parse_floats,
    _parse_hit,
    build_dropout_schedule,
    command_drones,
    reference_pose,
    render_demo_frame,
    simulate_reference_trajectory,
    step_wait,
)
from evaluator import (
    TASK_SPEC_PATH,
    add_cw_arc,
    compass_az_deg,
    euler_zyx_to_quat,
    evaluate,
    load_spec,
    merge_circle_intervals,
    ned_m_to_ue_cm,
    score_directory,
    ue_cm_to_ned_m,
    wrap_deg,
    write_json,
)

from cofly_l2_15_dropout_resume_orbit.motor_loss import MotorLoss
from cofly_l2_7_dropout_takeover.motor_loss import survey_landing_surface

HERE = Path(__file__).resolve().parent
DEFAULT_UZ_ROOT = HERE.parents[5] / "downloads" / "unrealzoo"
DEFAULT_RUNTIME_DIR = DEFAULT_UZ_ROOT / "UnrealZoo_UE5_7_Linux_v3.1.5"
DEFAULT_VULKAN_DEPS = "/usr/local/lib/python3.11/dist-packages/isaacsim/extscache/omni.gpu_foundation-0.0.0+69cbf6ad.lx64.r.cp311/bin/deps"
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
    raise TimeoutError(f"UnrealZoo Pyramid did not become ready within {timeout_s}s")


@contextmanager
def owned_unrealzoo_scene(
    *,
    runtime_dir: Path = DEFAULT_RUNTIME_DIR,
    uz_packages: Path = DEFAULT_UZ_ROOT,
    work_dir: Path = Path("/tmp/uz_l2e_l2_15_s3"),
    port: int = 9283,
    graphics_adapter: int = 4,
    map_name: str = "Pyramid",
    startup_timeout: float = 180.0,
):
    work_dir = Path(work_dir)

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
        f"[UnrealCV.Core]\nPort={port}\nWidth=1280\nHeight=720\nFOV=90\n"
        "DisableSKMAnnotation=true\nEnableInput=true\nEnableRightEye=false\n",
        encoding="utf-8",
    )

    env = os.environ.copy()
    ld_prev = env.get("LD_LIBRARY_PATH", "")
    if DEFAULT_VULKAN_DEPS not in ld_prev:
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


def probe_orbit(api, spec, schedule):
    client = api.client
    client.request("vset /action/game/pause")
    native_actor = spec["target"]["actor_label"]
    position = ue_cm_to_ned_m(_parse_floats(client.request(f"vget /object/{native_actor}/location")))
    if math.dist(position[:2], spec["target"]["target_2d_ned_m"]) > 1.5:
        raise RuntimeError(f"Native orbit landmark {native_actor} was not found at surveyed XY: {position}")
    probe = "OrbitClearanceProbe"
    start = ned_m_to_ue_cm(spec["agents"][spec["names"][0]]["start"]["world_ned_m"])
    api.new_obj_fromPath(DRONE_ASSET_PATH, probe, [*start[:2], start[2] + 2500.0], [0.0, 0.0, 0.0])
    client.request(f"vset /object/{probe}/scale 0.1 0.1 0.1")
    client.request(f"vbp {probe} set_phy 1")
    client.request(f"vbp {probe} nav_update_collision")
    client.request(f"vbp {probe} set_move 0 0 0 0")
    try:
        for name in spec["names"]:
            end = T_DROP_S if name == schedule["dropout_drone"] else TOTAL_END_S
            for time_s in np.linspace(0.0, end, int(end / 0.45) + 1):
                position, _ = reference_pose(spec, schedule, name, time_s)
                x, y, z = ned_m_to_ue_cm(position.tolist())
                client.request(f"vset /object/{probe}/location {x} {y} {z}")
                step_wait(client, 2)
                if _parse_hit(client.request(f"vbp {probe} get_hit")):
                    raise RuntimeError(f"{name} orbit route obstructed at {time_s:.2f}s: {position.tolist()}")
    finally:
        client.request(f"vset /object/{probe}/destroy")


def setup_scene(api, spec: dict) -> dict:
    client = api.client
    client.request("vset /action/game/pause")
    for cvar in ("r.BloomQuality 0", "r.MotionBlurQuality 0", "r.DepthOfFieldQuality 0", "r.LensFlareQuality 0"):
        client.request(f"vrun {cvar}")

    ov = spec["overview_camera"]
    ex, ey, ez = ov["ue_cm"]
    p, y, r = ov["rotation_pyr_deg"]
    client.request(f"vset /camera/0/location {ex} {ey} {ez}")
    client.request(f"vset /camera/0/rotation {p} {y} {r}")
    client.request(f"vset /camera/0/fov {ov['hfov_deg']}")

    cam_cfg = spec["camera"]
    spawn_origins_ue = {}
    for idx, name in enumerate(spec["names"]):
        stg = spec["agents"][name]["start"]
        ue_cm = ned_m_to_ue_cm(stg["world_ned_m"])
        spawn_origins_ue[name] = ue_cm
        tmp_ue = [ue_cm[0], ue_cm[1], ue_cm[2] + 1200.0 + 350.0 * idx]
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
        client.request(f"vbp {name} set_app {idx}")

    for _ in range(6):
        step_wait(client, STEP_TICKS)

    for name in spec["names"]:
        ue_cm = spawn_origins_ue[name]
        yaw = float(spec["agents"][name]["start"]["yaw_deg"])
        client.request(f"vset /object/{name}/location {ue_cm[0]} {ue_cm[1]} {ue_cm[2]}")
        rot_cmd = ((yaw - 180.0 + 180.0) % 360.0) - 180.0
        client.request(f"vbp {name} set_rotation {rot_cmd:.2f}")
        client.request(f"vbp {name} set_cam 0 40 0 0 {cam_cfg['mount_pitch_deg']:.1f} 90.0")
        if _parse_hit(client.request(f"vbp {name} get_hit")):
            raise RuntimeError(f"{name} hit obstacle during staging settle")

    cam_tokens = str(client.request("vget /cameras")).strip().split()
    cam_ids = {"overview": 0}
    for name in spec["names"]:
        matched = [idx for idx, tok in enumerate(cam_tokens) if f"CID-{name}-" in tok]
        if not matched:
            raise RuntimeError(f"Camera not found for {name} in {cam_tokens}")
        cam_ids[name] = matched[0]
        client.request(f"vset /camera/{cam_ids[name]}/fov {cam_cfg['hfov_deg']}")

    for _ in range(2):
        step_wait(client, 2)
        for cid in cam_ids.values():
            client.request(f"vget /camera/{cid}/lit bmp", timeout=30)

    for name in spec["names"]:
        ue_cm = spawn_origins_ue[name]
        yaw = float(spec["agents"][name]["start"]["yaw_deg"])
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
    return cam_ids


def read_observations(api, spec: dict, cam_ids: dict, stamp_ns: int, prev_pos_ned: dict | None, dt_s: float, failed_agent) -> dict:
    client = api.client
    cam_cfg = spec["camera"]
    agents = {}
    for name in spec["names"]:
        loc_ue = _parse_floats(client.request(f"vget /object/{name}/location"), 3)
        rot_pyr = _parse_floats(client.request(f"vget /object/{name}/rotation"), 3)
        hit = _parse_hit(client.request(f"vbp {name} get_hit"))
        pos_ned = ue_cm_to_ned_m(loc_ue)
        vel_ned = [0.0, 0.0, 0.0] if prev_pos_ned is None else [(pos_ned[k] - prev_pos_ned[name][k]) / dt_s for k in range(3)]
        yaw_deg = float(rot_pyr[1])
        agents[name] = {
            "position_world_ned_m": pos_ned,
            "position_ue_cm": loc_ue,
            "velocity_world_ned_mps": vel_ned,
            "yaw_deg": yaw_deg,
            "quaternion_xyzw": euler_zyx_to_quat(rot_pyr[2], rot_pyr[0], rot_pyr[1]),
            "landed_state": 1,
            "collision": hit,
        }
        if name == failed_agent:
            agents[name]["camera_lost"] = True
            continue
        cid = cam_ids[name]
        cam_loc = _parse_floats(client.request(f"vget /camera/{cid}/location"), 3)
        cam_rot = _parse_floats(client.request(f"vget /camera/{cid}/rotation"), 3)
        agents[name]["camera"] = {
            "position_world_ned_m": ue_cm_to_ned_m(cam_loc),
            "quaternion_xyzw": euler_zyx_to_quat(cam_rot[2], cam_rot[0], cam_rot[1]),
            "hfov_deg": float(cam_cfg["hfov_deg"]),
            "size_px": list(cam_cfg["size_px"]),
            "simulation_timestamp_ns": stamp_ns,
        }
    return agents


def read_images(api, cam_ids: dict, failed_agent) -> dict:
    imgs = {}
    for key, cid in cam_ids.items():
        if key == failed_agent:
            imgs[key] = np.zeros_like(imgs["overview"])
            continue
        raw = api.client.request(f"vget /camera/{cid}/lit bmp", timeout=30)
        if isinstance(raw, str):
            raise RuntimeError(f"Failed reading camera {key} ({cid}): {raw}")
        bgr = api.decoder.decode_img(raw, "bmp", False)
        if bgr is None:
            raise RuntimeError(f"Decoded None for camera {key} ({cid})")
        imgs[key] = bgr[:, :, :3].copy()
    return imgs


def record_episode(api, spec: dict, sched: dict, cam_ids: dict, out_dir: Path) -> dict:
    client = api.client
    names = list(spec["names"])
    zero_ns = 1_000_000_000
    step_ns = round(STEP * 1e9)
    n_steps = int(round(TOTAL_END_S * HZ)) + 1
    drop_frame = int(round(T_DROP_S * HZ))
    drop_d = sched["dropout_drone"]
    t2d = spec["target"]["target_2d_ned_m"]
    r_orb = float(spec["parameters"]["orbit_radius_m"])
    z_orb = float(spec["parameters"]["orbit_z_ned_m"])

    writer = DemoVideoWriter(out_dir / "demo_video.mp4")
    frames = []
    trails_xy = {n: [] for n in names}
    swept_intervals: list[tuple[float, float]] = []
    prev_az: dict[str, float] | None = None
    prev_pos: dict[str, list[float]] | None = None
    fault = None

    try:
        for index in range(n_steps):
            t_s = round(index * STEP, 4)
            stamp_ns = zero_ns + index * step_ns
            failed = drop_d if fault is not None else None
            agents = read_observations(api, spec, cam_ids, stamp_ns, prev_pos, STEP, failed)
            if index == drop_frame:
                actual = agents[drop_d]["position_world_ned_m"]
                ground = min(sched["failure_ground"],key=lambda pos: math.dist(pos[:2],actual[:2]))
                if math.dist(ground[:2],actual[:2]) > 0.72:
                    raise RuntimeError(f"Loss of lift outside measured native surface under {actual}")
                fault = MotorLoss(client,drop_d,actual,t_s,ground_z=ground[2])
                del agents[drop_d]["camera"]
                agents[drop_d]["camera_lost"] = True
                failed = drop_d
            prev_pos = {n: list(agents[n]["position_world_ned_m"]) for n in names}
            for n in names:
                trails_xy[n].append(agents[n]["position_world_ned_m"][:2])

            images = read_images(api, cam_ids, failed)

            if t_s >= SWEEP_START_S:
                if prev_az is None:
                    prev_az = {n: compass_az_deg(t2d, agents[n]["position_world_ned_m"][:2]) for n in names}
                else:
                    for n in names:
                        az_now = compass_az_deg(t2d, agents[n]["position_world_ned_m"][:2])
                        d_az = wrap_deg(az_now - prev_az[n])
                        prev_az[n] = az_now
                        pos_n = agents[n]["position_world_ned_m"]
                        on_ring = (
                            abs(math.hypot(pos_n[0] - t2d[0], pos_n[1] - t2d[1]) - r_orb) <= 0.85
                            and abs(pos_n[2] - z_orb) <= 0.85
                        )
                        if not (n == drop_d and t_s > T_DROP_S) and on_ring and d_az > 0.0:
                            add_cw_arc(swept_intervals, az_now - d_az, d_az)

            _, cov_deg, gap_deg = merge_circle_intervals(swept_intervals)
            if t_s < SWEEP_START_S:
                ms = "initial_staging"
            elif t_s < T_DROP_S:
                ms = "joint_orbit_entry"
            elif t_s < T_DROP_S + 5.5:
                ms = "dropout_triggered"
            elif gap_deg > 4.0:
                ms = "safe_park_and_handoff"
            else:
                ms = "full_coverage_and_hold"

            bgr_frame = render_demo_frame(
                images, spec, agents, t_s,
                covered_deg=cov_deg, gap_deg=gap_deg,
                drop_d=drop_d, active_milestone=ms, trails_xy=trails_xy,
            )
            writer.add_bgr(bgr_frame, stamp_ns, zero_ns)

            frames.append({
                "frame": index,
                "simulation_timestamp_ns": stamp_ns,
                "t_s": t_s,
                "agents": {
                    n: {k: v for k, v in agents[n].items() if k != "position_ue_cm"}
                    for n in names
                },
            })

            command_drones(client, spec, sched, agents, t_s)
            if fault is not None:
                fault.advance(t_s + STEP)
            if index % 40 == 0:
                print(f"Frame {index:3d} t={t_s:5.2f}s cov={cov_deg:5.1f}d gap={gap_deg:4.1f}d [{ms}]", flush=True)
            step_wait(client, STEP_TICKS)
    finally:
        writer.close()

    ov = spec["overview_camera"]
    p_ov, y_ov, r_ov = ov["rotation_pyr_deg"]
    events = [{
        "type": "logical_node_dropout",
        "frame": drop_frame,
        "t_s": round(drop_frame * STEP, 2),
        "drone": drop_d,
        "mechanism": "simulator_power_loss",
    }]
    traj = {
        "schema": "cofly-trajectory-v1",
        "task_id": spec["task_id"],
        "hz": HZ,
        "overview_camera": {
            "position_world_ned_m": list(ov["eye_ned_m"]),
            "quaternion_xyzw": euler_zyx_to_quat(r_ov, p_ov, y_ov),
            "hfov_deg": float(ov["hfov_deg"]),
            "size_px": list(ov["size_px"]),
        },
        "events": events,
        "frames": frames,
    }
    write_json(out_dir / "trajectory.json", traj)
    res = evaluate(spec, traj)
    write_json(out_dir / "metrics.json", res)
    if not res["success"]:
        raise RuntimeError(f"Live episode failed evaluation: {json.dumps(res['checks'])}")
    print(f"L2-15 S3 LIVE PASS: covered={res['covered_union_deg']}d min_sep={res['min_separation_m']}m", flush=True)
    return res


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--spec", type=Path, default=TASK_SPEC_PATH)
    parser.add_argument("--output-dir", type=Path, default=HERE)
    parser.add_argument("--graphics-adapter", type=int, default=4)
    parser.add_argument("--port", type=int, default=9283)
    parser.add_argument("--work-dir", type=Path, default=Path("/tmp/uz_l2e_l2_15_s3"))
    parser.add_argument("--evaluate-only", action="store_true")
    parser.add_argument("--offline-verify", action="store_true")
    args = parser.parse_args()

    spec = load_spec(args.spec)
    if args.evaluate_only:
        recorded_spec = args.output_dir / "task_spec.json"
        res = score_directory(args.output_dir,recorded_spec if recorded_spec.is_file() else args.spec)
        print(json.dumps(res, ensure_ascii=False, indent=2))
        sys.exit(0 if res["success"] else 1)

    if args.offline_verify:
        traj = simulate_reference_trajectory(spec)
        res = evaluate(spec, traj)
        print(json.dumps(res, ensure_ascii=False, indent=2))
        sys.exit(0 if res["success"] else 1)

    args.output_dir.mkdir(parents=True,exist_ok=True)
    if any((args.output_dir/name).exists() for name in ("task_spec.json","trajectory.json","metrics.json","demo_video.mp4")):
        raise FileExistsError(f"An episode artifact already exists in {args.output_dir}")
    with owned_unrealzoo_scene(work_dir=args.work_dir, port=args.port, graphics_adapter=args.graphics_adapter, map_name=spec["map"]) as api:
        api.client.request("vset /action/game/pause")
        if str(api.client.request("vget /action/game/is_paused")).strip().lower() != "true":
            raise RuntimeError("UnrealZoo must pause before measuring the landing surface")
        base_arc = spec["parameters"]["dropout_pre_sweep_deg"]
        offsets = (0,-11,10,-19,18) if spec["scene_id"] == "industrial_plant" else (0,)
        for offset in offsets:
            spec["parameters"]["dropout_pre_sweep_deg"] = base_arc+offset
            sched = build_dropout_schedule(spec)
            if offset and not evaluate(spec,simulate_reference_trajectory(spec))["success"]:
                continue
            pos, _ = reference_pose(spec,sched,sched["dropout_drone"],T_DROP_S)
            ground = []
            try:
                for dx,dy in ((0.0,0.0),(-0.6,0.0),(0.6,0.0),(0.0,-0.6),(0.0,0.6)):
                    point = [pos[0]+dx,pos[1]+dy,pos[2]]
                    ground.append([*point[:2],survey_landing_surface(api.client,point,lambda: step_wait(api.client,2))])
            except RuntimeError as error:
                print(f"Rejected loss site on {base_arc+offset} degree sweep: {error}",flush=True)
                continue
            sched["failure_ground"] = ground
            break
        else:
            raise RuntimeError("No native landing area verified on the available inspection arcs")
        probe_orbit(api, spec, sched)
        cam_ids = setup_scene(api, spec)
        write_json(args.output_dir / "task_spec.json",spec)
        record_episode(api, spec, sched, cam_ids, args.output_dir)


if __name__ == "__main__":
    main()
