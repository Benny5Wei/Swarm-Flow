"""Launch UnrealZoo Map_ChemicalPlant_1 (UE 5.7), probe ring clearances, record L2-8 S2, and export deliverables."""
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

import cv2
import numpy as np

HERE = Path(__file__).resolve().parent
BENCH_ROOT = HERE.parents[5]
sys.path.insert(0, str(HERE))

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

from cofly_l2_8_multi_target_orbit.variants.s2_industrial_plant.controller import (  # noqa: E402
    DEMO_H,
    DEMO_W,
    DemoVideoWriter,
    HZ,
    STEP,
    STEP_TICKS,
    build_allocation_schedule,
    command_drones,
    reference_pose,
    render_demo_frame,
    step_wait,
)
from cofly_l2_8_multi_target_orbit.variants.s2_industrial_plant.evaluator import (  # noqa: E402
    direction_az_sign,
    euler_zyx_to_quat,
    evaluate,
    frame_metrics,
    inward_yaw_deg,
    load_task_spec,
    ned_m_to_ue_cm,
    orbit_point_ned,
    polar_from_target,
    ue_cm_to_ned_m,
    wrap_deg,
    write_json,
)

DEFAULT_RUNTIME_DIR = BENCH_ROOT / "downloads/unrealzoo/UnrealZoo_UE5_7_Linux_v3.1.5"
DEFAULT_UZ_ROOT = BENCH_ROOT / "downloads/unrealzoo"
DEFAULT_VULKAN_DEPS = "/usr/local/lib/python3.11/dist-packages/isaacsim/extscache/omni.gpu_foundation-0.0.0+69cbf6ad.lx64.r.cp311/bin/deps"
DRONE_ASSET_PATH = "/Game/Drone_Pack/Drone_Bp/BP_Drone_customized.BP_Drone_customized"


def _ensure_uz_packages(uz_root: Path):
    for rel in ("runtime-packages", "unrealzoo-gym"):
        p = uz_root / rel
        if p.is_dir() and str(p) not in sys.path:
            sys.path.insert(0, str(p))
    from gym_unrealcv.envs.agent.character import Character_API  # noqa: E402
    return Character_API


@contextmanager
def owned_unrealzoo_scene(
    *,
    map_name,
    runtime_dir: Path,
    uz_packages: Path,
    work_dir: Path,
    port: int,
    graphics_adapter: int,
    startup_timeout: float,
):
    """Launch isolated UnrealZoo Map_ChemicalPlant_1 UE 5.7 instance and guarantee cleanup."""
    Character_API = _ensure_uz_packages(uz_packages)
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
        src = runtime_dir / rel
        if src.exists():
            (work_dir / rel).symlink_to(src)
    exe = work_dir / bin_rel / app
    shutil.copyfile(runtime_dir / bin_rel / app, exe)
    exe.chmod(0o700)
    (exe.parent / "unrealcv.ini").write_text(
        f"[UnrealCV.Core]\nPort={port}\nWidth=1280\nHeight=720\nFOV=86\n"
        "DisableSKMAnnotation=true\nEnableInput=true\nEnableRightEye=false\n",
        encoding="utf-8",
    )

    env = os.environ.copy()
    if Path(DEFAULT_VULKAN_DEPS).is_dir():
        env["LD_LIBRARY_PATH"] = f"{DEFAULT_VULKAN_DEPS}:{env.get('LD_LIBRARY_PATH', '')}"
    log_path = work_dir / "ue.log"
    cmd = [
        str(exe),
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
    print(f"Launching UnrealZoo Map_ChemicalPlant_1 on port={port}, gpu={graphics_adapter} in {work_dir}", flush=True)
    proc = subprocess.Popen(cmd, cwd=str(work_dir), env=env, stdout=subprocess.DEVNULL, stderr=subprocess.STDOUT)
    api = None
    try:
        deadline = time.monotonic() + startup_timeout
        while time.monotonic() < deadline:
            if proc.poll() is not None:
                tail = log_path.read_text(errors="ignore")[-2000:] if log_path.is_file() else ""
                raise RuntimeError(f"UE exited prematurely ({proc.returncode}):\n{tail}")
            if log_path.is_file():
                txt = log_path.read_text(errors="ignore")
                if f"Start listening on {port}" in txt and "Sampling complete" in txt:
                    break
            time.sleep(0.3)
        else:
            raise TimeoutError(f"UnrealZoo timed out after {startup_timeout}s")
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


def _parse_floats(text, expected=3):
    parts = str(text).strip().split()
    if len(parts) < expected:
        raise RuntimeError(f"Unexpected numeric response: {text!r}")
    return [float(parts[i]) for i in range(expected)]


def _parse_hit(text):
    return bool(int(json.loads(str(text)).get("Hit", 0))) if "{" in str(text) else ("true" in str(text).lower())


def probe_orbit_rings_and_transits(api, spec, plan):
    """Verify collision-free collider along every planned orbit arc and transit path."""
    client = api.client
    client.request("vset /action/game/pause")

    pts = []
    for tid, tspec in spec["targets"].items():
        t2d = tspec["center_2d_ned_m"]
        r = float(tspec["orbit_radius_m"])
        z = float(tspec["orbit_z_ned_m"])
        az0 = float(tspec["start_az_ned_deg"])
        arc = float(tspec["target_arc_deg"])
        dsgn = direction_az_sign(tspec.get("direction", "clockwise"))
        for k in range(73):
            frac = k / 72.0
            pts.append((f"{tid}_ring_{k}", orbit_point_ned(t2d, r, az0 + dsgn * frac * arc, z)))
    for t in np.arange(0.0, plan["total_duration_s"] + 0.1, 0.5):
        for n in spec["names"]:
            p, _, _ = reference_pose(plan, n, float(t))
            pts.append((f"plan_{n}_{t:.1f}", p.tolist()))

    pname = "ProbeOrbitPlant"
    api.new_obj_fromPath(DRONE_ASSET_PATH, pname, [-3000.0, -4000.0, 20000.0], [0.0, 0.0, 0.0])
    try:
        client.request(f"vset /object/{pname}/scale 0.1 0.1 0.1")
        client.request(f"vbp {pname} set_random 0")
        client.request(f"vbp {pname} set_interval 1000")
        client.request(f"vbp {pname} set_phy 1")
        client.request(f"vbp {pname} nav_update_collision")
        client.request(f"vbp {pname} set_move 0 0 0 0")
        step_wait(client, 2)
        for tag, ned in pts:
            ue = ned_m_to_ue_cm(ned)
            client.request(f"vset /object/{pname}/location {ue[0]:.1f} {ue[1]:.1f} {ue[2]:.1f}")
            step_wait(client, 2)
            if _parse_hit(client.request(f"vbp {pname} get_hit")):
                raise RuntimeError(f"Obstruction hit at {tag} NED={ned}")
    finally:
        client.request(f"vset /object/{pname}/location -3000.0 -4000.0 25000.0")
        client.request(f"vset /object/{pname}/destroy")
    print(f"UnrealZoo orbit/transit clearance probe OK ({len(pts)} pts)", flush=True)


def setup_scene(api, spec, plan):
    """Pause UE, probe clearances, spawn 3 drones, configure cameras."""
    client = api.client
    client.request("vset /action/game/pause")
    for cvar in ("r.BloomQuality 0", "r.MotionBlurQuality 0", "r.DepthOfFieldQuality 0", "r.LensFlareQuality 0"):
        client.request(f"vrun {cvar}")

    actors = set(str(client.request("vget /objects")).split())
    missing = [t["actor_label"] for t in spec["targets"].values() if t["actor_label"] not in actors]
    if missing:
        raise RuntimeError(f"Native orbit targets missing: {missing}")
    probe_orbit_rings_and_transits(api, spec, plan)

    ov = spec["overview_camera"]
    ex, ey, ez = ov["ue_cm"]
    p, y, r = ov["rotation_pyr_deg"]
    client.request(f"vset /camera/0/location {ex} {ey} {ez}")
    client.request(f"vset /camera/0/rotation {p} {y} {r}")
    client.request(f"vset /camera/0/fov {ov['hfov_deg']}")

    cam_cfg = spec["camera"]
    names = list(spec["names"])
    spawn_origins_ue = {}
    for idx, name in enumerate(names):
        pos_ned, yaw, _ = reference_pose(plan, name, 0.0)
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
        client.request(f"vbp {name} set_app {idx}")

    for _ in range(4):
        step_wait(client, STEP_TICKS)

    for name in names:
        ue_cm = spawn_origins_ue[name]
        _, yaw, _ = reference_pose(plan, name, 0.0)
        client.request(f"vset /object/{name}/location {ue_cm[0]} {ue_cm[1]} {ue_cm[2]}")
        client.request(f"vbp {name} set_rotation {yaw - 180.0:.2f}")
        client.request(f"vbp {name} set_cam 0 40 0 0 {cam_cfg['mount_pitch_deg']:.1f} 90.0")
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
        ue_cm = spawn_origins_ue[name]
        _, yaw, _ = reference_pose(plan, name, 0.0)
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


def read_observations(api, spec, cam_ids, stamp_ns, prev_pos_ned, dt_s):
    client = api.client
    cam_cfg = spec["camera"]
    agents = {}
    for name in spec["names"]:
        loc_ue = _parse_floats(client.request(f"vget /object/{name}/location"), 3)
        rot_pyr = _parse_floats(client.request(f"vget /object/{name}/rotation"), 3)
        hit = _parse_hit(client.request(f"vbp {name} get_hit"))
        cid = cam_ids[name]
        cam_loc_ue = _parse_floats(client.request(f"vget /camera/{cid}/location"), 3)
        cam_rot_pyr = _parse_floats(client.request(f"vget /camera/{cid}/rotation"), 3)
        pos_ned = ue_cm_to_ned_m(loc_ue)
        vel_ned = (
            [(pos_ned[k] - prev_pos_ned[name][k]) / dt_s for k in range(3)]
            if name in prev_pos_ned and dt_s > 0
            else [0.0, 0.0, 0.0]
        )
        agents[name] = {
            "position_world_ned_m": pos_ned,
            "position_ue_cm": loc_ue,
            "velocity_world_ned_mps": vel_ned,
            "quaternion_xyzw": euler_zyx_to_quat(rot_pyr[2], rot_pyr[0], rot_pyr[1]),
            "yaw_deg": rot_pyr[1],
            "landed_state": 1,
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


def read_images_bgr(api, spec, cam_ids):
    images = {}
    for key in ("overview", *spec["names"]):
        cid = cam_ids[key]
        raw = api.client.request(f"vget /camera/{cid}/lit bmp", timeout=30)
        images[key] = api.decoder.decode_img(raw, "bmp", False)
    return images


def run_episode(api, spec, output_dir):
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    plan = build_allocation_schedule(spec)
    print(f"L2-8 S2 plan: assignments={plan['assignments']}, dur={plan['total_duration_s']:.2f}s", flush=True)
    cam_ids = setup_scene(api, spec, plan)

    c = spec["criteria"]
    names = list(spec["names"])
    targets = spec["targets"]
    target_ids = list(targets.keys())

    sessions = {
        tid: {
            "active_drone": None,
            "ref_r_m": None,
            "ref_z_ned_m": None,
            "prev_az": None,
            "cum_orbit_deg": 0.0,
            "cum_reverse_deg": 0.0,
            "completed": False,
            "completed_by": None,
        }
        for tid in target_ids
    }

    frames = []
    milestones = {}
    trails = {n: [] for n in names}
    prev_pos_ned = {}
    hold_since_s = None
    hold_s = 0.0

    zero_ns = 1_000_000_000_000
    step_ns = round(STEP * 1e9)
    max_frames = int(round((plan["total_duration_s"] + 2.5) * HZ)) + 1

    video_path = output_dir / "demo_video.mp4"
    writer = DemoVideoWriter(video_path, width=DEMO_W, height=DEMO_H, nominal_hz=HZ)
    try:
        for index in range(max_frames):
            stamp_ns = zero_ns + index * step_ns
            t_s = index * STEP
            agents = read_observations(api, spec, cam_ids, stamp_ns, prev_pos_ned, STEP)
            images_bgr = read_images_bgr(api, spec, cam_ids)
            if not frames:
                for name, img in images_bgr.items():
                    cv2.imwrite(str(output_dir / f"first_{name}.png"), img)
                write_json(output_dir / "scene.json", {"map": spec["map"], "targets": spec["targets"], "route_probed": True})
            fm = frame_metrics(spec, agents)

            for n in names:
                trails[n].append(list(agents[n]["position_world_ned_m"]))
                if agents[n]["collision"]:
                    raise RuntimeError(f"Collision reported for {n} at t={t_s:.2f}s pos={agents[n]['position_world_ned_m']}")

            if index == 0:
                milestones["initial_staging_ready"] = {"frame": 0, "t_s": 0.0}

            for tid in target_ids:
                st = sessions[tid]
                if st["completed"]:
                    continue
                tspec = targets[tid]
                t2d = tspec["center_2d_ned_m"]
                dsgn = direction_az_sign(tspec.get("direction", "clockwise"))
                min_arc = float(tspec.get("min_orbit_angle_deg", c["min_orbit_angle_deg"]))
                if st["active_drone"] is None and index > 0 and prev_pos_ned:
                    for n in names:
                        pos = fm["positions"][n]
                        r_obs, az_obs = polar_from_target(t2d, pos[:2])
                        yaw_err = abs(wrap_deg(fm["yaws_deg"][n] - inward_yaw_deg(t2d, pos[:2])))
                        r_prev = math.hypot(prev_pos_ned[n][0] - t2d[0], prev_pos_ned[n][1] - t2d[1])
                        if (
                            c["orbit_min_radius_m"] <= r_obs <= c["orbit_max_radius_m"]
                            and yaw_err <= c["max_heading_error_deg"]
                            and abs(r_obs - r_prev) / STEP <= c["entry_max_radial_rate_mps"]
                        ):
                            st["active_drone"] = n
                            st["ref_r_m"] = r_obs
                            st["ref_z_ned_m"] = float(pos[2])
                            st["prev_az"] = az_obs
                            st["cum_orbit_deg"] = 0.0
                            st["cum_reverse_deg"] = 0.0
                            break
                elif st["active_drone"] is not None:
                    n = st["active_drone"]
                    pos = fm["positions"][n]
                    r_obs, az_obs = polar_from_target(t2d, pos[:2])
                    yaw_err = abs(wrap_deg(fm["yaws_deg"][n] - inward_yaw_deg(t2d, pos[:2])))
                    if (
                        abs(r_obs - st["ref_r_m"]) <= c["max_radial_error_m"]
                        and abs(pos[2] - st["ref_z_ned_m"]) <= c["max_altitude_error_m"]
                        and yaw_err <= c["max_heading_error_deg"]
                    ):
                        step_signed = dsgn * wrap_deg(az_obs - st["prev_az"])
                        st["cum_orbit_deg"] += step_signed
                        if step_signed < 0:
                            st["cum_reverse_deg"] += -step_signed
                        st["prev_az"] = az_obs
                        if st["cum_orbit_deg"] >= min_arc:
                            st["completed"] = True
                            st["completed_by"] = n
                    else:
                        st["active_drone"] = None

            active_cnt = sum(1 for st in sessions.values() if st["active_drone"] is not None or st["completed"])
            if "initial_staging_ready" in milestones and "first_wave_started" not in milestones and active_cnt >= len(names):
                milestones["first_wave_started"] = {"frame": index, "t_s": t_s}
            if "first_wave_started" in milestones and "sequential_reassigned" not in milestones:
                done_by = {st["completed_by"] for st in sessions.values() if st["completed"]}
                for st in sessions.values():
                    if not st["completed"] and st["active_drone"] in done_by:
                        milestones["sequential_reassigned"] = {"frame": index, "t_s": t_s}
                        break

            if all(st["completed"] for st in sessions.values()):
                if fm["max_speed_mps"] <= c["max_hold_speed_mps"]:
                    hold_since_s = t_s if hold_since_s is None else hold_since_s
                    hold_s = t_s - hold_since_s
                    if "all_targets_orbited_and_hold" not in milestones and hold_s >= c["min_hold_duration_s"]:
                        milestones["all_targets_orbited_and_hold"] = {"frame": index, "t_s": t_s}
                else:
                    hold_since_s = None
                    hold_s = 0.0

            command_drones(api.client, plan, agents, t_s)
            demo_bgr = render_demo_frame(
                images_bgr, spec, agents, t_s, milestones, sessions,
                fm=fm, hold_s=hold_s, trails=trails,
            )
            writer.add_bgr(demo_bgr, stamp_ns, zero_ns)

            # Strip internal helper keys for clean telemetry recording
            clean_agents = {}
            for n in names:
                a = agents[n]
                clean_agents[n] = {
                    "position_world_ned_m": a["position_world_ned_m"],
                    "velocity_world_ned_mps": a["velocity_world_ned_mps"],
                    "quaternion_xyzw": a["quaternion_xyzw"],
                    "landed_state": a["landed_state"],
                    "collision": a["collision"],
                    "camera": a["camera"],
                }
            frames.append({"frame": index, "simulation_timestamp_ns": stamp_ns, "t_s": t_s, "agents": clean_agents})
            prev_pos_ned = {n: list(agents[n]["position_world_ned_m"]) for n in names}

            if index % 40 == 0:
                comp = sum(1 for st in sessions.values() if st["completed"])
                print(f"Frame {index:3d} t={t_s:5.2f}s done={comp}/4 sep={fm['min_pair_m']:.2f}m", flush=True)
            if "all_targets_orbited_and_hold" in milestones and hold_s >= c["min_hold_duration_s"] + 0.5:
                break
            step_wait(api.client, STEP_TICKS)
    finally:
        writer.close()

    traj_payload = {
        "task_id": spec["task_id"],
        "parent_task_id": spec["parent_task_id"],
        "map": spec["map"],
        "scene_id": spec["scene_id"],
        "hz": HZ,
        "frames": frames,
    }
    write_json(output_dir / "trajectory.json", traj_payload)
    result = evaluate(spec, frames)
    write_json(output_dir / "metrics.json", result)
    if not result["success"]:
        raise RuntimeError(f"Episode failed evaluation: {json.dumps(result, ensure_ascii=False)}")
    print(f"L2-8 S2 PASS: {len(frames)} frames, dur={result['duration_s']:.2f}s, reused={result['reused_drones']}", flush=True)
    return result


def main(default_spec=HERE / "task_spec.json"):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--spec", type=Path, default=default_spec)
    parser.add_argument("--work-dir", type=Path, default=Path("/tmp/uz_l2c_l2_8_s2"))
    parser.add_argument("--runtime-dir", type=Path, default=DEFAULT_RUNTIME_DIR)
    parser.add_argument("--uz-packages", type=Path, default=DEFAULT_UZ_ROOT)
    parser.add_argument("--port", type=int, default=9263)
    parser.add_argument("--graphics-adapter", type=int, default=6)
    parser.add_argument("--startup-timeout", type=float, default=180.0)
    parser.add_argument("--keep-work", action="store_true")
    args = parser.parse_args()

    spec = load_task_spec(args.spec)
    try:
        with owned_unrealzoo_scene(
            map_name=spec["map"],
            runtime_dir=args.runtime_dir,
            uz_packages=args.uz_packages,
            work_dir=args.work_dir,
            port=args.port,
            graphics_adapter=args.graphics_adapter,
            startup_timeout=args.startup_timeout,
        ) as api:
            run_episode(api, spec, args.output_dir)
    finally:
        if not args.keep_work and args.work_dir.exists():
            shutil.rmtree(args.work_dir, ignore_errors=True)


if __name__ == "__main__":
    main()
