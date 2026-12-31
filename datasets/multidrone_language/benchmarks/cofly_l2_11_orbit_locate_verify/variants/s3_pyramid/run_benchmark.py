"""Launch isolated UnrealZoo Pyramid on CFS GPU 2, spawn 3D red marker on obelisk wall, execute L2-11 S3, and save deliverables."""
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
    demo_view,
    overview_camera_spec,
    scout_reference_pose,
    step_wait,
)
from evaluator import (
    NAMES,
    SCOUT_NAME,
    TASK_SPEC_PATH,
    VERIFIER_NAME,
    add_arc_interval,
    build_task_manifest,
    derive_verify_station,
    euler_zyx_to_quat,
    evaluate,
    frame_geometry,
    load_spec,
    merge_circle_intervals,
    ned_m_to_ue_cm,
    ue_cm_to_ned_m,
    wrap_deg,
    wrap_360,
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
CUBE_BP_PATH = "/Game/HumanCharacter/ThirdPersonBP/Blueprints/cube.Cube"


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
    raise TimeoutError(f"UnrealZoo Pyramid did not become ready within {timeout_s}s")


@contextmanager
def owned_unrealzoo_scene(
    *,
    runtime_dir=DEFAULT_RUNTIME_DIR,
    uz_packages=DEFAULT_UZ_ROOT,
    work_dir=Path("/tmp/uz_l2d_l2_11_s3"),
    port=9274,
    graphics_adapter=2,
    map_name="Pyramid",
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


def _spawn_pbr_cube(client, name, ue_cm, size_m, rgb, yaw_deg=0.0):
    x_cm, y_cm, z_cm = [float(v) for v in ue_cm]
    sx_m, sy_m, sz_m = [float(v) for v in size_m]
    res = client.request(f"vset /objects/spawn_from_path {CUBE_BP_PATH} {name} {x_cm:.2f} {y_cm:.2f} {z_cm:.2f}")
    if "error" in str(res).lower():
        raise RuntimeError(f"Failed to spawn CubeBP {name}: {res}")
    client.request(f"vset /object/{name}/scale {sx_m:.3f} {sy_m:.3f} {sz_m:.3f}")
    client.request(f"vset /object/{name}/rotation 0.00 {yaw_deg:.2f} 0.00")
    r, g, b = [int(v) for v in rgb]
    client.request(f"vbp {name} set_mat 0 {r / 255.0:.3f} {g / 255.0:.3f} {b / 255.0:.3f} 0.0 0.5 0.4 1 None")
    client.request(f"vset /object/{name}/color {r} {g} {b}")


def spawn_obelisk_red_marker(client, task):
    """Spawn a flush-mounted high-contrast 3D red anomaly marker + white backing frame on WestObelisk."""
    mg = task["marker_geometry"]
    m_cfg = task["marker"]
    red_rgb = m_cfg.get("red_rgb", [238, 24, 24])
    frame_rgb = m_cfg.get("frame_rgb", [245, 245, 245])

    frame_ue = ned_m_to_ue_cm(mg["frame_center_world_ned_m"])
    marker_ue = ned_m_to_ue_cm(mg["center_world_ned_m"])
    _spawn_pbr_cube(client, mg["frame_actor_name"], frame_ue, mg["frame_size_m"], frame_rgb, yaw_deg=mg["wall_yaw_deg"])
    _spawn_pbr_cube(client, mg["actor_name"], marker_ue, mg["size_m"], red_rgb, yaw_deg=mg["wall_yaw_deg"])
    step_wait(client, 2)

    rb_loc_ue = _parse_floats(client.request(f"vget /object/{mg['actor_name']}/location"), 3)
    rb_pos = ue_cm_to_ned_m(rb_loc_ue)
    pos_err = math.dist(rb_pos, mg["center_world_ned_m"])
    if pos_err > 0.10:
        raise RuntimeError(f"Spawned marker pose mismatch: expected {mg['center_world_ned_m']}, got {rb_pos}")
    print(f"Spawned 3D red marker '{mg['actor_name']}' on {mg['wall_face']} wall @ {[round(v, 3) for v in rb_pos]}", flush=True)
    return {
        "red_anomaly_marker": {
            **mg,
            "actual_actor_name": mg["actor_name"],
            "frame_actual_actor_name": mg["frame_actor_name"],
            "readback_center_world_ned_m": rb_pos,
            "material_applied": f"CubeBP_PBR_RGB({red_rgb})",
            "spawned": True,
        }
    }


def setup_scene(api, task):
    client = api.client
    client.request("vset /action/game/pause")
    for cvar in ("r.BloomQuality 0", "r.MotionBlurQuality 0", "r.DepthOfFieldQuality 0", "r.LensFlareQuality 0"):
        client.request(f"vrun {cvar}")

    scene_objects = spawn_obelisk_red_marker(client, task)

    ov = overview_camera_spec(task)
    ex, ey, ez = ov["ue_cm"]
    p, y, r = ov["rotation_pyr_deg"]
    client.request(f"vset /camera/0/location {ex} {ey} {ez}")
    client.request(f"vset /camera/0/rotation {p} {y} {r}")
    client.request(f"vset /camera/0/fov {ov['hfov_deg']}")

    cam_cfg = task["camera"]
    spawn_origins_ue = {}
    for idx, name in enumerate(NAMES):
        stg = task["agents"][name]["start"]
        ue_cm = ned_m_to_ue_cm(stg["world_ned_m"])
        spawn_origins_ue[name] = ue_cm
        yaw = float(stg["yaw_deg"])
        tmp_ue = [ue_cm[0], ue_cm[1], ue_cm[2] + 1500.0 + 400.0 * idx]
        api.new_obj_fromPath(DRONE_ASSET_PATH, name, tmp_ue, [0.0, yaw, 0.0])
        client.request(f"vset /object/{name}/scale 0.1 0.1 0.1")
        client.request(f"vset /object/{name}/location {ue_cm[0]} {ue_cm[1]} {ue_cm[2]}")
        client.request(f"vbp {name} set_rotation {yaw:.2f}")
        client.request(f"vbp {name} set_phy 1")
        client.request(f"vbp {name} set_random 0")
        client.request(f"vbp {name} set_interval 1000")
        col_res = json.loads(client.request(f"vbp {name} nav_update_collision"))
        if float(col_res.get("ReturnValue", -1)) <= 0:
            raise RuntimeError(f"Invalid collision radius for {name}: {col_res}")
        client.request(f"vbp {name} set_move 0 0 0 0")
        client.request(f"vbp {name} set_app {0 if idx == 0 else 2}")

    for _ in range(4):
        step_wait(client, STEP_TICKS)

    for _ in range(60):
        max_yerr = 0.0
        for name in NAMES:
            ue_cm = spawn_origins_ue[name]
            yaw = float(task["agents"][name]["start"]["yaw_deg"])
            client.request(f"vset /object/{name}/location {ue_cm[0]} {ue_cm[1]} {ue_cm[2]}")
            cur_yaw = _parse_floats(client.request(f"vget /object/{name}/rotation"), 3)[1]
            yerr = wrap_deg(yaw - cur_yaw)
            max_yerr = max(max_yerr, abs(yerr))
            cmd_yaw = 0.0 if abs(yerr) < 0.4 else max(-0.8, min(0.8, yerr / 45.0))
            client.request(f"vbp {name} set_move 0 0 0 {cmd_yaw:.4f}")
        step_wait(client, STEP_TICKS)
        if max_yerr < 0.8:
            break

    for name in NAMES:
        ue_cm = spawn_origins_ue[name]
        client.request(f"vset /object/{name}/location {ue_cm[0]} {ue_cm[1]} {ue_cm[2]}")
        client.request(f"vbp {name} set_move 0 0 0 0")
        client.request(f"vbp {name} set_cam 0 40 0 0 {cam_cfg['mount_pitch_deg']:.1f} 90.0")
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
        obj_rot = _parse_floats(client.request(f"vget /object/{name}/rotation"), 3)
        cam_rot = _parse_floats(client.request(f"vget /camera/{cam_ids[name]}/rotation"), 3)
        cam_yaw_err = wrap_deg(obj_rot[1] - cam_rot[1])
        if abs(cam_yaw_err) > 5.0:
            client.request(f"vbp {name} set_cam 0 40 0 0 {cam_cfg['mount_pitch_deg']:.1f} {90.0 + cam_yaw_err:.2f}")
            step_wait(client, 2)
            client.request(f"vget /camera/{cam_ids[name]}/lit bmp", timeout=30)
        client.request(f"vset /object/{name}/location {ue_cm[0]} {ue_cm[1]} {ue_cm[2]}")
        client.request(f"vbp {name} set_move 0 0 0 0")
    step_wait(client, 2)
    return cam_ids, scene_objects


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
    cam_ids, scene_objects = setup_scene(api, task)

    c = task["criteria"]
    marker_info = scene_objects["red_anomaly_marker"]
    marker_az = wrap_360(marker_info["azimuth_deg"])
    nominal_verify = derive_verify_station(task, marker_info)
    uv_margin = float(c["scout_marker_uv_margin"])

    frames = []
    reached_phases = {}
    prev_orbit_az = None
    cum_orbit_deg = 0.0
    swept_intervals = []
    obs_since_ns = None
    obs_streak = 0
    observed_info = None
    post_obs_arc_deg = 0.0
    cleared_info = None
    t_cleared_s = None
    verify_hold_since = None
    best_verify_hold_s = 0.0
    joint_hold_since = None
    best_joint_hold_s = 0.0
    trails_xy = {n: [] for n in NAMES}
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
            agents = read_observations(api, task, cam_ids, stamp_ns, prev_pos_ned, STEP)
            prev_pos_ned = {n: list(agents[n]["position_world_ned_m"]) for n in NAMES}
            images_bgr = read_images_bgr(api, cam_ids)

            geom = frame_geometry(task, agents, marker_info=marker_info)
            for n in NAMES:
                trails_xy[n].append(agents[n]["position_world_ned_m"][:2])
                if agents[n]["collision"] and geom["agls_m"][n] > c["ground_contact_margin_m"]:
                    raise RuntimeError(f"Airborne collision for {n} at t={t_s:.2f}s")

            scout_pos = geom["positions"][SCOUT_NAME]
            scout_r = geom["radii_m"][SCOUT_NAME]
            scout_az = geom["azimuths_deg"][SCOUT_NAME]
            scout_alt_ok = c["alt_min_ned_m"] <= scout_pos[2] <= c["alt_max_ned_m"]
            ver_alt_ok = c["alt_min_ned_m"] <= geom["positions"][VERIFIER_NAME][2] <= c["alt_max_ned_m"]

            if index == 0:
                reached_phases["staging"] = {"frame": 0, "t_s": 0.0}

            in_orbit = (c["orbit_r_min_m"] <= scout_r <= c["orbit_r_max_m"]) and scout_alt_ok
            step_d_az = 0.0
            if in_orbit:
                if prev_orbit_az is not None:
                    step_d_az = wrap_deg(scout_az - prev_orbit_az)
                    cum_orbit_deg += step_d_az
                    if geom["target_in_frame"][SCOUT_NAME]:
                        add_arc_interval(swept_intervals, prev_orbit_az, step_d_az)
                prev_orbit_az = scout_az
            else:
                prev_orbit_az = None

            s_vis = geom["marker_visibility"][SCOUT_NAME]
            if observed_info is None and in_orbit and s_vis is not None:
                sees = (
                    s_vis["in_frame"]
                    and uv_margin <= s_vis["u"] <= (1.0 - uv_margin)
                    and uv_margin <= s_vis["v"] <= (1.0 - uv_margin)
                    and s_vis["front_cos"] >= c["scout_marker_min_front_cos"]
                    and s_vis["dist_m"] <= c["scout_marker_max_dist_m"]
                )
                if sees:
                    obs_since_ns = stamp_ns if obs_since_ns is None else obs_since_ns
                    obs_streak += 1
                    if (stamp_ns - obs_since_ns) / 1e9 >= c["scout_marker_min_obs_s"] - 1e-6 or obs_streak >= 2:
                        observed_info = {
                            "frame": index,
                            "t_s": t_s,
                            "scout_azimuth_deg": scout_az,
                            "marker_dist_m": s_vis["dist_m"],
                            "front_cos": s_vis["front_cos"],
                            "uv": [s_vis["u"], s_vis["v"]],
                        }
                        reached_phases["marker_observed"] = dict(observed_info)
                        print(f"Marker observed in FOV at t={t_s:.2f}s (az={scout_az:.1f}d)", flush=True)
                else:
                    obs_since_ns = None
                    obs_streak = 0

            dist_scout_to_verify = math.dist(scout_pos, nominal_verify["world_ned_m"])
            if observed_info is not None and cleared_info is None and index > observed_info["frame"]:
                post_obs_arc_deg += step_d_az
                orbit_dir = 1.0 if post_obs_arc_deg >= 0.0 else -1.0
                signed_past = orbit_dir * wrap_deg(scout_az - marker_az)
                if abs(post_obs_arc_deg) >= 15.0 and signed_past >= c["vacate_sector_deg"] and dist_scout_to_verify >= c["vacate_radius_m"]:
                    t_cleared_s = t_s
                    cleared_info = {
                        "frame": index,
                        "t_s": t_s,
                        "scout_azimuth_deg": scout_az,
                        "sector_clearance_deg": signed_past,
                        "scout_dist_to_verify_zone_m": dist_scout_to_verify,
                    }
                    reached_phases["sector_cleared"] = dict(cleared_info)
                    print(f"Marker sector cleared at t={t_s:.2f}s (az={scout_az:.1f}d)", flush=True)

            _, covered_deg, _, gap_deg = merge_circle_intervals(swept_intervals)
            v_vis = geom["marker_visibility"][VERIFIER_NAME]
            verify_hold_s = 0.0
            joint_hold_s = 0.0
            if cleared_info is not None:
                at_verify = (
                    c["verify_min_dist_m"] <= v_vis["dist_m"] <= c["verify_max_dist_m"]
                    and v_vis["in_frame"]
                    and abs(v_vis["u"] - 0.5) <= c["verify_fov_center_u_tol"]
                    and abs(v_vis["v"] - 0.5) <= c["verify_fov_center_v_tol"]
                    and v_vis["front_cos"] >= c["verify_min_front_cos"]
                    and ver_alt_ok
                    and geom["speeds_mps"][VERIFIER_NAME] <= c["verify_hold_speed_mps"]
                )
                if at_verify:
                    verify_hold_since = stamp_ns if verify_hold_since is None else verify_hold_since
                    verify_hold_s = (stamp_ns - verify_hold_since) / 1e9
                    best_verify_hold_s = max(best_verify_hold_s, verify_hold_s)
                else:
                    verify_hold_since = None

                scout_done = (
                    abs(cum_orbit_deg) >= c["min_orbit_arc_deg"] - 1e-6
                    and gap_deg <= c["max_uncovered_gap_deg"]
                    and scout_alt_ok
                    and geom["speeds_mps"][SCOUT_NAME] <= c["max_hold_speed_mps"]
                    and dist_scout_to_verify >= c["scout_terminal_clear_m"]
                )
                if at_verify and scout_done:
                    joint_hold_since = stamp_ns if joint_hold_since is None else joint_hold_since
                    joint_hold_s = (stamp_ns - joint_hold_since) / 1e9
                    best_joint_hold_s = max(best_joint_hold_s, joint_hold_s)
                    if best_verify_hold_s >= c["verify_hold_s"] and joint_hold_s >= c["joint_hold_s"] and "verify_and_orbit_complete" not in reached_phases:
                        reached_phases["verify_and_orbit_complete"] = {"frame": index, "t_s": t_s}
                else:
                    joint_hold_since = None

            demo_bgr = demo_view(
                images_bgr,
                task,
                agents,
                t_s,
                reached_phases,
                geom=geom,
                marker_info=marker_info,
                cum_orbit_deg=cum_orbit_deg,
                swept_intervals=swept_intervals,
                covered_deg=covered_deg,
                observed_info=observed_info,
                cleared_info=cleared_info,
                dist_scout_to_verify=dist_scout_to_verify,
                verify_hold_s=verify_hold_s,
                joint_hold_s=joint_hold_s,
                trails_xy=trails_xy,
            )
            writer.add_bgr(demo_bgr, stamp_ns, zero_ns)

            command_drones(api.client, task, agents, t_s, marker_info=marker_info, t_cleared_s=t_cleared_s)
            frames.append({"frame": index, "simulation_timestamp_ns": stamp_ns, "t_s": t_s, "agents": agents})

            if "verify_and_orbit_complete" in reached_phases and best_joint_hold_s >= c["joint_hold_s"] + 0.4:
                break
            step_wait(api.client, STEP_TICKS)
    finally:
        writer.close()

    traj_payload = {
        "schema": "cofly-trajectory-v2",
        "task_id": task["task_id"],
        "map": task["map"],
        "scene_id": task["scene_id"],
        "hz": HZ,
        "scene_objects": scene_objects,
        "frames": frames,
    }
    write_json(output_dir / "trajectory.json", traj_payload)
    result = evaluate(task, traj_payload)
    write_json(output_dir / "metrics.json", result)
    if not result["success"]:
        raise RuntimeError(f"Episode failed evaluation: {json.dumps(result, ensure_ascii=False)}")
    print(f"L2-11 S3 PASS: {len(frames)} frames, duration={result['duration_s']:.2f}s", flush=True)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_BENCH_DIR)
    parser.add_argument("--spec", type=Path, default=TASK_SPEC_PATH)
    parser.add_argument("--work-dir", type=Path, default=Path("/tmp/uz_l2d_l2_11_s3"))
    parser.add_argument("--runtime-dir", type=Path, default=DEFAULT_RUNTIME_DIR)
    parser.add_argument("--uz-packages", type=Path, default=DEFAULT_UZ_ROOT)
    parser.add_argument("--port", type=int, default=9274)
    parser.add_argument("--graphics-adapter", type=int, default=2)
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
