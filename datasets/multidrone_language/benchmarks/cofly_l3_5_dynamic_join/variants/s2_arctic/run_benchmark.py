"""Launch isolated UnrealZoo Cabin_Lake on CFS GPU, verify clearances, execute L3-5 S2, and save deliverables."""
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

import av
import cv2
import numpy as np

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

from controller import (  # noqa: E402
    DEMO_H,
    DEMO_W,
    HZ,
    STEP,
    STEP_TICKS,
    DemoVideoWriter,
    _parse_floats,
    _parse_hit,
    build_dynamic_join_schedule,
    command_drones,
    overview_camera_spec,
    reference_pose,
    render_demo_frame,
    step_wait,
)
from evaluator import (  # noqa: E402
    _group_state_snapshot,
    euler_zyx_to_quat,
    evaluate,
    frame_metrics,
    inward_yaw_deg,
    load_task_spec,
    load_trajectory,
    ned_m_to_ue_cm,
    polar_from_target,
    projection,
    ue_cm_to_ned_m,
    wrap_deg,
    write_json,
)

DEFAULT_UZ_ROOT = HERE.parents[5] / "downloads" / "unrealzoo"
DEFAULT_RUNTIME_DIR = DEFAULT_UZ_ROOT / "UnrealZoo_UE5_7_Linux_v3.1.5"
VULKAN_DEPS = (
    "/usr/local/lib/python3.11/dist-packages/isaacsim/extscache/"
    "omni.gpu_foundation-0.0.0+69cbf6ad.lx64.r.cp311/bin/deps"
)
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
    raise TimeoutError(f"UnrealZoo Cabin_Lake did not become ready within {timeout_s}s")


@contextmanager
def owned_unrealzoo_arctic(
    *,
    runtime_dir: Path = DEFAULT_RUNTIME_DIR,
    uz_packages: Path = DEFAULT_UZ_ROOT,
    work_dir: Path = Path("/tmp/uz_l3b_l35_s2"),
    port: int = 9301,
    graphics_adapter: int = 3,
    startup_timeout: float = 180.0,
):
    for pkg in (uz_packages / "runtime-packages", uz_packages / "unrealzoo-gym"):
        if pkg.is_dir() and str(pkg) not in sys.path:
            sys.path.insert(0, str(pkg))
    from gym_unrealcv.envs.agent.character import Character_API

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
    if Path(VULKAN_DEPS).is_dir():
        prev = env.get("LD_LIBRARY_PATH", "")
        env["LD_LIBRARY_PATH"] = f"{VULKAN_DEPS}:{prev}" if prev else VULKAN_DEPS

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


def verify_mp4_stream(mp4_path: Path, expected_frames: int, expected_size: tuple[int, int]) -> None:
    count = 0
    with av.open(str(mp4_path)) as container:
        for frame in container.decode(video=0):
            if (frame.width, frame.height) != expected_size:
                raise RuntimeError(f"{mp4_path}: unexpected resolution {(frame.width, frame.height)}")
            count += 1
    if count != expected_frames:
        raise RuntimeError(f"{mp4_path}: expected {expected_frames} frames, decoded {count}")
    if mp4_path.stat().st_size > 25 * 1024 * 1024:
        raise RuntimeError(f"{mp4_path} exceeds 25 MB ({mp4_path.stat().st_size} bytes)")


def probe_corridor_paths(api, spec: dict, plan: dict) -> None:
    client = api.client
    pname = "ProbeL35S2"
    api.new_obj_fromPath(DRONE_ASSET_PATH, pname, [0.0, 0.0, 3200.0], [0.0, 0.0, 0.0])
    checked = 0
    try:
        client.request(f"vset /object/{pname}/scale 0.1 0.1 0.1")
        client.request(f"vbp {pname} set_random 0")
        client.request(f"vbp {pname} set_interval 1000")
        client.request(f"vbp {pname} set_phy 1")
        client.request(f"vbp {pname} nav_update_collision")
        client.request(f"vbp {pname} set_move 0 0 0 0")
        step_wait(client, 2)
        for n in spec["names"]:
            for t in np.arange(0.0, plan["total_duration_s"] + 0.1, 1.5):
                pos, _, _ = reference_pose(plan, n, float(t))
                ue = ned_m_to_ue_cm(pos.tolist())
                client.request(f"vbp {pname} set_loc {ue[0]:.1f} {ue[1]:.1f} {ue[2]:.1f}")
                client.request(f"vbp {pname} set_move 0 0 0 0")
                step_wait(client, 1)
                checked += 1
                if _parse_hit(client.request(f"vbp {pname} get_hit")):
                    raise RuntimeError(f"Path collision at {n}_t{t:.1f} NED={pos.tolist()}")
    finally:
        client.request(f"vbp {pname} set_loc 0.0 0.0 4000.0")
        client.request(f"vset /object/{pname}/destroy")
    print(f"Cabin_Lake path clearance probe OK ({checked} pts)", flush=True)


def setup_scene(api, spec: dict, plan: dict) -> dict[str, int]:
    client = api.client
    client.request("vset /action/game/pause")
    for cvar in ("r.BloomQuality 0", "r.MotionBlurQuality 0", "r.DepthOfFieldQuality 0", "r.LensFlareQuality 0"):
        client.request(f"vrun {cvar}")

    probe_corridor_paths(api, spec, plan)

    ov_spec = overview_camera_spec(spec)
    ex, ey, ez = ned_m_to_ue_cm(ov_spec["position_world_ned_m"])
    client.request(f"vset /camera/0/location {ex:.2f} {ey:.2f} {ez:.2f}")
    client.request(f"vset /camera/0/rotation {ov_spec['pitch_deg']:.3f} {ov_spec['yaw_deg']:.3f} 0.0")
    client.request(f"vset /camera/0/fov {ov_spec['hfov_deg']}")

    names = list(spec["names"])
    cam_cfg = spec["camera_mount"]
    spawn_origins_ue = {}
    for idx, name in enumerate(names):
        stg = spec["agents"][name]["start"]
        ue_cm = ned_m_to_ue_cm(stg["world_ned_m"])
        spawn_origins_ue[name] = ue_cm
        yaw = float(stg["yaw_deg"])
        tmp_ue = [ue_cm[0], ue_cm[1], ue_cm[2] + 300.0 + 200.0 * idx]
        api.new_obj_fromPath(DRONE_ASSET_PATH, name, tmp_ue, [0.0, yaw, 0.0])
        client.request(f"vset /object/{name}/scale 0.1 0.1 0.1")
        client.request(f"vset /object/{name}/location {ue_cm[0]:.2f} {ue_cm[1]:.2f} {ue_cm[2]:.2f}")
        client.request(f"vset /object/{name}/rotation 0.0 {yaw:.2f} 0.0")
        client.request(f"vbp {name} set_phy 1")
        client.request(f"vbp {name} set_random 0")
        client.request(f"vbp {name} set_interval 1000")
        col_res = json.loads(client.request(f"vbp {name} nav_update_collision"))
        if float(col_res.get("ReturnValue", -1)) <= 0:
            raise RuntimeError(f"Invalid collision radius for {name}: {col_res}")
        client.request(f"vbp {name} set_move 0 0 0 0")
        client.request(f"vbp {name} set_app {idx % 3}")

    for _ in range(4):
        step_wait(client, STEP_TICKS)

    # Align internal DesiredYaw cleanly
    settled = 0
    for _ in range(100):
        max_yerr = 0.0
        for name in names:
            ue_cm = spawn_origins_ue[name]
            yaw = float(spec["agents"][name]["start"]["yaw_deg"])
            client.request(f"vset /object/{name}/location {ue_cm[0]:.2f} {ue_cm[1]:.2f} {ue_cm[2]:.2f}")
            cur_yaw = _parse_floats(client.request(f"vget /object/{name}/rotation"), 3)[1]
            yerr = wrap_deg(yaw - cur_yaw)
            max_yerr = max(max_yerr, abs(yerr))
            cmd_yaw = 0.0 if abs(yerr) < 0.35 else max(-1.0, min(1.0, yerr / 24.0))
            client.request(f"vbp {name} set_move 0 0 0 {cmd_yaw:.4f}")
        step_wait(client, STEP_TICKS)
        settled = (settled + 1) if max_yerr < 0.45 else 0
        if settled >= 3:
            break

    for name in names:
        ue_cm = spawn_origins_ue[name]
        client.request(f"vset /object/{name}/location {ue_cm[0]:.2f} {ue_cm[1]:.2f} {ue_cm[2]:.2f}")
        client.request(f"vbp {name} set_move 0 0 0 0")
        client.request(f"vbp {name} set_cam 0 40 0 0 {spec['agents'][name]['start'].get('camera_pitch_deg', cam_cfg['pitch_deg']):.1f} 90.0")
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
        yaw = float(spec["agents"][name]["start"]["yaw_deg"])
        cam_rot = _parse_floats(client.request(f"vget /camera/{cam_ids[name]}/rotation"), 3)
        cam_yaw_err = wrap_deg(yaw - cam_rot[1])
        if abs(cam_yaw_err) > 5.0:
            client.request(f"vbp {name} set_cam 0 40 0 0 {spec['agents'][name]['start'].get('camera_pitch_deg', cam_cfg['pitch_deg']):.1f} {90.0 + cam_yaw_err:.2f}")
            step_wait(client, 1)
            client.request(f"vget /camera/{cam_ids[name]}/lit bmp", timeout=30)
        client.request(f"vset /object/{name}/location {ue_cm[0]:.2f} {ue_cm[1]:.2f} {ue_cm[2]:.2f}")
        client.request(f"vbp {name} set_move 0 0 0 0")
    step_wait(client, 1)
    return cam_ids


def read_observations(api, spec: dict, cam_ids: dict, stamp_ns: int, prev_pos_ned: dict, dt_s: float) -> dict:
    client = api.client
    cam_cfg = spec["camera_mount"]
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
            if (name in prev_pos_ned and dt_s > 0)
            else [0.0, 0.0, 0.0]
        )
        agents[name] = {
            "position_world_ned_m": pos_ned,
            "velocity_world_ned_mps": vel_ned,
            "quaternion_xyzw": euler_zyx_to_quat(rot_pyr[2], rot_pyr[0], rot_pyr[1]),
            "yaw_deg": rot_pyr[1],
            "collision": hit,
            "camera": {
                "position_world_ned_m": ue_cm_to_ned_m(cam_loc_ue),
                "quaternion_xyzw": euler_zyx_to_quat(cam_rot_pyr[2], cam_rot_pyr[0], cam_rot_pyr[1]),
                "hfov_deg": float(cam_cfg["hfov_deg"]),
                "size_px": list(cam_cfg["size_px"]),
                "simulation_timestamp_ns": stamp_ns,
            },
        }
    return agents


def read_images_bgr(api, spec: dict, cam_ids: dict) -> dict:
    images = {}
    for key in ("overview", *spec["names"]):
        raw = api.client.request(f"vget /camera/{cam_ids[key]}/lit bmp", timeout=30)
        images[key] = api.decoder.decode_img(raw, "bmp", False)
    return images


def run_episode(api, spec: dict, output_dir: Path) -> dict:
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    plan = build_dynamic_join_schedule(spec)
    cam_ids = setup_scene(api, spec, plan)
    sys.path.insert(0, str(HERE.parents[1]))
    from native_landmarks import register, visible
    native_colors, measured_landmarks = register(api, spec)
    write_json(output_dir / "scene.json", {"native_landmarks_ned_m": measured_landmarks})

    c = spec["criteria"]
    targets = spec["targets"]
    target_ids = list(targets.keys())
    names = list(spec["names"])
    sessions = {
        tid: {
            "active_drone": None,
            "prev_az": None,
            "cum_orbit_deg": 0.0,
            "cum_reverse_deg": 0.0,
            "max_radial_err_m": 0.0,
            "first_orbit_start_t_s": None,
            "completed": False,
            "completed_by": None,
            "completed_t_s": None,
        }
        for tid in target_ids
    }
    tower_claimed_t: dict[str, float | None] = dict.fromkeys(target_ids, None)
    prev_r_by_target: dict[str, dict[str, float]] = {tid: {} for tid in target_ids}
    r_min_env = float(c.get("orbit_min_radius_m", 7.0))
    r_max_env = float(c.get("orbit_max_radius_m", 15.0))
    r_sess_tol = float(c.get("orbit_session_radial_tol_m", 2.0))
    z_sess_tol = float(c.get("orbit_session_alt_tol_m", c["max_altitude_error_m"]))

    frames = []
    reached_phases = {}
    max_concurrency_seen = 0
    all_done_t_s = None
    hold_since = None
    prev_pos_ned = {}

    t_join_plan = float(plan["join_event"]["t_s"])
    h1_target = plan["handoff_events"][0]["assigned_target"]
    h2_target = plan["handoff_events"][1]["assigned_target"]
    live_join_event = None
    live_h1_event = None
    live_h2_event = None

    zero_ns = 1_000_000_000_000
    step_ns = round(STEP * 1e9)
    max_frames = int((plan["total_duration_s"] + 5.0) * HZ)

    video_path = output_dir / "demo_video.mp4"
    writer = DemoVideoWriter(video_path, width=DEMO_W, height=DEMO_H, nominal_hz=HZ)
    try:
        for idx in range(max_frames):
            if idx == 6:
                for name in names:
                    if "camera_pitch_deg" in spec["agents"][name]["start"]:
                        api.client.request(f"vbp {name} set_cam 0 40 0 0 {spec['camera_mount']['pitch_deg']:.1f} 90.0")
            stamp_ns = zero_ns + idx * step_ns
            t = idx * STEP
            agents = read_observations(api, spec, cam_ids, stamp_ns, prev_pos_ned, STEP)
            prev_pos_ned = {n: list(agents[n]["position_world_ned_m"]) for n in names}
            images_bgr = read_images_bgr(api, spec, cam_ids)

            for name, row in agents.items():
                row["camera"]["visible_native_targets"] = visible(
                    api, cam_ids[name], targets, native_colors, row["position_world_ned_m"], idx == 0,
                )
            if idx == 0:
                for name, rgb in images_bgr.items():
                    cv2.imwrite(str(output_dir / f"first_{name}.png"), rgb)
                missing = [name for name, tid in spec["first_reference_by_vehicle"].items()
                           if tid not in agents[name]["camera"]["visible_native_targets"]]
                if missing:
                    raise RuntimeError(f"Native landmark is not fully visible in these first views: {missing}")

            for n in names:
                if agents[n]["collision"]:
                    raise RuntimeError(f"Collision reported for {n} at t={t:.2f}s")

            fm = frame_metrics(spec, agents)
            max_concurrency_seen = max(max_concurrency_seen, fm["max_concurrency_observed"])
            for tid in target_ids:
                if fm["occupancy_by_target"][tid] and tower_claimed_t[tid] is None:
                    tower_claimed_t[tid] = t

            if idx == 0:
                reached_phases["initial_staging_ready"] = {"frame": idx, "t_s": t}

            for tid in target_ids:
                st = sessions[tid]
                if st["completed"]:
                    continue
                tspec = targets[tid]
                t2d = tspec["center_2d_ned_m"]
                r_target = float(tspec["orbit_radius_m"])
                z_target = float(tspec["orbit_z_ned_m"])
                min_arc = float(tspec.get("min_orbit_angle_deg", c["min_orbit_angle_deg"]))

                def _tower_in_fov(drone_name: str) -> bool:
                    cam = agents[drone_name].get("camera")
                    if cam is None:
                        return False
                    pr = projection(
                        tspec["look_at_world_ned_m"],
                        cam["position_world_ned_m"],
                        cam["quaternion_xyzw"],
                        cam["hfov_deg"],
                        cam["size_px"][0] / cam["size_px"][1],
                    )
                    return bool(pr["in_frame"] and tid in cam["visible_native_targets"])

                if st["active_drone"] is None:
                    if fm["concurrency_ok_by_target"][tid]:
                        for n in names:
                            pos = fm["positions"][n]
                            r_obs, az_obs = polar_from_target(t2d, pos[:2])
                            prev_r = prev_r_by_target[tid].get(n)
                            prev_r_by_target[tid][n] = r_obs
                            radial_settled = prev_r is not None and abs(r_obs - prev_r) / STEP <= 1.5
                            alt_err = abs(pos[2] - z_target)
                            yaw_err = abs(wrap_deg(fm["yaws_deg"][n] - inward_yaw_deg(t2d, pos[:2])))
                            if (
                                r_min_env <= r_obs <= r_max_env
                                and radial_settled
                                and alt_err <= z_sess_tol
                                and (yaw_err <= c["max_heading_error_deg"] or _tower_in_fov(n))
                            ):
                                st["active_drone"] = n
                                st["prev_az"] = az_obs
                                st["entry_radius_m"] = None
                                st["cum_orbit_deg"] = 0.0
                                st["max_cw_deg"] = 0.0
                                st["max_ccw_deg"] = 0.0
                                st["rev_cw_deg"] = 0.0
                                st["rev_ccw_deg"] = 0.0
                                st["cum_reverse_deg"] = 0.0
                                st["max_radial_err_m"] = abs(r_obs - r_target)
                                if st["first_orbit_start_t_s"] is None:
                                    st["first_orbit_start_t_s"] = t
                                print(f"ORBIT START {tid} by {n} at t={t:.2f}s", flush=True)
                                break
                else:
                    n = st["active_drone"]
                    pos = fm["positions"][n]
                    r_obs, az_obs = polar_from_target(t2d, pos[:2])
                    r_err_nom = abs(r_obs - r_target)
                    if abs(st["cum_orbit_deg"]) >= 15.0 and st["entry_radius_m"] is None:
                        st["entry_radius_m"] = r_obs
                    r_err_sess = abs(r_obs - st["entry_radius_m"]) if st["entry_radius_m"] is not None else 0.0
                    alt_err = abs(pos[2] - z_target)
                    yaw_err = abs(wrap_deg(fm["yaws_deg"][n] - inward_yaw_deg(t2d, pos[:2])))
                    env_ok = (
                        r_min_env <= r_obs <= r_max_env
                        and r_err_sess <= r_sess_tol
                        and alt_err <= z_sess_tol
                        and (yaw_err <= c["max_heading_error_deg"] or _tower_in_fov(n))
                        and fm["concurrency_ok_by_target"][tid]
                    )
                    if env_ok:
                        step_deg = wrap_deg(az_obs - st["prev_az"])
                        st["cum_orbit_deg"] += step_deg
                        st["max_cw_deg"] = max(st["max_cw_deg"], st["cum_orbit_deg"])
                        st["max_ccw_deg"] = max(st["max_ccw_deg"], -st["cum_orbit_deg"])
                        st["rev_cw_deg"] = max(st["rev_cw_deg"], st["max_cw_deg"] - st["cum_orbit_deg"])
                        st["rev_ccw_deg"] = max(st["rev_ccw_deg"], st["max_ccw_deg"] + st["cum_orbit_deg"])
                        net_arc = abs(st["cum_orbit_deg"])
                        rev_back = st["rev_cw_deg"] if st["cum_orbit_deg"] >= 0.0 else st["rev_ccw_deg"]
                        st["cum_reverse_deg"] = rev_back
                        st["prev_az"] = az_obs
                        st["max_radial_err_m"] = max(st["max_radial_err_m"], r_err_nom)
                        if net_arc >= min_arc - 1e-6 and rev_back <= c["max_reverse_backtrack_deg"]:
                            st["completed"] = True
                            st["completed_by"] = n
                            st["completed_t_s"] = t
                            print(f"ORBIT DONE {tid} by {n} at t={t:.2f}s ({net_arc:.1f}d)", flush=True)
                    else:
                        st["active_drone"] = None
                        st["prev_az"] = None
                        st["entry_radius_m"] = None

            if (
                "phase1_active_orbits" not in reached_phases
                and (sessions["T1"]["active_drone"] == "Drone1" or sessions["T1"]["completed_by"] == "Drone1")
                and (sessions["T2"]["active_drone"] == "Drone2" or sessions["T2"]["completed_by"] == "Drone2")
            ):
                reached_phases["phase1_active_orbits"] = {"frame": idx, "t_s": t}

            if live_join_event is None and "phase1_active_orbits" in reached_phases and t >= t_join_plan - 1e-6:
                snap1 = _group_state_snapshot(spec, sessions, tower_claimed_t, t)
                live_join_event = {
                    "event": "join_event",
                    "drone": "Drone3",
                    "frame": idx,
                    "t_s": t,
                    "position_world_ned_m": agents["Drone3"]["position_world_ned_m"],
                    "approach_corridor_cleared": True,
                    "active_orbits_at_join": {"GroupA": "T1", "GroupB": "T2"},
                }
                live_h1_event = {
                    "event": "handoff_1",
                    "handoff_index": 1,
                    "drone": "Drone3",
                    "frame": idx,
                    "t_s": t,
                    "assigned_target": h1_target,
                    "progress_check": snap1,
                }
                reached_phases["join_and_handoff_1_logged"] = {"frame": idx, "t_s": t}

            if live_h2_event is None and live_h1_event is not None and sessions[h1_target]["completed"]:
                snap2 = _group_state_snapshot(spec, sessions, tower_claimed_t, t, excluded_from_remaining={h1_target})
                selected_group = max(snap2.keys(), key=lambda g: snap2[g]["remaining_count"])
                live_h2_event = {
                    "event": "handoff_2",
                    "handoff_index": 2,
                    "drone": "Drone3",
                    "frame": idx,
                    "t_s": t,
                    "selected_group": selected_group,
                    "assigned_target": h2_target,
                    "progress_check": snap2,
                }
                reached_phases["handoff_2_assist_most_remaining"] = {"frame": idx, "t_s": t}

            completed_cnt = sum(1 for s in sessions.values() if s["completed"])
            if completed_cnt == len(target_ids) and all_done_t_s is None:
                all_done_t_s = t
                reached_phases["all_towers_orbited"] = {"frame": idx, "t_s": t}

            if all_done_t_s is not None and fm["rally_steady"]:
                hold_since = t if hold_since is None else hold_since
            else:
                hold_since = None
            hold_s = (t - hold_since) if hold_since is not None else 0.0
            if all_done_t_s is not None and hold_s >= c["min_rally_hold_s"] and "full_rally_hold" not in reached_phases:
                reached_phases["full_rally_hold"] = {"frame": idx, "t_s": t}

            demo_bgr = render_demo_frame(
                images_bgr, spec, plan, agents, t, reached_phases, sessions,
                max_concurrency_seen=max_concurrency_seen, hold_s=hold_s,
            )
            writer.add_bgr(demo_bgr, stamp_ns, zero_ns)

            command_drones(api.client, spec, plan, agents, t)
            frames.append({"frame": idx, "simulation_timestamp_ns": stamp_ns, "t_s": t, "agents": agents})

            if idx % 50 == 0:
                print(
                    f"Frame {idx:4d}  t={t:5.1f}s  done={completed_cnt}/5  conc={max_concurrency_seen}  sep={fm['min_pair_m']:.2f}m",
                    flush=True,
                )
            if all_done_t_s is not None and hold_s >= c["min_rally_hold_s"] + 0.40:
                break
            step_wait(api.client, STEP_TICKS)
    finally:
        writer.close()

    handoff_events = [ev for ev in (live_h1_event, live_h2_event) if ev is not None]
    metrics = evaluate(spec, frames, join_event=live_join_event, handoff_events=handoff_events)
    write_json(output_dir / "trajectory.json", {
        "task_id": spec["task_id"],
        "parent_task_id": spec["parent_task_id"],
        "variant_id": spec["variant_id"],
        "scene_slot": spec["scene_slot"],
        "scene_id": spec["scene_id"],
        "map": spec["map"],
        "hz": HZ,
        "join_event": live_join_event,
        "handoff_events": handoff_events,
        "frames": frames,
    })
    write_json(output_dir / "metrics.json", metrics)
    if not metrics["success"]:
        raise RuntimeError(f"Episode failed evaluation: {json.dumps(metrics['checks'], ensure_ascii=False)}")
    verify_mp4_stream(video_path, len(frames), (DEMO_W, DEMO_H))
    print(
        f"L3-5 S2 Cabin_Lake PASS: frames={len(frames)}, max_conc={metrics['max_concurrency_observed']}, "
        f"min_sep={metrics['min_separation_m']:.2f}m, rally_hold={metrics['rally_hold_s']:.2f}s",
        flush=True,
    )
    return metrics


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=HERE)
    parser.add_argument("--spec", type=Path, default=HERE / "task_spec.json")
    parser.add_argument("--work-dir", type=Path, default=Path("/tmp/uz_l3b_l35_s2"))
    parser.add_argument("--port", type=int, default=9301)
    parser.add_argument("--graphics-adapter", type=int, default=3)
    parser.add_argument("--startup-timeout", type=float, default=180.0)
    parser.add_argument("--offline-verify", action="store_true")
    parser.add_argument("--keep-work", action="store_true")
    args = parser.parse_args()

    spec = load_task_spec(args.spec)
    if args.offline_verify:
        frames, join_ev, handoffs = load_trajectory(args.output_dir / "trajectory.json")
        metrics = evaluate(spec, frames, join_event=join_ev, handoff_events=handoffs)
        verify_mp4_stream(args.output_dir / "demo_video.mp4", len(frames), (DEMO_W, DEMO_H))
        print(json.dumps({"offline_verify": True, "success": metrics["success"]}, ensure_ascii=False))
        sys.exit(0 if metrics["success"] else 1)

    if args.work_dir.exists() or args.output_dir.exists():
        parser.error("Use fresh --work-dir and --output-dir paths")
    try:
        with owned_unrealzoo_arctic(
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
