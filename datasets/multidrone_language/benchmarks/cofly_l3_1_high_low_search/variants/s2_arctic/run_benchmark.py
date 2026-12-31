"""Launch isolated UnrealZoo AncientRuins on CFS GPU 3, execute L3-1, and save deliverables."""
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

import cv2
import numpy as np

from controller import (
    DEMO_H,
    DEMO_W,
    HZ,
    STEP,
    STEP_TICKS,
    DemoVideoWriter,
    SearchVerifyPlanner,
    _parse_floats,
    _parse_hit,
    command_drones,
    render_demo_frame,
    step_wait,
)
from evaluator import (
    NAMES,
    OVERWATCH_GROUP,
    SEARCHER_NAME,
    VERIFIER_NAME,
    euler_zyx_to_quat,
    evaluate,
    frame_metrics,
    load_task_spec,
    projection,
    ue_cm_to_ned_m,
    wrap,
    write_json,
)

DEFAULT_BENCH_DIR = Path(__file__).resolve().parent
DEFAULT_UZ_ROOT = DEFAULT_BENCH_DIR.parents[5] / "downloads" / "unrealzoo"
DEFAULT_RUNTIME_DIR = DEFAULT_UZ_ROOT / "UnrealZoo_UE5_7_Linux_v3.1.5"
DEFAULT_VULKAN_DEPS = (
    "/usr/local/lib/python3.11/dist-packages/isaacsim/extscache/"
    "omni.gpu_foundation-0.0.0+69cbf6ad.lx64.r.cp311/bin/deps"
)
VULKAN_DEPS_CANDIDATES = (
    DEFAULT_VULKAN_DEPS,
    "/opt/env_isaacsim51/lib/python3.11/site-packages/isaacsim/extscache/"
    "omni.gpu_foundation-0.0.0+69cbf6ad.lx64.r.cp311/bin/deps",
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
    work_dir=Path("/tmp/uz_l3_1"),
    port=9131,
    graphics_adapter=3,
    startup_timeout=180.0,
):
    """Create isolated /tmp/uz_l3_1/ runtime, launch AncientRuins, and connect Character_API."""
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
    ld_extra = [p for p in VULKAN_DEPS_CANDIDATES if Path(p).is_dir()]
    if ld_extra:
        ld_prev = env.get("LD_LIBRARY_PATH", "")
        env["LD_LIBRARY_PATH"] = ":".join(ld_extra + ([ld_prev] if ld_prev else []))

    log_path = work_dir / "ue.log"
    cmd = [
        str(executable),
        app,
        "Arctic",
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
    print(f"Launching UnrealZoo Arctic on port={port}, gpu={graphics_adapter} in {work_dir}", flush=True)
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


def probe_sites_terrain(client, task):
    """Probe terrain clearance at staging, S1/S2 verify stations, mid standby, and rally slots."""
    client.request("vset /camera/0/rotation -89 0 0", timeout=90)
    client.request("vset /camera/0/fov 90", timeout=90)
    sites = []
    for n in NAMES:
        sites.append((f"staging_{n}", task["phases"]["staging"][n]["ue_cm"]))
    sites.append(("standby_mid_d4", task["phases"]["standby_mid_drone4"]["ue_cm"]))
    for sid, sp in task["suspects"].items():
        sites.append((f"{sid}_verify", sp["verify_station_ue_cm"]))
    for n in NAMES:
        sites.append((f"rally_{n}", task["phases"]["rally"][n]["ue_cm"]))

    min_clr = 999.0
    z_top = float(task["terrain"]["ridge_courtyard_ground_ue_cm"]) + 5500.0
    for tag, ue in sites:
        client.request(f"vset /camera/0/location {ue[0]} {ue[1]} {z_top:.1f}", timeout=90)
        step_wait(client, 2)
        client.request("vget /camera/0/depth npy", timeout=90)
        step_wait(client, 2)
        raw = client.request("vget /camera/0/depth npy", timeout=90)
        arr = np.load(io.BytesIO(raw))
        gz = z_top - float(arr[arr.shape[0] // 2, arr.shape[1] // 2])
        clr_m = (ue[2] - gz) / 100.0
        min_clr = min(min_clr, clr_m)
        if clr_m < 2.2:
            raise RuntimeError(f"Insufficient terrain clearance at {tag}: {clr_m:.2f}m (ground_z={gz:.1f}cm)")
    for sid, sp in task["suspects"].items():
        s_ue = sp["pos_ue_cm"]
        client.request(f"vset /camera/0/location {s_ue[0]} {s_ue[1]} {z_top:.1f}", timeout=90)
        step_wait(client, 2)
        raw = client.request("vget /camera/0/depth npy", timeout=90)
        arr = np.load(io.BytesIO(raw))
        gz = z_top - float(arr[arr.shape[0] // 2, arr.shape[1] // 2])
        print(f"Suspect {sid} terrain ground_z={gz:.1f}cm (spec={sp['ground_z_ue_cm']:.1f}cm, spawn_z={s_ue[2]:.1f}cm)", flush=True)
    print(f"Terrain probe OK ({len(sites)} pts): min_agl={min_clr:.2f}m", flush=True)


def setup_scene(api, task):
    """Pause UE, spawn S1 decoy + S2 survivor + 4 scaled drones, verify clean staging."""
    client = api.client
    client.request("vset /action/game/pause", timeout=90)
    for cvar in ("r.BloomQuality 0", "r.MotionBlurQuality 0", "r.DepthOfFieldQuality 0", "r.LensFlareQuality 0", "r.Tonemapper.Sharpen 0.9"):
        client.request(f"vrun {cvar}")

    probe_sites_terrain(client, task)

    # Spawn Suspect S1 (False Alarm: trail motorbike) and S2 (True Target: stranded survivor)
    s1 = task["suspects"]["S1"]
    s2 = task["suspects"]["S2"]
    for suspect, yaw in ((s1, 35.0), (s2, 180.0)):
        name = suspect["actor_name"]
        print(f"Loading native suspect {name}", flush=True)
        api.new_obj_fromPath(suspect["asset_path"], name, suspect["pos_ue_cm"], [0.0, yaw, 0.0])
        location = client.request(f"vget /object/{name}/location", timeout=20)
        print(f"Native suspect {name} pose {location}", flush=True)
        step_wait(client, 2)

    ov = task["overview_camera"]
    ex, ey, ez = ov["ue_cm"]
    p, y, r = ov["rotation_pyr_deg"]
    client.request(f"vset /camera/0/location {ex} {ey} {ez}", timeout=90)
    client.request(f"vset /camera/0/rotation {p} {y} {r}", timeout=90)
    client.request(f"vset /camera/0/fov {ov['hfov_deg']}", timeout=90)

    cam_cfg = task["camera"]
    spawn_origins_ue = {}
    for idx, name in enumerate(NAMES):
        stg = task["phases"]["staging"][name]
        ue_cm = list(stg["ue_cm"])
        spawn_origins_ue[name] = ue_cm
        tmp_ue = [ue_cm[0], ue_cm[1], ue_cm[2] + 1500.0 + 400.0 * idx]
        yaw = float(stg["yaw_deg"])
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
        app_id = 0 if name in OVERWATCH_GROUP else (2 if name == SEARCHER_NAME else 1)
        client.request(f"vbp {name} set_app {app_id}")

    for _ in range(6):
        step_wait(client, STEP_TICKS)

    for name in NAMES:
        ue_cm = spawn_origins_ue[name]
        yaw = float(task["phases"]["staging"][name]["yaw_deg"])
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
        yaw = float(task["phases"]["staging"][name]["yaw_deg"])
        cam_rot = _parse_floats(client.request(f"vget /camera/{cam_ids[name]}/rotation"), 3)
        cam_yaw_err = ((yaw - cam_rot[1] + 180.0) % 360.0) - 180.0
        if abs(cam_yaw_err) > 5.0:
            client.request(f"vbp {name} set_cam 0 40 0 0 {cam_cfg['mount_pitch_deg']:.1f} {90.0 + cam_yaw_err:.2f}")
            step_wait(client, 2)
            client.request(f"vget /camera/{cam_ids[name]}/lit bmp", timeout=30)
        client.request(f"vset /object/{name}/location {ue_cm[0]} {ue_cm[1]} {ue_cm[2]}")
        client.request(f"vbp {name} set_rotation {yaw - 180.0:.2f}")
        client.request(f"vbp {name} set_move 0 0 0 0")
    step_wait(client, 2)
    for name in NAMES:
        print(
            f"Setup {name} rot={client.request(f'vget /object/{name}/rotation')} "
            f"cam={client.request(f'vget /camera/{cam_ids[name]}/rotation')}",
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
                "hfov_deg": float(client.request(f"vget /camera/{cid}/fov")),
                "size_px": list(cam_cfg["size_px"]),
                "pitch_deg": cam_rot_pyr[0],
                "simulation_timestamp_ns": stamp_ns,
            },
        }
    return agents


def confirm_person(client, cam_id, camera, target, config):
    from person_visibility import person_silhouette

    raw = client.request(f"vget /camera/{cam_id}/depth npy", timeout=45)
    depth_m = np.load(io.BytesIO(raw)) / 100.0
    eye = camera["position_world_ned_m"]
    aspect = camera["size_px"][0] / camera["size_px"][1]
    return person_silhouette(
        depth_m, eye, target,
        lambda point: projection(point, eye, camera["quaternion_xyzw"], camera["hfov_deg"], aspect),
        config["minimum_target_height_px"], config["minimum_target_area_px"],
    )


def read_images_bgr(api, cam_ids):
    """Capture synchronized BGR frames using required UnrealCV BMP decoder."""
    images = {}
    for key in ("overview", *NAMES):
        cid = cam_ids[key]
        raw = api.client.request(f"vget /camera/{cid}/lit bmp", timeout=30)
        images[key] = api.decoder.decode_img(raw, "bmp", False)
    return images


def run_episode(api, task, output_dir, *, keyframe_dir=None):
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    if keyframe_dir is not None:
        Path(keyframe_dir).mkdir(parents=True, exist_ok=True)

    cam_ids = setup_scene(api, task)
    c = task["criteria"]
    person = task["suspects"]["S2"]
    measured_person = ue_cm_to_ned_m(_parse_floats(api.client.request(
        f"vget /object/{person['actor_name']}/location"
    ), 3))
    if math.dist(measured_person, person["pos_ned_m"]) > 0.6:
        raise RuntimeError(f"Native person is outside the surveyed target position: {measured_person}")
    display_gamma = float(task["camera"].get("display_gamma", 1.0))
    tone_curve = np.rint(255 * (np.arange(256) / 255) ** display_gamma).astype(np.uint8)
    planner = SearchVerifyPlanner(task)
    frames = []
    milestones = {}
    prev_pos_ned = {}
    prev_d3_az = None
    cum_arc = 0.0

    zero_ns = 1_000_000_000_000
    step_ns = round(STEP * 1e9)
    max_frames = int(84.0 * HZ)

    video_path = output_dir / "demo_video.mp4"
    writer = DemoVideoWriter(video_path, width=DEMO_W, height=DEMO_H, nominal_hz=HZ)
    verifier_close_view = None
    try:
        for index in range(max_frames):
            close_view = planner.d4_mode[-2:] if planner.d4_mode in ("transit_to_s1", "inspect_s1", "transit_to_s2", "inspect_s2") else None
            if close_view != verifier_close_view:
                camera = task["camera"]
                pitch = camera["verifier_inspection_pitch_deg"][close_view] if close_view else camera["mount_pitch_deg"]
                hfov = camera["verifier_hfov_deg"] if close_view else camera["hfov_deg"]
                api.client.request(f"vbp {VERIFIER_NAME} set_cam 0 40 0 0 {pitch:.1f} 90.0")
                api.client.request(f"vset /camera/{cam_ids[VERIFIER_NAME]}/fov {hfov}")
                verifier_close_view = close_view
            stamp_ns = zero_ns + index * step_ns
            t_s = index * STEP
            agents = read_observations(api, task, cam_ids, stamp_ns, prev_pos_ned, STEP)
            prev_pos_ned = {n: list(agents[n]["position_world_ned_m"]) for n in NAMES}
            verifier = agents[VERIFIER_NAME]
            if math.dist(verifier["position_world_ned_m"], person["pos_ned_m"]) <= c["verify_close_range_3d_m"]:
                verifier["camera"].update(confirm_person(
                    api.client, cam_ids[VERIFIER_NAME], verifier["camera"], measured_person, task["camera"],
                ))
            images_bgr = {name: cv2.LUT(image, tone_curve)
                          for name, image in read_images_bgr(api, cam_ids).items()}
            if index == 0:
                for name, image in images_bgr.items():
                    cv2.imwrite(str(output_dir / f"first_{name}.png"), image)

            for n in NAMES:
                if agents[n]["collision"]:
                    raise RuntimeError(f"Collision reported for {n} at t={t_s:.2f}s")

            fm = frame_metrics(task, agents)
            d3_az = fm["searcher"]["azimuth_deg"]
            if prev_d3_az is not None and not planner.rally_started:
                cum_arc += wrap(d3_az - prev_d3_az)
            prev_d3_az = d3_az

            if index == 0:
                init_ok = all(
                    m["start_error_m"] <= c["start_pos_error_m"]
                    and m["speed_mps"] <= c["max_start_speed_mps"]
                    and m["start_heading_error_deg"] <= c["heading_error_deg"]
                    for m in fm["agents"].values()
                )
                if not init_ok:
                    raise RuntimeError(f"Initial staging rejected: {fm['agents']}")
                milestones["initial_staging"] = {"frame": 0, "t_s": 0.0}
                print(f"Reached initial_staging at t={t_s:.2f}s", flush=True)

            emitted = planner.step(index, t_s, stamp_ns, agents, fm)
            for ev in emitted:
                print(f"EVENT t={t_s:.2f}s: {json.dumps(ev, ensure_ascii=False)}", flush=True)

            if planner.s1_verified and "s1_reported_and_false_alarm_ruled_out" not in milestones:
                milestones["s1_reported_and_false_alarm_ruled_out"] = {"frame": index, "t_s": t_s}
            if planner.s2_reported and "s2_reported_and_false_alarm" not in milestones and "s2_reported_after_breakpoint_resume" not in milestones:
                milestones["s2_reported_after_breakpoint_resume"] = {"frame": index, "t_s": t_s}

            rally_hold_s = (t_s - planner.rally_hold_start_s) if planner.rally_hold_start_s is not None else 0.0
            if planner.s2_verified and rally_hold_s >= c["rally_hold_s"] and "s2_verified_true_target_and_rally_hold" not in milestones:
                milestones["s2_verified_true_target_and_rally_hold"] = {"frame": index, "t_s": t_s}
                print(f"Reached s2_verified_true_target_and_rally_hold at t={t_s:.2f}s", flush=True)

            state_info = {
                "s1_reported": planner.s1_reported,
                "s1_verified": planner.s1_verified,
                "s2_reported": planner.s2_reported,
                "s2_verified": planner.s2_verified,
                "d3_mode": planner.d3_mode,
                "d4_mode": planner.d4_mode,
                "cum_arc": cum_arc,
            }
            demo_bgr = render_demo_frame(
                images_bgr,
                task,
                agents,
                t_s,
                milestones,
                fm=fm,
                state_info=state_info,
                rally_hold_s=rally_hold_s,
            )
            writer.add_bgr(demo_bgr, stamp_ns, zero_ns)

            if keyframe_dir is not None:
                if index == 0:
                    cv2.imwrite(str(Path(keyframe_dir) / "f000_start.png"), demo_bgr)
                elif planner.d4_mode == "inspect_s1" and not (Path(keyframe_dir) / "f_s1_verify.png").exists():
                    cv2.imwrite(str(Path(keyframe_dir) / "f_s1_verify.png"), demo_bgr)
                elif planner.d3_mode == "sweep_to_s2" and planner.s1_verified and not (Path(keyframe_dir) / "f_bp_resume.png").exists():
                    cv2.imwrite(str(Path(keyframe_dir) / "f_bp_resume.png"), demo_bgr)
                elif planner.d4_mode == "inspect_s2" and not (Path(keyframe_dir) / "f_s2_verify.png").exists():
                    cv2.imwrite(str(Path(keyframe_dir) / "f_s2_verify.png"), demo_bgr)

            command_drones(api.client, planner, agents, t_s)
            frame_obj = {
                "frame": index,
                "simulation_timestamp_ns": stamp_ns,
                "t_s": t_s,
                "agents": agents,
            }
            if emitted:
                frame_obj["events"] = emitted
            frames.append(frame_obj)

            if index % 40 == 0:
                print(
                    f"Frame {index:3d}  t={t_s:5.2f}s  d3_mode={planner.d3_mode}  d4_mode={planner.d4_mode}  "
                    f"az={d3_az:5.1f}  sep={fm['min_pair_m']:4.2f}m",
                    flush=True,
                )

            if "s2_verified_true_target_and_rally_hold" in milestones and rally_hold_s >= c["rally_hold_s"] + 0.4:
                if keyframe_dir is not None:
                    cv2.imwrite(str(Path(keyframe_dir) / "f_final_rally.png"), demo_bgr)
                break
            step_wait(api.client, STEP_TICKS)
    finally:
        writer.close()

    traj_payload = {
        "task_id": task["task_id"],
        "map": task["map"],
        "scene_id": task["scene_id"],
        "hz": HZ,
        "events": planner.events,
        "frames": frames,
    }
    write_json(output_dir / "trajectory.json", traj_payload)
    result = evaluate(task, traj_payload)
    write_json(output_dir / "metrics.json", result)
    if not result["success"]:
        raise RuntimeError(f"Episode failed evaluation: {json.dumps(result, ensure_ascii=False)}")
    print(
        f"L3-1 PASS: {len(frames)} frames, duration={result['duration_s']:.2f}s, "
        f"arc={result['search_orbit']['cum_orbit_deg']:.1f}deg, "
        f"min_sep={result['min_separation_m']:.2f}m, rally_hold={result['rally_hold_s']:.2f}s",
        flush=True,
    )
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_BENCH_DIR)
    parser.add_argument("--spec", type=Path, default=DEFAULT_BENCH_DIR / "task_spec.json")
    parser.add_argument("--work-dir", type=Path, default=Path("/tmp/uz_l3a_l3_1_s2"))
    parser.add_argument("--runtime-dir", type=Path, default=DEFAULT_RUNTIME_DIR)
    parser.add_argument("--uz-packages", type=Path, default=DEFAULT_UZ_ROOT)
    parser.add_argument("--port", type=int, default=9291)
    parser.add_argument("--graphics-adapter", type=int, default=0)
    parser.add_argument("--startup-timeout", type=float, default=180.0)
    parser.add_argument("--keyframe-dir", type=Path, default=Path("/tmp/uz_l3a_l3_1_s2_kf"))
    parser.add_argument("--keep-work", action="store_true")
    args = parser.parse_args()

    task = load_task_spec(args.spec)
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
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
