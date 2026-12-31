"""Launch isolated UnrealZoo Stadium on CFS, execute L2-4 S2, and save deliverables."""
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

_HERE = Path(__file__).resolve().parent
if str(_HERE) not in sys.path:
    sys.path.insert(0, str(_HERE))

import cv2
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
    demo_view,
    overview_camera_spec,
    step_wait,
)
from evaluator import (
    NAMES,
    PHASE_ORDER,
    euler_zyx_to_quat,
    evaluate,
    frame_geometry,
    load_task_spec,
    ue_cm_to_ned_m,
    write_json,
)

DEFAULT_BENCH_DIR = Path(__file__).resolve().parent
DEFAULT_UZ_ROOT = DEFAULT_BENCH_DIR.parents[5] / "downloads" / "unrealzoo"
DEFAULT_RUNTIME_DIR = DEFAULT_UZ_ROOT / "UnrealZoo_UE5_7_Linux_v3.1.5"
VULKAN_CANDIDATES = (
    "/usr/local/lib/python3.11/dist-packages/isaacsim/extscache/omni.gpu_foundation-0.0.0+69cbf6ad.lx64.r.cp311/bin/deps",
    "/opt/env_isaacsim51/lib/python3.11/site-packages/isaacsim/extscache/omni.gpu_foundation-0.0.0+69cbf6ad.lx64.r.cp311/bin/deps",
)
DRONE_ASSET_PATH = "/Game/Drone_Pack/Drone_Bp/BP_Drone_customized.BP_Drone_customized"


def _vulkan_ld_path():
    parts = [p for p in VULKAN_CANDIDATES if Path(p).is_dir()]
    prev = os.environ.get("LD_LIBRARY_PATH", "")
    if prev:
        parts.append(prev)
    return ":".join(parts)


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
    raise TimeoutError(f"UnrealZoo Stadium did not become ready within {timeout_s}s")


@contextmanager
def owned_unrealzoo_stadium(
    *,
    runtime_dir=DEFAULT_RUNTIME_DIR,
    uz_packages=DEFAULT_UZ_ROOT,
    work_dir=Path("/tmp/uz_l2b_l2_4_s2"),
    port=9251,
    graphics_adapter=4,
    startup_timeout=180.0,
):
    for pkg in (uz_packages / "runtime-packages", uz_packages / "unrealzoo-gym"):
        if pkg.is_dir() and str(pkg) not in sys.path:
            sys.path.append(str(pkg))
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
        f"[UnrealCV.Core]\nPort={port}\nWidth=1280\nHeight=720\nFOV=82\n"
        "DisableSKMAnnotation=true\nEnableInput=true\nEnableRightEye=false\n",
        encoding="utf-8",
    )

    env = os.environ.copy()
    env["LD_LIBRARY_PATH"] = _vulkan_ld_path()

    log_path = work_dir / "ue.log"
    cmd = [
        str(executable),
        app,
        "Stadium",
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
    print(f"Launching UnrealZoo Stadium on port={port}, gpu={graphics_adapter} in {work_dir}", flush=True)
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


def probe_pitch_ground(client, task):
    client.request("vset /camera/0/rotation -89.9 0 0")
    client.request("vset /camera/0/fov 90")
    zs = []
    for x in (-1000.0, 0.0, 1000.0):
        for y in (task["site"][key][1] * 100 for key in ("start_center_ned_m", "goal_center_ned_m")):
            client.request(f"vset /camera/0/location {x} {y} 2000.0")
            step_wait(client, 1)
            client.request("vget /camera/0/depth npy")
            raw = client.request("vget /camera/0/depth npy")
            arr = np.load(io.BytesIO(raw))
            gz_cm = 2000.0 - float(arr[arr.shape[0] // 2, arr.shape[1] // 2])
            zs.append(-gz_cm / 100.0)
    mean_gz = sum(zs) / len(zs)
    print(f"Stadium ground Z NED probe: {mean_gz:.4f}m across {len(zs)} pts", flush=True)
    return mean_gz


def setup_scene(api, task):
    client = api.client
    client.request("vset /action/game/pause")
    for cvar in ("r.BloomQuality 0", "r.MotionBlurQuality 0", "r.DepthOfFieldQuality 0", "r.LensFlareQuality 0"):
        client.request(f"vrun {cvar}")

    probed_ground = probe_pitch_ground(client, task)
    if abs(probed_ground - task["site"]["ground_z_ned_m"]) > 0.5:
        raise RuntimeError(f"Stadium ground differs from reference: {probed_ground:.2f} m")

    goal_name = task["scene_cues"]["landmark_actor"]
    if goal_name not in str(client.request("vget /objects")).split():
        raise RuntimeError(f"Native goal actor not found: {goal_name}")

    ov = overview_camera_spec(task)
    ex, ey, ez = ov["ue_world_cm"]
    p, y, r = ov["ue_rotation_pyr_deg"]
    client.request(f"vset /camera/0/location {ex:.2f} {ey:.2f} {ez:.2f}")
    client.request(f"vset /camera/0/rotation {p:.2f} {y:.2f} {r:.2f}")
    client.request(f"vset /camera/0/fov {ov['hfov_deg']}")

    cam_cfg = task["camera_mount"]
    spawn_origins_ue = {}
    for idx, name in enumerate(NAMES):
        stg = task["milestones"]["initial_united_formation"][name]
        wned = stg["world_ned_m"]
        ue_cm = [wned[0] * 100.0, wned[1] * 100.0, -wned[2] * 100.0]
        spawn_origins_ue[name] = ue_cm
        tmp_ue = [ue_cm[0], ue_cm[1], ue_cm[2] + 1500.0 + 400.0 * idx]
        yaw = float(stg["yaw_deg"])
        api.new_obj_fromPath(DRONE_ASSET_PATH, name, tmp_ue, [0.0, yaw, 0.0])
        client.request(f"vset /object/{name}/scale 0.1 0.1 0.1")
        client.request(f"vset /object/{name}/location {ue_cm[0]} {ue_cm[1]} {ue_cm[2]}")
        client.request(f"vbp {name} set_rotation {yaw - 180.0:.2f}")
        client.request(f"vbp {name} set_phy 1")
        client.request(f"vbp {name} set_random 0")
        client.request(f"vbp {name} set_interval 1000")
        col_res = json.loads(client.request(f"vbp {name} nav_update_collision"))
        if float(col_res.get("ReturnValue", -1)) <= 0:
            raise RuntimeError(f"Invalid collision radius for {name}: {col_res}")
        client.request(f"vbp {name} set_move 0 0 0 0")
        client.request(f"vbp {name} set_app {2 if idx < 2 else 4}")

    for _ in range(4):
        step_wait(client, STEP_TICKS)

    for name in NAMES:
        ue_cm = spawn_origins_ue[name]
        yaw = float(task["milestones"]["initial_united_formation"][name]["yaw_deg"])
        client.request(f"vset /object/{name}/location {ue_cm[0]} {ue_cm[1]} {ue_cm[2]}")
        client.request(f"vbp {name} set_rotation {yaw - 180.0:.2f}")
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
        yaw = float(task["milestones"]["initial_united_formation"][name]["yaw_deg"])
        cam_rot = _parse_floats(client.request(f"vget /camera/{cam_ids[name]}/rotation"), 3)
        cam_yaw_err = ((yaw - cam_rot[1] + 180.0) % 360.0) - 180.0
        if abs(cam_yaw_err) > 5.0:
            client.request(f"vbp {name} set_cam 0 40 0 0 {cam_cfg['pitch_deg']:.1f} {90.0 + cam_yaw_err:.2f}")
            step_wait(client, 1)
            client.request(f"vget /camera/{cam_ids[name]}/lit bmp", timeout=30)
        client.request(f"vset /object/{name}/location {ue_cm[0]} {ue_cm[1]} {ue_cm[2]}")
        client.request(f"vbp {name} set_rotation {yaw - 180.0:.2f}")
        client.request(f"vbp {name} set_move 0 0 0 0")
    step_wait(client, 1)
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
        vel_ned = [(pos_ned[k] - prev_pos_ned[name][k]) / dt_s for k in range(3)] if (name in prev_pos_ned and dt_s > 0) else [0.0, 0.0, 0.0]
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
        raw = api.client.request(f"vget /camera/{cam_ids[key]}/lit bmp", timeout=30)
        images[key] = api.decoder.decode_img(raw, "bmp", False)
    return images


def run_episode(api, task, output_dir):
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    cam_ids = setup_scene(api, task)

    c = task["criteria"]
    site = task["site"]
    half_along = float(site["pier"]["half_along_m"])
    frames = []
    reached_phases = {}
    phase_idx = 0
    hold_since = None
    trails = {n: [] for n in NAMES}
    prev_pos_ned = {}

    zero_ns = 1_000_000_000_000
    step_ns = round(STEP * 1e9)
    max_frames = int((TOTAL_MOTION_S + 3.0) * HZ)

    writer = DemoVideoWriter(output_dir / "demo_video.mp4", width=DEMO_W, height=DEMO_H, nominal_hz=HZ)
    try:
        for index in range(max_frames):
            stamp_ns = zero_ns + index * step_ns
            t_s = index * STEP
            agents = read_observations(api, task, cam_ids, stamp_ns, prev_pos_ned, STEP)
            prev_pos_ned = {n: list(agents[n]["position_world_ned_m"]) for n in NAMES}
            images_bgr = read_images_bgr(api, cam_ids)

            if index == 0:
                write_json(output_dir / "scene.json", {"map": task["map"], "native_goal": task["scene_cues"]})
                for name, image in images_bgr.items():
                    cv2.imwrite(str(output_dir / f"first_{name}.png"), image)

            geom = frame_geometry(task, agents)
            for n in NAMES:
                trails[n].append(agents[n]["position_world_ned_m"][:2])
                if agents[n]["collision"]:
                    raise RuntimeError(f"Collision for {n} at t={t_s:.2f}s")

            agl_ok = c["min_agl_m"] <= geom["min_agl_m"] and geom["max_agl_m"] <= c["max_agl_m"]
            intra_ok = max(geom["group_a_intra_dist_m"], geom["group_b_intra_dist_m"]) <= c["max_intra_group_dist_m"]

            if index == 0:
                if not (
                    geom["abreast_ok"]
                    and geom["max_speed_mps"] <= c["start_speed_mps"]
                    and geom["max_heading_error_deg"] <= c["start_heading_error_deg"]
                ):
                    raise RuntimeError(f"Initial united formation rejected: {geom}")
                reached_phases["initial_united_formation"] = {"frame": index, "t_s": 0.0}
                phase_idx = 1

            c_along = geom["centroid_along_m"]
            if phase_idx == 1 and c_along >= -half_along - 2.0 and geom["opposite_sides_ok"] and intra_ok and agl_ok:
                reached_phases["split_entry"] = {"frame": index, "t_s": t_s}
                phase_idx = 2
            if phase_idx == 2 and c_along >= 0.0 and geom["opposite_sides_ok"] and intra_ok and agl_ok:
                reached_phases["opposite_side_bypass"] = {"frame": index, "t_s": t_s}
                phase_idx = 3
            if phase_idx == 3 and geom["all_past_pier"] and geom["all_past_finish"] and agl_ok:
                reached_phases["cross_finish_line"] = {"frame": index, "t_s": t_s}
                phase_idx = 4

            terminal_ok = (
                geom["all_past_finish"]
                and geom["all_in_rally_zone"]
                and geom["abreast_ok"]
                and geom["max_heading_error_deg"] <= c["hold_heading_error_deg"]
                and geom["max_speed_mps"] <= c["max_hold_speed_mps"]
                and agl_ok
            )
            if phase_idx == 4 and terminal_ok:
                reached_phases["rejoin_rally_hold"] = {"frame": index, "t_s": t_s}
                phase_idx = 5

            hold_since = (hold_since if hold_since is not None else t_s) if (phase_idx == 5 and terminal_ok) else None
            hold_s = (t_s - hold_since) if hold_since is not None else 0.0
            active_ms = PHASE_ORDER[phase_idx] if phase_idx < len(PHASE_ORDER) else "rejoin_rally_hold"

            hud = demo_view(images_bgr, task, agents, t_s, reached_phases, hold_s=hold_s, trails=trails, active_milestone=active_ms)
            writer.add_bgr(hud, stamp_ns, zero_ns)

            frames.append({"frame": index, "simulation_timestamp_ns": stamp_ns, "t_s": t_s, "agents": agents})
            if index % 40 == 0:
                print(
                    f"Frame {index:3d}  t={t_s:5.2f}s  along={c_along:+6.2f}m  "
                    f"clrL={geom['min_group_a_left_clr_m']:+5.2f}m  clrR={geom['min_group_b_right_clr_m']:+5.2f}m  hold={hold_s:.2f}s",
                    flush=True,
                )
            if phase_idx == len(PHASE_ORDER) and hold_since is not None and hold_s >= c["joint_hold_s"] + 0.40:
                break

            command_drones(api.client, task, agents, t_s)
            step_wait(api.client, STEP_TICKS)
    finally:
        writer.close()

    res = evaluate(task, frames)
    write_json(output_dir / "trajectory.json", frames)
    write_json(output_dir / "metrics.json", res)
    if not res["success"]:
        raise RuntimeError(f"Episode failed evaluator: {json.dumps(res['checks'], indent=2)}")
    print(f"L2-4 S2 PASS: {len(frames)} frames, dur={res['duration_s']:.2f}s, sep={res['min_separation_m']:.2f}m", flush=True)
    return res


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--work-dir", type=Path, required=True)
    parser.add_argument("--runtime-dir", type=Path, default=DEFAULT_RUNTIME_DIR)
    parser.add_argument("--uz-packages", type=Path, default=DEFAULT_UZ_ROOT)
    parser.add_argument("--port", type=int, default=9251)
    parser.add_argument("--graphics-adapter", type=int, default=4)
    parser.add_argument("--evaluate-only", action="store_true")
    args = parser.parse_args()

    task = load_task_spec(DEFAULT_BENCH_DIR / "task_spec.json")
    if args.evaluate_only:
        frames = json.loads((args.output_dir / "trajectory.json").read_text(encoding="utf-8"))
        res = evaluate(task, frames)
        write_json(args.output_dir / "metrics.json", res)
        print(json.dumps(res, ensure_ascii=False, indent=2))
        sys.exit(0 if res["success"] else 1)

    try:
        with owned_unrealzoo_stadium(
            runtime_dir=args.runtime_dir,
            uz_packages=args.uz_packages,
            work_dir=args.work_dir,
            port=args.port,
            graphics_adapter=args.graphics_adapter,
        ) as api:
            run_episode(api, task, args.output_dir)
    finally:
        if args.work_dir.exists():
            shutil.rmtree(args.work_dir, ignore_errors=True)


if __name__ == "__main__":
    main()
