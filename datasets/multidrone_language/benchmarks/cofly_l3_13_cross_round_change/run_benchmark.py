"""Capture native-object change detection in an isolated simulator."""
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
from controller import (
    STEP, STEP_TICKS, HZ, DemoVideoWriter, _parse_floats, _parse_hit,
    command_drones, step_wait, reference_pose_ned, schedule,
)
from native_change import (
    NAMES, euler_zyx_to_quat, evaluate, load_task_spec, ue_cm_to_ned_m,
    wrap_deg, write_json, verify_stock, remove_item, valid_switch, mask_counts,
)

DEFAULT_BENCH_DIR = Path(__file__).resolve().parent
DEFAULT_UZ_ROOT = DEFAULT_BENCH_DIR.parents[3] / "downloads" / "unrealzoo"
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
    raise TimeoutError(f"UnrealZoo ContainerYard_Night did not become ready within {timeout_s}s")


@contextmanager
def owned_scene(
    *,
    map_name,
    runtime_dir=DEFAULT_RUNTIME_DIR,
    uz_packages=DEFAULT_UZ_ROOT,
    work_dir=Path("/tmp/uz_l3_13"),
    port=9143,
    graphics_adapter=5,
    startup_timeout=180.0,
):
    """Create isolated work_dir runtime, launch an existing UnrealZoo map, and connect Character_API."""
    work_dir = Path(work_dir)
    if work_dir.exists():
        raise FileExistsError(work_dir)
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
    """Pause UE and verify both camera platforms at their initial poses."""
    client = api.client
    client.request("vset /action/game/pause")
    for cvar in ("r.BloomQuality 0", "r.MotionBlurQuality 0", "r.DepthOfFieldQuality 0", "r.LensFlareQuality 0"):
        client.request(f"vrun {cvar}")

    verify_stock(client, task)

    ov = task["overview_camera"]
    ex, ey, ez = ov["ue_cm"]
    p, y, r = ov["rotation_pyr_deg"]
    client.request(f"vset /camera/0/location {ex} {ey} {ez}")
    client.request(f"vset /camera/0/rotation {p} {y} {r}")
    client.request(f"vset /camera/0/fov {ov['hfov_deg']}")

    cam_cfg = task["camera"]
    spawn_origins_ue = {}
    app_map = {"Drone1": 0, "Drone2": 2}
    for idx, name in enumerate(NAMES):
        stg = task["staging"][name]
        ue_cm = list(stg["ue_cm"])
        spawn_origins_ue[name] = ue_cm
        tmp_ue = [ue_cm[0], ue_cm[1], ue_cm[2] + 1500.0 + 400.0 * idx]
        yaw = float(stg["yaw_deg"])
        api.new_obj_fromPath(DRONE_ASSET_PATH, name, tmp_ue, [0.0, yaw, 0.0])
        client.request(f"vset /object/{name}/scale 0.1 0.1 0.1")
        client.request(f"vset /object/{name}/location {ue_cm[0]} {ue_cm[1]} {ue_cm[2]}")
        client.request(f"vset /object/{name}/rotation 0.0 {yaw:.2f} 0.0")
        client.request(f"vbp {name} set_random 0")
        client.request(f"vbp {name} set_interval 1000")
        client.request(f"vbp {name} set_phy 1")
        col_res = json.loads(client.request(f"vbp {name} nav_update_collision"))
        if float(col_res.get("ReturnValue", -1)) <= 0:
            raise RuntimeError(f"Invalid collision radius for {name}: {col_res}")
        client.request(f"vbp {name} set_move 0 0 0 0")
        client.request(f"vbp {name} set_app {app_map[name]}")

    for _ in range(4):
        step_wait(client, STEP_TICKS)

    # BP_Drone tracks an internal desired yaw even after an actor rotation reset.
    settled = 0
    for _ in range(150):
        max_error = 0.0
        for name in NAMES:
            body_yaw = _parse_floats(client.request(f"vget /object/{name}/rotation"), 3)[1]
            error = wrap_deg(task["staging"][name]["yaw_deg"] - body_yaw)
            max_error = max(max_error, abs(error))
            turn = max(-1.0, min(1.0, error / 35.0)) if abs(error) > 0.3 else 0.0
            client.request(f"vbp {name} set_move 0 0 0 {turn:.4f}")
        step_wait(client, STEP_TICKS)
        settled = settled + 1 if max_error <= 0.3 else 0
        if settled >= 3:
            break
    else:
        raise RuntimeError(f"Staging yaw did not settle ({max_error:.2f} deg)")

    for name in NAMES:
        ue_cm = spawn_origins_ue[name]
        client.request(f"vset /object/{name}/location {ue_cm[0]} {ue_cm[1]} {ue_cm[2]}")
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
        step_wait(client, 1)
        for cid in cam_ids.values():
            client.request(f"vget /camera/{cid}/lit bmp", timeout=30)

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
        # Cancel the bank-induced lateral component of the pitched optical axis.
        pitch = cam_cfg["mount_pitch_deg"]
        sin_yaw = -math.tan(math.radians(rot_pyr[2])) * math.tan(math.radians(pitch))
        mount_yaw = 90.0 + math.degrees(math.asin(sin_yaw))
        client.request(f"vbp {name} set_cam 0 40 0 0 {pitch:.1f} {mount_yaw:.4f}")
        cam_loc_ue = _parse_floats(client.request(f"vget /camera/{cid}/location"), 3)
        cam_rot_pyr = _parse_floats(client.request(f"vget /camera/{cid}/rotation"), 3)
        delta = wrap_deg(cam_rot_pyr[1] - rot_pyr[1])
        if abs(delta) > 2.0:
            raise RuntimeError(f"{name} camera yaw offset {delta:.3f} deg at {stamp_ns} ns")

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
    """Capture synchronized BGR frames using UnrealCV BMP decoder."""
    images = {}
    for key in ("overview", *NAMES):
        cid = cam_ids[key]
        raw = api.client.request(f"vget /camera/{cid}/lit bmp", timeout=30)
        images[key] = api.decoder.decode_img(raw, "bmp", False)
    return images


def compose(images, seconds):
    canvas = np.zeros((1080, 1920, 3), dtype=np.uint8)
    canvas[:720, 320:1600] = images["overview"][:, :, :3]
    for i, name in enumerate(NAMES):
        tile = cv2.resize(images[name][:, :, :3], (640, 360), interpolation=cv2.INTER_AREA)
        canvas[720:, 320 + 640 * i:960 + 640 * i] = tile
        cv2.putText(canvas, name, (334 + 640 * i, 754), 0, 0.65, (255, 255, 255), 2, cv2.LINE_AA)
    cv2.putText(canvas, f"{seconds:.1f} s", (32, 56), 0, 0.9, (235, 235, 235), 2, cv2.LINE_AA)
    return canvas


def run_episode(api, task, output):
    cam_ids = setup_scene(api, task)
    path, changed = schedule(task)
    zero = 1_000_000_000_000
    previous = {}
    frames = []
    event = None
    writer = DemoVideoWriter(output / "demo_video.mp4")
    try:
        for idx in range(int(math.ceil(path[-1][0] * HZ)) + 1):
            seconds = idx / HZ
            stamp = zero + round(seconds * 1e9)
            if seconds >= changed and event is None:
                counts = mask_counts(api.client, 0, task, output / "before.png")
                event = remove_item(api.client, task, seconds)
                event["before"] = counts
            if event and "after" not in event and seconds >= changed + 0.3:
                event["after"] = mask_counts(api.client, 0, task, output / "after.png")
                write_json(output / "native_change.json", event)
                if not valid_switch(task, event):
                    raise RuntimeError(f"Unverified native change: {event}")
            agents = read_observations(api, task, cam_ids, stamp, previous, STEP)
            previous = {n: a["position_world_ned_m"] for n, a in agents.items()}
            images = read_images_bgr(api, cam_ids)
            if idx == 0:
                for key, image in images.items():
                    if not cv2.imwrite(str(output / f"first_{key}.png"), image[:, :, :3]):
                        raise OSError(f"Cannot write {key} first frame")
                for name in NAMES:
                    counts = mask_counts(api.client, cam_ids[name], task, output / f"first_mask_{name}.png")
                    if counts[0] < 200:
                        raise RuntimeError(f"First native object not visible to {name}: {counts}")
            if any(ag["collision"] for ag in agents.values()):
                raise RuntimeError(f"Collision at {seconds:.1f} s")
            frames.append({"frame": idx, "simulation_timestamp_ns": stamp, "t_s": seconds, "agents": agents})
            writer.add_bgr(compose(images, seconds), stamp, zero)
            if idx % 40 == 0:
                print(f"Frame {idx} t={seconds:.1f}s", flush=True)
            command_drones(api.client, task, agents, seconds, (path, changed))
            step_wait(api.client)
    finally:
        payload = {"frames": frames, "native_change": event}
        write_json(output / "trajectory.json", payload)
        writer.close()
    result = evaluate(task, payload)
    write_json(output / "metrics.json", result)
    if not result["success"]:
        raise RuntimeError(f"Evaluation failed: {result}")
    print(f"L3-13 PASS {len(frames)} frames", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--spec", type=Path, default=DEFAULT_BENCH_DIR / "task_spec.json")
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--work-dir", type=Path, required=True)
    parser.add_argument("--port", type=int, required=True)
    parser.add_argument("--graphics-adapter", type=int, required=True)
    args = parser.parse_args()
    task = load_task_spec(args.spec)
    args.output_dir.mkdir(parents=True, exist_ok=False)
    write_json(args.output_dir / "task_spec.json", task)
    with owned_scene(map_name=task["map"], work_dir=args.work_dir, graphics_adapter=args.graphics_adapter,
                     port=args.port) as api:
        run_episode(api, task, args.output_dir)


if __name__ == "__main__":
    main()
