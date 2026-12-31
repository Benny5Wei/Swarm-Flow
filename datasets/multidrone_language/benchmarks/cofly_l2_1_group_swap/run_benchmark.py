"""Record drone pairs scanning and swapping two native landmarks."""
import argparse
from contextlib import contextmanager
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time

import cv2
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))

from cofly_l2_1_group_swap.controller import (
    HZ, STEP, STEP_TICKS, DemoVideoWriter, _parse_floats, _parse_hit, command_drones, step_wait,
)
from cofly_l2_1_group_swap.evaluator import (
    euler_zyx_to_quat, load_task_spec, ned_m_to_ue_cm, ue_cm_to_ned_m, wrap, write_json,
)
from cofly_l2_1_group_swap.scan_mission import GROUP_A, NAMES, build_plan, evaluate, reference_pose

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
    work_dir=Path("/tmp/uz_l2_1"),
    port=9112,
    graphics_adapter=2,
    startup_timeout=180.0,
):
    """Create isolated /tmp/uz_l2_1/ runtime, launch ContainerYard_Night, and connect Character_API."""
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
    """Pause UE, configure overview & 4 scaled drones, verify clean collision-free staging."""
    client = api.client
    client.request("vset /action/game/pause")
    for cvar in ("r.BloomQuality 0", "r.MotionBlurQuality 0", "r.DepthOfFieldQuality 0", "r.LensFlareQuality 0"):
        client.request(f"vrun {cvar}")

    ov = task["overview_camera"]
    ex, ey, ez = ov["ue_cm"]
    p, y, r = ov["rotation_pyr_deg"]
    client.request(f"vset /camera/0/location {ex} {ey} {ez}")
    client.request(f"vset /camera/0/rotation {p} {y} {r}")
    client.request(f"vset /camera/0/fov {ov['hfov_deg']}")

    cam_cfg = task["camera"]
    spawn_origins_ue = {}
    for idx, name in enumerate(NAMES):
        stg = task["phases"]["staging"][name]
        ue_cm = list(stg["ue_cm"])
        spawn_origins_ue[name] = ue_cm
        # Spawn well separated high above containers before scaling 0.1 and positioning
        tmp_ue = [ue_cm[0], ue_cm[1], ue_cm[2] + 1500.0 + 400.0 * idx]
        yaw = float(stg["yaw_deg"])
        api.new_obj_fromPath(DRONE_ASSET_PATH, name, tmp_ue, [0.0, yaw, 0.0])
        client.request(f"vset /object/{name}/scale 0.1 0.1 0.1")
        client.request(f"vset /object/{name}/location {ue_cm[0]} {ue_cm[1]} {ue_cm[2]}")
        client.request(f"vbp {name} set_rotation {wrap(yaw - 180):.2f}")
        client.request(f"vbp {name} set_phy 1")
        client.request(f"vbp {name} set_random 0")
        client.request(f"vbp {name} set_interval 1000")
        col_res = json.loads(client.request(f"vbp {name} nav_update_collision"))
        if float(col_res.get("ReturnValue", -1)) <= 0:
            raise RuntimeError(f"Invalid collision radius for {name}: {col_res}")
        client.request(f"vbp {name} set_move 0 0 0 0")
        # GroupA = spy/white (0), GroupB = police/blue-white (2)
        client.request(f"vbp {name} set_app {0 if name in GROUP_A else 2}")

    for _ in range(6):
        step_wait(client, STEP_TICKS)

    for name in NAMES:
        ue_cm = spawn_origins_ue[name]
        stg = task["phases"]["staging"][name]
        yaw = float(stg["yaw_deg"])
        client.request(f"vset /object/{name}/location {ue_cm[0]} {ue_cm[1]} {ue_cm[2]}")
        client.request(f"vbp {name} set_rotation {wrap(yaw - 180):.2f}")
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

    # Flush 2-frame CaptureFast render buffer and verify onboard camera aligns with drone forward yaw
    for _ in range(2):
        step_wait(client, 2)
        for cid in cam_ids.values():
            client.request(f"vget /camera/{cid}/lit bmp", timeout=30)

    camera_offsets = dict.fromkeys(NAMES, 90.0)
    for name in NAMES:
        ue_cm = spawn_origins_ue[name]
        yaw = float(task["phases"]["staging"][name]["yaw_deg"])
        cam_rot = _parse_floats(client.request(f"vget /camera/{cam_ids[name]}/rotation"), 3)
        body_yaw = _parse_floats(client.request(f"vget /object/{name}/rotation"))[1]
        cam_yaw_err = wrap(body_yaw - cam_rot[1])
        if abs(cam_yaw_err) > 2.0:
            camera_offsets[name] += cam_yaw_err
            client.request(f"vbp {name} set_cam 0 40 0 0 {cam_cfg['mount_pitch_deg']:.1f} {90.0 + cam_yaw_err:.2f}")
            step_wait(client, 2)
            client.request(f"vget /camera/{cam_ids[name]}/lit bmp", timeout=30)
        client.request(f"vset /object/{name}/location {ue_cm[0]} {ue_cm[1]} {ue_cm[2]}")
        client.request(f"vbp {name} set_rotation {wrap(yaw - 180):.2f}")
        client.request(f"vbp {name} set_move 0 0 0 0")
    step_wait(client, 2)
    d1_cid = cam_ids["Drone1"]
    print(
        f"Setup pose Drone1 rot={client.request('vget /object/Drone1/rotation')} "
        f"cam={client.request(f'vget /camera/{d1_cid}/rotation')}",
        flush=True,
    )
    return cam_ids, camera_offsets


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
    """Capture synchronized BGR frames using required UnrealCV BMP decoder."""
    images = {}
    for key in ("overview", *NAMES):
        cid = cam_ids[key]
        raw = api.client.request(f"vget /camera/{cid}/lit bmp", timeout=30)
        img = api.decoder.decode_img(raw, "bmp", False)
        images[key] = img
    return images



def probe_routes(api, task, plans, duration):
    client = api.client
    client.request("vset /action/game/pause")
    label = "CoverageRouteProbe"
    api.new_obj_fromPath(DRONE_ASSET_PATH, label, task["overview_camera"]["ue_cm"], [0.0, 0.0, 0.0])
    client.request(f"vset /object/{label}/scale 0.1 0.1 0.1")
    client.request(f"vbp {label} set_phy 1")
    client.request(f"vbp {label} set_random 0")
    client.request(f"vbp {label} set_interval 1000")
    client.request(f"vbp {label} nav_update_collision")
    try:
        for n in NAMES:
            for t in np.arange(0.0, duration, 0.25):
                pt, _, _ = reference_pose(plans[n], float(t))
                x, y, z = ned_m_to_ue_cm(pt)
                client.request(f"vset /object/{label}/location {x:.2f} {y:.2f} {z:.2f}")
                step_wait(client, 2)
                if _parse_hit(client.request(f"vbp {label} get_hit")):
                    raise RuntimeError(f"Blocked inspection corridor for {n} at {pt.tolist()}")
    finally:
        client.request(f"vset /object/{label}/destroy")


def montage(images, elapsed):
    canvas = np.empty((1080, 1920, 3), dtype=np.uint8)
    canvas[:, :1280] = cv2.resize(images["overview"], (1280, 1080))
    for index, name in enumerate(NAMES):
        y = 270 * index
        canvas[y:y + 270, 1280:] = cv2.resize(images[name], (640, 270))
        cv2.putText(canvas, name, (1300, y + 38), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (250, 250, 250), 2)
    cv2.putText(canvas, f"L2-1 | {elapsed:.1f} s", (24, 42), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (250, 250, 250), 2)
    return canvas


def run_episode(api, task, output_dir):
    plans, end = build_plan(task)
    probe_routes(api, task, plans, end)
    cam_ids, camera_offsets = setup_scene(api, task)
    write_json(output_dir / "task_spec.json", task)
    write_json(output_dir / "scene.json", {"map": task["map"], "targets": task["targets"], "route_probed": True})
    frames, prev = [], {}
    zero = 1_000_000_000
    writer = DemoVideoWriter(output_dir / "demo_video.mp4")
    try:
        for index in range(round(end * HZ) + 1):
            t = index * STEP
            stamp = zero + round(t * 1e9)
            agents = read_observations(api, task, cam_ids, stamp, prev, STEP)
            prev = {n: a["position_world_ned_m"] for n, a in agents.items()}
            images = read_images_bgr(api, cam_ids)
            if index == 0:
                for key, img in images.items():
                    cv2.imwrite(str(output_dir / f"first_{key}.png"), img)
            frames.append({"frame": index, "simulation_timestamp_ns": stamp, "t_s": t, "agents": agents})
            writer.add_bgr(montage(images, t), stamp, zero)
            if any(a["collision"] for a in agents.values()):
                raise RuntimeError(f"Aircraft collision at {t:.2f}s")
            command_drones(api.client, plans, agents, t, camera_offsets)
            step_wait(api.client, STEP_TICKS)
    finally:
        writer.close()
        write_json(output_dir / "trajectory.json", {"task_id": task["task_id"], "frames": frames})
        result = evaluate(task, frames)
        write_json(output_dir / "metrics.json", result)
    if not result["success"]:
        raise RuntimeError(f"Episode failed, see {output_dir / 'metrics.json'}")


def main(default_spec=HERE / "task_spec.json"):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--work-dir", type=Path, required=True)
    parser.add_argument("--spec", type=Path, default=default_spec)
    parser.add_argument("--runtime-dir", type=Path, default=DEFAULT_RUNTIME_DIR)
    parser.add_argument("--uz-packages", type=Path, default=DEFAULT_UZ_ROOT)
    parser.add_argument("--graphics-adapter", type=int, default=0)
    parser.add_argument("--port", type=int, default=9231)
    parser.add_argument("--startup-timeout", type=float, default=180.0)
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True)
    task = load_task_spec(args.spec)
    with owned_scene(map_name=task["map"], runtime_dir=args.runtime_dir, uz_packages=args.uz_packages,
                     work_dir=args.work_dir, port=args.port, graphics_adapter=args.graphics_adapter,
                     startup_timeout=args.startup_timeout) as api:
        run_episode(api, task, args.output_dir)


if __name__ == "__main__":
    main()
