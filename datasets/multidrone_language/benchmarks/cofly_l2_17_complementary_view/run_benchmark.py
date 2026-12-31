"""Run a two-drone L2-17 episode in a private UnrealZoo instance."""
from __future__ import annotations

import argparse
from contextlib import contextmanager
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import time

import cv2

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from cofly_l2_17_complementary_view.controller import (
    FlightDisplay,
    HZ,
    STEP,
    STEP_TICKS,
    TOTAL_END_S,
    DemoVideoWriter,
    _parse_floats,
    _parse_hit,
    build_complementary_schedule,
    command_drones,
    simulate_reference_trajectory,
    spawn_container_trucks,
    step_wait,
)
from cofly_l2_17_complementary_view.evaluator import (
    euler_zyx_to_quat,
    evaluate,
    load_spec,
    ned_m_to_ue_cm,
    score_directory,
    ue_cm_to_ned_m,
    write_json,
)

HERE = Path(__file__).resolve().parent
DEFAULT_UZ_ROOT = HERE.parents[3] / "downloads/unrealzoo"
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
    raise TimeoutError(f"UnrealZoo did not become ready within {timeout_s}s")


@contextmanager
def owned_unrealzoo_scene(
    *,
    runtime_dir: Path = DEFAULT_RUNTIME_DIR,
    uz_packages: Path = DEFAULT_UZ_ROOT,
    work_dir: Path,
    port: int,
    graphics_adapter: int,
    map_name: str,
    startup_timeout: float = 180.0,
):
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
        f"[UnrealCV.Core]\nPort={port}\nWidth=1280\nHeight=720\nFOV=92\n"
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
    for pkg in (uz_packages / "runtime-packages", uz_packages / "unrealzoo-gym"):
        if pkg.is_dir() and str(pkg) not in sys.path:
            sys.path.insert(0, str(pkg))
    from gym_unrealcv.envs.agent.character import Character_API

    proc = subprocess.Popen(cmd, cwd=work_dir, env=env, stdout=subprocess.DEVNULL, stderr=subprocess.STDOUT)
    print(f"Python PID {os.getpid()}, UE PID {proc.pid}", flush=True)
    api = None
    try:
        _wait_unrealzoo_ready(proc, log_path, port, startup_timeout)
        time.sleep(0.8)
        api = Character_API(port=port, ip="127.0.0.1", resolution=(1280, 720), comm_mode="tcp")
        api.check_connection()
        yield api
    finally:
        if proc.poll() is None:
            proc.terminate()
            try:
                proc.wait(timeout=15)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait()
        if api is not None:
            api.client.disconnect()


def setup_scene(api, spec: dict) -> dict:
    client = api.client
    client.request("vset /action/game/pause")
    for cvar in ("r.BloomQuality 0", "r.MotionBlurQuality 0", "r.DepthOfFieldQuality 0", "r.LensFlareQuality 0"):
        client.request(f"vrun {cvar}")

    spawn_container_trucks(client, spec)

    ov = spec["overview_camera"]
    ex, ey, ez = ov["ue_cm"]
    p, y, r = ov["rotation_pyr_deg"]
    client.request(f"vset /camera/0/location {ex} {ey} {ez}")
    client.request(f"vset /camera/0/rotation {p} {y} {r}")
    client.request(f"vset /camera/0/fov {ov['hfov_deg']}")

    cam_cfg = spec["camera_mount"]
    spawn_origins_ue = {}
    for idx, name in enumerate(spec["names"]):
        stg = spec["agents"][name]["start"]
        ue_cm = ned_m_to_ue_cm(stg["world_ned_m"])
        spawn_origins_ue[name] = ue_cm
        tmp_ue = [ue_cm[0], ue_cm[1], ue_cm[2] + 1000.0 + 350.0 * idx]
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
        client.request(f"vbp {name} set_app {0 if idx == 0 else 2}")

    for _ in range(6):
        step_wait(client, STEP_TICKS)

    for name in spec["names"]:
        ue_cm = spawn_origins_ue[name]
        yaw = float(spec["agents"][name]["start"]["yaw_deg"])
        client.request(f"vset /object/{name}/location {ue_cm[0]} {ue_cm[1]} {ue_cm[2]}")
        rot_cmd = ((yaw - 180.0 + 180.0) % 360.0) - 180.0
        client.request(f"vbp {name} set_rotation {rot_cmd:.2f}")
        client.request(f"vbp {name} set_cam 0 40 0 0 {cam_cfg['pitch_deg']:.1f} 90.0")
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
            client.request(f"vbp {name} set_cam 0 40 0 0 {cam_cfg['pitch_deg']:.1f} {90.0 + cam_yaw_err:.2f}")
            step_wait(client, 2)
            client.request(f"vget /camera/{cam_ids[name]}/lit bmp", timeout=30)
        client.request(f"vset /object/{name}/location {ue_cm[0]} {ue_cm[1]} {ue_cm[2]}")
        rot_cmd = ((yaw - 180.0 + 180.0) % 360.0) - 180.0
        client.request(f"vbp {name} set_rotation {rot_cmd:.2f}")
        client.request(f"vbp {name} set_move 0 0 0 0")
    step_wait(client, 2)
    return cam_ids


def read_observations(api, spec: dict, cam_ids: dict, stamp_ns: int, prev_pos_ned: dict | None, dt_s: float) -> dict:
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
            "camera": {
                "position_world_ned_m": ue_cm_to_ned_m(cam_loc_ue),
                "quaternion_xyzw": euler_zyx_to_quat(cam_rot_pyr[2], cam_rot_pyr[0], cam_rot_pyr[1]),
                "hfov_deg": float(cam_cfg["hfov_deg"]),
                "size_px": list(cam_cfg["size_px"]),
                "simulation_timestamp_ns": stamp_ns,
            },
        }
    return agents


def read_images(api, cam_ids: dict) -> dict:
    imgs = {}
    for key, cid in cam_ids.items():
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

    display = FlightDisplay(spec, sched)
    writer = DemoVideoWriter(out_dir / "demo_video.mp4")
    frames = []
    prev_pos: dict[str, list[float]] | None = None

    try:
        for index in range(n_steps):
            t_s = round(index * STEP, 4)
            stamp_ns = zero_ns + index * step_ns
            agents = read_observations(api, spec, cam_ids, stamp_ns, prev_pos, STEP)
            prev_pos = {n: list(agents[n]["position_world_ned_m"]) for n in names}
            images = read_images(api, cam_ids)

            bgr_frame = display.render(images, agents, t_s)
            writer.add_bgr(bgr_frame, stamp_ns, zero_ns)

            frames.append({
                "frame": index,
                "simulation_timestamp_ns": stamp_ns,
                "t_s": t_s,
                "agents": {n: {k: v for k, v in agents[n].items() if k != "position_ue_cm"} for n in names},
            })
            command_drones(client, spec, sched, agents, t_s)
            if index % 40 == 0:
                print(f"Frame {index:3d} t={t_s:5.2f}s", flush=True)
            step_wait(client, STEP_TICKS)
    finally:
        writer.close()

    ov = spec["overview_camera"]
    p_ov, y_ov, r_ov = ov["rotation_pyr_deg"]
    traj = {
        "schema": "cofly-trajectory-v1",
        "task_id": spec["task_id"],
        "hz": HZ,
        "overview_camera": {
            "position_world_ned_m": ue_cm_to_ned_m(ov["ue_cm"]),
            "quaternion_xyzw": euler_zyx_to_quat(r_ov, p_ov, y_ov),
            "hfov_deg": float(ov["hfov_deg"]),
            "size_px": list(ov["size_px"]),
        },
        "frames": frames,
    }
    write_json(out_dir / "trajectory.json", traj)
    res = evaluate(spec, traj)
    write_json(out_dir / "metrics.json", res)
    if not res["success"]:
        raise RuntimeError(f"Live episode failed evaluation: {res}")
    print(f"L2-17 LIVE PASS: win={res['winning_bay']} hold={res['overhead_hold_s']}s", flush=True)
    return res


def main(suite=HERE):
    cv2.setNumThreads(1)
    spec_path = suite / "task_spec.json"
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=suite)
    parser.add_argument("--graphics-adapter", type=int, default=0)
    parser.add_argument("--port", type=int, default=9300)
    parser.add_argument("--evaluate-only", action="store_true")
    parser.add_argument("--offline-verify", action="store_true")
    args = parser.parse_args()

    spec = load_spec(spec_path)
    if args.evaluate_only:
        res = score_directory(args.output_dir, spec_path)
        print(json.dumps(res, ensure_ascii=False, allow_nan=False, indent=2))
        sys.exit(0 if res["success"] else 1)

    if args.offline_verify:
        traj = simulate_reference_trajectory(spec)
        res = evaluate(spec, traj)
        print(json.dumps(res, ensure_ascii=False, allow_nan=False, indent=2))
        sys.exit(0 if res["success"] else 1)

    sched = build_complementary_schedule(spec)
    with tempfile.TemporaryDirectory(prefix="l217_") as tmp, owned_unrealzoo_scene(
        work_dir=Path(tmp), port=args.port, graphics_adapter=args.graphics_adapter, map_name=spec["map"]
    ) as api:
        cam_ids = setup_scene(api, spec)
        record_episode(api, spec, sched, cam_ids, args.output_dir)


if __name__ == "__main__":
    main()
