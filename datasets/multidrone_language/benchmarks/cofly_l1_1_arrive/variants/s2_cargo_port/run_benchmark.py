"""Record one UnrealZoo L1-1 episode in an isolated runtime."""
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

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[2]))

from cofly_l1_1_arrive.controller import add_fleet_options, build_approach, configure_fleet
from cofly_l1_1_arrive.evaluator import FleetArrival, load_task_spec, wrap_deg, write_json
from cofly_l1_1_arrive.recording import EpisodeRecording
from cofly_l1_1_arrive.variants.s2_cargo_port.controller import (
    HZ, STEP, STEP_TICKS, command_drones, ned_m_to_ue_cm, ue_cm_to_ned_m,
)

DEFAULT_UZ_ROOT = HERE.parents[5] / "downloads" / "unrealzoo"
DEFAULT_RUNTIME_DIR = DEFAULT_UZ_ROOT / "UnrealZoo_UE5_7_Linux_v3.1.5"
DEFAULT_VULKAN_DEPS = (
    "/usr/local/lib/python3.11/dist-packages/isaacsim/extscache/"
    "omni.gpu_foundation-0.0.0+69cbf6ad.lx64.r.cp311/bin/deps"
)
DRONE_ASSET_PATH = "/Game/Drone_Pack/Drone_Bp/BP_Drone_customized.BP_Drone_customized"


def euler_zyx_to_quat(roll_deg: float, pitch_deg: float, yaw_deg: float) -> list[float]:
    """Aerospace ZYX Euler angles (deg) in NED -> [qx, qy, qz, qw]."""
    r = math.radians(float(roll_deg)) * 0.5
    p = math.radians(float(pitch_deg)) * 0.5
    y = math.radians(float(yaw_deg)) * 0.5
    cr, sr = math.cos(r), math.sin(r)
    cp, sp = math.cos(p), math.sin(p)
    cy, sy = math.cos(y), math.sin(y)
    return [
        sr * cp * cy - cr * sp * sy,
        cr * sp * cy + sr * cp * sy,
        cr * cp * sy - sr * sp * cy,
        cr * cp * cy + sr * sp * sy,
    ]




def step_wait(client, ticks: int = STEP_TICKS, timeout_s: float = 15.0) -> None:
    res_q = client.request(f"vset /action/game/step_ticks {int(ticks)}")
    if "error" in str(res_q).lower():
        raise RuntimeError(f"step_ticks failed: {res_q}")
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        res = client.request("vget /action/game/is_paused")
        if str(res).strip().lower() == "true":
            return
        time.sleep(0.003)
    raise RuntimeError("Timed out waiting for UnrealZoo step_ticks auto-pause")


def _parse_floats(text: str, expected: int = 3) -> list[float]:
    parts = str(text).strip().split()
    if len(parts) < expected:
        raise RuntimeError(f"Unexpected numeric response: {text!r}")
    return [float(parts[i]) for i in range(expected)]


def _parse_hit(text: str) -> bool:
    return bool(int(json.loads(str(text)).get("Hit", 0)))


def _wait_unrealzoo_ready(proc, log_path: Path, port: int, timeout_s: float, map_name: str) -> None:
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
    raise TimeoutError(f"UnrealZoo {map_name} did not become ready within {timeout_s}s")


@contextmanager
def owned_unrealzoo_scene(
    *,
    map_name: str,
    runtime_dir: Path,
    uz_packages: Path,
    work_dir: Path,
    port: int,
    graphics_adapter: int,
    startup_timeout: float,
):
    """Create isolated UnrealZoo runtime, launch map, and connect Character_API."""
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
    for pkg in (uz_packages / "runtime-packages", uz_packages / "unrealzoo-gym"):
        if pkg.is_dir() and str(pkg) not in sys.path:
            sys.path.insert(0, str(pkg))
    from gym_unrealcv.envs.agent.character import Character_API

    with (work_dir / "launcher.log").open("wb") as log:
        proc = subprocess.Popen(cmd, cwd=str(work_dir), env=env, stdout=log, stderr=subprocess.STDOUT)
    api = None
    try:
        _wait_unrealzoo_ready(proc, log_path, port, startup_timeout, map_name)
        time.sleep(0.8)
        api = Character_API(port=port, ip="127.0.0.1", resolution=(1280, 720), comm_mode="tcp")
        api.check_connection()
        yield api
    finally:
        try:
            if api is not None:
                api.client.disconnect()
        finally:
            if proc.poll() is None:
                proc.terminate()
                try:
                    proc.wait(timeout=15)
                except subprocess.TimeoutExpired:
                    proc.kill()
                    proc.wait()


def probe_scene_geometry(api, spec: dict, plan: dict, output: Path) -> None:
    """Verify flight corridors and standoff slots are unobstructed in the live map."""
    client = api.client
    client.request("vset /action/game/pause")

    pts = []
    for n in spec["names"]:
        start = plan["starts"][n]["world_ned_m"]
        goal = plan["goals"][n]["world_ned_m"]
        count = math.ceil(math.dist(start, goal) / 0.5)
        pts.extend([a + (b - a) * k / count for a, b in zip(start, goal)] for k in range(count + 1))

    pname = "ProbeClear"
    u0 = ned_m_to_ue_cm(pts[0])
    api.new_obj_fromPath(DRONE_ASSET_PATH, pname, [u0[0], u0[1], u0[2] + 2500.0], [0.0, 0.0, 0.0])
    client.request(f"vset /object/{pname}/scale 0.1 0.1 0.1")
    client.request(f"vbp {pname} set_phy 1")
    client.request(f"vbp {pname} nav_update_collision")
    client.request(f"vbp {pname} set_move 0 0 0 0")
    step_wait(client, 2)
    try:
        for pt in pts:
            ue = ned_m_to_ue_cm(pt)
            client.request(f"vset /object/{pname}/location {ue[0]} {ue[1]} {ue[2]}")
            step_wait(client, 2)
            if _parse_hit(client.request(f"vbp {pname} get_hit")):
                raise RuntimeError(f"Flight corridor obstructed in {spec['map']} at {pt}")
    finally:
        client.request(f"vset /object/{pname}/destroy")
    write_json(output / "scene.json", {
        "map": spec["map"], "surveyed_target": spec["target"],
        "tested_positions_world_ned_m": pts, "collision_probe_hit_count": 0,
        "target_framing_method": "calibrated_projection_and_saved_first_rgb",
    })


def set_body_yaw(client, name: str, yaw: float) -> None:
    # The Blueprint applies a 180° mesh offset and owns the physics yaw.
    client.request(f"vbp {name} set_rotation {wrap_deg(yaw - 180.0):.2f}")


def align_fpv(client, names: list[str], cam_ids: dict[str, int], pitch: float) -> None:
    offsets = dict.fromkeys(names, 90.0)
    for attempt in range(4):
        step_wait(client, 2)
        errors = {}
        for name in names:
            cid = cam_ids[name]
            client.request(f"vget /camera/{cid}/lit bmp", timeout=30)
            body_yaw = _parse_floats(client.request(f"vget /object/{name}/rotation"))[1]
            camera_yaw = _parse_floats(client.request(f"vget /camera/{cid}/rotation"))[1]
            delta = wrap_deg(camera_yaw - body_yaw)
            if abs(delta) > 2.0:
                errors[name] = delta
        if not errors:
            return
        if attempt == 3:
            raise RuntimeError(f"FPV/body yaw differs by more than 2 degrees: {errors}")
        for name, delta in errors.items():
            offsets[name] = wrap_deg(offsets[name] - delta)
            client.request(f"vbp {name} set_cam 0 40 0 0 {pitch:.1f} {offsets[name]:.2f}")


def setup_scene(api, spec: dict) -> dict[str, int]:
    """Configure overview camera and spawn 4 scaled BP_Drone_customized vehicles."""
    client = api.client
    client.request("vset /action/game/pause")
    for cvar in ("r.BloomQuality 0", "r.MotionBlurQuality 0", "r.DepthOfFieldQuality 0", "r.LensFlareQuality 0"):
        client.request(f"vrun {cvar}")

    ov = spec["overview_camera"]
    eye = ov["eye_ned_m"]
    look = ov["look_ned_m"]
    dx, dy, dz = (b - a for a, b in zip(eye, look))
    ov_yaw = math.degrees(math.atan2(dy, dx))
    ov_pitch = -math.degrees(math.atan2(dz, math.hypot(dx, dy)))
    ov_ue = ned_m_to_ue_cm(eye)
    client.request(f"vset /camera/0/location {ov_ue[0]} {ov_ue[1]} {ov_ue[2]}")
    client.request(f"vset /camera/0/rotation {ov_pitch:.3f} {ov_yaw:.3f} 0.0")
    client.request(f"vset /camera/0/fov {ov['hfov_deg']}")

    cam_cfg = spec["camera_mount"]
    names = list(spec["names"])
    spawn_origins_ue = {}
    for idx, name in enumerate(names):
        st = spec["agents"][name]["start"]
        ue_cm = ned_m_to_ue_cm(st["world_ned_m"])
        spawn_origins_ue[name] = ue_cm
        tmp_ue = [ue_cm[0], ue_cm[1], ue_cm[2] + 1500.0 + 350.0 * idx]
        yaw = float(st["yaw_deg"])
        api.new_obj_fromPath(DRONE_ASSET_PATH, name, tmp_ue, [0.0, yaw, 0.0])
        client.request(f"vset /object/{name}/scale 0.1 0.1 0.1")
        client.request(f"vset /object/{name}/location {ue_cm[0]} {ue_cm[1]} {ue_cm[2]}")
        client.request(f"vbp {name} set_phy 1")
        client.request(f"vbp {name} set_random 0")
        client.request(f"vbp {name} set_interval 1000")
        set_body_yaw(client, name, yaw)
        col_res = json.loads(client.request(f"vbp {name} nav_update_collision"))
        if float(col_res.get("ReturnValue", -1)) <= 0:
            raise RuntimeError(f"Invalid collision radius for {name}: {col_res}")
        client.request(f"vbp {name} set_move 0 0 0 0")
        client.request(f"vbp {name} set_app {idx % 3}")

    for _ in range(6):
        step_wait(client, STEP_TICKS)

    for name in names:
        ue_cm = spawn_origins_ue[name]
        yaw = float(spec["agents"][name]["start"]["yaw_deg"])
        client.request(f"vset /object/{name}/location {ue_cm[0]} {ue_cm[1]} {ue_cm[2]}")
        set_body_yaw(client, name, yaw)
        client.request(f"vbp {name} set_cam 0 40 0 0 {cam_cfg['pitch_deg']:.1f} 90.0")
        if _parse_hit(client.request(f"vbp {name} get_hit")):
            raise RuntimeError(f"{name} hit obstacle during staging settle")

    cam_tokens = str(client.request("vget /cameras")).strip().split()
    cam_ids: dict[str, int] = {"overview": 0}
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
        client.request(f"vset /object/{name}/location {ue_cm[0]} {ue_cm[1]} {ue_cm[2]}")
        set_body_yaw(client, name, yaw)
        client.request(f"vbp {name} set_move 0 0 0 0")
    align_fpv(client, names, cam_ids, cam_cfg["pitch_deg"])
    return cam_ids


def read_observations(api, spec: dict, cam_ids: dict[str, int], stamp_ns: int, prev_pos_ned: dict, dt_s: float) -> dict:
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


def read_images_rgb(api, spec: dict, cam_ids: dict[str, int]) -> dict:
    images = {}
    for key in ("overview", *spec["names"]):
        cid = cam_ids[key]
        raw = api.client.request(f"vget /camera/{cid}/lit bmp", timeout=30)
        images[key] = cv2.cvtColor(api.decoder.decode_img(raw, "bmp", False), cv2.COLOR_BGR2RGB)
    return images


def run_episode(api, spec: dict, output: Path) -> None:
    plan = build_approach(spec)
    probe_scene_geometry(api, spec, plan, output)
    cameras = setup_scene(api, spec)
    names = spec["names"]
    scorer = FleetArrival(spec)
    step_ns = round(STEP * 1e9)
    staging = read_observations(api, spec, cameras, 0, {}, STEP)
    previous = {n: staging[n]["position_world_ned_m"] for n in names}
    step_wait(api.client)
    with EpisodeRecording(output, spec) as recording:
        for index in range(int((plan["total_duration_s"] + 2.0) * HZ)):
            stamp = (index + 1) * step_ns
            t_s = index * STEP
            agents = read_observations(api, spec, cameras, stamp, previous, STEP)
            previous = {n: a["position_world_ned_m"] for n, a in agents.items()}
            frame = {"frame": index, "simulation_timestamp_ns": stamp, "t_s": t_s, "agents": agents}
            scorer.observe(frame)
            recording.add(read_images_rgb(api, spec, cameras), frame, scorer)
            if index == 0 and not scorer.initial["pass"]:
                raise RuntimeError(f"Invalid initial staging. See first images and {output / 'metrics.json'}")
            if scorer.collisions or scorer.downwash_violations or scorer.min_agl < spec["criteria"]["min_agl_m"]:
                raise RuntimeError(f"Safety violation at {t_s:.2f}s. See {output / 'metrics.json'}")
            if scorer.hold_s >= spec["criteria"]["joint_hold_s"] + 0.5:
                break
            command_drones(api.client, spec, plan, agents, t_s)
            step_wait(api.client)


def main(default_spec: Path = HERE / "task_spec.json", default_port: int = 9201) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, required=True, help="Create this directory for the new episode.")
    parser.add_argument("--spec", type=Path, default=default_spec)
    parser.add_argument("--work-dir", type=Path, help="Create the isolated runtime under this path.")
    parser.add_argument("--runtime-dir", type=Path, default=DEFAULT_RUNTIME_DIR)
    parser.add_argument("--uz-packages", type=Path, default=DEFAULT_UZ_ROOT)
    parser.add_argument("--port", type=int, default=default_port)
    parser.add_argument("--graphics-adapter", type=int, default=0)
    parser.add_argument("--startup-timeout", type=float, default=180.0)
    add_fleet_options(parser)
    args = parser.parse_args()
    spec = configure_fleet(load_task_spec(args.spec), args.drone_count, args.formation)
    output = args.output_dir.resolve()
    output.mkdir(parents=True)
    work = args.work_dir.resolve() if args.work_dir else output / "runtime"
    with owned_unrealzoo_scene(
        map_name=spec["map"], runtime_dir=args.runtime_dir.resolve(), uz_packages=args.uz_packages.resolve(),
        work_dir=work, port=args.port, graphics_adapter=args.graphics_adapter, startup_timeout=args.startup_timeout,
    ) as api:
        run_episode(api, spec, output)
    print(f"{spec['task_id']} passed. Evidence at {output}", flush=True)


if __name__ == "__main__":
    main()
