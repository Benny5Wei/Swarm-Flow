"""Launch isolated UnrealZoo AncientRuins on assigned CFS GPU, probe clearance, execute L1-2 S2, and save deliverables."""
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

from controller import (
    HZ,
    STEP,
    STEP_TICKS,
    TOTAL_MOTION_S,
    DemoVideoWriter,
    command_drones,
    reference_pose,
    render_demo_frame,
)
from evaluator import (
    _derive_initial_formation,
    evaluate,
    frame_geometry,
    load_task_spec,
    ned_m_to_ue_cm,
    ue_cm_to_ned_m,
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


def euler_zyx_to_quat(roll_deg: float, pitch_deg: float, yaw_deg: float) -> list[float]:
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
    raise TimeoutError(f"UnrealZoo AncientRuins did not become ready within {timeout_s}s")


@contextmanager
def owned_unrealzoo_scene(
    *,
    map_name: str = "AncientRuins",
    runtime_dir: Path = DEFAULT_RUNTIME_DIR,
    uz_packages: Path = DEFAULT_UZ_ROOT,
    work_dir: Path = Path("/tmp/uz_l1a_l1_2_s2"),
    port: int = 9203,
    graphics_adapter: int = 3,
    startup_timeout: float = 180.0,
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
        f"[UnrealCV.Core]\nPort={port}\nWidth=1280\nHeight=720\nFOV=82\n"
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


def probe_scene_geometry(api, spec: dict) -> None:
    client = api.client
    client.request("vset /action/game/pause")

    pts = []
    for n in spec["names"]:
        for k in range(16):
            pts.append(reference_pose(spec, n, TOTAL_MOTION_S * k / 15.0)[0].tolist())

    pname = "ProbeClear"
    u0 = ned_m_to_ue_cm(pts[0])
    api.new_obj_fromPath(DRONE_ASSET_PATH, pname, [u0[0], u0[1], u0[2] + 2000.0], [0.0, 0.0, 0.0])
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
                raise RuntimeError(f"Retreat corridor obstructed in AncientRuins at NED {pt}")
    finally:
        client.request(f"vset /object/{pname}/destroy")
    print(f"Scene corridor probe OK ({len(pts)} waypoints unobstructed)", flush=True)


def setup_scene(api, spec: dict) -> dict[str, int]:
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
        client.request(f"vbp {name} set_random 0")
        client.request(f"vbp {name} set_interval 1000")
        client.request(f"vset /object/{name}/location {ue_cm[0]} {ue_cm[1]} {ue_cm[2]}")
        client.request(f"vset /object/{name}/rotation 0.0 {yaw:.2f} 0.0")
        client.request(f"vbp {name} set_phy 1")
        client.request(f"vbp {name} set_rotation {yaw - 180.0:.2f}")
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
        client.request(f"vbp {name} set_rotation {yaw - 180.0:.2f}")
        client.request(f"vset /object/{name}/rotation 0.0 {yaw:.2f} 0.0")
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

    for name in names:
        ue_cm = spawn_origins_ue[name]
        yaw = float(spec["agents"][name]["start"]["yaw_deg"])
        client.request(f"vset /object/{name}/location {ue_cm[0]} {ue_cm[1]} {ue_cm[2]}")
        client.request(f"vbp {name} set_rotation {yaw - 180.0:.2f}")
        client.request(f"vbp {name} set_move 0 0 0 0")

    for _ in range(2):
        step_wait(client, 2)
        for cid in cam_ids.values():
            client.request(f"vget /camera/{cid}/lit bmp", timeout=30)

    for name in names:
        ue_cm = spawn_origins_ue[name]
        yaw = float(spec["agents"][name]["start"]["yaw_deg"])
        cam_rot = _parse_floats(client.request(f"vget /camera/{cam_ids[name]}/rotation"), 3)
        cam_yaw_err = ((yaw - cam_rot[1] + 180.0) % 360.0) - 180.0
        if abs(cam_yaw_err) > 5.0:
            client.request(f"vbp {name} set_cam 0 40 0 0 {cam_cfg['pitch_deg']:.1f} {90.0 + cam_yaw_err:.2f}")
            step_wait(client, 2)
            client.request(f"vget /camera/{cam_ids[name]}/lit bmp", timeout=30)
        client.request(f"vset /object/{name}/location {ue_cm[0]} {ue_cm[1]} {ue_cm[2]}")
        client.request(f"vbp {name} set_rotation {yaw - 180.0:.2f}")
        client.request(f"vbp {name} set_move 0 0 0 0")
    step_wait(client, 2)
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


def read_images_bgr(api, spec: dict, cam_ids: dict[str, int]) -> dict:
    images = {}
    for key in ("overview", *spec["names"]):
        cid = cam_ids[key]
        raw = api.client.request(f"vget /camera/{cid}/lit bmp", timeout=30)
        images[key] = api.decoder.decode_img(raw, "bmp", False)
    return images


def run_episode(api, spec: dict, output_dir: Path) -> dict:
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    probe_scene_geometry(api, spec)
    cam_ids = setup_scene(api, spec)

    c = spec["criteria"]
    names = list(spec["names"])
    target_2d = spec["target"]["target_2d_ned_m"]
    target_delta = spec["parameters"]["retreat_increment_m"]

    frames = []
    milestones = {}
    trails_xy = {n: [] for n in names}
    hold_start_s = None
    prev_pos_ned = {}
    d0_live = None
    u_retreat_live = None
    ref_agl_m = None
    ref_slots_body = None
    ref_edges = None

    zero_ns = 1_000_000_000_000
    step_ns = round(STEP * 1e9)
    max_frames = int((TOTAL_MOTION_S + 2.0) * HZ)

    video_path = output_dir / "demo_video.mp4"
    writer = DemoVideoWriter(video_path, width=1920, height=1080, nominal_hz=HZ)
    try:
        for index in range(max_frames):
            stamp_ns = zero_ns + index * step_ns
            t_s = index * STEP
            agents = read_observations(api, spec, cam_ids, stamp_ns, prev_pos_ned, STEP)
            prev_pos_ned = {n: list(agents[n]["position_world_ned_m"]) for n in names}
            for n in names:
                trails_xy[n].append(agents[n]["position_world_ned_m"][:2])
            images_bgr = read_images_bgr(api, spec, cam_ids)

            for n in names:
                if agents[n]["collision"]:
                    raise RuntimeError(f"Collision reported for {n} at t={t_s:.2f}s")

            if index == 0:
                pos0 = {n: agents[n]["position_world_ned_m"] for n in names}
                c0_xy = [sum(pos0[n][k] for n in names) / len(names) for k in range(2)]
                d0_live = math.hypot(c0_xy[0] - target_2d[0], c0_xy[1] - target_2d[1])
                u_retreat_live = [(c0_xy[0] - target_2d[0]) / d0_live, (c0_xy[1] - target_2d[1]) / d0_live]
                ref_agl_m, ref_slots_body, ref_edges = _derive_initial_formation(spec, agents)

            geom = frame_geometry(
                spec,
                agents,
                initial_dist_m=d0_live,
                retreat_unit_xy=u_retreat_live,
                ref_agl_m=ref_agl_m,
                ref_slots_body=ref_slots_body,
                ref_edges=ref_edges,
            )

            if index == 0:
                milestones["initial_formation"] = {"frame": 0, "t_s": 0.0}
                print(f"Reached initial_formation at t={t_s:.2f}s", flush=True)

            axis_ok = (
                geom["cross_track_error_m"] <= c["max_cross_track_error_m"]
                and geom["max_agl_error_m"] <= c["max_alt_error_m"]
                and geom["axis_deviation_3d_m"] <= c["max_axis_deviation_3d_m"]
            )
            form_ok = (
                geom["max_slot_error_m"] <= c["max_slot_error_m"]
                and geom["max_spacing_error_m"] <= c["max_spacing_error_m"]
                and geom["max_heading_error_deg"] <= c["heading_error_deg"]
            )
            dist_reached = (
                abs(geom["retreat_increment_m"] - target_delta) <= c["retreat_dist_error_m"]
                and abs(geom["retreat_along_axis_m"] - target_delta) <= c["retreat_dist_error_m"]
            )

            if "initial_formation" in milestones and "radial_retreat_progress" not in milestones:
                if geom["retreat_along_axis_m"] >= c["progress_halfway_m"] and axis_ok and form_ok:
                    milestones["radial_retreat_progress"] = {"frame": index, "t_s": t_s}
                    print(f"Reached radial_retreat_progress at t={t_s:.2f}s", flush=True)

            if "radial_retreat_progress" in milestones and "retreat_distance_reached" not in milestones:
                if dist_reached and axis_ok and form_ok:
                    milestones["retreat_distance_reached"] = {"frame": index, "t_s": t_s}
                    print(f"Reached retreat_distance_reached at t={t_s:.2f}s", flush=True)

            hold_s = 0.0
            if "retreat_distance_reached" in milestones and dist_reached and axis_ok and form_ok and geom["max_speed_mps"] <= c["max_hold_speed_mps"]:
                if hold_start_s is None:
                    hold_start_s = t_s
                hold_s = t_s - hold_start_s
                if "terminal_retreat_hold" not in milestones and hold_s >= c["joint_hold_s"]:
                    milestones["terminal_retreat_hold"] = {"frame": index, "t_s": t_s}
                    print(f"Reached terminal_retreat_hold at t={t_s:.2f}s", flush=True)
            else:
                hold_start_s = None

            demo_bgr = render_demo_frame(
                images_bgr,
                spec,
                agents,
                t_s,
                milestones,
                geom=geom,
                hold_s=hold_s,
                trails_xy=trails_xy,
            )
            writer.add_bgr(demo_bgr, stamp_ns, zero_ns)

            command_drones(api.client, spec, agents, t_s)
            frames.append({"frame": index, "simulation_timestamp_ns": stamp_ns, "t_s": t_s, "agents": agents})

            if index % 25 == 0:
                print(
                    f"Frame {index:3d}  t={t_s:5.2f}s  milestones={len(milestones)}/4  "
                    f"retreat={geom['retreat_increment_m']:+5.2f}m  spd={geom['max_speed_mps']:4.2f}m/s",
                    flush=True,
                )

            if "terminal_retreat_hold" in milestones and hold_s >= c["joint_hold_s"] + 0.5:
                break
            step_wait(api.client, STEP_TICKS)
    finally:
        writer.close()

    traj_payload = {
        "task_id": spec["task_id"],
        "parent_task_id": spec["parent_task_id"],
        "variant_id": spec["variant_id"],
        "scene_slot": spec["scene_slot"],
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
    print(
        f"{spec['task_id']} PASS: {len(frames)} frames, duration={result['duration_s']:.2f}s, "
        f"retreat={result['final_retreat_increment_m']:.2f}m, hold={result['joint_terminal_hold_s']:.2f}s, "
        f"min_sep={result['min_separation_m']:.2f}m",
        flush=True,
    )
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_BENCH_DIR)
    parser.add_argument("--spec", type=Path, default=DEFAULT_BENCH_DIR / "task_spec.json")
    parser.add_argument("--work-dir", type=Path, default=Path("/tmp/uz_l1a_l1_2_s2"))
    parser.add_argument("--runtime-dir", type=Path, default=DEFAULT_RUNTIME_DIR)
    parser.add_argument("--uz-packages", type=Path, default=DEFAULT_UZ_ROOT)
    parser.add_argument("--port", type=int, default=9203)
    parser.add_argument("--graphics-adapter", type=int, default=3)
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
