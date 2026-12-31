"""Launch isolated UnrealZoo PostSoviet_Village on CFS GPU, record L1-3b S2, evaluate, and export deliverables."""
from __future__ import annotations

import argparse
from contextlib import contextmanager
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time

import av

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
    command_fleet,
    overview_camera_spec,
    reference_pose,
    render_demo_frame,
    step_wait,
)
from evaluator import (
    euler_zyx_to_quat,
    evaluate,
    expected_slot_positions,
    frame_metrics,
    load_frames,
    load_task_spec,
    ned_m_to_ue_cm,
    ue_cm_to_ned_m,
    wrap,
    write_json,
)

HERE = Path(__file__).resolve().parent
DEFAULT_UZ_ROOT = HERE.parents[5] / "downloads" / "unrealzoo"
DEFAULT_RUNTIME_DIR = DEFAULT_UZ_ROOT / "UnrealZoo_UE5_7_Linux_v3.1.5"
VULKAN_DEPS_CANDIDATES = (
    "/opt/env_isaacsim51/lib/python3.11/site-packages/isaacsim/extscache/omni.gpu_foundation-0.0.0+69cbf6ad.lx64.r.cp311/bin/deps",
    "/usr/local/lib/python3.11/dist-packages/isaacsim/extscache/omni.gpu_foundation-0.0.0+69cbf6ad.lx64.r.cp311/bin/deps",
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
    raise TimeoutError(f"UnrealZoo PostSoviet_Village did not become ready within {timeout_s}s")


@contextmanager
def owned_unrealzoo_scene(
    *,
    runtime_dir: Path = DEFAULT_RUNTIME_DIR,
    uz_packages: Path = DEFAULT_UZ_ROOT,
    work_dir: Path = Path("/tmp/uz_l1b_l1_3b_sv"),
    port: int = 9211,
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
        "PostSoviet_Village",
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
    print(f"Launching UnrealZoo PostSoviet_Village on port={port}, gpu={graphics_adapter} in {work_dir}", flush=True)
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


def verify_mp4_stream(mp4_path: Path, expected_frames: int, expected_size: tuple[int, int]) -> None:
    count = 0
    with av.open(str(mp4_path)) as container:
        for frame in container.decode(video=0):
            if (frame.width, frame.height) != expected_size:
                raise RuntimeError(f"{mp4_path}: unexpected resolution {(frame.width, frame.height)}")
            count += 1
    if count != expected_frames:
        raise RuntimeError(f"{mp4_path}: expected {expected_frames} frames, decoded {count}")


def setup_scene(api, spec: dict) -> dict[str, int]:
    client = api.client
    client.request("vset /action/game/pause")
    for cvar in ("r.BloomQuality 0", "r.MotionBlurQuality 0", "r.DepthOfFieldQuality 0", "r.LensFlareQuality 0"):
        client.request(f"vrun {cvar}")

    ov_spec = overview_camera_spec(spec)
    ex, ey, ez = ned_m_to_ue_cm(ov_spec["position_world_ned_m"])
    client.request(f"vset /camera/0/location {ex} {ey} {ez}")
    client.request(f"vset /camera/0/rotation {ov_spec['pitch_deg']:.3f} {ov_spec['yaw_deg']:.3f} 0.0")
    client.request(f"vset /camera/0/fov {ov_spec['hfov_deg']}")

    names = list(spec["names"])
    start_slots = expected_slot_positions(spec, float(spec["orbit"]["start_az_ned_deg"]))
    yaw = float(spec["formation"]["fixed_yaw_deg"])
    cam_cfg = spec["camera_mount"]

    for idx, name in enumerate(names):
        ue_cm = ned_m_to_ue_cm(start_slots[name])
        tmp_ue = [ue_cm[0], ue_cm[1], ue_cm[2] + 1500.0 + 400.0 * idx]
        api.new_obj_fromPath(DRONE_ASSET_PATH, name, tmp_ue, [0.0, yaw, 0.0])
        client.request(f"vset /object/{name}/scale 0.1 0.1 0.1")
        client.request(f"vset /object/{name}/location {ue_cm[0]} {ue_cm[1]} {ue_cm[2]}")
        client.request(f"vset /object/{name}/rotation 0.0 {yaw:.2f} 0.0")
        client.request(f"vbp {name} set_phy 1")
        client.request(f"vbp {name} set_random 0")
        client.request(f"vbp {name} set_interval 1000")
        col_res = json.loads(client.request(f"vbp {name} nav_update_collision"))
        if float(col_res.get("ReturnValue", -1)) <= 0:
            raise RuntimeError(f"Invalid collision radius for {name}: {col_res}")
        client.request(f"vbp {name} set_move 0 0 0 0")
        client.request(f"vbp {name} set_app {idx % 3}")

    for _ in range(6):
        step_wait(client, STEP_TICKS)

    for name in names:
        ue_cm = ned_m_to_ue_cm(start_slots[name])
        client.request(f"vset /object/{name}/location {ue_cm[0]} {ue_cm[1]} {ue_cm[2]}")
        client.request(f"vset /object/{name}/rotation 0.0 {yaw:.2f} 0.0")
        client.request(f"vbp {name} set_cam 0 40 0 0 {cam_cfg['pitch_deg']:.1f} 90.0")
        if _parse_hit(client.request(f"vbp {name} get_hit")):
            raise RuntimeError(f"{name} hit obstacle during staging settle at {start_slots[name]}")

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
        ue_cm = ned_m_to_ue_cm(start_slots[name])
        cam_rot = _parse_floats(client.request(f"vget /camera/{cam_ids[name]}/rotation"), 3)
        cam_yaw_err = wrap(yaw - cam_rot[1])
        if abs(cam_yaw_err) > 5.0:
            client.request(f"vbp {name} set_cam 0 40 0 0 {cam_cfg['pitch_deg']:.1f} {90.0 + cam_yaw_err:.2f}")
            step_wait(client, 1)
            client.request(f"vget /camera/{cam_ids[name]}/lit bmp", timeout=30)
        client.request(f"vset /object/{name}/location {ue_cm[0]} {ue_cm[1]} {ue_cm[2]}")
        client.request(f"vset /object/{name}/rotation 0.0 {yaw:.2f} 0.0")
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


def record_episode(api, spec: dict, output_dir: Path) -> tuple[list[dict], dict]:
    output_dir.mkdir(parents=True, exist_ok=True)
    cam_ids = setup_scene(api, spec)

    names = list(spec["names"])
    c = spec["criteria"]
    phase_order = list(spec["phase_order"])
    direction_sign = 1.0 if spec["orbit"]["direction"] == "clockwise" else -1.0

    frames = []
    reached_phases = {}
    phase_idx = 0
    prev_az = None
    cum_orbit_deg = 0.0
    cum_reverse_deg = 0.0
    hold_since = None
    prev_pos_ned = {}
    trails_xy = {n: [] for n in names}

    zero_ns = 1_000_000_000_000
    step_ns = round(STEP * 1e9)
    max_frames = int((TOTAL_MOTION_S + 3.0) * HZ)

    video_path = output_dir / "demo_video.mp4"
    writer = DemoVideoWriter(video_path, width=DEMO_W, height=DEMO_H, nominal_hz=HZ)
    try:
        for idx in range(max_frames):
            stamp_ns = zero_ns + idx * step_ns
            t = idx * STEP
            agents = read_observations(api, spec, cam_ids, stamp_ns, prev_pos_ned, STEP)
            prev_pos_ned = {n: list(agents[n]["position_world_ned_m"]) for n in names}
            for n in names:
                trails_xy[n].append(agents[n]["position_world_ned_m"][:2])
                if agents[n]["collision"] and (c["default_ground_z_ned_m"] - agents[n]["position_world_ned_m"][2]) > c["ground_contact_margin_m"]:
                    raise RuntimeError(f"Airborne collision for {n} at t={t:.2f}s")

            images_bgr = read_images_bgr(api, spec, cam_ids)
            fm = frame_metrics(spec, agents)

            az = fm["centroid_azimuth_deg"]
            if prev_az is not None:
                step_signed = direction_sign * wrap(az - prev_az)
                cum_orbit_deg += step_signed
                if step_signed < 0.0:
                    cum_reverse_deg += -step_signed
            prev_az = az

            geom_ok = (
                fm["radial_error_m"] <= c["max_radial_error_m"]
                and fm["max_slot_error_m"] <= c["max_slot_error_m"]
                and fm["max_z_error_m"] <= c["max_altitude_error_m"]
                and fm["max_heading_error_deg"] <= c["max_heading_error_deg"]
            )
            if idx == 0:
                if not (geom_ok and fm["max_speed_mps"] <= c["start_speed_mps"]):
                    raise RuntimeError(f"Initial formation rejected: {fm}")
                reached_phases["initial_formation_ready"] = {"frame": idx, "t_s": t}
                phase_idx = 1

            for ms, thresh in (("orbit_45deg", 0.5 * c["min_orbit_angle_deg"]), ("orbit_90deg", c["min_orbit_angle_deg"])):
                if phase_idx < len(phase_order) and phase_order[phase_idx] == ms and cum_orbit_deg >= thresh - 1e-6 and geom_ok:
                    reached_phases[ms] = {"frame": idx, "t_s": t}
                    phase_idx += 1

            terminal_ok = (
                cum_orbit_deg >= c["min_orbit_angle_deg"] - 1e-6
                and geom_ok
                and fm["max_speed_mps"] <= c["max_hold_speed_mps"]
            )
            if phase_idx == 3 and terminal_ok:
                reached_phases["terminal_hover_hold"] = {"frame": idx, "t_s": t}
                phase_idx = 4
            hold_since = (hold_since if hold_since is not None else t) if (phase_idx == 4 and terminal_ok) else None
            hold_s = (t - hold_since) if hold_since is not None else 0.0

            demo_bgr = render_demo_frame(
                images_bgr,
                spec,
                agents,
                t,
                reached_phases,
                cum_orbit_deg=cum_orbit_deg,
                cum_reverse_deg=cum_reverse_deg,
                hold_s=hold_s,
                trails_xy=trails_xy,
            )
            writer.add_bgr(demo_bgr, stamp_ns, zero_ns)

            command_fleet(api.client, spec, agents, t)
            frames.append({"frame": idx, "simulation_timestamp_ns": stamp_ns, "t_s": t, "agents": agents})
            if idx % 30 == 0:
                print(
                    f"Frame {idx:3d}  t={t:5.2f}s  orbit={cum_orbit_deg:5.1f}d  "
                    f"r_err={fm['radial_error_m']:.3f}m  slot_err={fm['max_slot_error_m']:.3f}m",
                    flush=True,
                )
            if phase_idx == len(phase_order) and hold_since is not None and hold_s >= c["min_hold_duration_s"] + 0.40:
                break
            step_wait(api.client, STEP_TICKS)
    finally:
        writer.close()

    metrics = evaluate(spec, frames)
    if not metrics["success"]:
        raise RuntimeError(f"Episode failed evaluation: {json.dumps(metrics, ensure_ascii=False)}")
    write_json(output_dir / "metrics.json", metrics)
    write_json(output_dir / "trajectory.json", {
        "task_id": spec["task_id"],
        "task_slug": spec["task_slug"],
        "scene_id": spec["scene_id"],
        "map": spec["map"],
        "hz": HZ,
        "frames": frames,
    })
    verify_mp4_stream(video_path, len(frames), (DEMO_W, DEMO_H))
    return frames, metrics


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=HERE)
    parser.add_argument("--spec", type=Path, default=HERE / "task_spec.json")
    parser.add_argument("--work-dir", type=Path, default=Path("/tmp/uz_l1b_l1_3b_sv"))
    parser.add_argument("--port", type=int, default=9211)
    parser.add_argument("--graphics-adapter", type=int, default=3)
    parser.add_argument("--startup-timeout", type=float, default=180.0)
    parser.add_argument("--offline-verify", action="store_true")
    parser.add_argument("--keep-work", action="store_true")
    args = parser.parse_args()

    spec = load_task_spec(args.spec)
    if args.offline_verify:
        frames = load_frames(args.output_dir / "trajectory.json")
        metrics = evaluate(spec, frames)
        verify_mp4_stream(args.output_dir / "demo_video.mp4", len(frames), (DEMO_W, DEMO_H))
        print(json.dumps({"offline_verify": True, "metrics": metrics}, ensure_ascii=False, indent=2))
        sys.exit(0 if metrics["success"] else 1)

    try:
        with owned_unrealzoo_scene(
            work_dir=args.work_dir,
            port=args.port,
            graphics_adapter=args.graphics_adapter,
            startup_timeout=args.startup_timeout,
        ) as api:
            _, metrics = record_episode(api, spec, args.output_dir)
            print(
                f"L1-3b S2 PASS: frames={metrics['frames']}, orbit={metrics['net_orbit_angle_deg']:.2f}deg, "
                f"slot_err={metrics['max_slot_error_m']:.3f}m",
                flush=True,
            )
    finally:
        if not args.keep_work and args.work_dir.exists():
            shutil.rmtree(args.work_dir, ignore_errors=True)


if __name__ == "__main__":
    main()
