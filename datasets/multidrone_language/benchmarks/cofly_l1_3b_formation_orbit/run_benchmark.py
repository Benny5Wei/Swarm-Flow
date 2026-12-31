"""Launch isolated Coast.umap UE 5.8.3 instance, record L1-3b, evaluate, and export deliverables."""
from __future__ import annotations

import argparse
from contextlib import ExitStack, contextmanager
import json
import math
import os
from pathlib import Path
import shutil
import socket
import subprocess
import sys
import tempfile
import time
import uuid

import av
import cosysairsim as air

HERE = Path(__file__).resolve().parent
DATA = HERE.parents[1]
sys.path.insert(0, str(DATA / "service"))
from landmark_framing import wrap  # noqa: E402
from runtime import SCENES, VideoSink, launch_args_for, settings_for  # noqa: E402

from controller import (
    HZ,
    STEP,
    STREAM_SIZES,
    TOTAL_MOTION_S,
    command_fleet,
    prepare_lighting,
    probe_coast_site,
    read_images,
    read_observations,
    render_demo_frame,
    setup_cameras,
)
from evaluator import evaluate, expected_slot_positions, frame_metrics, load_frames, load_task_spec, write_json


@contextmanager
def owned_coast_scene(
    spec: dict,
    work: Path,
    *,
    graphics_adapter: int = 0,
    port: int = 41591,
    saved_dir_suffix: str = "cofly_l1_3b",
    startup_timeout: int = 1800,
    rpc_timeout: int = 300,
    settle_seconds: float = 3.0,
):
    """Start an isolated Coast UE 5.8.3 process and guarantee clean teardown."""
    scene = SCENES["coast"]
    names = list(spec["names"])
    start_slots = expected_slot_positions(spec, float(spec["orbit"]["start_az_ned_deg"]))
    fixed_yaw = float(spec["formation"]["fixed_yaw_deg"])
    req = {
        "scene_id": "coast",
        "capture": {},
        "initial_state": {"mode": "airborne_formation", "heading_degrees": fixed_yaw},
        "spawn_positions_ned_m": [
            {"vehicle_name": n, **dict(zip("xyz", start_slots[n]))}
            for n in names
        ],
    }
    settings = settings_for(req, {n: fixed_yaw for n in names})
    settings["SettingsVersion"] = 1.2
    settings.update(ApiServerPort=port, BenchmarkInstance=uuid.uuid4().hex)
    for vehicle in settings["Vehicles"].values():
        vehicle.pop("Sensors", None)
    settings_path = work / "airsim-settings.json"
    write_json(settings_path, settings)

    args = launch_args_for(scene, settings_path, work / "ue.log", capture=req["capture"])
    args = ["-RenderOffScreen" if a == "-RenderOffscreen" else a for a in args]
    args.extend(["-Multiprocess", "-unattended", f"-saveddirsuffix={saved_dir_suffix}", f"-graphicsadapter={graphics_adapter}"])
    print(f"Launching Coast UE 5.8.3 on port {port} GPU {graphics_adapter} suffix={saved_dir_suffix}", flush=True)
    with (work / "launcher.log").open("wb") as log:
        game = subprocess.Popen(args, stdout=log, stderr=subprocess.STDOUT)
    client = None
    try:
        deadline = time.monotonic() + startup_timeout
        while time.monotonic() < deadline:
            if game.poll() is not None:
                raise RuntimeError(f"Coast UE exited with {game.returncode}. See {work / 'ue.log'}")
            try:
                with socket.create_connection(("127.0.0.1", port), timeout=0.5):
                    break
            except OSError:
                time.sleep(0.5)
        else:
            raise TimeoutError(f"Coast UE RPC timed out after {startup_timeout}s")

        client = air.MultirotorClient(ip="127.0.0.1", port=port, timeout_value=rpc_timeout)
        if json.loads(client.getSettingsString()).get("BenchmarkInstance") != settings["BenchmarkInstance"]:
            raise RuntimeError("Connected to unexpected UE instance")
        if set(client.listVehicles()) != set(names):
            raise RuntimeError(f"Expected vehicles {names}, got {client.listVehicles()}")
        client.simPause(True)
        time.sleep(settle_seconds)
        yield client, start_slots
    finally:
        if client is not None:
            try:
                client.client.close()
            except Exception:
                pass
        if game.poll() is None:
            game.terminate()
            try:
                game.wait(timeout=30)
            except subprocess.TimeoutExpired:
                game.kill()
                game.wait()


def transcode_faststart(src_mp4: Path, dst_mp4: Path) -> None:
    """Encode crisp 1080p yuv420p H.264 MP4 with +faststart moov atom at front."""
    cmd = [
        "ffmpeg", "-y", "-i", str(src_mp4),
        "-c:v", "libx264", "-crf", "19", "-preset", "medium",
        "-pix_fmt", "yuv420p", "-movflags", "+faststart",
        str(dst_mp4),
    ]
    subprocess.run(cmd, check=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE)


def verify_mp4_stream(mp4_path: Path, expected_frames: int, expected_size: tuple[int, int]) -> None:
    """Decode and verify MP4 frame count and resolution via PyAV."""
    count = 0
    with av.open(str(mp4_path)) as container:
        for frame in container.decode(video=0):
            if (frame.width, frame.height) != expected_size:
                raise RuntimeError(f"{mp4_path}: unexpected resolution {(frame.width, frame.height)}")
            count += 1
    if count != expected_frames:
        raise RuntimeError(f"{mp4_path}: expected {expected_frames} frames, decoded {count}")


def record_episode(client: air.MultirotorClient, spec: dict, work: Path, spawn_origins: dict) -> tuple[list[dict], dict]:
    """Run synchronized closed-loop recording and return frames + metrics."""
    episode = work / "episode"
    episode.mkdir(parents=True, exist_ok=True)
    client.simPause(True)
    client.reset()
    client.simPause(True)
    prepare_lighting(client)

    names = list(spec["names"])
    for n in names:
        client.enableApiControl(True, vehicle_name=n)
        if not client.armDisarm(True, vehicle_name=n):
            raise RuntimeError(f"Failed to arm {n}")

    capture, overview = setup_cameras(client, spec, spawn_origins)
    write_json(episode / "overview-camera.json", overview)
    for step in range(20):
        stamp, agents = read_observations(client, spec, spawn_origins)
        command_fleet(client, spec, agents, 0.0)
        if step in (0, 10, 19):
            read_images(capture, spec, spawn_origins, agents, stamp)
        client.simContinueForTime(STEP)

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
    trails_xy = {n: [] for n in names}
    max_frames = int((TOTAL_MOTION_S + 2.0) * HZ)

    with ExitStack() as stack:
        sinks = {}
        for s_name, size in STREAM_SIZES.items():
            sinks[s_name] = VideoSink(episode / "video" / s_name, *size, nominal_hz=HZ)
            stack.callback(sinks[s_name].close)

        for idx in range(max_frames):
            stamp, agents = read_observations(client, spec, spawn_origins)
            if not frames:
                zero = stamp
            t = (stamp - zero) / 1e9
            images = read_images(capture, spec, spawn_origins, agents, stamp)
            fm = frame_metrics(spec, agents)
            for n in names:
                trails_xy[n].append(agents[n]["position_world_ned_m"][:2])
                if agents[n]["collision"] and (c["default_ground_z_ned_m"] - agents[n]["position_world_ned_m"][2]) > c["ground_contact_margin_m"]:
                    raise RuntimeError(f"Airborne collision for {n} at t={t:.2f}s: {agents[n]}")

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
                    raise RuntimeError(f"Initial formation staging rejected: {fm}")
                reached_phases["initial_formation_ready"] = {"frame": idx, "t_s": t}
                phase_idx = 1

            for ms, thresh in (("orbit_45deg", 45.0), ("orbit_90deg", 90.0)):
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

            images["demo"] = render_demo_frame(
                images, spec, agents, t, reached_phases,
                cum_orbit_deg=cum_orbit_deg, cum_reverse_deg=cum_reverse_deg,
                hold_s=hold_s, trails_xy=trails_xy,
            )
            for s_name, img in images.items():
                sinks[s_name].add(img.tobytes(), stamp, zero, raw_rgb=True)

            command_fleet(client, spec, agents, t)
            frames.append({"frame": idx, "simulation_timestamp_ns": stamp, "t_s": t, "agents": agents})
            if idx % 40 == 0:
                print(
                    f"Frame {idx:3d}  t={t:5.2f}s  orbit={cum_orbit_deg:5.1f}d  "
                    f"backtrack={cum_reverse_deg:.3f}d  r_err={fm['radial_error_m']:.3f}m  "
                    f"slot_err={fm['max_slot_error_m']:.3f}m",
                    flush=True,
                )
            if phase_idx == len(phase_order) and hold_since is not None and hold_s >= c["min_hold_duration_s"] + 0.30:
                break
            client.simContinueForTime(STEP)

    metrics = evaluate(spec, frames)
    if not metrics["success"]:
        write_json(episode / "failed_metrics.json", metrics)
        raise RuntimeError(
            f"Episode failed evaluation: checks={metrics['checks']} "
            f"orbit={metrics['net_orbit_angle_deg']:.3f} "
            f"backtrack={metrics['cum_reverse_backtrack_deg']:.3f} "
            f"drawdown={metrics['max_drawdown_deg']:.3f}"
        )
    return frames, metrics


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--graphics-adapter", type=int, default=0)
    parser.add_argument("--port", type=int, default=41591)
    parser.add_argument("--saveddirsuffix", default="cofly_l1_3b")
    parser.add_argument("--startup-timeout", type=int, default=1800)
    parser.add_argument("--rpc-timeout", type=int, default=300)
    parser.add_argument("--offline-verify", action="store_true", help="Re-evaluate existing trajectory.json and demo_video.mp4")
    parser.add_argument("--keep-work", action="store_true")
    args = parser.parse_args()

    spec = load_task_spec()
    if args.offline_verify:
        frames = load_frames(HERE / "trajectory.json")
        metrics = evaluate(spec, frames)
        verify_mp4_stream(HERE / "demo_video.mp4", len(frames), (1920, 1080))
        print(json.dumps({"offline_verify": True, "metrics": metrics}, ensure_ascii=False, indent=2))
        sys.exit(0 if metrics["success"] else 1)

    work = Path(tempfile.mkdtemp(prefix="cofly-l1-3b-"))
    try:
        with owned_coast_scene(
            spec, work,
            graphics_adapter=args.graphics_adapter,
            port=args.port,
            saved_dir_suffix=args.saveddirsuffix,
            startup_timeout=args.startup_timeout,
            rpc_timeout=args.rpc_timeout,
        ) as (client, spawn_origins):
            probe_res = probe_coast_site(client, spec, work)
            print(f"Coast lighthouse probe OK: {probe_res['finial_probe']}", flush=True)
            frames, metrics = record_episode(client, spec, work, spawn_origins)

        write_json(HERE / "metrics.json", metrics)
        write_json(HERE / "trajectory.json", {
            "task_id": spec["task_id"],
            "task_slug": spec["task_slug"],
            "scene": spec["scene"],
            "target": spec["target"],
            "names": spec["names"],
            "frames": frames,
        })
        raw_demo = work / "episode" / "video" / "demo" / "video.mp4"
        transcode_faststart(raw_demo, HERE / "demo_video.mp4")
        verify_mp4_stream(HERE / "demo_video.mp4", len(frames), (1920, 1080))
        print(
            f"L1-3b PASS: frames={len(frames)}, orbit={metrics['net_orbit_angle_deg']:.2f}deg, "
            f"backtrack={metrics['cum_reverse_backtrack_deg']:.3f}deg, "
            f"r_err={metrics['max_radial_error_m']:.3f}m, slot_err={metrics['max_slot_error_m']:.3f}m",
            flush=True,
        )
    finally:
        if not args.keep_work and work.exists():
            shutil.rmtree(work, ignore_errors=True)


if __name__ == "__main__":
    main()
