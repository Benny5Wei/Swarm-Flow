"""Launch CitySample UE 5.8.3 on CFS GPU, verify street clock orbit clearance, and record L1-3b S3."""
from __future__ import annotations

import argparse
from contextlib import contextmanager
import json
import math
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
import cv2
from msgpackrpc.error import TransportError

HERE = Path(__file__).resolve().parent
DATA = HERE.parents[3]
sys.path.insert(0, str(DATA / "service"))
from capture_streaming import wait_ready  # noqa: E402
from landmark_framing import wrap  # noqa: E402
from runtime import SCENES, launch_args_for, settings_for  # noqa: E402

from controller import (
    DEMO_H,
    DEMO_W,
    HZ,
    STEP,
    TOTAL_MOTION_S,
    DemoVideoWriter,
    command_fleet,
    configure_fleet,
    prepare_lighting,
    probe_citysample_site,
    read_images,
    read_observations,
    render_demo_frame,
    setup_cameras,
)
from evaluator import evaluate, expected_slot_positions, frame_metrics, load_frames, load_task_spec, write_json


@contextmanager
def owned_citysample_scene(
    spec: dict,
    work: Path,
    *,
    graphics_adapter: int = 4,
    port: int = 41712,
    saved_dir_suffix: str = "cofly_l1b_l1_3b_cs",
    startup_timeout: int = 1800,
    streaming_timeout: float = 180.0,
    rpc_timeout: int = 300,
    settle_seconds: float = 15.0,
):
    scene = SCENES["citysample"]
    names = list(spec["names"])
    start_slots = expected_slot_positions(spec, float(spec["orbit"]["start_az_ned_deg"]))
    fixed_yaw = float(spec["formation"]["fixed_yaw_deg"])
    req = {
        "scene_id": "citysample",
        "capture": {},
        "initial_state": {"mode": "airborne_formation", "heading_degrees": fixed_yaw},
        "spawn_positions_ned_m": [
            {"vehicle_name": n, **dict(zip("xyz", start_slots[n]))}
            for n in names
        ],
    }
    settings = settings_for(req, {n: fixed_yaw for n in names})
    token = uuid.uuid4().hex
    settings.update(ApiServerPort=port, BenchmarkInstance=token)
    for vehicle in settings["Vehicles"].values():
        vehicle.pop("Sensors", None)
    settings_path = work / "airsim-settings.json"
    write_json(settings_path, settings)

    streaming = work / "streaming-request.json"
    t2d = spec["target"]["target_2d_ned_m"]
    write_json(streaming, {
        "schema": "capture-region-streaming-v1",
        "nonce": token,
        "result_path": str(work / "streaming-response.json"),
        "radius_m": 150.0,
        "center_world_ned_m": [t2d[0], t2d[1], 4.89],
    })

    args = launch_args_for(scene, settings_path, work / "ue.log", capture=req["capture"], streaming_request=streaming)
    args.extend(["-Multiprocess", "-unattended", "-NoAsyncLoadingThread",
                 f"-saveddirsuffix={saved_dir_suffix}", f"-graphicsadapter={graphics_adapter}"])
    print(f"Launching CitySample UE 5.8.3 on port={port} GPU={graphics_adapter} suffix={saved_dir_suffix}", flush=True)
    with (work / "launcher.log").open("wb") as log:
        game = subprocess.Popen(args, stdout=log, stderr=subprocess.STDOUT)
    client = None
    try:
        deadline = time.monotonic() + startup_timeout
        while time.monotonic() < deadline:
            if game.poll() is not None:
                raise RuntimeError(f"CitySample UE exited with {game.returncode}. See {work / 'ue.log'}")
            try:
                with socket.create_connection(("127.0.0.1", port), timeout=0.5):
                    pass
            except OSError:
                time.sleep(0.5)
                continue
            client = air.MultirotorClient(ip="127.0.0.1", port=port, timeout_value=rpc_timeout)
            try:
                instance_settings = json.loads(client.getSettingsString())
            except TransportError:
                client.client.close()
                client = None
                time.sleep(0.5)
                continue
            break
        else:
            raise TimeoutError(f"CitySample UE RPC timed out after {startup_timeout}s")

        if instance_settings.get("BenchmarkInstance") != token:
            raise RuntimeError("Connected to unexpected UE instance")
        if set(client.listVehicles()) != set(names):
            raise RuntimeError(f"Expected vehicles {names}, got {client.listVehicles()}")
        client.simPause(True)
        loaded = wait_ready(streaming, game, timeout=streaming_timeout)
        time.sleep(settle_seconds)
        yield client, start_slots, loaded["coordinate_frame"]["origin_ue_cm"]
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


def verify_mp4_stream(mp4_path: Path, expected_frames: int, expected_size: tuple[int, int]) -> None:
    count = 0
    with av.open(str(mp4_path)) as container:
        for frame in container.decode(video=0):
            if (frame.width, frame.height) != expected_size:
                raise RuntimeError(f"{mp4_path}: unexpected resolution {(frame.width, frame.height)}")
            count += 1
    if count != expected_frames:
        raise RuntimeError(f"{mp4_path}: expected {expected_frames} frames, decoded {count}")


def record_episode(client: air.MultirotorClient, spec: dict, work: Path, spawn_origins: dict, output_dir: Path) -> tuple[list[dict], dict]:
    output_dir.mkdir(parents=True, exist_ok=True)
    client.simPause(True)
    client.reset()
    client.simPause(True)
    prepare_lighting(client)

    names = list(spec["names"])
    for n in names:
        client.enableApiControl(True, vehicle_name=n)
        if not client.armDisarm(True, vehicle_name=n):
            raise RuntimeError(f"Failed to arm {n}")

    capture, _ = setup_cameras(client, spec, spawn_origins)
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
    max_frames = int((TOTAL_MOTION_S + 2.5) * HZ)

    video_path = output_dir / "demo_video.mp4"
    writer = DemoVideoWriter(video_path, width=DEMO_W, height=DEMO_H, nominal_hz=HZ)
    try:
        for idx in range(max_frames):
            stamp, agents = read_observations(client, spec, spawn_origins)
            if not frames:
                zero = stamp
            t = (stamp - zero) / 1e9
            images = read_images(capture, spec, spawn_origins, agents, stamp)
            if idx == 0:
                for name, rgb in images.items():
                    if not cv2.imwrite(str(output_dir / f"first_{name}.png"), cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)):
                        raise OSError(f"Failed to save the initial image for {name}")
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

            demo_rgb = render_demo_frame(
                images, spec, agents, t, reached_phases,
                cum_orbit_deg=cum_orbit_deg, cum_reverse_deg=cum_reverse_deg,
                hold_s=hold_s, trails_xy=trails_xy,
            )
            writer.add_rgb(demo_rgb, stamp, zero)

            command_fleet(client, spec, agents, t)
            frames.append({"frame": idx, "simulation_timestamp_ns": stamp, "t_s": t, "agents": agents})
            if idx % 40 == 0:
                print(
                    f"Frame {idx:3d}  t={t:5.2f}s  orbit={cum_orbit_deg:5.1f}d  "
                    f"r_err={fm['radial_error_m']:.3f}m  slot_err={fm['max_slot_error_m']:.3f}m",
                    flush=True,
                )
            if phase_idx == len(phase_order) and hold_since is not None and hold_s >= c["min_hold_duration_s"] + 0.35:
                break
            client.simContinueForTime(STEP)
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
    parser.add_argument("--spec", type=Path)
    parser.add_argument("--graphics-adapter", type=int, default=4)
    parser.add_argument("--port", type=int, default=41712)
    parser.add_argument("--saveddirsuffix", default="cofly_l1b_l1_3b_cs")
    parser.add_argument("--startup-timeout", type=int, default=1800)
    parser.add_argument("--rpc-timeout", type=int, default=300)
    parser.add_argument("--offline-verify", action="store_true")
    parser.add_argument("--keep-work", action="store_true")
    parser.add_argument("--drone-count", type=int, help="Number of aircraft from the surveyed formation")
    parser.add_argument("--formation", choices=("surveyed", "staggered"),
                        help="Use the surveyed or an offset starting formation")
    args = parser.parse_args()

    episode_spec = args.output_dir / "task_spec.json"
    if args.offline_verify:
        spec = load_task_spec(args.spec or (episode_spec if episode_spec.exists() else None))
        frames = load_frames(args.output_dir / "trajectory.json")
        metrics = evaluate(spec, frames)
        verify_mp4_stream(args.output_dir / "demo_video.mp4", len(frames), (DEMO_W, DEMO_H))
        print(json.dumps({"offline_verify": True, "metrics": metrics}, ensure_ascii=False, indent=2))
        sys.exit(0 if metrics["success"] else 1)

    spec = configure_fleet(load_task_spec(args.spec), args.drone_count, args.formation)
    work = Path(tempfile.mkdtemp(prefix="cofly-l1b-l1-3b-cs-"))
    try:
        with owned_citysample_scene(
            spec, work,
            graphics_adapter=args.graphics_adapter,
            port=args.port,
            saved_dir_suffix=args.saveddirsuffix,
            startup_timeout=args.startup_timeout,
            rpc_timeout=args.rpc_timeout,
        ) as (client, spawn_origins, ue_origin_cm):
            probe_res = probe_citysample_site(client, spec, ue_origin_cm, work)
            args.output_dir.mkdir(parents=True, exist_ok=True)
            write_json(args.output_dir / "scene.json", probe_res)
            if probe_res.get("measured_ground_z_ned_m") is not None:
                spec["criteria"]["default_ground_z_ned_m"] = float(probe_res["measured_ground_z_ned_m"])
            print(f"CitySample street clock probe OK: {probe_res['clock_probe']}", flush=True)
            _, metrics = record_episode(client, spec, work, spawn_origins, args.output_dir)
            if episode_spec.resolve() != (args.spec or HERE / "task_spec.json").resolve():
                write_json(episode_spec, spec)
            print(
                f"L1-3b S3 PASS: frames={metrics['frames']}, orbit={metrics['net_orbit_angle_deg']:.2f}deg, "
                f"slot_err={metrics['max_slot_error_m']:.3f}m",
                flush=True,
            )
    finally:
        if not args.keep_work and work.exists():
            shutil.rmtree(work, ignore_errors=True)


if __name__ == "__main__":
    main()
