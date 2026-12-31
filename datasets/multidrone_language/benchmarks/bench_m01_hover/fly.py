"""Launch a private CitySample game and record one privileged L2 M01 (Fly to Target and Hold) episode."""
import argparse
from contextlib import contextmanager
from datetime import datetime
import json
import math
import os
from pathlib import Path
import shutil
import socket
import subprocess
import tempfile
import time
import uuid

from task import NAMES, TASK_ID, make_task, write_json
from bench_job import BenchJob
from capture_streaming import wait_ready
import cosysairsim as air
from runtime import SCENES, launch_args_for, settings_for

SPAWN_DROP_CLEARANCE_M = 0.57


@contextmanager
def owned_scene(task, work, *, graphics_adapter=None, startup_timeout=600,
                streaming_timeout=120.0, settle_seconds=20.0, rpc_timeout=300,
                saved_dir_suffix="bench_m01"):
    scene = SCENES["citysample"]
    spawn_z = task["site"]["ground_z_ned_m"] - SPAWN_DROP_CLEARANCE_M
    spawn_origins = {
        n: [
            task["formations"]["ground_start"][n]["world_ned_m"][0],
            task["formations"]["ground_start"][n]["world_ned_m"][1],
            spawn_z,
        ]
        for n in NAMES
    }
    req = {
        "scene_id": "citysample",
        "capture": {},
        "initial_state": {"mode": "ground_line", "heading_degrees": task["site"]["heading_deg"]},
        "spawn_positions_ned_m": [
            {"vehicle_name": n, **dict(zip("xyz", spawn_origins[n]))}
            for n in NAMES
        ],
    }
    settings = settings_for(req, {n: task["site"]["heading_deg"] for n in NAMES})
    with socket.socket() as reservation:
        reservation.bind(("127.0.0.1", 0))
        port = reservation.getsockname()[1]
    token = uuid.uuid4().hex
    settings.update(ApiServerPort=port, BenchmarkInstance=token)
    for vehicle in settings["Vehicles"].values():
        vehicle.pop("Sensors", None)
    settings_path = work / "airsim-settings.json"
    write_json(settings_path, settings)

    # Stream 100 m covering both the spawn avenue and Junction_RedSedan intersection.
    hx, hy = task["site"]["home_xy_ned_m"]
    tx, ty = task["target"]["pivot_world_ned_m"][:2]
    corridor_center = [0.5 * (hx + tx), 0.5 * (hy + ty), task["site"]["ground_z_ned_m"]]
    streaming = work / "streaming-request.json"
    write_json(
        streaming,
        {
            "schema": "capture-region-streaming-v1",
            "nonce": token,
            "result_path": str(work / "streaming-response.json"),
            "radius_m": 100.0,
            "center_world_ned_m": corridor_center,
        },
    )
    args = launch_args_for(
        scene,
        settings_path,
        work / "ue.log",
        capture=req["capture"],
        streaming_request=streaming,
    )
    args.extend(["-Multiprocess", "-unattended"])
    if saved_dir_suffix:
        args.append(f"-saveddirsuffix={saved_dir_suffix}")
    if graphics_adapter is not None:
        args.append(f"-graphicsadapter={graphics_adapter}")
    print(
        f"Loading CitySample for L2 M01 on loopback port {port} "
        f"(gpu={graphics_adapter}, suffix={saved_dir_suffix}); log {work / 'ue.log'}",
        flush=True,
    )
    with (work / "launcher.log").open("wb") as log:
        game = subprocess.Popen(args, stdout=log, stderr=subprocess.STDOUT)
    client = None
    try:
        deadline = time.monotonic() + startup_timeout
        while time.monotonic() < deadline:
            if game.poll() is not None:
                raise RuntimeError(f"CitySample exited with {game.returncode}. See {work / 'ue.log'}")
            try:
                with socket.create_connection(("127.0.0.1", port), timeout=0.5):
                    break
            except OSError:
                time.sleep(0.5)
        else:
            raise TimeoutError(f"CitySample RPC startup timed out after {startup_timeout}s")
        client = air.MultirotorClient(ip="127.0.0.1", port=port, timeout_value=rpc_timeout)
        if json.loads(client.getSettingsString()).get("BenchmarkInstance") != token:
            raise RuntimeError("Unexpected game instance")
        if set(client.listVehicles()) != set(NAMES):
            raise RuntimeError(f"Expected {NAMES}, got {client.listVehicles()}")
        client.simPause(True)
        loaded = wait_ready(streaming, game, timeout=streaming_timeout)
        actual = loaded["coordinate_frame"]
        if (
            math.dist(actual["origin_ue_cm"], task["frame"]["ue_origin_cm"]) > 2.0
            or actual["world_to_meters"] != 100
            or any(actual["world_origin_location_ue"])
        ):
            raise RuntimeError(f"CitySample coordinate system changed: {actual}")
        time.sleep(settle_seconds)
        yield client, spawn_origins, loaded
    finally:
        if client is not None:
            client.client.close()
        if game.poll() is None:
            game.terminate()
            try:
                game.wait(timeout=30)
            except subprocess.TimeoutExpired:
                game.kill()
                game.wait()


def main():
    default_timeout = int(os.environ.get("SWARM_FLOW_UE_STARTUP_TIMEOUT_SECONDS", "600"))
    env_adapter = os.environ.get("SWARM_FLOW_UE_GRAPHICS_ADAPTER")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, help="New run directory (default: dated dataset runs)")
    parser.add_argument(
        "--graphics-adapter",
        type=int,
        default=int(env_adapter) if env_adapter is not None and env_adapter != "" else None,
        help="Vulkan GPU adapter index passed as -graphicsadapter=N",
    )
    parser.add_argument(
        "--startup-timeout",
        type=int,
        default=default_timeout,
        help="Seconds to wait for UE AirSim RPC startup (default: env or 600)",
    )
    parser.add_argument(
        "--streaming-timeout",
        type=float,
        default=120.0,
        help="Seconds to wait for World Partition region streaming",
    )
    parser.add_argument(
        "--settle-seconds",
        type=float,
        default=20.0,
        help="Seconds to let CitySample finish material/LOD streaming",
    )
    parser.add_argument(
        "--rpc-timeout",
        type=int,
        default=300,
        help="AirSim RPC socket timeout in seconds",
    )
    parser.add_argument(
        "--saveddirsuffix",
        default="bench_m01",
        help="UE -saveddirsuffix to isolate Saved/ locks across parallel GPUs",
    )
    parser.add_argument("--keep-work", action="store_true", help="Keep temporary UE log/work directory")
    args = parser.parse_args()
    if args.graphics_adapter is not None and args.graphics_adapter < 0:
        parser.error("--graphics-adapter must be non-negative")
    if args.startup_timeout <= 0 or args.streaming_timeout <= 0 or args.settle_seconds < 0 or args.rpc_timeout <= 0:
        parser.error("Timeout arguments must be positive and settle-seconds non-negative")

    now = datetime.now()
    output = args.output or (
        Path(__file__).resolve().parents[2]
        / "runs"
        / now.date().isoformat()
        / now.strftime("bench_m01_hover_%H%M%S_%f")
    )
    output = output.resolve()
    if output.exists():
        parser.error(f"Run already exists: {output}")
    output.parent.mkdir(parents=True, exist_ok=True)

    data_root = Path(__file__).resolve().parents[2]
    with BenchJob(data_root, TASK_ID, "M01 飞抵目标后悬停 (4-Drone Diamond)", output) as job:
        work = Path(tempfile.mkdtemp(prefix="bench-m01-hover-"))
        nominal_task = make_task()
        from flight import capture, settle_ground

        job.stage("加载 CitySample 场景")
        with owned_scene(
            nominal_task,
            work,
            graphics_adapter=args.graphics_adapter,
            startup_timeout=args.startup_timeout,
            streaming_timeout=args.streaming_timeout,
            settle_seconds=args.settle_seconds,
            rpc_timeout=args.rpc_timeout,
            saved_dir_suffix=args.saveddirsuffix,
        ) as (client, spawn_origins, streaming_info):
            job.stage("标定路面高度并采集轨迹")
            ground_z, per_drone_z, settled_agents = settle_ground(client, spawn_origins)
            print(f"Measured road ground Z: {ground_z:.4f} m ({per_drone_z})", flush=True)
            task = make_task(ground_z_ned_m=ground_z)
            capture(client, task, work, spawn_origins)
            write_json(
                work / "episode" / "scene.json",
                {
                    "site_id": task["site"]["site_id"],
                    "map": task["map"],
                    "measured_ground_z_ned_m": ground_z,
                    "per_drone_ground_z_ned_m": per_drone_z,
                    "spawn_origins_ned_m": spawn_origins,
                    "coordinate_frame": streaming_info["coordinate_frame"],
                    "settled_start_positions_ned_m": {
                        n: settled_agents[n]["position_world_ned_m"] for n in NAMES
                    },
                },
            )
        from verify import verify_recording

        job.stage("复核轨迹与视频")
        verify_recording(work / "episode", work / "episode" / "start_finish.jpg", require_demo=True)
        job.stage("发布实例")
        with tempfile.TemporaryDirectory(prefix=".bench-m01-", dir=output.parent) as staging:
            ready = Path(staging) / "episode"
            shutil.copytree(work / "episode", ready)
            job.publish(ready)
        if args.keep_work:
            print(f"Kept work directory {work}", flush=True)
        else:
            shutil.rmtree(work)
    print(f"Published {output}", flush=True)


if __name__ == "__main__":
    main()
