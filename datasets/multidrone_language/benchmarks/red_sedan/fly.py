"""Launch a private CitySample game and record one privileged dual-drone episode."""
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

from task import DATA, NAMES, TASK_ID, make_task, write_json
from bench_job import BenchJob
import cosysairsim as air
from runtime import SCENES, launch_args_for, settings_for
from capture_streaming import wait_ready


@contextmanager
def owned_scene(task, work, *, graphics_adapter=None, startup_timeout=600,
                streaming_timeout=120.0, settle_seconds=20.0, rpc_timeout=300):
    scene = SCENES["citysample"]
    poses = {n: task["agents"][n]["start"] for n in NAMES}
    req = {"scene_id": "citysample", "capture": {},
           "initial_state": {"mode": "airborne_formation", "heading_degrees": 0},
           "spawn_positions_ned_m": [{"vehicle_name": n, **dict(zip("xyz", p["world_ned_m"]))}
                                     for n, p in poses.items()]}
    settings = settings_for(req, {n: p["yaw_deg"] for n, p in poses.items()})
    # Bind a fresh loopback port, and match this game's settings token before touching it.
    with socket.socket() as reservation:
        reservation.bind(("127.0.0.1", 0))
        port = reservation.getsockname()[1]
    token = uuid.uuid4().hex
    settings.update(ApiServerPort=port, BenchmarkInstance=token)
    for vehicle in settings["Vehicles"].values():
        vehicle.pop("Sensors", None)
    settings_path = work / "airsim-settings.json"
    write_json(settings_path, settings)
    streaming = work / "streaming-request.json"
    write_json(streaming, {"schema": "capture-region-streaming-v1", "nonce": token,
                           "result_path": str(work / "streaming-response.json"), "radius_m": 100.0,
                           "center_world_ned_m": task["car"]["pivot_world_ned_m"]})
    args = launch_args_for(scene, settings_path, work / "ue.log", capture=req["capture"],
                           streaming_request=streaming)
    args.extend(["-Multiprocess", "-unattended"])
    if graphics_adapter is not None:
        args.append(f"-graphicsadapter={graphics_adapter}")
    print(f"Loading CitySample on loopback port {port} (gpu={graphics_adapter}); log {work / 'ue.log'}", flush=True)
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
            raise RuntimeError("The game did not spawn the benchmark pair")
        client.simPause(True)
        loaded = wait_ready(streaming, game, timeout=streaming_timeout)
        actual = loaded["coordinate_frame"]
        if (math.dist(actual["origin_ue_cm"], task["frame"]["ue_origin_cm"]) > 2 or
                actual["world_to_meters"] != 100 or any(actual["world_origin_location_ue"])):
            raise RuntimeError(f"CitySample coordinate system changed: {actual}")
        time.sleep(settle_seconds)  # Let CitySample stream the junction and finish material loading.
        yield client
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
    parser.add_argument("--graphics-adapter", type=int,
                        default=int(env_adapter) if env_adapter is not None and env_adapter != "" else None,
                        help="Vulkan GPU adapter index passed as -graphicsadapter=N")
    parser.add_argument("--startup-timeout", type=int, default=default_timeout,
                        help="Seconds to wait for UE AirSim RPC startup (default: env or 600)")
    parser.add_argument("--streaming-timeout", type=float, default=120.0,
                        help="Seconds to wait for World Partition region streaming")
    parser.add_argument("--settle-seconds", type=float, default=20.0,
                        help="Seconds to let CitySample finish material/LOD streaming")
    parser.add_argument("--rpc-timeout", type=int, default=300,
                        help="AirSim RPC socket timeout in seconds")
    parser.add_argument("--keep-work", action="store_true",
                        help="Keep temporary UE log/work directory after publishing")
    args = parser.parse_args()
    if args.graphics_adapter is not None and args.graphics_adapter < 0:
        parser.error("--graphics-adapter must be non-negative")
    if args.startup_timeout <= 0 or args.streaming_timeout <= 0 or args.settle_seconds < 0 or args.rpc_timeout <= 0:
        parser.error("Timeout arguments must be positive and settle-seconds non-negative")
    now = datetime.now()
    output = args.output or DATA / "runs" / now.date().isoformat() / now.strftime("red_sedan_front_rear_%H%M%S_%f")
    output = output.resolve()
    if output.exists():
        parser.error(f"Run already exists: {output}")
    output.parent.mkdir(parents=True, exist_ok=True)
    with BenchJob(DATA, TASK_ID, "双机观测红色轿车的车头与车尾", output) as job:
        work = Path(tempfile.mkdtemp(prefix="red-sedan-"))
        task = make_task()
        from flight import capture
        job.stage("加载 CitySample 场景")
        with owned_scene(task, work, graphics_adapter=args.graphics_adapter,
                         startup_timeout=args.startup_timeout,
                         streaming_timeout=args.streaming_timeout,
                         settle_seconds=args.settle_seconds,
                         rpc_timeout=args.rpc_timeout) as client:
            job.stage("采集轨迹与图像")
            capture(client, task, work)
        from verify import verify_recording
        job.stage("复核轨迹与视频")
        verify_recording(work / "episode", work / "episode" / "start_finish.jpg", require_demo=True)
        job.stage("发布实例")
        with tempfile.TemporaryDirectory(prefix=".red-sedan-", dir=output.parent) as staging:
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
