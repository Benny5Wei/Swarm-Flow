"""Launch an isolated Coast UE 5.8.3 instance and record one CoFly-S L1-8a episode."""
import argparse
from contextlib import contextmanager
from datetime import datetime
import json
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

SPAWN_DROP_CLEARANCE_M = 0.60


@contextmanager
def owned_scene(task, work, *, graphics_adapter=None, startup_timeout=300,
                settle_seconds=14.0, rpc_timeout=300, saved_dir_suffix="cofly_l1_8a",
                port=0):
    scene = SCENES["coast"]
    spawn_z = task["site"]["ground_z_ned_m"] - SPAWN_DROP_CLEARANCE_M
    spawn_origins = {
        n: [
            task["agents"][n]["start"]["world_ned_m"][0],
            task["agents"][n]["start"]["world_ned_m"][1],
            spawn_z,
        ]
        for n in NAMES
    }
    req = {
        "scene_id": "coast",
        "capture": {},
        "initial_state": {"mode": "ground_line", "heading_degrees": 0.0},
        "spawn_positions_ned_m": [
            {"vehicle_name": n, **dict(zip("xyz", spawn_origins[n]))}
            for n in NAMES
        ],
    }
    settings = settings_for(req, {n: 0.0 for n in NAMES})
    if port == 0:
        with socket.socket() as reservation:
            reservation.bind(("127.0.0.1", 0))
            port = reservation.getsockname()[1]
    token = uuid.uuid4().hex
    settings.update(ApiServerPort=port, BenchmarkInstance=token)
    for vehicle in settings["Vehicles"].values():
        vehicle.pop("Sensors", None)
    settings_path = work / "airsim-settings.json"
    write_json(settings_path, settings)

    args = launch_args_for(scene, settings_path, work / "ue.log", capture=req["capture"])
    args.extend(["-Multiprocess", "-unattended"])
    if saved_dir_suffix:
        args.append(f"-saveddirsuffix={saved_dir_suffix}")
    if graphics_adapter is not None:
        args.append(f"-graphicsadapter={graphics_adapter}")
    print(
        f"Loading Coast for L1-8a on loopback port {port} "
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
                raise RuntimeError(f"Coast UE exited with {game.returncode}. See {work / 'ue.log'}")
            try:
                with socket.create_connection(("127.0.0.1", port), timeout=0.5):
                    break
            except OSError:
                time.sleep(0.5)
        else:
            raise TimeoutError(f"Coast RPC startup timed out after {startup_timeout}s")
        client = air.MultirotorClient(ip="127.0.0.1", port=port, timeout_value=rpc_timeout)
        if json.loads(client.getSettingsString()).get("BenchmarkInstance") != token:
            raise RuntimeError("Unexpected game instance")
        if set(client.listVehicles()) != set(NAMES):
            raise RuntimeError(f"Expected {NAMES}, got {client.listVehicles()}")
        client.simPause(True)
        time.sleep(settle_seconds)
        yield client, spawn_origins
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
    default_timeout = int(os.environ.get("SWARM_FLOW_UE_STARTUP_TIMEOUT_SECONDS", "300"))
    env_adapter = os.environ.get("SWARM_FLOW_UE_GRAPHICS_ADAPTER")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, help="New run directory (default: dated dataset runs)")
    parser.add_argument(
        "--graphics-adapter",
        type=int,
        default=int(env_adapter) if env_adapter is not None and env_adapter != "" else None,
        help="Vulkan GPU adapter index passed as -graphicsadapter=N",
    )
    parser.add_argument("--port", type=int, default=0, help="AirSim RPC port (0 = dynamic loopback)")
    parser.add_argument("--startup-timeout", type=int, default=default_timeout)
    parser.add_argument("--settle-seconds", type=float, default=14.0)
    parser.add_argument("--rpc-timeout", type=int, default=300)
    parser.add_argument("--saveddirsuffix", default="cofly_l1_8a")
    parser.add_argument("--keep-work", action="store_true")
    args = parser.parse_args()

    now = datetime.now()
    output = args.output or (
        DATA / "runs" / now.date().isoformat() / now.strftime("cofly_l1_8a_underalloc_%H%M%S_%f")
    )
    output = output.resolve()
    if output.exists():
        parser.error(f"Run already exists: {output}")
    output.parent.mkdir(parents=True, exist_ok=True)

    with BenchJob(DATA, TASK_ID, "L1-8a 欠分配风电巡检调度 (2 Drones -> 4 Turbines)", output) as job:
        work = Path(tempfile.mkdtemp(prefix="cofly-l1-8a-"))
        nominal_task = make_task()
        from flight import capture, settle_ground

        job.stage("加载 Coast 风电场场景")
        with owned_scene(
            nominal_task,
            work,
            graphics_adapter=args.graphics_adapter,
            startup_timeout=args.startup_timeout,
            settle_seconds=args.settle_seconds,
            rpc_timeout=args.rpc_timeout,
            saved_dir_suffix=args.saveddirsuffix,
            port=args.port,
        ) as (client, spawn_origins):
            job.stage("标定地面高度并采集轨迹")
            ground_z, per_drone_z, settled_agents = settle_ground(client, spawn_origins)
            print(f"Measured Coast ground Z: {ground_z:.4f} m ({per_drone_z})", flush=True)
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
                    "settled_start_positions_ned_m": {
                        n: settled_agents[n]["position_world_ned_m"] for n in NAMES
                    },
                },
            )
        from verify import verify_recording

        job.stage("复核轨迹与视频")
        verify_recording(work / "episode", work / "episode" / "start_finish.jpg", require_demo=True)
        job.stage("发布实例")
        with tempfile.TemporaryDirectory(prefix=".cofly-l1-8a-", dir=output.parent) as staging:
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
