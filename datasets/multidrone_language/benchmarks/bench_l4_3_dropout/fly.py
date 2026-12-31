"""Launch a private CitySample game and record counterfactual Branch A (nominal) and/or Branch B (dropout takeover) for L4-3."""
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

from task import (
    ACTIVE_NAMES,
    DATA,
    NAMES,
    TASK_ID,
    make_task,
    score_pair_dirs,
    write_json,
)
from bench_job import BenchJob
from capture_streaming import wait_ready
import cosysairsim as air
from runtime import SCENES, launch_args_for, settings_for

SPAWN_DROP_CLEARANCE_M = 0.57


@contextmanager
def owned_scene(task, work, *, graphics_adapter=None, startup_timeout=600,
                streaming_timeout=120.0, settle_seconds=20.0, rpc_timeout=300,
                saved_dir_suffix="bench_l4_3"):
    scene = SCENES["citysample"]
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
        "scene_id": "citysample",
        "capture": {},
        "initial_state": {"mode": "ground_line", "heading_degrees": task["site"]["heading_deg"]},
        "spawn_positions_ned_m": [
            {"vehicle_name": n, **dict(zip("xyz", spawn_origins[n]))}
            for n in NAMES
        ],
    }
    settings = settings_for(req, {n: task["agents"][n]["start"]["yaw_deg"] for n in NAMES})
    with socket.socket() as reservation:
        reservation.bind(("127.0.0.1", 0))
        port = reservation.getsockname()[1]
    token = uuid.uuid4().hex
    settings.update(ApiServerPort=port, BenchmarkInstance=token)
    for vehicle in settings["Vehicles"].values():
        vehicle.pop("Sensors", None)
    settings_path = work / "airsim-settings.json"
    write_json(settings_path, settings)

    # Stream 150 m around plaza center so all 3 landmarks + flight corridors load cleanly.
    hx, hy = task["site"]["home_xy_ned_m"]
    streaming = work / "streaming-request.json"
    write_json(streaming, {
        "schema": "capture-region-streaming-v1",
        "nonce": token,
        "result_path": str(work / "streaming-response.json"),
        "radius_m": 150.0,
        "center_world_ned_m": [hx + 5.0, hy + 2.0, task["site"]["ground_z_ned_m"]],
    })
    args = launch_args_for(scene, settings_path, work / "ue.log", capture=req["capture"],
                           streaming_request=streaming)
    args.extend(["-Multiprocess", "-unattended"])
    if saved_dir_suffix:
        args.append(f"-saveddirsuffix={saved_dir_suffix}")
    if graphics_adapter is not None:
        args.append(f"-graphicsadapter={graphics_adapter}")
    print(f"Loading CitySample for L4-3 on loopback port {port} (gpu={graphics_adapter}); log {work / 'ue.log'}",
          flush=True)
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
        if (math.dist(actual["origin_ue_cm"], task["frame"]["ue_origin_cm"]) > 2
                or actual["world_to_meters"] != 100 or any(actual["world_origin_location_ue"])):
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


def _publish_branch(branch, client, spawn_origins, streaming_info, work_root, output,
                    *, dropout_agent, dropout_time):
    from flight import capture, settle_ground
    from verify import verify_recording

    bwork = work_root / f"branch_{branch}"
    bwork.mkdir(parents=True, exist_ok=True)
    shutil.copy(work_root / "airsim-settings.json", bwork / "airsim-settings.json")

    ground_z, per_drone_z, settled_agents = settle_ground(client, spawn_origins)
    print(f"[{branch}] Measured road ground Z: {ground_z:.4f} m ({per_drone_z})", flush=True)
    task = make_task(
        branch=branch,
        ground_z_ned_m=ground_z,
        dropout_agent=dropout_agent,
        dropout_time_s=dropout_time,
    )
    capture(client, task, bwork, spawn_origins)
    write_json(bwork / "episode" / "scene.json", {
        "site_id": task["site"]["site_id"],
        "map": task["map"],
        "branch": branch,
        "measured_ground_z_ned_m": ground_z,
        "per_drone_ground_z_ned_m": per_drone_z,
        "spawn_origins_ned_m": spawn_origins,
        "coordinate_frame": streaming_info["coordinate_frame"],
        "settled_start_positions_ned_m": {
            n: settled_agents[n]["position_world_ned_m"] for n in NAMES
        },
    })
    verify_recording(bwork / "episode", bwork / "episode" / "start_finish.jpg", require_demo=True)

    with BenchJob(DATA, f"{TASK_ID}-{branch}", f"L4-3 成员失效动态接管 Branch {branch}", output) as job:
        job.stage("发布实例")
        with tempfile.TemporaryDirectory(prefix=f".l4_3_{branch}-", dir=output.parent) as staging:
            ready = Path(staging) / "episode"
            shutil.copytree(bwork / "episode", ready)
            job.publish(ready)
    print(f"Published Branch {branch}: {output}", flush=True)
    return output


def main():
    default_timeout = int(os.environ.get("SWARM_FLOW_UE_STARTUP_TIMEOUT_SECONDS", "600"))
    env_adapter = os.environ.get("SWARM_FLOW_UE_GRAPHICS_ADAPTER")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--branch", choices=("A", "B", "both"), default="both",
                        help="Which counterfactual branch(es) to record (default: both)")
    parser.add_argument("--output-a", type=Path, help="Output dir for Branch A (when --branch A or both)")
    parser.add_argument("--output-b", type=Path, help="Output dir for Branch B (when --branch B or both)")
    parser.add_argument("--dropout-agent", choices=ACTIVE_NAMES, default="Drone1")
    parser.add_argument("--dropout-time", type=float, default=15.0)
    parser.add_argument("--graphics-adapter", type=int,
                        default=int(env_adapter) if env_adapter is not None and env_adapter != "" else None,
                        help="Vulkan GPU adapter index passed as -graphicsadapter=N")
    parser.add_argument("--saved-dir-suffix", default="bench_l4_3",
                        help="UE5 -saveddirsuffix value to isolate Saved/ directory")
    parser.add_argument("--startup-timeout", type=int, default=default_timeout)
    parser.add_argument("--streaming-timeout", type=float, default=120.0)
    parser.add_argument("--settle-seconds", type=float, default=20.0)
    parser.add_argument("--rpc-timeout", type=int, default=300)
    parser.add_argument("--keep-work", action="store_true")
    args = parser.parse_args()

    branches = ("A", "B") if args.branch == "both" else (args.branch,)
    now = datetime.now()
    date_dir = DATA / "runs" / now.date().isoformat()
    stamp_id = now.strftime("%H%M%S_%f")
    outputs = {}
    for br in branches:
        explicit = args.output_a if br == "A" else args.output_b
        out = (explicit or (date_dir / f"bench_l4_3_dropout_{br}_{stamp_id}")).resolve()
        if out.exists():
            parser.error(f"Run already exists: {out}")
        out.parent.mkdir(parents=True, exist_ok=True)
        outputs[br] = out

    work = Path(tempfile.mkdtemp(prefix="l4-3-dropout-"))
    nominal_task = make_task(branch="A")
    try:
        with owned_scene(
            nominal_task,
            work,
            graphics_adapter=args.graphics_adapter,
            startup_timeout=args.startup_timeout,
            streaming_timeout=args.streaming_timeout,
            settle_seconds=args.settle_seconds,
            rpc_timeout=args.rpc_timeout,
            saved_dir_suffix=args.saved_dir_suffix,
        ) as (client, spawn_origins, streaming_info):
            for br in branches:
                _publish_branch(
                    br,
                    client,
                    spawn_origins,
                    streaming_info,
                    work,
                    outputs[br],
                    dropout_agent=args.dropout_agent,
                    dropout_time=args.dropout_time,
                )
        if args.branch == "both":
            pair = score_pair_dirs(outputs["A"], outputs["B"])
            write_json(outputs["B"] / "pair_score.json", pair)
            write_json(outputs["A"] / "pair_score.json", pair)
            print("A/B PAIR SCORE:", json.dumps(pair["checks"], ensure_ascii=False), flush=True)
            if not pair["pair_success"]:
                raise RuntimeError(f"A/B Pair Success failed: {pair}")
    finally:
        if args.keep_work:
            print(f"Kept work directory {work}", flush=True)
        else:
            shutil.rmtree(work, ignore_errors=True)


if __name__ == "__main__":
    main()
