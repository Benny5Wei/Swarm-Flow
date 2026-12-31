"""Launch a private CitySample game and record one privileged M03 3-drone formation 2D orbit episode."""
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
    DATA,
    DEFAULT_GROUND_Z_NED_M,
    NAMES,
    ORBIT_ALTITUDE_AGL_M,
    ORBIT_RADIUS_M,
    TASK_ID,
    UE_ORIGIN_CM,
    make_task,
    write_json,
)
from bench_job import BenchJob
from capture_streaming import wait_ready
import cosysairsim as air
from runtime import SCENES, launch_args_for, settings_for

UE_SITE_PROBE_SOURCE = r'''
import json, math, traceback
from pathlib import Path
import unreal as u

def vec(v):
    return [float(v.x), float(v.y), float(v.z)]

def run(req_path):
    req = json.loads(Path(req_path).read_text())
    try:
        w = u.find_object(None, "/Game/Map/Big_City_LVL.Big_City_LVL")
        actors = u.GameplayStatics.get_all_actors_of_class(w, u.StaticMeshActor)
        cars = [a for a in actors if a.get_actor_label() == req["target_label"]]
        if len(cars) != 1:
            raise RuntimeError(f"Expected 1 target actor {req['target_label']}, got {len(cars)}")
        car = cars[0]
        mesh = car.static_mesh_component
        mat_name = mesh.get_material(mesh.get_material_index("veh_carPaint")).get_name()

        origin = req["ue_origin_cm"]
        cx, cy = req["target_2d_ned_m"]
        def ned_to_ue(p):
            return u.Vector(origin[0] + p[0]*100.0, origin[1] + p[1]*100.0, origin[2] - p[2]*100.0)
        def trace(start_ue, end_ue, radius_cm=0.0):
            if radius_cm > 0:
                h = u.SystemLibrary.sphere_trace_single(
                    w, start_ue, end_ue, radius_cm,
                    u.TraceTypeQuery.ECC_VISIBILITY, True, [], u.DrawDebugTrace.NONE, False
                )
            else:
                h = u.SystemLibrary.line_trace_single(
                    w, start_ue, end_ue,
                    u.TraceTypeQuery.ECC_VISIBILITY, True, [], u.DrawDebugTrace.NONE, False
                )
            if not h:
                return None
            d = h.to_dict()
            act = d.get("hit_actor")
            return {
                "actor": act.get_actor_label() if act else None,
                "impact_ue": vec(d["impact_point"]),
            }

        # Measure ground Z across the 360 deg orbit ring at R=7.5m and R=10.0m
        ground_zs = []
        for r in (req["orbit_radius_m"], req["orbit_radius_m"] + 2.5):
            for i in range(16):
                ang = 2.0 * math.pi * i / 16.0
                px, py = cx + r * math.cos(ang), cy + r * math.sin(ang)
                h = trace(ned_to_ue([px, py, -15.0]), ned_to_ue([px, py, 10.0]))
                if h and h["actor"] != req["target_label"]:
                    ground_zs.append((origin[2] - h["impact_ue"][2]) / 100.0)
        mean_gz = sum(ground_zs) / len(ground_zs)

        # Verify 360 deg obstacle-free orbit clearance at orbit altitude across inner/center/outer radii.
        ring_hits = []
        z_air = mean_gz - req["orbit_agl_m"]
        for r in (req["orbit_radius_m"] - 2.5, req["orbit_radius_m"], req["orbit_radius_m"] + 2.5):
            for i in range(36):
                a0 = 2.0 * math.pi * i / 36.0
                a1 = 2.0 * math.pi * ((i + 1) % 36) / 36.0
                p0 = [cx + r * math.cos(a0), cy + r * math.sin(a0), z_air]
                p1 = [cx + r * math.cos(a1), cy + r * math.sin(a1), z_air]
                h = trace(ned_to_ue(p0), ned_to_ue(p1), radius_cm=100.0)
                if h and h["actor"] != "BP_FlyingPawn":
                    ring_hits.append({"r": r, "deg": i * 10, "hit": h})

        ans = {
            "stamp": req["stamp"],
            "target": {
                "label": car.get_actor_label(),
                "pivot_ue_cm": vec(car.get_actor_location()),
                "yaw_deg": float(car.get_actor_rotation().yaw),
                "mesh": mesh.static_mesh.get_name(),
                "material": mat_name,
            },
            "ground_z_samples": len(ground_zs),
            "measured_ground_z_ned_m": mean_gz,
            "ring_hits": ring_hits,
        }
    except Exception:
        ans = {"stamp": req["stamp"], "error": traceback.format_exc()}
    p = Path(req["response"])
    tmp = p.with_suffix(".tmp")
    tmp.write_text(json.dumps(ans, indent=2))
    tmp.replace(p)
'''


def probe_orbit_site(client, task, work):
    mod = work / "ue_site_probe_mod.py"
    runner = work / "ue_site_probe_run.py"
    req_path = work / "ue_site_probe_req.json"
    res_path = work / "ue_site_probe_res.json"
    mod.write_text(UE_SITE_PROBE_SOURCE, encoding="utf-8")
    runner.write_text(
        f"import sys\nsys.path.insert(0, {str(work)!r})\nfrom ue_site_probe_mod import run\nrun({str(req_path)!r})\n",
        encoding="utf-8",
    )
    write_json(req_path, {
        "stamp": 1,
        "response": str(res_path),
        "ue_origin_cm": UE_ORIGIN_CM,
        "target_label": task["target"]["label"],
        "target_2d_ned_m": task["target"]["target_2d_ned_m"],
        "orbit_radius_m": ORBIT_RADIUS_M,
        "orbit_agl_m": ORBIT_ALTITUDE_AGL_M,
    })
    if not client.simRunConsoleCommand(f'py "{runner}"'):
        raise RuntimeError("UE rejected M03 site clearance probe")
    deadline = time.monotonic() + 30.0
    while time.monotonic() < deadline:
        if res_path.is_file():
            res = json.loads(res_path.read_text(encoding="utf-8"))
            if res.get("stamp") == 1:
                break
        time.sleep(0.05)
    else:
        raise TimeoutError("UE M03 site probe timed out")
    if "error" in res:
        raise RuntimeError(f"UE M03 site probe failed: {res['error']}")
    t = res["target"]
    if (
        t["label"] != task["target"]["label"]
        or t["mesh"] != task["target"]["body_mesh"]
        or t["material"] != task["target"]["paint_material"]
        or math.dist(t["pivot_ue_cm"], task["target"]["pivot_ue_cm"]) > 5.0
    ):
        raise RuntimeError(f"Unexpected live target actor: {t}")
    if res["ring_hits"]:
        raise RuntimeError(f"Orbit 360-deg clearance obstructed: {res['ring_hits']}")
    return res


@contextmanager
def owned_scene(task, work, *, graphics_adapter=None, startup_timeout=600,
                streaming_timeout=120.0, settle_seconds=20.0, rpc_timeout=300):
    scene = SCENES["citysample"]
    spawn_origins = {
        n: list(task["agents"][n]["start"]["world_ned_m"])
        for n in NAMES
    }
    req = {
        "scene_id": "citysample",
        "capture": {},
        "initial_state": {"mode": "airborne_formation", "heading_degrees": task["site"]["heading_deg"]},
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

    # Stream 120 m around target 2D center so the full 360 deg orbit + approach corridor are loaded.
    streaming = work / "streaming-request.json"
    write_json(streaming, {
        "schema": "capture-region-streaming-v1",
        "nonce": token,
        "result_path": str(work / "streaming-response.json"),
        "radius_m": 120.0,
        "center_world_ned_m": task["target"]["pivot_world_ned_m"],
    })
    args = launch_args_for(scene, settings_path, work / "ue.log", capture=req["capture"],
                           streaming_request=streaming)
    args.extend(["-Multiprocess", "-unattended", "-saveddirsuffix=bench_m03"])
    if graphics_adapter is not None:
        args.append(f"-graphicsadapter={graphics_adapter}")
    print(f"Loading CitySample for M03 on loopback port {port} (gpu={graphics_adapter}); log {work / 'ue.log'}",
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
    output = args.output or DATA / "runs" / now.date().isoformat() / now.strftime("bench_m03_orbit_%H%M%S_%f")
    output = output.resolve()
    if output.exists():
        parser.error(f"Run already exists: {output}")
    output.parent.mkdir(parents=True, exist_ok=True)

    with BenchJob(DATA, TASK_ID, "M03 飞抵目标后绕目标 2D 坐标整队绕飞", output) as job:
        work = Path(tempfile.mkdtemp(prefix="m03-orbit-"))
        nominal_task = make_task(ground_z_ned_m=DEFAULT_GROUND_Z_NED_M)
        from flight import capture
        job.stage("加载 CitySample 场景")
        with owned_scene(nominal_task, work, graphics_adapter=args.graphics_adapter,
                         startup_timeout=args.startup_timeout,
                         streaming_timeout=args.streaming_timeout,
                         settle_seconds=args.settle_seconds,
                         rpc_timeout=args.rpc_timeout) as (client, spawn_origins, streaming_info):
            job.stage("核验目标与 360° 净空并采集轨迹")
            probe_info = probe_orbit_site(client, nominal_task, work)
            measured_gz = probe_info["measured_ground_z_ned_m"]
            print(
                f"Live UE verified {nominal_task['target']['label']}; "
                f"measured ground Z: {measured_gz:.4f} m (ring_hits=0)",
                flush=True,
            )
            # Keep spawn_origins consistent with nominal_task; update task ground_z for reporting if within 0.15 m.
            if abs(measured_gz - DEFAULT_GROUND_Z_NED_M) > 0.25:
                raise RuntimeError(f"Ground Z {measured_gz:.3f} deviates from surveyed {DEFAULT_GROUND_Z_NED_M}")
            task = make_task(ground_z_ned_m=DEFAULT_GROUND_Z_NED_M)
            capture(client, task, work, spawn_origins)
            write_json(work / "episode" / "scene.json", {
                "site_id": task["site"]["site_id"],
                "map": task["map"],
                "target_probe": probe_info["target"],
                "measured_ground_z_ned_m": measured_gz,
                "nominal_ground_z_ned_m": DEFAULT_GROUND_Z_NED_M,
                "ring_clearance_hits": len(probe_info["ring_hits"]),
                "spawn_origins_ned_m": spawn_origins,
                "coordinate_frame": streaming_info["coordinate_frame"],
            })
        from verify import verify_recording
        job.stage("复核轨迹与视频")
        verify_recording(work / "episode", work / "episode" / "start_finish.jpg", require_demo=True)
        job.stage("发布实例")
        with tempfile.TemporaryDirectory(prefix=".m03-", dir=output.parent) as staging:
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
