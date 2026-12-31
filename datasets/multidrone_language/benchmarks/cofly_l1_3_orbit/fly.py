"""Launch a private Forest UE 5.8.3 game and record one L1-3 4-drone 360-deg ring orbit episode."""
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
    ORBIT_RADIUS_M,
    ORBIT_Z_NED_M,
    TASK_ID,
    make_task,
    write_json,
)
from flight import DEPLOY_END_S, OVERVIEW_EYE_NED_M, capture, reference_pose
from bench_job import BenchJob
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
        w = u.find_object(None, "/Game/SwarmFlow/Field/Forest.Forest")
        actors = u.GameplayStatics.get_all_actors_of_class(w, u.StaticMeshActor)
        terrains = [a for a in actors if a.get_actor_label() == "ForestTerrain"]
        if len(terrains) != 1:
            raise RuntimeError(f"Expected 1 ForestTerrain actor, got {len(terrains)}")
        roofs = [a for a in actors if a.get_actor_label() == "Roof"]
        if not roofs:
            raise RuntimeError("Forest lookout tower Roof actor not found")
        origin = terrains[0].get_actor_location()

        def ned_to_ue(p):
            return origin + u.Vector(p[0]*100.0, p[1]*100.0, -p[2]*100.0)

        def trace(start_ned, end_ned, radius_m=0.0):
            start_ue, end_ue = ned_to_ue(start_ned), ned_to_ue(end_ned)
            args = (u.TraceTypeQuery.ECC_VISIBILITY, True, [], u.DrawDebugTrace.NONE, False)
            if radius_m > 0:
                h = u.SystemLibrary.sphere_trace_single(w, start_ue, end_ue, radius_m*100.0, *args)
            else:
                h = u.SystemLibrary.line_trace_single(w, start_ue, end_ue, *args)
            if not h:
                return None
            d = h.to_dict()
            act = d.get("hit_actor")
            imp = (d["impact_point"] - origin) / 100.0
            return {
                "actor": act.get_actor_label() if act else None,
                "impact_ned_m": [float(imp.x), float(imp.y), -float(imp.z)],
            }

        cx, cy = req["target_2d_ned_m"]
        r_orb = req["orbit_radius_m"]
        z_orb = req["orbit_z_ned_m"]

        # Positive control: probe tower roof directly from above
        roof_hit = trace([cx, cy, -30.0], [cx, cy, 0.0], radius_m=0.3)

        # Sample terrain Z around the R=8.0m orbit ring
        ground_zs = []
        for i in range(16):
            ang = 2.0 * math.pi * i / 16.0
            px, py = cx + r_orb * math.cos(ang), cy + r_orb * math.sin(ang)
            h = trace([px, py, -3.0], [px, py, 5.0])
            if h and h["actor"] == "ForestTerrain":
                ground_zs.append(h["impact_ned_m"][2])
        mean_gz = sum(ground_zs) / len(ground_zs)

        # Verify 360-deg obstacle-free orbit ring at R=8.0m and Z=-10.5m
        ring_hits = []
        for i in range(36):
            a0 = 2.0 * math.pi * i / 36.0
            a1 = 2.0 * math.pi * ((i + 1) % 36) / 36.0
            p0 = [cx + r_orb * math.cos(a0), cy + r_orb * math.sin(a0), z_orb]
            p1 = [cx + r_orb * math.cos(a1), cy + r_orb * math.sin(a1), z_orb]
            h = trace(p0, p1, radius_m=1.0)
            if h and h["actor"] != "BP_FlyingPawn":
                ring_hits.append({"deg": i * 10, "hit": h})

        # Verify all 4 deployment trajectories
        deploy_hits = []
        for name, pts in req["deploy_paths"].items():
            for p0, p1 in zip(pts[:-1], pts[1:]):
                h = trace(p0, p1, radius_m=0.8)
                if h and h["actor"] != "BP_FlyingPawn":
                    deploy_hits.append({"drone": name, "hit": h})

        ans = {
            "stamp": req["stamp"],
            "roof_probe": roof_hit,
            "roof_actor_count": len(roofs),
            "ground_z_samples": len(ground_zs),
            "measured_ground_z_ned_m": mean_gz,
            "ring_hits": ring_hits,
            "deploy_hits": deploy_hits,
        }
    except Exception:
        ans = {"stamp": req["stamp"], "error": traceback.format_exc()}
    p = Path(req["response"])
    tmp = p.with_suffix(".tmp")
    tmp.write_text(json.dumps(ans, indent=2))
    tmp.replace(p)
'''


def probe_forest_site(client, task, work):
    mod = work / "ue_site_probe_mod.py"
    runner = work / "ue_site_probe_run.py"
    req_path = work / "ue_site_probe_req.json"
    res_path = work / "ue_site_probe_res.json"
    mod.write_text(UE_SITE_PROBE_SOURCE, encoding="utf-8")
    runner.write_text(
        f"import sys\nsys.path.insert(0, {str(work)!r})\nfrom ue_site_probe_mod import run\nrun({str(req_path)!r})\n",
        encoding="utf-8",
    )
    deploy_paths = {
        name: [
            reference_pose(task, name, DEPLOY_END_S * k / 15.0)[0].tolist()
            for k in range(16)
        ]
        for name in NAMES
    }
    write_json(req_path, {
        "stamp": 1,
        "response": str(res_path),
        "target_2d_ned_m": task["target"]["target_2d_ned_m"],
        "orbit_radius_m": ORBIT_RADIUS_M,
        "orbit_z_ned_m": ORBIT_Z_NED_M,
        "deploy_paths": deploy_paths,
    })
    if not client.simRunConsoleCommand(f'py "{runner}"'):
        raise RuntimeError("UE rejected Forest site clearance probe")
    deadline = time.monotonic() + 30.0
    while time.monotonic() < deadline:
        if res_path.is_file():
            res = json.loads(res_path.read_text(encoding="utf-8"))
            if res.get("stamp") == 1:
                break
        time.sleep(0.05)
    else:
        raise TimeoutError("UE Forest site probe timed out")
    if "error" in res:
        raise RuntimeError(f"UE Forest site probe failed: {res['error']}")
    if not res["roof_probe"] or res["roof_probe"]["actor"] != "Roof":
        raise RuntimeError(f"Tower roof positive control failed: {res['roof_probe']}")
    if res["ring_hits"]:
        raise RuntimeError(f"Orbit 360-deg ring clearance obstructed: {res['ring_hits']}")
    if res["deploy_hits"]:
        raise RuntimeError(f"Deployment path obstructed: {res['deploy_hits']}")
    return res


@contextmanager
def owned_scene(task, work, *, graphics_adapter=None, port=None, startup_timeout=600,
                settle_seconds=3.0, rpc_timeout=300):
    scene = SCENES["forest"]
    spawn_origins = {
        n: list(task["agents"][n]["start"]["world_ned_m"])
        for n in NAMES
    }
    req = {
        "scene_id": "forest",
        "capture": {},
        "initial_state": {"mode": "airborne_formation", "heading_degrees": 0.0},
        "spawn_positions_ned_m": [
            {"vehicle_name": n, **dict(zip("xyz", spawn_origins[n]))}
            for n in NAMES
        ],
    }
    settings = settings_for(req, {n: task["agents"][n]["start"]["yaw_deg"] for n in NAMES})
    if port is None:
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
    args.extend(["-Multiprocess", "-unattended", "-saveddirsuffix=cofly_l1_3"])
    if graphics_adapter is not None:
        args.append(f"-graphicsadapter={graphics_adapter}")
    print(f"Loading Forest for L1-3 on loopback port {port} (gpu={graphics_adapter}); log {work / 'ue.log'}",
          flush=True)
    with (work / "launcher.log").open("wb") as log:
        game = subprocess.Popen(args, stdout=log, stderr=subprocess.STDOUT)
    client = None
    try:
        deadline = time.monotonic() + startup_timeout
        while time.monotonic() < deadline:
            if game.poll() is not None:
                raise RuntimeError(f"Forest exited with {game.returncode}. See {work / 'ue.log'}")
            try:
                with socket.create_connection(("127.0.0.1", port), timeout=0.5):
                    break
            except OSError:
                time.sleep(0.5)
        else:
            raise TimeoutError(f"Forest RPC startup timed out after {startup_timeout}s")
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
    default_timeout = int(os.environ.get("SWARM_FLOW_UE_STARTUP_TIMEOUT_SECONDS", "600"))
    env_adapter = os.environ.get("SWARM_FLOW_UE_GRAPHICS_ADAPTER")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, help="New run directory (default: dated dataset runs)")
    parser.add_argument("--graphics-adapter", type=int,
                        default=int(env_adapter) if env_adapter is not None and env_adapter != "" else None,
                        help="Vulkan GPU adapter index passed as -graphicsadapter=N")
    parser.add_argument("--port", type=int, default=41592, help="AirSim RPC port (default: 41592)")
    parser.add_argument("--startup-timeout", type=int, default=default_timeout,
                        help="Seconds to wait for UE AirSim RPC startup (default: env or 600)")
    parser.add_argument("--settle-seconds", type=float, default=3.0,
                        help="Seconds to let UE finish initial frame settle")
    parser.add_argument("--rpc-timeout", type=int, default=300,
                        help="AirSim RPC socket timeout in seconds")
    parser.add_argument("--keep-work", action="store_true",
                        help="Keep temporary UE log/work directory after publishing")
    args = parser.parse_args()
    if args.graphics_adapter is not None and args.graphics_adapter < 0:
        parser.error("--graphics-adapter must be non-negative")
    if args.startup_timeout <= 0 or args.settle_seconds < 0 or args.rpc_timeout <= 0:
        parser.error("Timeout arguments must be positive and settle-seconds non-negative")

    now = datetime.now()
    output = args.output or DATA / "runs" / now.date().isoformat() / now.strftime("cofly_l1_3_orbit_%H%M%S_%f")
    output = output.resolve()
    if output.exists():
        parser.error(f"Run already exists: {output}")
    output.parent.mkdir(parents=True, exist_ok=True)

    with BenchJob(DATA, TASK_ID, "L1-3 绕飞 — 水塔外壁多角度拍摄", output) as job:
        work = Path(tempfile.mkdtemp(prefix="cofly-l1-3-orbit-"))
        nominal_task = make_task(ground_z_ned_m=DEFAULT_GROUND_Z_NED_M)
        job.stage("加载 Forest 场景")
        with owned_scene(nominal_task, work, graphics_adapter=args.graphics_adapter,
                         port=args.port,
                         startup_timeout=args.startup_timeout,
                         settle_seconds=args.settle_seconds,
                         rpc_timeout=args.rpc_timeout) as (client, spawn_origins):
            job.stage("核验塔体与 360° 净空并采集轨迹")
            probe_info = probe_forest_site(client, nominal_task, work)
            measured_gz = probe_info["measured_ground_z_ned_m"]
            print(
                f"Live UE verified {nominal_task['target']['label']}; "
                f"measured ring ground Z: {measured_gz:.4f} m (ring_hits=0, deploy_hits=0)",
                flush=True,
            )
            task = make_task(ground_z_ned_m=measured_gz)
            capture(client, task, work, spawn_origins)
            write_json(work / "episode" / "scene.json", {
                "site_id": task["site"]["site_id"],
                "map": task["map"],
                "roof_probe": probe_info["roof_probe"],
                "measured_ground_z_ned_m": measured_gz,
                "ring_clearance_hits": len(probe_info["ring_hits"]),
                "deploy_clearance_hits": len(probe_info["deploy_hits"]),
                "overview_eye_ned_m": list(OVERVIEW_EYE_NED_M),
                "spawn_origins_ned_m": spawn_origins,
            })
        from verify import verify_recording
        job.stage("复核轨迹与视频")
        verify_recording(work / "episode", work / "episode" / "start_finish.jpg", require_demo=True)
        job.stage("发布实例")
        with tempfile.TemporaryDirectory(prefix=".l1-3-", dir=output.parent) as staging:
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
