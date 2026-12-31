"""Launch a private Blocks/Canyon game and record one CoFly-S L2-4 split bypass & rejoin episode."""
import argparse
from contextlib import contextmanager
from datetime import datetime
import json
import os
from pathlib import Path
import shutil
import socket
import subprocess
import sys
import tempfile
import time
import uuid

from evaluator import DATA, NAMES, TASK_ID, UE_ORIGIN_CM, make_task, write_json
from bench_job import BenchJob
import cosysairsim as air
from controller import OVERVIEW_EYE_NED_M, OVERVIEW_LOOK_NED_M, capture, reference_pose
from runtime import SCENES, launch_args_for, settings_for

UE_CANYON_PROBE_SOURCE = r'''
import json, traceback
from pathlib import Path
import unreal as u

def vec(v):
    return [float(v.x), float(v.y), float(v.z)]

def run(req_path):
    req = json.loads(Path(req_path).read_text())
    try:
        w = u.find_object(None, "/Game/SwarmFlow/Field/Canyon.Canyon")
        if w is None:
            raise RuntimeError("Canyon world not loaded")
        pawns = list(u.GameplayStatics.get_all_actors_of_class(w, u.Pawn))
        actors = u.GameplayStatics.get_all_actors_of_class(w, u.StaticMeshActor)

        piers = [a for a in actors if a.get_name() == req["pier_actor_name"]]
        if len(piers) != 1:
            raise RuntimeError(f"Expected 1 pier actor {req['pier_actor_name']}, got {len(piers)}")
        pier = piers[0]
        p_origin, p_extent = pier.get_actor_bounds(True)

        origin = req["ue_origin_cm"]
        def ned_to_ue(p):
            return u.Vector(origin[0] + p[0] * 100.0, origin[1] + p[1] * 100.0, origin[2] - p[2] * 100.0)

        def sphere_trace(a_ned, b_ned, radius_cm=85.0):
            h = u.SystemLibrary.sphere_trace_single(
                w, ned_to_ue(a_ned), ned_to_ue(b_ned), radius_cm,
                u.TraceTypeQuery.ECC_VISIBILITY, True, pawns, u.DrawDebugTrace.NONE, False
            )
            if not h:
                return None
            d = h.to_dict()
            act = d.get("hit_actor")
            return {"actor": act.get_actor_label() if act else None, "impact_ue": vec(d["impact_point"])}

        def line_trace(a_ned, b_ned):
            h = u.SystemLibrary.line_trace_single(
                w, ned_to_ue(a_ned), ned_to_ue(b_ned),
                u.TraceTypeQuery.ECC_VISIBILITY, True, pawns, u.DrawDebugTrace.NONE, False
            )
            if not h:
                return None
            d = h.to_dict()
            act = d.get("hit_actor")
            return {"actor": act.get_actor_label() if act else None, "impact_ue": vec(d["impact_point"])}

        ground_zs = []
        for xm in (146.0, 134.0, 120.0, 106.0, 91.0):
            for ym in (-24.0, -12.0, -3.0, 3.0):
                h = line_trace([xm, ym, -4.0], [xm, ym, 5.0])
                if h:
                    ground_zs.append((origin[2] - h["impact_ue"][2]) / 100.0)
        mean_gz = sum(ground_zs) / len(ground_zs)

        route_hits = []
        for name, pts in req["routes"].items():
            for a, b in zip(pts[:-1], pts[1:]):
                h = sphere_trace(a, b, 85.0)
                if h:
                    route_hits.append({"drone": name, "a": a, "b": b, "hit": h})

        eye = req["overview_eye_ned_m"]
        los_checks = {}
        for label, target in req["los_targets"].items():
            los_checks[label] = line_trace(eye, target)

        ans = {
            "stamp": req["stamp"],
            "pier": {
                "label": pier.get_actor_label(),
                "name": pier.get_name(),
                "loc_cm": vec(pier.get_actor_location()),
                "bounds_origin_cm": vec(p_origin),
                "bounds_extent_cm": vec(p_extent),
            },
            "ground_z_samples": len(ground_zs),
            "measured_ground_z_ned_m": mean_gz,
            "route_hits": route_hits,
            "overview_los": los_checks,
        }
    except Exception:
        ans = {"stamp": req["stamp"], "error": traceback.format_exc()}
    p = Path(req["response"])
    tmp = p.with_suffix(".tmp")
    tmp.write_text(json.dumps(ans, indent=2))
    tmp.replace(p)
'''


def probe_canyon_site(client, task, work):
    mod = work / "ue_canyon_probe_mod.py"
    runner = work / "ue_canyon_probe_run.py"
    req_path = work / "ue_canyon_probe_req.json"
    res_path = work / "ue_canyon_probe_res.json"
    mod.write_text(UE_CANYON_PROBE_SOURCE, encoding="utf-8")
    runner.write_text(
        f"import sys\nsys.path.insert(0, {str(work)!r})\nfrom ue_canyon_probe_mod import run\nrun({str(req_path)!r})\n",
        encoding="utf-8",
    )
    sample_ts = [0.0, 3.0, 6.1, 10.6, 15.1, 18.6, 22.6]
    routes = {
        n: [reference_pose(task, n, ts)[0].tolist() for ts in sample_ts]
        for n in NAMES
    }
    los_targets = {
        "start_center": task["site"]["start_center_ned_m"],
        "left_pass": [119.0, 3.0, task["parameters"]["flight_z_ned_m"]],
        "right_pass": [119.0, -24.2, task["parameters"]["flight_z_ned_m"]],
        "rejoin_left": [91.0, 1.5, task["parameters"]["flight_z_ned_m"]],
        "rejoin_right": [91.0, -7.5, task["parameters"]["flight_z_ned_m"]],
    }
    write_json(req_path, {
        "stamp": 1,
        "response": str(res_path),
        "ue_origin_cm": UE_ORIGIN_CM,
        "pier_actor_name": task["site"]["pier"]["actor_name"],
        "overview_eye_ned_m": OVERVIEW_EYE_NED_M,
        "routes": routes,
        "los_targets": los_targets,
    })
    if res_path.exists():
        res_path.unlink()
    if not client.simRunConsoleCommand(f'py "{runner}"'):
        raise RuntimeError("UE rejected Canyon L2-4 site probe")
    deadline = time.monotonic() + 30.0
    while time.monotonic() < deadline:
        if res_path.is_file():
            res = json.loads(res_path.read_text(encoding="utf-8"))
            if res.get("stamp") == 1:
                break
        time.sleep(0.05)
    else:
        raise TimeoutError("UE Canyon L2-4 site probe timed out")
    if "error" in res:
        raise RuntimeError(f"UE Canyon L2-4 probe failed: {res['error']}")
    if res["route_hits"]:
        raise RuntimeError(f"Split bypass corridor obstructed: {res['route_hits']}")
    blocked_los = {k: v for k, v in res["overview_los"].items() if v is not None}
    if blocked_los:
        print(f"Warning: overview LOS partial occlusion: {blocked_los}", flush=True)
    return res


@contextmanager
def owned_scene(task, work, *, graphics_adapter=None, port=41595, startup_timeout=1800,
                settle_seconds=15.0, rpc_timeout=300):
    scene = SCENES["canyon"]
    spawn_origins = {
        "Drone1": [148.0, -7.5, -0.6],
        "Drone2": [148.0, -10.5, -0.6],
        "Drone3": [148.0, -13.5, -0.6],
        "Drone4": [148.0, -16.5, -0.6],
    }
    req = {
        "scene_id": "canyon",
        "capture": {},
        "initial_state": {"mode": "airborne_formation", "heading_degrees": task["site"]["heading_deg"]},
        "spawn_positions_ned_m": [
            {"vehicle_name": n, **dict(zip("xyz", spawn_origins[n]))}
            for n in NAMES
        ],
    }
    settings = settings_for(req, {n: task["site"]["heading_deg"] for n in NAMES})
    if port == 0:
        with socket.socket() as reservation:
            reservation.bind(("127.0.0.1", 0))
            port = reservation.getsockname()[1]
    token = uuid.uuid4().hex
    settings.update(SettingsVersion=1.2, ApiServerPort=port, BenchmarkInstance=token)
    for vehicle in settings["Vehicles"].values():
        vehicle.pop("Sensors", None)
    settings_path = work / "airsim-settings.json"
    write_json(settings_path, settings)

    args = launch_args_for(scene, settings_path, work / "ue.log", capture=req["capture"])
    args.extend(["-Multiprocess", "-unattended", "-saveddirsuffix=cofly_l2_4"])
    if graphics_adapter is not None:
        args.append(f"-graphicsadapter={graphics_adapter}")
    print(f"Loading Canyon for CoFly-S L2-4 on loopback port {port} (gpu={graphics_adapter}); log {work / 'ue.log'}",
          flush=True)
    with (work / "launcher.log").open("wb") as log:
        game = subprocess.Popen(args, stdout=log, stderr=subprocess.STDOUT)
    client = None
    try:
        deadline = time.monotonic() + startup_timeout
        while time.monotonic() < deadline:
            if game.poll() is not None:
                raise RuntimeError(f"Canyon exited with {game.returncode}. See {work / 'ue.log'}")
            try:
                with socket.create_connection(("127.0.0.1", port), timeout=0.5):
                    break
            except OSError:
                time.sleep(0.5)
        else:
            raise TimeoutError(f"Canyon RPC startup timed out after {startup_timeout}s")
        client = air.MultirotorClient(ip="127.0.0.1", port=port, timeout_value=rpc_timeout)
        if json.loads(client.getSettingsString()).get("BenchmarkInstance") != token:
            raise RuntimeError("Unexpected game instance")
        if set(client.listVehicles()) != set(NAMES):
            raise RuntimeError(f"Expected {NAMES}, got {client.listVehicles()}")
        time.sleep(settle_seconds)
        client.simPause(True)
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
    default_timeout = int(os.environ.get("SWARM_FLOW_UE_STARTUP_TIMEOUT_SECONDS", "1800"))
    env_adapter = os.environ.get("SWARM_FLOW_UE_GRAPHICS_ADAPTER")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, help="New run directory (default: dated dataset runs)")
    parser.add_argument("--graphics-adapter", type=int,
                        default=int(env_adapter) if env_adapter is not None and env_adapter != "" else 5,
                        help="Vulkan GPU adapter index passed as -graphicsadapter=N (default: 5)")
    parser.add_argument("--port", type=int, default=41595, help="AirSim RPC port (default: 41595)")
    parser.add_argument("--startup-timeout", type=int, default=default_timeout,
                        help="Seconds to wait for UE AirSim RPC startup (default: 1800)")
    parser.add_argument("--settle-seconds", type=float, default=15.0,
                        help="Seconds to let Canyon AssetRegistryGather settle before pausing")
    parser.add_argument("--rpc-timeout", type=int, default=300,
                        help="AirSim RPC socket timeout in seconds")
    parser.add_argument("--keep-work", action="store_true",
                        help="Keep temporary UE log/work directory after publishing")
    args = parser.parse_args()

    now = datetime.now()
    output = args.output or DATA / "runs" / now.date().isoformat() / now.strftime("cofly_l2_4_split_bypass_%H%M%S_%f")
    output = output.resolve()
    if output.exists():
        parser.error(f"Run already exists: {output}")
    output.parent.mkdir(parents=True, exist_ok=True)

    with BenchJob(DATA, TASK_ID, "L2-4 分向绕经与汇合 — 峡谷河道分汊两侧绕经并下游复队", output) as job:
        work = Path(tempfile.mkdtemp(prefix="l2-4-split-bypass-"))
        nominal_task = make_task()
        job.stage("加载 Canyon 峡谷场景")
        with owned_scene(nominal_task, work, graphics_adapter=args.graphics_adapter,
                         port=args.port, startup_timeout=args.startup_timeout,
                         settle_seconds=args.settle_seconds, rpc_timeout=args.rpc_timeout) as (client, spawn_origins):
            job.stage("核验分汊左右通道净空并采集 4 机轨迹")
            probe_info = probe_canyon_site(client, nominal_task, work)
            measured_gz = probe_info["measured_ground_z_ned_m"]
            print(f"Live UE verified Canyon Pillar (119,-12); measured riverbed Z_ned={measured_gz:.4f}m, route_hits=0", flush=True)
            task = make_task(ground_z_ned_m=measured_gz)
            capture(client, task, work, spawn_origins)
            write_json(work / "episode" / "scene.json", {
                "site_id": task["site"]["site_id"],
                "map": task["map"],
                "pier_probe": probe_info["pier"],
                "measured_ground_z_ned_m": measured_gz,
                "route_hits": probe_info["route_hits"],
                "overview_los": probe_info["overview_los"],
                "overview_eye_ned_m": OVERVIEW_EYE_NED_M,
                "overview_look_ned_m": OVERVIEW_LOOK_NED_M,
                "spawn_origins_ned_m": spawn_origins,
            })
        from verify import verify_recording
        job.stage("复核轨迹与视频")
        verify_recording(work / "episode", work / "episode" / "start_finish.jpg", require_demo=True)
        sys.path.insert(0, str(DATA / "skills/multidrone-benchmark/scripts"))
        from verify_media import verify_media
        media = verify_media(work / "episode", ["overview", "demo"])
        if not media["media_verified"]:
            raise RuntimeError(f"Media verification failed: {media}")
        job.stage("发布实例")
        with tempfile.TemporaryDirectory(prefix=".l2-4-", dir=output.parent) as staging:
            ready = Path(staging) / "episode"
            shutil.copytree(work / "episode", ready)
            job.publish(ready)
        bench_dir = Path(__file__).resolve().parent
        for fname in ("demo_video.mp4", "metrics.json", "trajectory.json"):
            shutil.copy2(output / fname, bench_dir / fname)
        if args.keep_work:
            print(f"Kept work directory {work}", flush=True)
        else:
            shutil.rmtree(work)
    print(f"Published {output}", flush=True)


if __name__ == "__main__":
    main()
