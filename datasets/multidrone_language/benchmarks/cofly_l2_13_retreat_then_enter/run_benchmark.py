"""Launch Forest UE 5.8.3 on CFS GPU, verify obstacle clearance, and record CoFly-S L2-13."""
import argparse
from contextlib import contextmanager
import json
from pathlib import Path
import shutil
import socket
import subprocess
import sys
import tempfile
import time
import uuid

BENCH_DIR = Path(__file__).resolve().parent
SERVICE_DIR = BENCH_DIR.parents[1] / "service"
if str(SERVICE_DIR) not in sys.path:
    sys.path.insert(0, str(SERVICE_DIR))

import cosysairsim as air  # noqa: E402
from runtime import SCENES, launch_args_for, settings_for  # noqa: E402

from controller import SEGMENTS, capture, reference_ned  # noqa: E402
from evaluator import DEFAULT_NAMES, TASK_SPEC_PATH, evaluate, load_frames, load_task_spec, write_json  # noqa: E402

UE_SITE_PROBE_SOURCE = r'''
import json, math, traceback
from pathlib import Path
import unreal as u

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
        r_ring = req["station_radius_m"]
        z_work = req["work_z_ned_m"]

        roof_hit = trace([cx, cy, -30.0], [cx, cy, 0.0], radius_m=0.3)
        ground_zs = []
        for i in range(16):
            ang = 2.0 * math.pi * i / 16.0
            px, py = cx + r_ring * math.cos(ang), cy + r_ring * math.sin(ang)
            h = trace([px, py, -3.0], [px, py, 5.0])
            if h and h["actor"] == "ForestTerrain":
                ground_zs.append(h["impact_ned_m"][2])
        mean_gz = sum(ground_zs) / len(ground_zs)

        ring_hits = []
        for i in range(36):
            a0 = 2.0 * math.pi * i / 36.0
            a1 = 2.0 * math.pi * ((i + 1) % 36) / 36.0
            p0 = [cx + r_ring * math.cos(a0), cy + r_ring * math.sin(a0), z_work]
            p1 = [cx + r_ring * math.cos(a1), cy + r_ring * math.sin(a1), z_work]
            h = trace(p0, p1, radius_m=1.0)
            if h and h["actor"] != "BP_FlyingPawn":
                ring_hits.append({"deg": i * 10, "hit": h})

        path_hits = []
        for label, pts in req["paths"].items():
            for p0, p1 in zip(pts[:-1], pts[1:]):
                h = trace(p0, p1, radius_m=0.8)
                if h and h["actor"] != "BP_FlyingPawn":
                    path_hits.append({"path": label, "hit": h})

        ans = {
            "stamp": req["stamp"],
            "roof_probe": roof_hit,
            "measured_ground_z_ned_m": mean_gz,
            "ring_hits": ring_hits,
            "path_hits": path_hits,
        }
    except Exception:
        ans = {"stamp": req["stamp"], "error": traceback.format_exc()}
    Path(req["response"]).write_text(json.dumps(ans, indent=2))
'''


def probe_forest_site(client, task, work, names=DEFAULT_NAMES):
    mod = work / "ue_site_probe_mod.py"
    runner = work / "ue_site_probe_run.py"
    req_path = work / "ue_site_probe_req.json"
    res_path = work / "ue_site_probe_res.json"
    mod.write_text(UE_SITE_PROBE_SOURCE, encoding="utf-8")
    runner.write_text(
        f"import sys\nsys.path.insert(0, {str(work)!r})\nfrom ue_site_probe_mod import run\nrun({str(req_path)!r})\n",
        encoding="utf-8",
    )
    total_s = sum(seg[2] for seg in SEGMENTS)
    paths = {
        name: [reference_ned(task, name, total_s * k / 24.0).tolist() for k in range(25)]
        for name in names
    }
    write_json(req_path, {
        "stamp": 1,
        "response": str(res_path),
        "target_2d_ned_m": task["target"]["target_2d_ned_m"],
        "station_radius_m": task["site"]["station_radius_m"],
        "work_z_ned_m": task["site"]["work_z_ned_m"],
        "paths": paths,
    })
    if not client.simRunConsoleCommand(f'py "{runner}"'):
        raise RuntimeError("UE rejected Forest site probe")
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
        raise RuntimeError(f"UE Forest probe error: {res['error']}")
    if not res["roof_probe"] or res["roof_probe"]["actor"] != "Roof":
        raise RuntimeError(f"Tower roof probe failed: {res['roof_probe']}")
    if res["ring_hits"]:
        raise RuntimeError(f"Station ring clearance obstructed: {res['ring_hits']}")
    if res["path_hits"]:
        raise RuntimeError(f"Flight path obstructed: {res['path_hits']}")
    return res


@contextmanager
def owned_scene(task, work, *, graphics_adapter=0, port=41593, startup_timeout=1800,
                settle_seconds=3.0, rpc_timeout=300, names=DEFAULT_NAMES):
    scene = SCENES["forest"]
    staging = task["reference_plan"]["phases"]["staging"]
    spawn_origins = {n: list(staging[n]["world_ned_m"]) for n in names}
    req = {
        "scene_id": "forest",
        "capture": {},
        "initial_state": {"mode": "airborne_formation", "heading_degrees": 0.0},
        "spawn_positions_ned_m": [
            {"vehicle_name": n, **dict(zip("xyz", spawn_origins[n]))}
            for n in names
        ],
    }
    settings = settings_for(req, {n: float(staging[n]["yaw_deg"]) for n in names})
    token = uuid.uuid4().hex
    settings.update(ApiServerPort=port, BenchmarkInstance=token)
    for vehicle in settings["Vehicles"].values():
        vehicle.pop("Sensors", None)
    settings_path = work / "airsim-settings.json"
    write_json(settings_path, settings)

    args = launch_args_for(scene, settings_path, work / "ue.log", capture=req["capture"])
    args.extend(["-Multiprocess", "-unattended", "-saveddirsuffix=cofly_l2_13"])
    if graphics_adapter is not None:
        args.append(f"-graphicsadapter={graphics_adapter}")
    print(f"Launching Forest UE 5.8.3 on port {port} (gpu={graphics_adapter})", flush=True)
    with (work / "launcher.log").open("wb") as log:
        game = subprocess.Popen(args, stdout=log, stderr=subprocess.STDOUT)
    client = None
    try:
        deadline = time.monotonic() + startup_timeout
        while time.monotonic() < deadline:
            if game.poll() is not None:
                raise RuntimeError(f"Forest exited {game.returncode}. See {work / 'ue.log'}")
            try:
                with socket.create_connection(("127.0.0.1", port), timeout=0.5):
                    break
            except OSError:
                time.sleep(0.5)
        else:
            raise TimeoutError(f"Forest RPC startup timed out after {startup_timeout}s")
        client = air.MultirotorClient(ip="127.0.0.1", port=port, timeout_value=rpc_timeout)
        if json.loads(client.getSettingsString()).get("BenchmarkInstance") != token:
            raise RuntimeError("Unexpected UE instance")
        if set(client.listVehicles()) != set(names):
            raise RuntimeError(f"Expected {names}, got {client.listVehicles()}")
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
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=BENCH_DIR)
    parser.add_argument("--spec", type=Path, default=TASK_SPEC_PATH)
    parser.add_argument("--graphics-adapter", type=int, default=0)
    parser.add_argument("--port", type=int, default=41593)
    parser.add_argument("--startup-timeout", type=int, default=1800)
    parser.add_argument("--rpc-timeout", type=int, default=300)
    parser.add_argument("--settle-seconds", type=float, default=3.0)
    parser.add_argument("--evaluate-only", action="store_true")
    args = parser.parse_args()

    task = load_task_spec(args.spec)
    if args.evaluate_only:
        frames = load_frames(args.output_dir / "trajectory.json")
        res = evaluate(task, frames)
        print(json.dumps(res, ensure_ascii=False, indent=2))
        sys.exit(0 if res["success"] else 1)

    work = Path(tempfile.mkdtemp(prefix="cofly-l2-13-"))
    try:
        with owned_scene(
            task,
            work,
            graphics_adapter=args.graphics_adapter,
            port=args.port,
            startup_timeout=args.startup_timeout,
            settle_seconds=args.settle_seconds,
            rpc_timeout=args.rpc_timeout,
        ) as (client, spawn_origins):
            probe_info = probe_forest_site(client, task, work)
            measured_gz = probe_info["measured_ground_z_ned_m"]
            print(f"Live UE verified tower & zero obstacles; ground Z={measured_gz:.4f}m", flush=True)
            task["site"]["ground_z_ned_m"] = float(measured_gz)
            capture(client, task, work, spawn_origins, args.output_dir)
    finally:
        shutil.rmtree(work, ignore_errors=True)

    offline_res = evaluate(task, load_frames(args.output_dir / "trajectory.json"))
    if not offline_res["success"]:
        raise RuntimeError(f"Offline re-evaluation failed: {offline_res['checks']}")
    print("Offline re-evaluation verified PASS", flush=True)


if __name__ == "__main__":
    main()
