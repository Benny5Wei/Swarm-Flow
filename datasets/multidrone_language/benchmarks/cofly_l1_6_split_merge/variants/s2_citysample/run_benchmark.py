"""Verify the native CitySample stone-tower corridors and record L1-6 S2."""
import argparse
from contextlib import contextmanager
import json
from pathlib import Path
import socket
import shutil
import subprocess
import sys
import tempfile
import time
import uuid

import av
import numpy as np

from controller import T_TOTAL_S, capture, reference_pose
from evaluator import BENCH_DIR, DATA, FLEET_COUNTS, evaluate, load_task_spec, score_run, write_json

_SERVICE_DIR = DATA / "service"
if _SERVICE_DIR.is_dir() and str(_SERVICE_DIR) not in sys.path:
    sys.path.insert(0, str(_SERVICE_DIR))

try:
    import cosysairsim as air  # noqa: E402
    from capture_streaming import wait_ready  # noqa: E402
    from runtime import SCENES, launch_args_for, settings_for  # noqa: E402
except ImportError:
    air = None
    wait_ready = None
    SCENES = None
    launch_args_for = None
    settings_for = None

UE_TOWER_PROBE_SOURCE = r'''
import json, traceback
from pathlib import Path
import unreal as u

def run(req_path):
    req = json.loads(Path(req_path).read_text(encoding="utf-8"))
    try:
        w = u.find_object(None, "/Game/Map/Big_City_LVL.Big_City_LVL")
        pawns = u.GameplayStatics.get_all_actors_of_class(w, u.Pawn)
        own = [p for p in pawns if p.get_name() in req["ignore_pawns"]]
        origin = req["ue_origin_cm"]

        def ned_to_ue(p):
            return u.Vector(origin[0] + p[0] * 100.0, origin[1] + p[1] * 100.0, origin[2] - p[2] * 100.0)

        def trace(a, b, r=0.0):
            args = (u.TraceTypeQuery.ECC_VISIBILITY, True, own, u.DrawDebugTrace.NONE, False)
            su, eu = ned_to_ue(a), ned_to_ue(b)
            h = u.SystemLibrary.sphere_trace_single(w, su, eu, r * 100.0, *args) if r > 0 else u.SystemLibrary.line_trace_single(w, su, eu, *args)
            if not h:
                return None
            d = h.to_dict()
            act = d.get("hit_actor")
            imp = d["impact_point"]
            return {"actor": act.get_actor_label() if act else None,
                    "ned": [(imp.x - origin[0]) / 100.0, (imp.y - origin[1]) / 100.0, (origin[2] - imp.z) / 100.0]}

        path_hits = []
        for n, pts in req["paths"].items():
            for p0, p1 in zip(pts[:-1], pts[1:]):
                h = trace(p0, p1, r=0.8)
                if h:
                    path_hits.append({"drone": n, "p0": p0, "p1": p1, "hit": h})

        tower_hits = [trace(front, rear, r=0.8) for front, rear in req["tower_crossings"]]
        view_hits = {}
        for name, path in req["paths"].items():
            view_hits[name] = [trace(path[0], anchor) for anchor in req["facade_anchors_ned_m"]]

        ans = {"stamp": req["stamp"], "path_hits": path_hits,
               "tower_hits": tower_hits, "first_view_obstructions": view_hits}
    except Exception:
        ans = {"stamp": req["stamp"], "error": traceback.format_exc()}
    Path(req["response"]).write_text(json.dumps(ans, indent=2), encoding="utf-8")
'''


def probe_tower_corridors(client, task, work):
    mod = work / "ue_tower_probe_mod.py"
    runner = work / "ue_tower_probe_run.py"
    req_path = work / "ue_tower_probe_req.json"
    res_path = work / "ue_tower_probe_res.json"
    mod.write_text(UE_TOWER_PROBE_SOURCE, encoding="utf-8")
    runner.write_text(
        f"import sys\nsys.path.insert(0, {str(work)!r})\nfrom ue_tower_probe_mod import run\nrun({str(req_path)!r})\n",
        encoding="utf-8",
    )
    ts = np.linspace(0.0, T_TOTAL_S, 133)
    paths = {n: [reference_pose(task, n, t)[0].tolist() for t in ts] for n in task["agents"]}
    front_x, tower_y, tower_z = task["scene_cues"]["tower_front_ned_m"]
    facade_anchors = [[front_x + 0.5, tower_y + dy, tower_z] for dy in (-4.0, 0.0, 4.0)]
    crossings = [[[front_x + 4.0, y, z], [front_x - 4.0, y, z]]
                 for y in (tower_y - 4.0, tower_y, tower_y + 4.0)
                 for z in (tower_z - 1.0, tower_z, tower_z + 1.0)]
    write_json(req_path, {
        "stamp": 1,
        "response": str(res_path),
        "ue_origin_cm": task["frame"]["ue_origin_cm"],
        "ignore_pawns": list(task["agents"]),
        "paths": paths,
        "tower_crossings": crossings,
        "facade_anchors_ned_m": facade_anchors,
    })
    res_path.unlink(missing_ok=True)
    if not client.simRunConsoleCommand(f'py "{runner}"'):
        raise RuntimeError("UE rejected CitySample tower probe")
    deadline = time.monotonic() + 30.0
    while time.monotonic() < deadline:
        if res_path.is_file():
            res = json.loads(res_path.read_text(encoding="utf-8"))
            if res.get("stamp") == 1:
                break
        time.sleep(0.05)
    else:
        raise TimeoutError("UE CitySample tower probe timed out")
    if "error" in res:
        raise RuntimeError(f"UE CitySample tower probe failed: {res['error']}")
    if res["path_hits"]:
        raise RuntimeError(f"CitySample corridor obstructed: {res['path_hits']}")
    if any(not hit or abs(hit["ned"][0] - front_x) > 1.0 for hit in res["tower_hits"]):
        raise RuntimeError(f"No continuous tower front across the flight layer: {res['tower_hits']}")
    if any(sum(hit is None for hit in hits) < 2 for hits in res["first_view_obstructions"].values()):
        raise RuntimeError(f"Stone tower is obscured from a starting camera: {res['first_view_obstructions']}")
    res["first_fpv_native_anchors_ned_m"] = facade_anchors
    return res


@contextmanager
def owned_scene(task, work, *, graphics_adapter=1, port=41722, saveddirsuffix="cofly_l1c_l16_s2",
                startup_timeout=1800, streaming_timeout=240.0, settle_seconds=12.0, rpc_timeout=300):
    scene = SCENES["citysample"]
    heading = float(task["site"]["heading_deg"])
    spawn_origins = {n: list(task["agents"][n]["start"]["world_ned_m"]) for n in task["agents"]}
    req = {
        "scene_id": "citysample",
        "capture": {},
        "initial_state": {"mode": "airborne_formation", "heading_degrees": heading},
        "spawn_positions_ned_m": [{"vehicle_name": n, **dict(zip("xyz", spawn_origins[n]))} for n in task["agents"]],
    }
    settings = settings_for(req, {n: heading for n in task["agents"]})
    token = uuid.uuid4().hex
    settings.update(SettingsVersion=1.2, ApiServerPort=port, BenchmarkInstance=token)
    for vehicle in settings["Vehicles"].values():
        vehicle.pop("Sensors", None)
    settings_path = work / "airsim-settings.json"
    write_json(settings_path, settings)

    streaming = work / "streaming-request.json"
    write_json(streaming, {
        "schema": "capture-region-streaming-v1",
        "nonce": token,
        "result_path": str(work / "streaming-response.json"),
        "radius_m": 150.0,
        "center_world_ned_m": task["scene_cues"]["tower_center_ned_m"],
    })

    args = launch_args_for(scene, settings_path, work / "ue.log", capture=req["capture"], streaming_request=streaming)
    args.extend(["-Multiprocess", "-unattended", f"-saveddirsuffix={saveddirsuffix}"])
    if graphics_adapter is not None:
        args.append(f"-graphicsadapter={graphics_adapter}")
    print(f"Launching CitySample UE 5.8.3 for L1-6 S2 on port={port}, gpu={graphics_adapter}", flush=True)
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
            raise TimeoutError("CitySample RPC startup timed out")
        client = air.MultirotorClient(ip="127.0.0.1", port=port, timeout_value=rpc_timeout)
        if json.loads(client.getSettingsString()).get("BenchmarkInstance") != token:
            raise RuntimeError("Unexpected game instance")
        if set(client.listVehicles()) != set(task["agents"]):
            raise RuntimeError(f"Expected {tuple(task['agents'])}, got {client.listVehicles()}")
        client.simPause(True)
        wait_ready(streaming, game, timeout=streaming_timeout)
        time.sleep(settle_seconds)
        yield client, spawn_origins
    finally:
        if client is not None:
            client.client.close()
        if game.poll() is None:
            game.terminate()
            try:
                game.wait(timeout=20)
            except subprocess.TimeoutExpired:
                game.kill()
                game.wait()


def verify_deliverables(out_dir):
    spec = load_task_spec(out_dir / "task_spec.json")
    traj = json.loads((out_dir / "trajectory.json").read_text(encoding="utf-8"))
    frames = traj["frames"] if isinstance(traj, dict) else traj
    res = evaluate(spec, frames)
    metrics = json.loads((out_dir / "metrics.json").read_text(encoding="utf-8"))
    if res != metrics or not res["success"]:
        raise RuntimeError("metrics.json disagrees with evaluator or failed")
    mp4 = out_dir / "demo_video.mp4"
    with av.open(str(mp4)) as container:
        decoded = sum(1 for _ in container.decode(video=0))
        if decoded != len(frames):
            raise RuntimeError(f"demo_video frame count {decoded} != {len(frames)}")
    print(f"Deliverables verified: frames={len(frames)}, mp4_bytes={mp4.stat().st_size}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--spec", type=Path)
    parser.add_argument("--drone-count", type=int, choices=FLEET_COUNTS)
    parser.add_argument("--output-dir", type=Path, default=BENCH_DIR)
    parser.add_argument("--graphics-adapter", type=int, default=1)
    parser.add_argument("--port", type=int, default=41722)
    parser.add_argument("--saveddirsuffix", type=str, default="cofly_l1c_l16_s2")
    parser.add_argument("--startup-timeout", type=int, default=1800)
    parser.add_argument("--settle-seconds", type=float, default=12.0)
    parser.add_argument("--rpc-timeout", type=int, default=300)
    parser.add_argument("--keyframe-dir", type=Path, default=None)
    parser.add_argument("--keep-work", action="store_true")
    parser.add_argument("--evaluate-only", action="store_true")
    args = parser.parse_args()

    if args.evaluate_only:
        res = score_run(args.output_dir, spec_path=args.spec)
        print(json.dumps(res, ensure_ascii=False, indent=2))
        sys.exit(0 if res["success"] else 1)

    task = load_task_spec(args.spec, args.drone_count)
    output_spec = args.output_dir / "task_spec.json"
    if output_spec.exists() and load_task_spec(output_spec) != task:
        parser.error("The output directory contains a different fleet configuration")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    if not output_spec.exists():
        write_json(output_spec, task)
    work = Path(tempfile.mkdtemp(prefix="l1c-l16-s2-city-"))
    try:
        with owned_scene(
            task, work,
            graphics_adapter=args.graphics_adapter,
            port=args.port,
            saveddirsuffix=args.saveddirsuffix,
            startup_timeout=args.startup_timeout,
            settle_seconds=args.settle_seconds,
            rpc_timeout=args.rpc_timeout,
        ) as (client, spawn_origins):
            proof = probe_tower_corridors(client, task, work)
            write_json(args.output_dir / "scene.json", proof)
            capture(client, task, work, spawn_origins, out_dir=args.output_dir.resolve(),
                    keyframe_dir=args.keyframe_dir, first_view_anchors=proof["first_fpv_native_anchors_ned_m"])
        verify_deliverables(args.output_dir.resolve())
    finally:
        if not args.keep_work:
            shutil.rmtree(work, ignore_errors=True)


if __name__ == "__main__":
    main()
