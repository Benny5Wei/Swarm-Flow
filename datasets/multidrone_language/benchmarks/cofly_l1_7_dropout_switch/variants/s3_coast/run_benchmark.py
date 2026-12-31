"""Launch Coast.umap on CFS UE 5.8.3, probe clearance, and record CoFly-S L1-7 S3 deliverables."""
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

import av

from controller import capture, reference_pose, total_motion_s
from evaluator import BENCH_DIR, DATA, NAMES, evaluate, load_task_spec, score_run, write_json

_SERVICE_DIR = DATA / "service"
if _SERVICE_DIR.is_dir() and str(_SERVICE_DIR) not in sys.path:
    sys.path.insert(0, str(_SERVICE_DIR))

try:
    import cosysairsim as air  # noqa: E402
    from runtime import SCENES, launch_args_for, settings_for  # noqa: E402
except ImportError:
    air = None
    SCENES = None
    launch_args_for = None
    settings_for = None

UE_COAST_PROBE_SOURCE = r'''
import json, traceback
from pathlib import Path
import unreal as u

def run(req_path):
    req = json.loads(Path(req_path).read_text(encoding="utf-8"))
    try:
        w = u.find_object(None, "/Game/SwarmFlow/Field/Coast.Coast")
        actors = u.GameplayStatics.get_all_actors_of_class(w, u.StaticMeshActor)
        terrains = [a for a in actors if a.get_actor_label() == "CoastTerrain"]
        if len(terrains) != 1:
            raise RuntimeError(f"Expected 1 CoastTerrain actor, got {len(terrains)}")
        origin = terrains[0].get_actor_location()

        def ned_to_ue(p):
            return origin + u.Vector(p[0] * 100.0, p[1] * 100.0, -p[2] * 100.0)

        def trace(start_ned, end_ned, radius_m=0.0):
            args = (u.TraceTypeQuery.ECC_VISIBILITY, True, [], u.DrawDebugTrace.NONE, False)
            su, eu = ned_to_ue(start_ned), ned_to_ue(end_ned)
            h = u.SystemLibrary.sphere_trace_single(w, su, eu, radius_m * 100.0, *args) if radius_m > 0 else u.SystemLibrary.line_trace_single(w, su, eu, *args)
            if not h:
                return None
            d = h.to_dict()
            act = d.get("hit_actor")
            imp = (d["impact_point"] - origin) / 100.0
            return {
                "actor": act.get_actor_label() if act else None,
                "impact_ned_m": [float(imp.x), float(imp.y), -float(imp.z)],
            }

        path_hits = []
        for name, pts in req["paths"].items():
            for p0, p1 in zip(pts[:-1], pts[1:]):
                h = trace(p0, p1, radius_m=0.9)
                if h and h["actor"] != "BP_FlyingPawn":
                    path_hits.append({"drone": name, "p0": p0, "p1": p1, "hit": h})

        eye = req["overview_eye_ned_m"]
        los_hits = []
        for label, pt in req["los_targets"].items():
            h = trace(eye, pt)
            if h and h["actor"] not in ("BP_FlyingPawn", None, "BeaconTower", "Finial", "Lantern"):
                los_hits.append({"target": label, "hit": h})

        ground_zs = []
        for xm in (10.0, 14.0, 18.0, 22.0, 26.0):
            for ym in (-11.0, -7.0, -3.0):
                g = trace([xm, ym, -12.0], [xm, ym, 10.0])
                if g and g["actor"] != "BP_FlyingPawn":
                    ground_zs.append(g["impact_ned_m"][2])
        mean_gz = sum(ground_zs) / len(ground_zs) if ground_zs else 0.0

        ans = {"stamp": req["stamp"], "path_hits": path_hits, "los_hits": los_hits, "measured_ground_z_ned_m": mean_gz}
    except Exception:
        ans = {"stamp": req["stamp"], "error": traceback.format_exc()}
    p = Path(req["response"])
    tmp = p.with_suffix(".tmp")
    tmp.write_text(json.dumps(ans, indent=2), encoding="utf-8")
    tmp.replace(p)
'''


def probe_coast_site(client, task, work):
    mod = work / "ue_coast_probe_mod.py"
    runner = work / "ue_coast_probe_run.py"
    req_path = work / "ue_coast_probe_req.json"
    res_path = work / "ue_coast_probe_res.json"
    mod.write_text(UE_COAST_PROBE_SOURCE, encoding="utf-8")
    runner.write_text(
        f"import sys\nsys.path.insert(0, {str(work)!r})\nfrom ue_coast_probe_mod import run\nrun({str(req_path)!r})\n",
        encoding="utf-8",
    )
    dur_s = total_motion_s(task)
    sample_ts = [dur_s * k / 32.0 for k in range(33)]
    paths = {n: [reference_pose(task, n, ts)[0].tolist() for ts in sample_ts] for n in NAMES}
    los_targets = {
        "lighthouse": task["site"]["landmark_aim_world_ned_m"],
        "diamond_center": [task["site"]["home_xy_ned_m"][0], task["site"]["home_xy_ned_m"][1], -task["site"]["aerial_shoot_alt_m"]],
        "dropout_park": task["dropout"]["park_station"]["world_ned_m"],
    }
    write_json(req_path, {
        "stamp": 1,
        "response": str(res_path),
        "paths": paths,
        "overview_eye_ned_m": task["overview_camera"]["eye_ned_m"],
        "los_targets": los_targets,
    })
    res_path.unlink(missing_ok=True)
    if not client.simRunConsoleCommand(f'py "{runner}"'):
        raise RuntimeError("UE rejected Coast site probe")
    deadline = time.monotonic() + 30.0
    while time.monotonic() < deadline:
        if res_path.is_file():
            res = json.loads(res_path.read_text(encoding="utf-8"))
            if res.get("stamp") == 1:
                break
        time.sleep(0.05)
    else:
        raise TimeoutError("UE Coast site probe timed out")
    if "error" in res:
        raise RuntimeError(f"UE Coast probe failed: {res['error']}")
    if res["path_hits"]:
        raise RuntimeError(f"Coast flight corridor obstructed: {res['path_hits']}")
    if res["los_hits"]:
        raise RuntimeError(f"Overview LOS obstructed: {res['los_hits']}")
    return res


@contextmanager
def owned_scene(task, work, *, graphics_adapter=1, port=41721, saveddirsuffix="cofly_l1c_l17_s3",
                startup_timeout=1800, settle_seconds=5.0, rpc_timeout=300):
    scene = SCENES["coast"]
    heading = float(task["site"]["heading_deg"])
    spawn_origins = {n: list(task["agents"][n]["start"]["world_ned_m"]) for n in NAMES}
    req = {
        "scene_id": "coast",
        "capture": {},
        "initial_state": {"mode": "airborne_formation", "heading_degrees": heading},
        "spawn_positions_ned_m": [{"vehicle_name": n, **dict(zip("xyz", spawn_origins[n]))} for n in NAMES],
    }
    settings = settings_for(req, {n: heading for n in NAMES})
    token = uuid.uuid4().hex
    settings.update(SettingsVersion=1.2, ApiServerPort=port, BenchmarkInstance=token)
    for vehicle in settings["Vehicles"].values():
        vehicle.pop("Sensors", None)
    settings_path = work / "airsim-settings.json"
    write_json(settings_path, settings)

    args = launch_args_for(scene, settings_path, work / "ue.log", capture=req["capture"])
    args.extend(["-Multiprocess", "-unattended", f"-saveddirsuffix={saveddirsuffix}"])
    if graphics_adapter is not None:
        args.append(f"-graphicsadapter={graphics_adapter}")
    print(f"Launching Coast UE 5.8.3 for L1-7 S3 on port={port}, gpu={graphics_adapter}", flush=True)
    with (work / "launcher.log").open("wb") as log:
        game = subprocess.Popen(args, stdout=log, stderr=subprocess.STDOUT)
    client = None
    try:
        deadline = time.monotonic() + startup_timeout
        while time.monotonic() < deadline:
            if game.poll() is not None:
                raise RuntimeError(f"Coast exited with {game.returncode}. See {work / 'ue.log'}")
            try:
                with socket.create_connection(("127.0.0.1", port), timeout=0.5):
                    break
            except OSError:
                time.sleep(0.5)
        else:
            raise TimeoutError("Coast RPC startup timed out")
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
    parser.add_argument("--spec", type=Path, default=BENCH_DIR / "task_spec.json")
    parser.add_argument("--output-dir", type=Path, default=BENCH_DIR)
    parser.add_argument("--graphics-adapter", type=int, default=1)
    parser.add_argument("--port", type=int, default=41721)
    parser.add_argument("--saveddirsuffix", type=str, default="cofly_l1c_l17_s3")
    parser.add_argument("--startup-timeout", type=int, default=1800)
    parser.add_argument("--settle-seconds", type=float, default=5.0)
    parser.add_argument("--rpc-timeout", type=int, default=300)
    parser.add_argument("--keyframe-dir", type=Path, default=None)
    parser.add_argument("--keep-work", action="store_true")
    parser.add_argument("--evaluate-only", action="store_true")
    args = parser.parse_args()

    if args.evaluate_only:
        res = score_run(args.output_dir, spec_path=args.spec)
        print(json.dumps(res, ensure_ascii=False, indent=2))
        sys.exit(0 if res["success"] else 1)

    task = load_task_spec(args.spec)
    work = Path(tempfile.mkdtemp(prefix="l1c-l17-s3-coast-"))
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
            probe_coast_site(client, task, work)
            capture(client, task, work, spawn_origins, out_dir=args.output_dir.resolve(), keyframe_dir=args.keyframe_dir)
        verify_deliverables(args.output_dir.resolve())
    finally:
        if not args.keep_work:
            shutil.rmtree(work, ignore_errors=True)


if __name__ == "__main__":
    main()
