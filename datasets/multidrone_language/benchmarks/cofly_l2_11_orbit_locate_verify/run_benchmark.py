"""Launch Forest UE 5.8.3 on CFS GPU, spawn 3D red tower marker, verify clearance, and record L2-11."""
import argparse
from contextlib import contextmanager
import json
import math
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

try:
    import cosysairsim as air  # noqa: E402
    from runtime import SCENES, launch_args_for, settings_for  # noqa: E402
except ImportError:  # Offline evaluation environment without AirSim/runtime deps
    air = None
    SCENES = None
    launch_args_for = None
    settings_for = None

from controller import DEPLOY_END_S, capture, scout_reference_pose  # noqa: E402
from evaluator import (  # noqa: E402
    NAMES,
    SCOUT_NAME,
    TASK_SPEC_PATH,
    VERIFIER_NAME,
    build_task_manifest,
    derive_verify_station,
    load_spec,
    score_directory,
    write_json,
)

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
        decks = [a for a in actors if a.get_actor_label() == "Deck"]
        if not decks:
            raise RuntimeError("Forest lookout tower Deck actor not found")
        origin = terrains[0].get_actor_location()
        deck_loc = (decks[0].get_actor_location() - origin) / 100.0
        deck_z_ned_m = -float(deck_loc.z)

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

        roof_hit = trace([cx, cy, -30.0], [cx, cy, 0.0], radius_m=0.3)
        ground_zs = []
        for i in range(16):
            ang = 2.0 * math.pi * i / 16.0
            px, py = cx + r_orb * math.cos(ang), cy + r_orb * math.sin(ang)
            h = trace([px, py, -3.0], [px, py, 5.0])
            if h and h["actor"] == "ForestTerrain":
                ground_zs.append(h["impact_ned_m"][2])
        mean_gz = sum(ground_zs) / len(ground_zs)

        ring_hits = []
        for i in range(36):
            a0 = 2.0 * math.pi * i / 36.0
            a1 = 2.0 * math.pi * ((i + 1) % 36) / 36.0
            p0 = [cx + r_orb * math.cos(a0), cy + r_orb * math.sin(a0), z_orb]
            p1 = [cx + r_orb * math.cos(a1), cy + r_orb * math.sin(a1), z_orb]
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
            "measured_deck_z_ned_m": deck_z_ned_m,
            "ring_hits": ring_hits,
            "path_hits": path_hits,
        }
    except Exception:
        ans = {"stamp": req["stamp"], "error": traceback.format_exc()}
    Path(req["response"]).write_text(json.dumps(ans, indent=2))
'''


UE_PAINT_MARKER_SOURCE = r'''
import json, traceback
from pathlib import Path
import unreal as u

def run(req_path):
    req = json.loads(Path(req_path).read_text())
    try:
        w = u.find_object(None, "/Game/SwarmFlow/Field/Forest.Forest")
        if not w:
            raise RuntimeError("Forest world not loaded")

        def pick_material(candidates, fallback_rgb):
            for path in candidates:
                try:
                    mat = u.load_asset(path)
                    if mat:
                        return mat, path
                except Exception:
                    pass
            base = u.load_asset("/Engine/BasicShapes/BasicShapeMaterial")
            if base:
                dyn = u.MaterialLibrary.create_dynamic_material_instance(w, base)
                if dyn:
                    col = u.LinearColor(*fallback_rgb, 1.0)
                    dyn.set_vector_parameter_value("Color", col)
                    dyn.set_vector_parameter_value("BaseColor", col)
                    return dyn, f"DynamicBasicShape({fallback_rgb})"
            raise RuntimeError(f"No material found in {candidates}")

        m_red, red_src = pick_material(req["red_materials"], [0.95, 0.02, 0.02])
        m_white, white_src = pick_material(req["white_materials"], [0.92, 0.92, 0.92])

        marker_painted = False
        frame_painted = False
        recent = []
        for a in u.GameplayStatics.get_all_actors_of_class(w, u.Actor):
            nm = a.get_name()
            lbl = a.get_actor_label() if hasattr(a, "get_actor_label") else ""
            tags = [str(t) for t in getattr(a, "tags", [])]
            keys = {nm, lbl, *tags}
            smcs = list(a.get_components_by_class(u.StaticMeshComponent))
            if smcs:
                recent.append([nm, lbl, tags])
            if not smcs:
                continue
            if req["marker_actor"] in keys:
                smcs[0].set_material(0, m_red)
                marker_painted = True
            elif req["frame_actor"] in keys:
                smcs[0].set_material(0, m_white)
                frame_painted = True

        ans = {
            "stamp": req["stamp"],
            "marker_painted": marker_painted,
            "frame_painted": frame_painted,
            "marker_material": red_src,
            "frame_material": white_src,
            "recent_actors": recent[-10:] if not (marker_painted and frame_painted) else [],
        }
    except Exception:
        ans = {"stamp": req["stamp"], "error": traceback.format_exc()}
    Path(req["response"]).write_text(json.dumps(ans, indent=2))
'''


def _run_ue_python(client, work, tag, source, payload, timeout_s=30.0):
    mod = work / f"{tag}_mod.py"
    runner = work / f"{tag}_run.py"
    req_path = work / f"{tag}_req.json"
    res_path = work / f"{tag}_res.json"
    if res_path.exists():
        res_path.unlink()
    mod.write_text(source, encoding="utf-8")
    runner.write_text(
        f"import sys\nsys.path.insert(0, {str(work)!r})\nfrom {tag}_mod import run\nrun({str(req_path)!r})\n",
        encoding="utf-8",
    )
    req_data = dict(payload)
    req_data["stamp"] = int(time.time() * 1000)
    req_data["response"] = str(res_path)
    write_json(req_path, req_data)
    if not client.simRunConsoleCommand(f'py "{runner}"'):
        raise RuntimeError(f"UE rejected python command for {tag}")
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        if res_path.is_file():
            res = json.loads(res_path.read_text(encoding="utf-8"))
            if res.get("stamp") == req_data["stamp"]:
                break
        time.sleep(0.05)
    else:
        raise TimeoutError(f"UE python command {tag} timed out")
    if "error" in res:
        raise RuntimeError(f"UE {tag} error: {res['error']}")
    return res


def spawn_tower_red_marker(client, task, work):
    """Spawn a flush-mounted high-contrast 3D red anomaly marker + white border on ForestLookoutTower."""
    mg = task["marker_geometry"]
    m_cfg = task["marker"]
    q_wall = air.euler_to_quaternion(0.0, 0.0, math.radians(mg["wall_yaw_deg"]))

    existing = set(client.simListSceneObjects())
    for cand in (mg["frame_actor_name"], mg["actor_name"]):
        if cand in existing:
            client.simDestroyObject(cand)

    frame_pose = air.Pose(air.Vector3r(*mg["frame_center_world_ned_m"]), q_wall)
    frame_scale = air.Vector3r(*mg["frame_size_m"])
    actual_frame = client.simSpawnObject(
        mg["frame_actor_name"], mg["asset_name"], frame_pose, frame_scale, False, False
    )
    if not actual_frame:
        raise RuntimeError(f"Failed to spawn marker backing frame {mg['frame_actor_name']}")

    marker_pose = air.Pose(air.Vector3r(*mg["center_world_ned_m"]), q_wall)
    marker_scale = air.Vector3r(*mg["size_m"])
    actual_marker = client.simSpawnObject(
        mg["actor_name"], mg["asset_name"], marker_pose, marker_scale, False, False
    )
    if not actual_marker:
        raise RuntimeError(f"Failed to spawn 3D red marker {mg['actor_name']}")

    paint_res = _run_ue_python(
        client,
        work,
        "ue_paint_marker",
        UE_PAINT_MARKER_SOURCE,
        {
            "marker_actor": actual_marker,
            "frame_actor": actual_frame,
            "red_materials": m_cfg.get("preferred_materials", []),
            "white_materials": m_cfg.get("frame_materials", []),
        },
    )
    if not paint_res.get("marker_painted"):
        raise RuntimeError(f"Failed to apply red material to {actual_marker}: {paint_res}")

    rb_pose = client.simGetObjectPose(actual_marker, ned=True)
    rb_pos = [float(rb_pose.position.x_val), float(rb_pose.position.y_val), float(rb_pose.position.z_val)]
    pos_err = math.dist(rb_pos, mg["center_world_ned_m"])
    if pos_err > 0.08:
        raise RuntimeError(
            f"Spawned marker pose mismatch: expected {mg['center_world_ned_m']}, got {rb_pos} (err={pos_err:.3f}m)"
        )

    print(
        f"Spawned 3D red marker '{actual_marker}' on {mg['wall_face']} wall "
        f"(az={mg['azimuth_deg']:.1f}d, pos={[round(v, 3) for v in rb_pos]}, mat={paint_res['marker_material']})",
        flush=True,
    )
    return {
        "red_anomaly_marker": {
            **mg,
            "actual_actor_name": actual_marker,
            "frame_actual_actor_name": actual_frame,
            "readback_center_world_ned_m": rb_pos,
            "material_applied": paint_res["marker_material"],
            "frame_material_applied": paint_res["frame_material"],
            "spawned": True,
        }
    }


def probe_forest_site(client, task, work):
    scout_deploy = [scout_reference_pose(task, DEPLOY_END_S * k / 15.0)[0].tolist() for k in range(16)]
    standby_pt = list(task["agents"][VERIFIER_NAME]["standby"]["world_ned_m"])
    verify_pt = list(derive_verify_station(task)["world_ned_m"])
    verifier_transit = [
        [standby_pt[j] + (verify_pt[j] - standby_pt[j]) * k / 15.0 for j in range(3)]
        for k in range(16)
    ]
    res = _run_ue_python(
        client,
        work,
        "ue_site_probe",
        UE_SITE_PROBE_SOURCE,
        {
            "target_2d_ned_m": task["target"]["target_2d_ned_m"],
            "orbit_radius_m": task["parameters"]["orbit_radius_m"],
            "orbit_z_ned_m": task["parameters"]["orbit_z_ned_m"],
            "paths": {
                f"{SCOUT_NAME}_deploy": scout_deploy,
                f"{VERIFIER_NAME}_verify_transit": verifier_transit,
            },
        },
    )
    if not res["roof_probe"] or res["roof_probe"]["actor"] != "Roof":
        raise RuntimeError(f"Tower roof probe failed: {res['roof_probe']}")
    if res["ring_hits"]:
        raise RuntimeError(f"Orbit ring clearance obstructed: {res['ring_hits']}")
    if res["path_hits"]:
        raise RuntimeError(f"Flight path obstructed: {res['path_hits']}")
    return res


@contextmanager
def owned_scene(task, work, *, graphics_adapter=3, port=41611, saveddirsuffix="cofly_l2_11_v2",
                startup_timeout=1800, settle_seconds=3.0, rpc_timeout=300):
    scene = SCENES["forest"]
    spawn_origins = {n: list(task["agents"][n]["start"]["world_ned_m"]) for n in NAMES}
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
    token = uuid.uuid4().hex
    settings.update(ApiServerPort=port, BenchmarkInstance=token)
    for vehicle in settings["Vehicles"].values():
        vehicle.pop("Sensors", None)
    settings_path = work / "airsim-settings.json"
    write_json(settings_path, settings)

    args = launch_args_for(scene, settings_path, work / "ue.log", capture=req["capture"])
    args.extend(["-Multiprocess", "-unattended", f"-saveddirsuffix={saveddirsuffix}"])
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
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=BENCH_DIR)
    parser.add_argument("--graphics-adapter", type=int, default=3)
    parser.add_argument("--port", type=int, default=41611)
    parser.add_argument("--saveddirsuffix", type=str, default="cofly_l2_11_v2")
    parser.add_argument("--startup-timeout", type=int, default=1800)
    parser.add_argument("--rpc-timeout", type=int, default=300)
    parser.add_argument("--settle-seconds", type=float, default=3.0)
    parser.add_argument("--marker-azimuth", type=float, default=None)
    parser.add_argument("--evaluate-only", action="store_true")
    args = parser.parse_args()

    if args.evaluate_only:
        res = score_directory(args.output_dir, TASK_SPEC_PATH)
        print(json.dumps(res, ensure_ascii=False, indent=2))
        sys.exit(0 if res["success"] else 1)

    spec = load_spec(TASK_SPEC_PATH)
    nominal_task = build_task_manifest(spec, marker_azimuth_deg=args.marker_azimuth)
    work = Path(tempfile.mkdtemp(prefix="cofly-l2-11-"))
    try:
        with owned_scene(
            nominal_task,
            work,
            graphics_adapter=args.graphics_adapter,
            port=args.port,
            saveddirsuffix=args.saveddirsuffix,
            startup_timeout=args.startup_timeout,
            settle_seconds=args.settle_seconds,
            rpc_timeout=args.rpc_timeout,
        ) as (client, spawn_origins):
            probe_info = probe_forest_site(client, nominal_task, work)
            measured_gz = probe_info["measured_ground_z_ned_m"]
            measured_dz = probe_info["measured_deck_z_ned_m"]
            print(
                f"Live UE verified tower & zero obstacles; ground Z={measured_gz:.4f}m, deck Z={measured_dz:.4f}m",
                flush=True,
            )
            task = build_task_manifest(
                spec,
                ground_z_ned_m=measured_gz,
                deck_z_ned_m=measured_dz,
                marker_azimuth_deg=args.marker_azimuth,
            )
            capture(client, task, work, spawn_origins, args.output_dir, spawn_marker_fn=spawn_tower_red_marker)
    except Exception:
        ue_log = work / "ue.log"
        if ue_log.is_file():
            tail = ue_log.read_text(encoding="utf-8", errors="replace").splitlines()[-40:]
            print("=== UE LOG TAIL ON ERROR ===", flush=True)
            print("\n".join(tail), flush=True)
        raise
    finally:
        shutil.rmtree(work, ignore_errors=True)

    offline_res = score_directory(args.output_dir, TASK_SPEC_PATH)
    if not offline_res["success"]:
        raise RuntimeError(f"Offline re-evaluation failed: {offline_res['checks']}")
    print("Offline re-evaluation verified PASS", flush=True)


if __name__ == "__main__":
    main()
