"""Launch Coast UE 5.8.3, spawn 3D orange-red lighthouse marker, probe clearance, and record L3-3."""
from __future__ import annotations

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

try:
    import av
except ImportError:
    av = None

try:
    import cosysairsim as air
except ImportError:
    air = None

HERE = Path(__file__).resolve().parent
DATA = HERE.parents[1]
_SERVICE_DIR = DATA / "service"
if _SERVICE_DIR.is_dir() and str(_SERVICE_DIR) not in sys.path:
    sys.path.insert(0, str(_SERVICE_DIR))

try:
    from runtime import SCENES, launch_args_for, settings_for  # noqa: E402
except ImportError:
    SCENES = None
    launch_args_for = None
    settings_for = None

from controller import T_TOTAL_MAX, capture_episode, reference_pose  # noqa: E402
from evaluator import (  # noqa: E402
    TASK_SPEC_PATH,
    build_task_manifest,
    derive_verify_station,
    initial_staging_positions,
    load_frames,
    load_spec,
    score_directory,
    write_json,
)

UE_COAST_PROBE_SOURCE = r'''
import json, math, traceback
from pathlib import Path
import unreal as u

def run(req_path):
    req = json.loads(Path(req_path).read_text())
    try:
        w = u.find_object(None, "/Game/SwarmFlow/Field/Coast.Coast")
        actors = u.GameplayStatics.get_all_actors_of_class(w, u.StaticMeshActor)
        terrains = [a for a in actors if a.get_actor_label() == "CoastTerrain"]
        if len(terrains) != 1:
            raise RuntimeError(f"Expected 1 CoastTerrain actor, got {len(terrains)}")
        finials = [a for a in actors if a.get_actor_label() == "Finial"]
        towers = [a for a in actors if a.get_actor_label() == "BeaconTower"]
        if not finials or not towers:
            raise RuntimeError(f"Lighthouse actors missing: finials={len(finials)}, towers={len(towers)}")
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
            return {"actor": act.get_actor_label() if act else None, "impact_ned_m": [float(imp.x), float(imp.y), -float(imp.z)]}

        cx, cy = req["target_2d_ned_m"]
        finial_hit = trace([cx, cy, -32.0], [cx, cy, 0.0], radius_m=0.4)
        az_rad = math.radians(req["marker_azimuth_deg"])
        z_wall = req["marker_z_ned_m"]
        wall_hit = trace(
            [cx + 6.0 * math.cos(az_rad), cy + 6.0 * math.sin(az_rad), z_wall],
            [cx, cy, z_wall],
            radius_m=0.0,
        )
        measured_wall_radius_m = None
        if wall_hit and wall_hit["actor"] == "BeaconTower":
            ix, iy = wall_hit["impact_ned_m"][:2]
            measured_wall_radius_m = math.hypot(ix - cx, iy - cy)

        path_hits = []
        for name, pts in req["flight_paths"].items():
            for p0, p1 in zip(pts[:-1], pts[1:]):
                h = trace(p0, p1, radius_m=0.9)
                if h and h["actor"] != "BP_FlyingPawn":
                    path_hits.append({"drone": name, "hit": h})

        eye = req["overview_eye_ned_m"]
        los_hits = []
        target_actors = {"BP_FlyingPawn", None, "BeaconTower", "Finial", "Lantern", "LanternRoof", "Eaves", "Gallery", "Rail", "Frame", "Base", "TowerWindow"}
        for deg in range(0, 360, 45):
            a = math.radians(deg)
            tgt = [cx + req["radius_m"] * math.cos(a), cy + req["radius_m"] * math.sin(a), req["orbit_z_ned_m"]]
            lh = trace(eye, tgt, radius_m=0.0)
            if lh and lh["actor"] not in target_actors:
                los_hits.append({"deg": deg, "hit": lh})

        ans = {
            "stamp": req["stamp"],
            "finial_probe": finial_hit,
            "wall_probe": wall_hit,
            "measured_wall_radius_m": measured_wall_radius_m,
            "path_hits": path_hits,
            "los_hits": los_hits,
        }
    except Exception:
        ans = {"stamp": req["stamp"], "error": traceback.format_exc()}
    p = Path(req["response"])
    tmp = p.with_suffix(".tmp")
    tmp.write_text(json.dumps(ans, indent=2))
    tmp.replace(p)
'''

UE_PAINT_MARKER_SOURCE = r'''
import json, traceback
from pathlib import Path
import unreal as u

def run(req_path):
    req = json.loads(Path(req_path).read_text())
    try:
        w = u.find_object(None, "/Game/SwarmFlow/Field/Coast.Coast")
        if not w:
            raise RuntimeError("Coast world not loaded")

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

        m_red, red_src = pick_material(req["red_materials"], [0.95, 0.14, 0.02])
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


def _run_ue_python(client, work: Path, tag: str, source: str, payload: dict, timeout_s: float = 30.0) -> dict:
    mod = work / f"{tag}_mod.py"
    runner = work / f"{tag}_run.py"
    req_path = work / f"{tag}_req.json"
    res_path = work / f"{tag}_res.json"
    res_path.unlink(missing_ok=True)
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


def spawn_lighthouse_marker(client, task: dict, work: Path) -> dict:
    """Spawn flush-mounted high-contrast 3D orange-red marker + white backing frame on CoastLighthouse."""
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
        raise RuntimeError(f"Failed to spawn 3D orange-red marker {mg['actor_name']}")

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
        f"Spawned 3D marker '{actual_marker}' on {mg['wall_face']} lighthouse wall "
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


def probe_coast_site(client, task: dict, work: Path) -> dict:
    """Verify Coast.umap lighthouse wall, 4-drone flight + verify corridors, and overview LOS."""
    dp_cfg = task["nominal_dropout"]
    mg = task["marker_geometry"]
    flight_paths = {
        n: [
            reference_pose(
                task,
                n,
                T_TOTAL_MAX * k / 64.0,
                marker_info=mg,
                t_sweep_start_actual=6.6,
                dropout_az_deg=dp_cfg["dropout_az_deg"],
                t_drop_actual=14.0,
                t_cleared_actual=32.5,
            )[0].tolist()
            for k in range(65)
        ]
        for n in task["names"]
    }
    # Add direct check for close-up verify station
    ver_pt = derive_verify_station(task, mg)["world_ned_m"]
    stby_pt = task["agents"][dp_cfg["verifier_agent"]]["standby"]["world_ned_m"]
    flight_paths["verifier_verify_direct"] = [stby_pt, ver_pt]

    res = _run_ue_python(
        client,
        work,
        "ue_coast_probe",
        UE_COAST_PROBE_SOURCE,
        {
            "target_2d_ned_m": task["target"]["target_2d_ned_m"],
            "marker_azimuth_deg": mg["azimuth_deg"],
            "marker_z_ned_m": mg["center_world_ned_m"][2],
            "radius_m": task["parameters"]["orbit_radius_m"],
            "orbit_z_ned_m": task["parameters"]["orbit_z_ned_m"],
            "overview_eye_ned_m": task["overview_camera"]["eye_ned_m"],
            "flight_paths": flight_paths,
        },
    )
    if not res["finial_probe"] or res["finial_probe"]["actor"] not in ("Finial", "LanternRoof", "BeaconTower"):
        raise RuntimeError(f"Lighthouse positive control failed: {res['finial_probe']}")
    if res["path_hits"]:
        raise RuntimeError(f"Flight/park clearance obstructed: {res['path_hits']}")
    if res["los_hits"]:
        raise RuntimeError(f"Overview LOS obstructed: {res['los_hits']}")
    return res


@contextmanager
def owned_coast_scene(
    task: dict,
    work: Path,
    *,
    graphics_adapter: int = 1,
    port: int = 41603,
    saved_dir_suffix: str = "cofly_l3_3",
    startup_timeout: int = 1800,
    rpc_timeout: int = 300,
    settle_seconds: float = 3.0,
):
    """Start an isolated Coast UE 5.8.3 process and guarantee clean teardown."""
    scene = SCENES["coast"]
    names = list(task["names"])
    start_slots = initial_staging_positions(task)
    t2d = task["target"]["target_2d_ned_m"]
    yaws = {
        n: math.degrees(math.atan2(t2d[1] - start_slots[n][1], t2d[0] - start_slots[n][0]))
        for n in names
    }

    req = {
        "scene_id": "coast",
        "capture": {},
        "initial_state": {"mode": "airborne_formation", "heading_degrees": 0.0},
        "spawn_positions_ned_m": [
            {"vehicle_name": n, **dict(zip("xyz", start_slots[n]))}
            for n in names
        ],
    }
    settings = settings_for(req, yaws)
    settings["SettingsVersion"] = 1.2
    settings.update(ApiServerPort=port, BenchmarkInstance=uuid.uuid4().hex)
    for vehicle in settings["Vehicles"].values():
        vehicle.pop("Sensors", None)
    settings_path = work / "airsim-settings.json"
    write_json(settings_path, settings)

    args = launch_args_for(scene, settings_path, work / "ue.log", capture=req["capture"])
    args.extend(["-Multiprocess", "-unattended", f"-saveddirsuffix={saved_dir_suffix}", f"-graphicsadapter={graphics_adapter}"])
    print(f"Launching Coast UE 5.8.3 on port {port} GPU {graphics_adapter} suffix={saved_dir_suffix}", flush=True)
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
            raise TimeoutError(f"Coast UE RPC timed out after {startup_timeout}s")

        client = air.MultirotorClient(ip="127.0.0.1", port=port, timeout_value=rpc_timeout)
        if json.loads(client.getSettingsString()).get("BenchmarkInstance") != settings["BenchmarkInstance"]:
            raise RuntimeError("Connected to unexpected UE instance")
        if set(client.listVehicles()) != set(names):
            raise RuntimeError(f"Expected vehicles {names}, got {client.listVehicles()}")
        client.simPause(True)
        time.sleep(settle_seconds)
        yield client, start_slots
    finally:
        if client is not None:
            try:
                client.client.close()
            except Exception:
                pass
        if game.poll() is None:
            game.terminate()
            try:
                game.wait(timeout=30)
            except subprocess.TimeoutExpired:
                game.kill()
                game.wait()


def verify_mp4_stream(mp4_path: Path, expected_frames: int, expected_size: tuple[int, int]) -> None:
    """Decode and verify MP4 frame count and resolution via PyAV."""
    if av is None:
        raise RuntimeError("PyAV (`av`) is required to verify demo_video.mp4")
    count = 0
    with av.open(str(mp4_path)) as container:
        if len(container.streams.video) != 1:
            raise RuntimeError(f"{mp4_path}: expected 1 video stream")
        for frame in container.decode(video=0):
            if (frame.width, frame.height) != expected_size:
                raise RuntimeError(f"{mp4_path}: unexpected resolution {(frame.width, frame.height)}")
            count += 1
    if count != expected_frames:
        raise RuntimeError(f"{mp4_path}: expected {expected_frames} frames, decoded {count}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=HERE)
    parser.add_argument("--graphics-adapter", type=int, default=1)
    parser.add_argument("--port", type=int, default=41603)
    parser.add_argument("--saveddirsuffix", default="cofly_l3_3")
    parser.add_argument("--startup-timeout", type=int, default=1800)
    parser.add_argument("--rpc-timeout", type=int, default=300)
    parser.add_argument("--marker-azimuth", type=float, default=None, help="Override 3D marker azimuth (deg)")
    parser.add_argument("--evaluate-only", "--offline-verify", action="store_true", dest="evaluate_only")
    parser.add_argument("--keep-work", action="store_true")
    args = parser.parse_args()

    spec = load_spec(TASK_SPEC_PATH)
    task = build_task_manifest(spec, marker_azimuth_deg=args.marker_azimuth)
    if args.evaluate_only:
        metrics = score_directory(args.output_dir, TASK_SPEC_PATH)
        payload = load_frames(args.output_dir)
        frames = payload["frames"] if isinstance(payload, dict) else payload
        if av is not None and (args.output_dir / "demo_video.mp4").is_file():
            verify_mp4_stream(args.output_dir / "demo_video.mp4", len(frames), (1920, 1080))
        print(json.dumps({"evaluate_only": True, "metrics": metrics}, ensure_ascii=False, indent=2))
        sys.exit(0 if metrics["success"] else 1)

    if air is None or SCENES is None:
        raise RuntimeError("cosysairsim and service/runtime are required for live UE recording")

    work = Path(tempfile.mkdtemp(prefix="cofly-l3-3-"))
    try:
        with owned_coast_scene(
            task,
            work,
            graphics_adapter=args.graphics_adapter,
            port=args.port,
            saved_dir_suffix=args.saveddirsuffix,
            startup_timeout=args.startup_timeout,
            rpc_timeout=args.rpc_timeout,
        ) as (client, spawn_origins):
            probe_res = probe_coast_site(client, task, work)
            if probe_res.get("measured_wall_radius_m") is not None:
                task = build_task_manifest(
                    spec,
                    wall_radius_m=probe_res["measured_wall_radius_m"],
                    marker_azimuth_deg=args.marker_azimuth,
                )
            print(
                f"Coast lighthouse probe OK: finial={probe_res['finial_probe']}, "
                f"wall_r={probe_res.get('measured_wall_radius_m')}",
                flush=True,
            )
            metrics = capture_episode(
                client, task, work, spawn_origins, args.output_dir, spawn_marker_fn=spawn_lighthouse_marker
            )

        payload = load_frames(args.output_dir)
        frames = payload["frames"] if isinstance(payload, dict) else payload
        verify_mp4_stream(args.output_dir / "demo_video.mp4", len(frames), (1920, 1080))
        print(
            f"L3-3 PASS: frames={metrics['frames']}, covered={metrics['covered_union_deg']:.2f}deg, "
            f"uncov_gap={metrics['uncovered_gap_deg']:.3f}deg, verify_hold={metrics['best_verify_hold_s']:.2f}s, "
            f"joint_hold={metrics['joint_terminal_hold_s']:.2f}s",
            flush=True,
        )
    finally:
        if not args.keep_work and work.exists():
            shutil.rmtree(work, ignore_errors=True)


if __name__ == "__main__":
    main()
