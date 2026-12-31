"""Launch isolated Coast.umap UE 5.8.3 instance, spawn 3D status beacons, record L3-11, and export deliverables."""
from __future__ import annotations

import argparse
from contextlib import ExitStack, contextmanager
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

import av
import cosysairsim as air

HERE = Path(__file__).resolve().parent
DATA = HERE.parents[1]
sys.path.insert(0, str(DATA / "service"))
from runtime import SCENES, VideoSink, launch_args_for, settings_for  # noqa: E402

from controller import (  # noqa: E402
    HZ,
    STEP,
    STREAM_SIZES,
    BeaconRecoveryPlanner,
    command_fleet,
    prepare_lighting,
    read_images,
    read_observations,
    render_demo_frame,
    setup_cameras,
)
from evaluator import (  # noqa: E402
    compute_beacon_geometry,
    evaluate,
    frame_metrics,
    load_task_spec,
    load_trajectory,
    write_json,
)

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

        tower_probes = {}
        for wid, mxy in req["tower_masts"].items():
            mx, my = mxy
            ground_hit = trace([mx + 8.0, my, -60.0], [mx + 8.0, my, 20.0])
            top_hit = trace([mx, my, -60.0], [mx, my, 5.0], radius_m=0.4)
            tower_probes[wid] = {"ground_hit": ground_hit, "top_hit": top_hit}

        eye = req["overview_eye_ned_m"]
        los_hits = []
        for wid, pt in req["standoffs"].items():
            h = trace(eye, pt)
            if h and h["actor"] not in ("BP_FlyingPawn", None, "BeaconTower", "Finial", "Lantern", "Mast", "Stripe", "Nacelle", "RotorHub", "Blade"):
                los_hits.append({"waypoint": wid, "hit": h})

        standoff_hits = []
        for wid, pt in req["standoffs"].items():
            h = trace([pt[0], pt[1], pt[2] - 4.0], [pt[0], pt[1], pt[2] + 4.0], radius_m=0.9)
            if h and h["actor"] != "BP_FlyingPawn":
                standoff_hits.append({"waypoint": wid, "hit": h})

        ans = {
            "stamp": req["stamp"],
            "tower_probes": tower_probes,
            "los_hits": los_hits,
            "standoff_hits": standoff_hits,
        }
    except Exception:
        ans = {"stamp": req["stamp"], "error": traceback.format_exc()}
    p = Path(req["response"])
    tmp = p.with_suffix(".tmp")
    tmp.write_text(json.dumps(ans, indent=2), encoding="utf-8")
    tmp.replace(p)
'''

UE_PAINT_BEACONS_SOURCE = r'''
import json, traceback
from pathlib import Path
import unreal as u

def run(req_path):
    req = json.loads(Path(req_path).read_text(encoding="utf-8"))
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
            raise RuntimeError(f"No material available for {candidates}")

        mats = req["materials"]
        mat_cache = {
            "off": pick_material([], mats["off_rgb"]),
            "green": pick_material(mats.get("green_materials", []), mats["green_rgb"]),
            "red": pick_material(mats.get("red_materials", []), mats["red_rgb"]),
            "white": pick_material(mats.get("frame_materials", []), mats["white_rgb"]),
        }

        updates = req["updates"]
        disable_col = set(req.get("disable_collision_actors", []))
        painted = {}
        for a in u.GameplayStatics.get_all_actors_of_class(w, u.Actor):
            nm = a.get_name()
            lbl = a.get_actor_label() if hasattr(a, "get_actor_label") else ""
            tags = [str(t) for t in getattr(a, "tags", [])]
            keys = {nm, lbl, *tags}
            hit = next((k for k in keys if k in updates or k in disable_col), None)
            if not hit:
                continue
            if hit in disable_col and hasattr(a, "set_actor_enable_collision"):
                a.set_actor_enable_collision(False)
            if hit in updates:
                smcs = list(a.get_components_by_class(u.StaticMeshComponent))
                if smcs:
                    mat_obj, mat_src = mat_cache[updates[hit]]
                    smcs[0].set_material(0, mat_obj)
                    painted[hit] = mat_src

        ans = {"stamp": req["stamp"], "painted": painted}
    except Exception:
        ans = {"stamp": req["stamp"], "error": traceback.format_exc()}
    p = Path(req["response"])
    tmp = p.with_suffix(".tmp")
    tmp.write_text(json.dumps(ans, indent=2), encoding="utf-8")
    tmp.replace(p)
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


def probe_coast_clearance(client: air.MultirotorClient, spec: dict, work: Path) -> dict:
    """Verify all 4 front-row Coast landmarks exist, standoff sites are clear, and overview LOS is unobstructed."""
    tower_masts = {tid: t["center_2d_ned_m"] for tid, t in spec["targets"].items()}
    standoffs = {tid: t["solo_standoff_ned_m"] for tid, t in spec["targets"].items()}
    res = _run_ue_python(
        client,
        work,
        "ue_coast_probe",
        UE_COAST_PROBE_SOURCE,
        {
            "tower_masts": tower_masts,
            "standoffs": standoffs,
            "overview_eye_ned_m": spec["overview_camera"]["eye_ned_m"],
        },
    )
    if res["standoff_hits"]:
        raise RuntimeError(f"Standoff position obstructed: {res['standoff_hits']}")
    if res["los_hits"]:
        raise RuntimeError(f"Overview LOS obstructed: {res['los_hits']}")
    return res


def spawn_status_beacons(client: air.MultirotorClient, spec: dict, work: Path) -> dict:
    """Spawn 3D status beacons & white backing collars on T1..T4 via simSpawnObject and verify poses."""
    mat_cfg = spec["beacon_materials"]
    asset_name = mat_cfg.get("asset_name", "Cube")
    existing = set(client.simListSceneObjects())

    for tid in spec["target_order"]:
        geom = compute_beacon_geometry(spec, tid)
        for cand in (geom["frame_actor_name"], geom["actor_name"]):
            if cand in existing:
                client.simDestroyObject(cand)

    updates: dict[str, str] = {}
    disable_col: list[str] = []
    spawned_info: dict[str, dict] = {}

    for tid in spec["target_order"]:
        geom = compute_beacon_geometry(spec, tid)
        q_wall = air.euler_to_quaternion(0.0, 0.0, math.radians(geom["yaw_deg"]))

        actual_frame = client.simSpawnObject(
            geom["frame_actor_name"],
            asset_name,
            air.Pose(air.Vector3r(*geom["frame_center_world_ned_m"]), q_wall),
            air.Vector3r(*geom["frame_size_m"]),
            False,
            False,
        )
        if not actual_frame:
            raise RuntimeError(f"Failed to spawn beacon collar {geom['frame_actor_name']}")

        actual_beacon = client.simSpawnObject(
            geom["actor_name"],
            asset_name,
            air.Pose(air.Vector3r(*geom["center_world_ned_m"]), q_wall),
            air.Vector3r(*geom["size_m"]),
            False,
            False,
        )
        if not actual_beacon:
            raise RuntimeError(f"Failed to spawn 3D beacon {geom['actor_name']}")

        updates[actual_frame] = "white"
        updates[actual_beacon] = "off"
        disable_col.extend([actual_frame, actual_beacon])

        rb_pose = client.simGetObjectPose(actual_beacon, ned=True)
        rb_pos = [float(rb_pose.position.x_val), float(rb_pose.position.y_val), float(rb_pose.position.z_val)]
        pos_err = math.dist(rb_pos, geom["center_world_ned_m"])
        if pos_err > 0.12:
            raise RuntimeError(f"Spawned beacon {actual_beacon} pose mismatch: {rb_pos} vs {geom['center_world_ned_m']}")

        spawned_info[tid] = {
            **geom,
            "actual_actor_name": actual_beacon,
            "frame_actual_actor_name": actual_frame,
            "readback_center_world_ned_m": rb_pos,
            "initial_state": "off",
        }

    paint_res = _run_ue_python(
        client,
        work,
        "ue_paint_beacons",
        UE_PAINT_BEACONS_SOURCE,
        {
            "materials": mat_cfg,
            "updates": updates,
            "disable_collision_actors": disable_col,
        },
    )
    print(f"Spawned 3D status beacons on T1..T4: {paint_res.get('painted', {})}", flush=True)
    return spawned_info


def update_beacon_color_ue(
    client: air.MultirotorClient,
    spec: dict,
    work: Path,
    spawned_info: dict,
    tid: str,
    color_state: str,
) -> str:
    """Dynamically paint tower `tid`'s spawned 3D beacon (`green` or `red`) in Coast UE."""
    actor_name = spawned_info[tid]["actual_actor_name"]
    paint_res = _run_ue_python(
        client,
        work,
        f"ue_paint_{tid}_{color_state}",
        UE_PAINT_BEACONS_SOURCE,
        {
            "materials": spec["beacon_materials"],
            "updates": {actor_name: color_state},
            "disable_collision_actors": [],
        },
    )
    mat_src = paint_res.get("painted", {}).get(actor_name, "unknown")
    print(f"3D Beacon {tid} ({actor_name}) -> {color_state.upper()} [{mat_src}]", flush=True)
    return mat_src


@contextmanager
def owned_coast_scene(
    spec: dict,
    work: Path,
    *,
    graphics_adapter: int = 7,
    port: int = 41611,
    saved_dir_suffix: str = "cofly_l3_11",
    startup_timeout: int = 1800,
    rpc_timeout: int = 300,
    settle_seconds: float = 3.0,
):
    """Start an isolated Coast UE 5.8.3 process and guarantee clean teardown."""
    scene = SCENES["coast"]
    names = list(spec["names"])
    spawn_origins = {n: list(spec["agents"][n]["start"]["world_ned_m"]) for n in names}
    req = {
        "scene_id": "coast",
        "capture": {},
        "initial_state": {"mode": "airborne_formation", "heading_degrees": 0.0},
        "spawn_positions_ned_m": [
            {"vehicle_name": n, **dict(zip("xyz", spawn_origins[n]))}
            for n in names
        ],
    }
    settings = settings_for(req, {n: float(spec["agents"][n]["start"]["yaw_deg"]) for n in names})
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

        time.sleep(1.0)
        last_err = None
        for _ in range(15):
            if game.poll() is not None:
                raise RuntimeError(f"Coast UE exited with {game.returncode}. See {work / 'ue.log'}")
            try:
                client = air.MultirotorClient(ip="127.0.0.1", port=port, timeout_value=rpc_timeout)
                if json.loads(client.getSettingsString()).get("BenchmarkInstance") != settings["BenchmarkInstance"]:
                    raise RuntimeError("Connected to unexpected UE instance")
                break
            except Exception as exc:
                last_err = exc
                if client is not None:
                    try:
                        client.client.close()
                    except Exception:
                        pass
                    client = None
                time.sleep(1.0)
        else:
            raise RuntimeError(f"Failed to connect to Coast UE RPC on port {port}: {last_err}")
        if set(client.listVehicles()) != set(names):
            raise RuntimeError(f"Expected vehicles {names}, got {client.listVehicles()}")
        client.simPause(True)
        time.sleep(settle_seconds)
        yield client, spawn_origins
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


def transcode_faststart(src_mp4: Path, dst_mp4: Path) -> None:
    """Encode crisp 1080p yuv420p H.264 MP4 <= 25 MB with +faststart moov atom at front."""
    for crf in ("20", "22", "24", "26"):
        tmp_mp4 = dst_mp4.with_suffix(".tmp.mp4")
        cmd = [
            "ffmpeg", "-y", "-i", str(src_mp4),
            "-fps_mode", "passthrough",
            "-c:v", "libx264", "-crf", crf, "-preset", "medium",
            "-pix_fmt", "yuv420p", "-movflags", "+faststart",
            str(tmp_mp4),
        ]
        subprocess.run(cmd, check=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
        tmp_mp4.replace(dst_mp4)
        if dst_mp4.stat().st_size <= 25 * 1024 * 1024:
            return
    raise RuntimeError(f"Transcoded video {dst_mp4} exceeds 25 MB even at crf=26")


def verify_mp4_stream(mp4_path: Path, expected_frames: int, expected_size: tuple[int, int]) -> None:
    """Decode and verify MP4 frame count and resolution via PyAV."""
    count = 0
    with av.open(str(mp4_path)) as container:
        for frame in container.decode(video=0):
            if (frame.width, frame.height) != expected_size:
                raise RuntimeError(f"{mp4_path}: unexpected resolution {(frame.width, frame.height)}")
            count += 1
    if count != expected_frames:
        raise RuntimeError(f"{mp4_path}: expected {expected_frames} frames, decoded {count}")


def record_episode(
    client: air.MultirotorClient,
    spec: dict,
    work: Path,
    spawn_origins: dict,
    spawned_beacons: dict,
) -> tuple[list[dict], dict, dict]:
    """Run synchronized closed-loop recording with live 3D beacon updates and return frames, scene_objects, metrics."""
    episode = work / "episode"
    episode.mkdir(parents=True, exist_ok=True)
    client.simPause(True)
    prepare_lighting(client)

    names = list(spec["names"])
    for n in names:
        client.enableApiControl(True, vehicle_name=n)
        if not client.armDisarm(True, vehicle_name=n):
            raise RuntimeError(f"Failed to arm {n}")

    capture, overview = setup_cameras(client, spec, spawn_origins)
    write_json(episode / "overview-camera.json", overview)

    planner = BeaconRecoveryPlanner(
        spec,
        original_inspector=names[0],
        survivors=(names[1], names[2]),
        initial_positions_ned={n: spec["agents"][n]["start"]["world_ned_m"] for n in names},
    )

    for step in range(15):
        stamp, agents = read_observations(client, spec, spawn_origins)
        command_fleet(client, spec, planner, agents, 0.0)
        if step in (0, 7, 14):
            read_images(capture, spec, spawn_origins, agents, stamp)
        client.simContinueForTime(STEP)

    c = spec["criteria"]
    frames = []
    milestones = {}
    rally_hold_start_s = None
    max_frames = 1200

    with ExitStack() as stack:
        sink = VideoSink(episode / "video" / "demo", *STREAM_SIZES["demo"], nominal_hz=HZ)
        stack.callback(sink.close)

        for idx in range(max_frames):
            stamp, agents = read_observations(client, spec, spawn_origins)
            if not frames:
                zero = stamp
            t_s = (stamp - zero) / 1e9
            images_bgr = read_images(capture, spec, spawn_origins, agents, stamp)

            for n in names:
                if agents[n]["collision"] and (spec["site"]["default_ground_z_ned_m"] - agents[n]["position_world_ned_m"][2]) > c["ground_contact_margin_m"]:
                    raise RuntimeError(f"Airborne collision for {n} at t={t_s:.2f}s")

            fm = frame_metrics(
                spec,
                agents,
                dropout_agent=planner.original_inspector,
                survivors=planner.survivors,
            )
            beacon_updates = planner.step(t_s, fm)
            for tid, new_col in beacon_updates:
                mat_src = update_beacon_color_ue(client, spec, work, spawned_beacons, tid, new_col)
                spawned_beacons[tid][f"material_applied_{new_col}"] = mat_src
                spawned_beacons[tid]["final_state"] = new_col

            if idx == 0:
                milestones["initial_staging"] = {"frame": 0, "t_s": 0.0}

            if (
                "initial_staging" in milestones
                and "initial_inspection_and_beacons" not in milestones
                and planner.dropout_t_s is not None
            ):
                milestones["initial_inspection_and_beacons"] = {"frame": idx, "t_s": t_s}

            if (
                "initial_inspection_and_beacons" in milestones
                and "dropout_safe_park" not in milestones
                and fm["dropout_min_target_dist_m"] >= c["dropout_min_outside_target_dist_m"]
                and not fm["dropout_in_rally_zone"]
                and fm["dropout_speed_mps"] <= c["dropout_park_max_speed_mps"]
            ):
                milestones["dropout_safe_park"] = {"frame": idx, "t_s": t_s}

            if (
                "dropout_safe_park" in milestones
                and "recovery_all_green_no_revisit" not in milestones
                and planner.recovery_done
                and all(planner.beacon_states[t] == "green" for t in spec["target_order"])
            ):
                milestones["recovery_all_green_no_revisit"] = {"frame": idx, "t_s": t_s}

            rally_hold_s = 0.0
            if "recovery_all_green_no_revisit" in milestones:
                if fm["rally_active_steady"]:
                    if rally_hold_start_s is None:
                        rally_hold_start_s = t_s
                    rally_hold_s = t_s - rally_hold_start_s
                    if "rally_2drone_formation_hold" not in milestones and rally_hold_s >= c["rally_hold_s"]:
                        milestones["rally_2drone_formation_hold"] = {"frame": idx, "t_s": t_s}
                else:
                    rally_hold_start_s = None

            demo_bgr = render_demo_frame(
                images_bgr,
                spec,
                agents,
                t_s,
                milestones,
                fm=fm,
                dropout_agent=planner.original_inspector,
                beacon_states=planner.beacon_states,
                rally_hold_s=rally_hold_s,
            )
            demo_rgb = demo_bgr[:, :, ::-1].copy()
            sink.add(demo_rgb.tobytes(), stamp, zero, raw_rgb=True)

            command_fleet(client, spec, planner, agents, t_s)
            frames.append({
                "frame": idx,
                "simulation_timestamp_ns": stamp,
                "t_s": t_s,
                "beacon_states": dict(planner.beacon_states),
                "agents": agents,
            })

            if idx % 50 == 0:
                print(
                    f"Frame {idx:3d}  t={t_s:5.2f}s  phase={planner.phase:10s}  "
                    f"milestones={len(milestones)}/{len(spec['milestone_order'])}  "
                    f"sep={fm['min_pair_m']:4.2f}m  beacons={planner.beacon_states}",
                    flush=True,
                )

            if "rally_2drone_formation_hold" in milestones and rally_hold_s >= c["rally_hold_s"] + 0.4:
                break
            client.simContinueForTime(STEP)

    scene_objects = {"status_beacons": spawned_beacons}
    metrics = evaluate(spec, frames, scene_objects=scene_objects)
    if not metrics["success"]:
        write_json(episode / "failed_metrics.json", metrics)
        raise RuntimeError(f"Episode failed evaluation: {json.dumps(metrics, ensure_ascii=False)}")
    return frames, scene_objects, metrics


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--graphics-adapter", type=int, default=7)
    parser.add_argument("--port", type=int, default=41611)
    parser.add_argument("--saveddirsuffix", default="cofly_l3_11")
    parser.add_argument("--startup-timeout", type=int, default=1800)
    parser.add_argument("--rpc-timeout", type=int, default=300)
    parser.add_argument("--offline-verify", action="store_true", help="Re-evaluate existing trajectory.json and demo_video.mp4")
    parser.add_argument("--keep-work", action="store_true")
    args = parser.parse_args()

    spec = load_task_spec()
    if args.offline_verify:
        frames, scene_objects = load_trajectory(HERE / "trajectory.json")
        metrics = evaluate(spec, frames, scene_objects=scene_objects)
        verify_mp4_stream(HERE / "demo_video.mp4", len(frames), (1920, 1080))
        print(json.dumps({"offline_verify": True, "metrics": metrics}, ensure_ascii=False, indent=2))
        sys.exit(0 if metrics["success"] else 1)

    work = Path(tempfile.mkdtemp(prefix="cofly-l3-11-"))
    try:
        with owned_coast_scene(
            spec,
            work,
            graphics_adapter=args.graphics_adapter,
            port=args.port,
            saved_dir_suffix=args.saveddirsuffix,
            startup_timeout=args.startup_timeout,
            rpc_timeout=args.rpc_timeout,
        ) as (client, spawn_origins):
            client.simPause(True)
            client.reset()
            client.simPause(True)
            probe_res = probe_coast_clearance(client, spec, work)
            print(f"Coast 4-landmark UE clearance probe PASS: {list(probe_res['tower_probes'])}", flush=True)
            spawned_beacons = spawn_status_beacons(client, spec, work)
            frames, scene_objects, metrics = record_episode(client, spec, work, spawn_origins, spawned_beacons)

        write_json(HERE / "metrics.json", metrics)
        write_json(HERE / "trajectory.json", {
            "task_id": spec["task_id"],
            "task_slug": spec["task_slug"],
            "scene": spec["scene"],
            "names": spec["names"],
            "scene_objects": scene_objects,
            "frames": frames,
        })
        raw_demo = work / "episode" / "video" / "demo" / "video.mp4"
        transcode_faststart(raw_demo, HERE / "demo_video.mp4")
        verify_mp4_stream(HERE / "demo_video.mp4", len(frames), (1920, 1080))
        print(
            f"L3-11 PASS: {len(frames)} frames, duration={metrics['duration_s']:.2f}s, "
            f"max_conc={metrics['max_concurrency_observed']}, rally_hold={metrics['rally_hold_s']:.2f}s, "
            f"min_sep={metrics['min_separation_m']:.2f}m",
            flush=True,
        )
    finally:
        if not args.keep_work and work.exists():
            shutil.rmtree(work, ignore_errors=True)


if __name__ == "__main__":
    main()
