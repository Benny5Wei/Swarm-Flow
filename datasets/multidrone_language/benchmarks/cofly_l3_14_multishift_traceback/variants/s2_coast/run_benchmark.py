"""Launch AirSim Coast on CFS GPU, spawn high-contrast coastal beacon towers, probe paths, and record L3-14 S2."""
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

import cv2

BENCH_DIR = Path(__file__).resolve().parent
SERVICE_DIR = next(p / "service" for p in BENCH_DIR.parents if (p / "service").is_dir())
if str(SERVICE_DIR) not in sys.path:
    sys.path.insert(0, str(SERVICE_DIR))

try:
    import cosysairsim as air  # noqa: E402
    from runtime import SCENES, apply_collection_lighting, launch_args_for, settings_for  # noqa: E402
except ImportError:
    air = None
    SCENES = None
    apply_collection_lighting = None
    launch_args_for = None
    settings_for = None

from controller import (  # noqa: E402
    DEMO_H,
    DEMO_W,
    HZ,
    STEP,
    TOTAL_MOTION_S,
    DemoVideoWriter,
    ProgressAlarmTracker,
    build_scene_props_metadata,
    command_drones,
    desired_state_ned,
    read_images_bgr,
    read_observations,
    render_demo_frame,
    setup_cameras,
)
from evaluator import NAMES, evaluate, frame_metrics, load_task_spec, write_json  # noqa: E402

UE_PAINT_PROPS_SOURCE = r'''
import json, traceback
from pathlib import Path
import unreal as u

def run(req_path):
    req = json.loads(Path(req_path).read_text())
    try:
        w = u.find_object(None, "/Game/SwarmFlow/Field/Coast.Coast")
        base = u.load_asset("/Engine/BasicShapes/BasicShapeMaterial")

        def make_mat(rgb):
            dyn = u.MaterialLibrary.create_dynamic_material_instance(w, base)
            col = u.LinearColor(float(rgb[0]), float(rgb[1]), float(rgb[2]), 1.0)
            dyn.set_vector_parameter_value("Color", col)
            dyn.set_vector_parameter_value("BaseColor", col)
            return dyn

        mats = {item["actor"]: make_mat(item["rgb"]) for item in req["items"]}
        painted = {}
        for a in u.GameplayStatics.get_all_actors_of_class(w, u.Actor):
            nm = a.get_name()
            lbl = a.get_actor_label() if hasattr(a, "get_actor_label") else ""
            tags = [str(t) for t in getattr(a, "tags", [])]
            keys = {nm, lbl, *tags}
            for target_name, mat in mats.items():
                if target_name in keys:
                    for smc in a.get_components_by_class(u.StaticMeshComponent):
                        smc.set_material(0, mat)
                        painted[target_name] = True
        ans = {"stamp": req["stamp"], "painted": painted}
    except Exception:
        ans = {"stamp": req["stamp"], "error": traceback.format_exc()}
    Path(req["response"]).write_text(json.dumps(ans, indent=2))
'''

UE_COAST_PROBE_SOURCE = r'''
import json, traceback
from pathlib import Path
import unreal as u

def run(req_path):
    req = json.loads(Path(req_path).read_text())
    try:
        w = u.find_object(None, "/Game/SwarmFlow/Field/Coast.Coast")
        origin = u.Vector(*req["ue_origin_cm"])
        pawns = list(u.GameplayStatics.get_all_actors_of_class(w, u.Pawn))

        def ned_to_ue(p):
            return origin + u.Vector(p[0] * 100.0, p[1] * 100.0, -p[2] * 100.0)

        hits = []
        args = (u.TraceTypeQuery.ECC_VISIBILITY, True, pawns, u.DrawDebugTrace.NONE, False)
        for tag, pts in req["paths"].items():
            for p0, p1 in zip(pts[:-1], pts[1:]):
                h = u.SystemLibrary.sphere_trace_single(w, ned_to_ue(p0), ned_to_ue(p1), 120.0, *args)
                if h:
                    d = h.to_dict()
                    act = d.get("hit_actor")
                    lbl = act.get_actor_label() if act else None
                    if lbl != "BP_FlyingPawn":
                        imp = (d["impact_point"] - origin) / 100.0
                        hits.append({"path": tag, "actor": lbl, "ned": [round(float(imp.x), 2), round(float(imp.y), 2), round(-float(imp.z), 2)]})
        ans = {"stamp": req["stamp"], "hits": hits}
    except Exception:
        ans = {"stamp": req["stamp"], "error": traceback.format_exc()}
    Path(req["response"]).write_text(json.dumps(ans, indent=2))
'''


def _run_ue_python(client, work, tag, source, payload, timeout_s=30.0):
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


def _rgb01(rgb255):
    return [float(v) / 255.0 for v in rgb255]


def _spawn_box(client, existing, name, pos_ned, scale_xyz):
    if name in existing:
        try:
            client.simDestroyObject(name)
        except Exception:
            pass
    q_id = air.Quaternionr(0.0, 0.0, 0.0, 1.0)
    spawned = client.simSpawnObject(
        name, "DynamicBlockBeacon",
        air.Pose(air.Vector3r(*map(float, pos_ned)), q_id),
        air.Vector3r(*map(float, scale_xyz)),
        physics_enabled=False, is_blueprint=False,
    )
    if not spawned:
        raise RuntimeError(f"Failed to spawn {name}")


def spawn_high_contrast_towers(client, task, work):
    vis = task["beacon_visuals"]
    existing = set(client.simListSceneObjects())
    paint_items = []
    hx, hy, hz = vis["hidden_beacon_ned_m"]
    for sname in task["station_order"]:
        st = task["stations"][sname]
        sx, sy, gz = st["pos_ned_m"]
        _spawn_box(client, existing, f"TowerBase_{sname}", [sx, sy, gz - 1.0], vis["tower_base_size_m"])
        _spawn_box(client, existing, f"TowerShaft_{sname}", [sx, sy, gz - 5.5], vis["tower_shaft_size_m"])
        _spawn_box(client, existing, f"TowerCollar_{sname}", [sx, sy, gz - 9.8], vis["tower_collar_size_m"])
        _spawn_box(client, existing, f"TowerCap_{sname}", [sx, sy, gz - 10.6], vis["tower_cap_size_m"])
        _spawn_box(client, existing, f"Beacon_{sname}", [hx, hy, hz], vis["alarm_beacon_size_m"])
        paint_items.extend([
            {"actor": f"TowerBase_{sname}", "rgb": _rgb01(vis["tower_base_rgb"])},
            {"actor": f"TowerShaft_{sname}", "rgb": _rgb01(vis["tower_shaft_rgb"])},
            {"actor": f"TowerCollar_{sname}", "rgb": _rgb01(vis["tower_collar_rgb"])},
            {"actor": f"TowerCap_{sname}", "rgb": _rgb01(vis["tower_cap_off_rgb"])},
            {"actor": f"Beacon_{sname}", "rgb": _rgb01(vis["alarm_beacon_rgb"])},
        ])
    res = _run_ue_python(client, work, "paint_coast_towers", UE_PAINT_PROPS_SOURCE, {"items": paint_items})
    if len(res.get("painted", {})) < len(paint_items):
        raise RuntimeError(f"Not all Coast tower actors painted: {res}")


def update_alarm_beacons_airsim(client, task, work, active_station, prev_active_station):
    if active_station == prev_active_station:
        return active_station
    vis = task["beacon_visuals"]
    q_id = air.Quaternionr(0.0, 0.0, 0.0, 1.0)
    if prev_active_station is not None:
        hx, hy, hz = vis["hidden_beacon_ned_m"]
        client.simSetObjectPose(f"Beacon_{prev_active_station}", air.Pose(air.Vector3r(float(hx), float(hy), float(hz)), q_id), teleport=True)
    if active_station is not None:
        bx, by, bz = task["stations"][active_station]["beacon_ned_m"]
        client.simSetObjectPose(f"Beacon_{active_station}", air.Pose(air.Vector3r(float(bx), float(by), float(bz)), q_id), teleport=True)
    return active_station


def probe_corridor(client, task, work):
    sim_ps = {"t1_t": 4.0, "t2_t": 11.0, "t3_t": 19.5, "all_alarms_off_t": 23.0, "t4_t": 32.0}
    ts = [float(k) for k in range(int(TOTAL_MOTION_S) + 1)]
    paths = {n: [desired_state_ned(task, t, phase_state=sim_ps)[0][n] for t in ts] for n in NAMES}
    res = _run_ue_python(client, work, "probe_coast", UE_COAST_PROBE_SOURCE, {
        "ue_origin_cm": task["frame"]["ue_origin_cm"],
        "paths": paths,
    })
    if res["hits"]:
        raise RuntimeError(f"Coast L3-14 S2 probe hit obstacles: {res['hits'][:5]}")


@contextmanager
def owned_coast_scene(task, work, *, graphics_adapter=3, port=41825, startup_timeout=900, settle_seconds=3.0, rpc_timeout=300):
    scene = dict(SCENES["coast"])
    scene["frozen"] = False
    spawn_origins = {n: list(task["staging"][n]["world_ned_m"]) for n in NAMES}
    req = {
        "scene_id": "coast",
        "capture": {},
        "initial_state": {"mode": "airborne_formation", "heading_degrees": 90.0},
        "spawn_positions_ned_m": [
            {"vehicle_name": n, **dict(zip("xyz", spawn_origins[n]))}
            for n in NAMES
        ],
    }
    settings = settings_for(req, {n: float(task["staging"][n]["yaw_deg"]) for n in NAMES})
    token = uuid.uuid4().hex
    settings.update(ApiServerPort=port, BenchmarkInstance=token)
    for vehicle in settings["Vehicles"].values():
        vehicle.pop("Sensors", None)
    settings_path = work / "airsim-settings.json"
    write_json(settings_path, settings)

    args = launch_args_for(scene, settings_path, work / "ue.log", capture=req["capture"])
    args.extend(["-Multiprocess", "-unattended", "-saveddirsuffix=cofly_l3d_l3_14_s2"])
    if graphics_adapter is not None:
        args.append(f"-graphicsadapter={graphics_adapter}")
    print(f"Launching AirSim Coast on port={port}, gpu={graphics_adapter}", flush=True)
    with (work / "launcher.log").open("wb") as log:
        game = subprocess.Popen(args, stdout=log, stderr=subprocess.STDOUT)
    client = None
    try:
        deadline = time.monotonic() + startup_timeout
        while time.monotonic() < deadline:
            if game.poll() is not None:
                raise RuntimeError(f"Coast exited {game.returncode}. See {work / 'ue.log'}")
            try:
                with socket.create_connection(("127.0.0.1", port), timeout=0.5):
                    break
            except OSError:
                time.sleep(0.5)
        else:
            raise TimeoutError(f"Coast RPC startup timed out after {startup_timeout}s")

        client = air.MultirotorClient(ip="127.0.0.1", port=port, timeout_value=rpc_timeout)
        client.confirmConnection()
        if json.loads(client.getSettingsString()).get("BenchmarkInstance") != token:
            raise RuntimeError("Connected to unexpected Coast UE instance")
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


def run_episode(client, task, spawn_origins, work, output_dir, *, keyframe_dir=None):
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    client.simPause(True)
    client.reset()
    client.simPause(True)
    apply_collection_lighting(client, {"scene_id": "coast", "capture": {}})
    for cvar in ("r.MotionBlurQuality 0", "r.DepthOfFieldQuality 0", "r.LensFlareQuality 0"):
        client.simRunConsoleCommand(cvar)

    spawn_high_contrast_towers(client, task, work)
    probe_corridor(client, task, work)
    print("Coast L3-14 S2 clearance probe OK (101 pts)", flush=True)

    for n in NAMES:
        client.enableApiControl(True, vehicle_name=n)
        if not client.armDisarm(True, vehicle_name=n):
            raise RuntimeError(f"Failed to arm {n}")

    capture_dev = setup_cameras(client, task, spawn_origins)
    for step in range(120):
        stamp, agents = read_observations(client, task, spawn_origins)
        command_drones(client, task, agents, 0.0, {})
        if step in (0, 10, 19) or step >= 19:
            max_spd = max(math.hypot(*agents[n]["velocity_world_ned_mps"]) for n in NAMES)
            if step >= 19 and max_spd <= 0.15:
                read_images_bgr(capture_dev, task, spawn_origins, agents, stamp)
                break
        if step in (0, 10, 19):
            read_images_bgr(capture_dev, task, spawn_origins, agents, stamp)
        client.simContinueForTime(STEP)

    c = task["criteria"]
    frames = []
    milestones = {}
    phase_state = {}
    alarm_tracker = ProgressAlarmTracker(task)
    prev_active_beacon = None
    station_order = task["station_order"]
    station_settled_t = {}
    cur_hold_start_s = None
    overlap_start_s = None
    best_overlap_s = 0.0
    leader_seq = []
    lead_swaps = 0
    ret_hold_start_s = None
    ret_hold_s = 0.0
    first_ret_station = None

    zero_ns = None
    max_frames = int((TOTAL_MOTION_S + 34.0) * HZ)
    video_path = output_dir / "demo_video.mp4"
    writer = DemoVideoWriter(video_path, width=DEMO_W, height=DEMO_H, fps=HZ)
    try:
        for index in range(max_frames):
            stamp_ns, agents = read_observations(client, task, spawn_origins)
            if zero_ns is None:
                zero_ns = stamp_ns
            t_s = (stamp_ns - zero_ns) / 1e9
            for n in NAMES:
                if agents[n]["collision"]:
                    raise RuntimeError(f"Collision reported for {n} at t={t_s:.2f}s ({agents[n]['collision_object']})")

            images_bgr = read_images_bgr(capture_dev, task, spawn_origins, agents, stamp_ns)
            fm = frame_metrics(task, agents)
            patrol_active = "initial_staging" in milestones and len(station_settled_t) >= 1
            active_beacon = alarm_tracker.step(t_s, fm, patrol_active)
            prev_active_beacon = update_alarm_beacons_airsim(client, task, work, active_beacon, prev_active_beacon)
            if alarm_tracker.all_extinguished and phase_state.get("all_alarms_off_t") is None:
                phase_state["all_alarms_off_t"] = alarm_tracker.last_off_s

            if index == 0:
                milestones["initial_staging"] = {"frame": 0, "t_s": 0.0}

            n_settled = len(station_settled_t)
            if "initial_staging" in milestones and n_settled < len(station_order):
                if fm["leader"] is not None:
                    if not leader_seq or leader_seq[-1] != fm["leader"]:
                        if leader_seq:
                            lead_swaps += 1
                        leader_seq.append(fm["leader"])
                cur_st = station_order[n_settled]
                if n_settled > 0:
                    prev_st = station_order[n_settled - 1]
                    prev_tag = "Pair1" if (n_settled - 1) % 2 == 0 else "Pair2"
                    cur_tag = "Pair2" if prev_tag == "Pair1" else "Pair1"
                    if fm["pair_stations"][prev_tag][prev_st]["steady"] and fm["pair_stations"][cur_tag][cur_st]["steady"]:
                        overlap_start_s = t_s if overlap_start_s is None else overlap_start_s
                        best_overlap_s = max(best_overlap_s, t_s - overlap_start_s)
                    else:
                        overlap_start_s = None
                else:
                    cur_tag = "Pair1"
                if fm["pair_stations"][cur_tag][cur_st]["steady"]:
                    cur_hold_start_s = t_s if cur_hold_start_s is None else cur_hold_start_s
                    if (t_s - cur_hold_start_s) >= c["station_hold_s"] and (n_settled == 0 or best_overlap_s >= c["min_handover_overlap_s"]):
                        station_settled_t[cur_st] = t_s
                        phase_state[f"{cur_st.lower()}_t"] = t_s
                        cur_hold_start_s = None
                        overlap_start_s = None
                        best_overlap_s = 0.0
                        print(f"Settled {cur_st} ({cur_tag}) at t={t_s:.2f}s", flush=True)
                else:
                    cur_hold_start_s = None

            if "alarms_observed_in_overlap" not in milestones and alarm_tracker.all_extinguished and len(station_settled_t) >= 2:
                milestones["alarms_observed_in_overlap"] = {"frame": index, "t_s": t_s}
            if "north_relay_complete" not in milestones and "alarms_observed_in_overlap" in milestones and len(station_settled_t) == len(station_order):
                milestones["north_relay_complete"] = {"frame": index, "t_s": t_s}

            earliest = task["expected_earliest_station"]
            if len(station_settled_t) == len(station_order):
                if first_ret_station is None:
                    entered = [s for s in task["alarm_candidates"] if fm["pair_station_xy_dists_m"]["Pair2"][s] <= c["return_visit_perimeter_xy_m"]]
                    if entered:
                        entered.sort(key=lambda s: fm["pair_station_xy_dists_m"]["Pair2"][s])
                        first_ret_station = entered[0]
                        if first_ret_station == earliest:
                            milestones["first_shot_return_earliest"] = {"frame": index, "t_s": t_s}
                if fm["pair_return_verify"]["Pair2"]["steady"]:
                    ret_hold_start_s = t_s if ret_hold_start_s is None else ret_hold_start_s
                    ret_hold_s = t_s - ret_hold_start_s
                    if "return_verify_hold_complete" not in milestones and ret_hold_s >= c["return_hold_s"]:
                        milestones["return_verify_hold_complete"] = {"frame": index, "t_s": t_s}
                else:
                    ret_hold_start_s = None

            hud = render_demo_frame(
                images_bgr, task, agents, t_s, milestones,
                fm=fm, phase_state=phase_state, active_alarm=active_beacon,
                beacon_flashes=alarm_tracker.all_flashes,
                handover_count=max(0, len(station_settled_t) - 1),
                lead_swap_count=lead_swaps, return_hold_s=ret_hold_s,
            )
            writer.write(hud)

            if keyframe_dir is not None and (index in (0, 140, 260, 520) or (active_beacon is not None and index % 20 == 0)):
                kf = Path(keyframe_dir)
                kf.mkdir(parents=True, exist_ok=True)
                cv2.imwrite(str(kf / f"frame_{index:04d}.png"), hud)

            frames.append({
                "frame": index,
                "simulation_timestamp_ns": stamp_ns,
                "t_s": t_s,
                "active_alarm_station": active_beacon,
                "agents": agents,
            })

            if "return_verify_hold_complete" in milestones and ret_hold_s >= c["return_hold_s"] + 0.5:
                if keyframe_dir is not None:
                    kf = Path(keyframe_dir)
                    kf.mkdir(parents=True, exist_ok=True)
                    cv2.imwrite(str(kf / f"frame_{index:04d}_final.png"), hud)
                break

            command_drones(client, task, agents, t_s, phase_state)
            client.simContinueForTime(STEP)
    finally:
        writer.close()

    traj_payload = {
        "task_id": task["task_id"],
        "map": task["map"],
        "scene_id": task["scene_id"],
        "hz": HZ,
        "scene_props": build_scene_props_metadata(task),
        "beacon_flashes": alarm_tracker.completed,
        "frames": frames,
    }
    write_json(output_dir / "trajectory.json", traj_payload)
    result = evaluate(task, traj_payload)
    write_json(output_dir / "metrics.json", result)
    print(f"Finished L3-14 S2: success={result['success']} frames={len(frames)} mp4={video_path.stat().st_size}B", flush=True)
    if not result["success"]:
        raise RuntimeError(f"Episode failed evaluation: {json.dumps(result, ensure_ascii=False)}")
    return result


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--output-dir", type=Path, default=BENCH_DIR)
    p.add_argument("--work-dir", type=Path, default=Path("/tmp/uz_l3d_l3_14_s2"))
    p.add_argument("--port", type=int, default=41825)
    p.add_argument("--graphics-adapter", type=int, default=3)
    p.add_argument("--keyframe-dir", type=Path, default=None)
    p.add_argument("--keep-work", action="store_true")
    args = p.parse_args()
    if args.work_dir.exists():
        shutil.rmtree(args.work_dir)
    args.work_dir.mkdir(parents=True, exist_ok=True)
    task = load_task_spec(BENCH_DIR / "task_spec.json")
    try:
        with owned_coast_scene(task, args.work_dir, graphics_adapter=args.graphics_adapter, port=args.port) as (client, spawn_origins):
            run_episode(client, task, spawn_origins, args.work_dir, args.output_dir, keyframe_dir=args.keyframe_dir)
    finally:
        if not args.keep_work and args.work_dir.exists():
            shutil.rmtree(args.work_dir, ignore_errors=True)


if __name__ == "__main__":
    main()
