"""Launch CitySample Big_City_LVL on CFS GPU, execute L3-2 (S3), and save deliverables."""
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

import cosysairsim as air

HERE = Path(__file__).resolve().parent
DATA = HERE.parents[3]
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(DATA / "service"))
from capture_streaming import wait_ready  # noqa: E402
from runtime import SCENES, apply_collection_lighting, launch_args_for, settings_for  # noqa: E402

from controller import (  # noqa: E402
    DEMO_H,
    DEMO_W,
    HZ,
    STEP,
    TOTAL_MOTION_S,
    DemoVideoWriter,
    _van_parts_ned,
    command_drones,
    occluder_pose_at,
    read_images_bgr,
    read_observations,
    reference_pose_ned,
    render_demo_frame,
    setup_cameras,
    update_occluder_airsim,
)
from evaluator import (  # noqa: E402
    NAMES,
    evaluate,
    frame_metrics,
    infer_roles,
    load_task_spec,
    write_json,
)

DEFAULT_BENCH_DIR = HERE

UE_SITE_PROBE_SOURCE = r'''
import json, math, traceback
from pathlib import Path
import unreal as u

def run(req_path):
    req = json.loads(Path(req_path).read_text())
    try:
        w = u.find_object(None, "/Game/Map/Big_City_LVL.Big_City_LVL")
        if w is None:
            raise RuntimeError("Could not find Big_City_LVL")
        pawns = list(u.GameplayStatics.get_all_actors_of_class(w, u.Pawn))
        origin = u.Vector(*req["ue_origin_cm"])

        def ned_to_ue(p):
            return origin + u.Vector(p[0] * 100.0, p[1] * 100.0, -p[2] * 100.0)

        def trace(start_ned, end_ned, radius_m=0.0):
            args = (u.TraceTypeQuery.ECC_VISIBILITY, True, pawns, u.DrawDebugTrace.NONE, False)
            s_ue, e_ue = ned_to_ue(start_ned), ned_to_ue(end_ned)
            h = u.SystemLibrary.sphere_trace_single(w, s_ue, e_ue, radius_m * 100.0, *args) if radius_m > 0 else u.SystemLibrary.line_trace_single(w, s_ue, e_ue, *args)
            if not h:
                return None
            d = h.to_dict()
            act = d.get("hit_actor")
            imp = d["impact_point"]
            return {"actor": act.get_actor_label() if act else None, "ned": [(imp.x - origin.x) / 100.0, (imp.y - origin.y) / 100.0, (origin.z - imp.z) / 100.0]}

        t_pos = req["target_ned_m"]
        clock_hit = trace([t_pos[0], t_pos[1], -12.0], [t_pos[0], t_pos[1], 8.0], radius_m=0.4)
        path_hits = []
        for label, pts in req["paths"].items():
            for p0, p1 in zip(pts[:-1], pts[1:]):
                h = trace(p0, p1, radius_m=0.7)
                if h:
                    path_hits.append({"path": label, "hit": h})

        ans = {"stamp": req["stamp"], "clock_hit": clock_hit, "path_hits": path_hits}
    except Exception:
        ans = {"stamp": req["stamp"], "error": traceback.format_exc()}
    Path(req["response"]).write_text(json.dumps(ans, indent=2))
'''

UE_PAINT_PROPS_SOURCE = r'''
import json, traceback
from pathlib import Path
import unreal as u

def run(req_path):
    req = json.loads(Path(req_path).read_text())
    try:
        w = u.find_object(None, "/Game/Map/Big_City_LVL.Big_City_LVL")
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
                    try:
                        rc = a.get_root_component()
                        if rc is not None:
                            rc.set_mobility(u.ComponentMobility.MOVABLE)
                    except Exception:
                        pass
                    for smc in a.get_components_by_class(u.StaticMeshComponent):
                        try:
                            smc.set_mobility(u.ComponentMobility.MOVABLE)
                        except Exception:
                            pass
                        smc.set_material(0, mat)
                        painted[target_name] = True
        ans = {"stamp": req["stamp"], "painted": painted}
    except Exception:
        ans = {"stamp": req["stamp"], "error": traceback.format_exc()}
    Path(req["response"]).write_text(json.dumps(ans, indent=2))
'''


def _run_ue_python(client, work, tag, source, payload, timeout_s=30.0):
    mod = work / f"{tag}_mod.py"
    runner = work / f"{tag}_run.py"
    req_path = work / f"{tag}_req.json"
    res_path = work / f"{tag}_res.json"
    mod.write_text(source, encoding="utf-8")
    runner.write_text(
        f"import sys\nsys.path.insert(0, {str(work)!r})\nfrom {tag}_mod import run\nrun({str(req_path)!r})\n",
        encoding="utf-8",
    )
    req_data = dict(payload)
    req_data["stamp"] = int(time.time() * 1000) % 1_000_000_000
    req_data["response"] = str(res_path)
    write_json(req_path, req_data)
    if not client.simRunConsoleCommand(f'py "{runner}"'):
        raise RuntimeError(f"UE rejected python command {tag}")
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


@contextmanager
def owned_citysample_scene(
    task: dict,
    work: Path,
    *,
    graphics_adapter: int = 0,
    port: int = 41793,
    saved_dir_suffix: str = "l3a_l32_s3",
    startup_timeout: int = 1800,
    streaming_timeout: float = 1800.0,
    rpc_timeout: int = 1200,
    settle_seconds: float = 15.0,
):
    scene = SCENES["citysample"]
    spawn_origins = {
        n: list(task["phases"]["staging"][n]["world_ned_m"])
        for n in NAMES
    }
    req = {
        "scene_id": "citysample",
        "capture": {},
        "initial_state": {"mode": "airborne_formation", "heading_degrees": 0.0},
        "spawn_positions_ned_m": [
            {"vehicle_name": n, "x": spawn_origins[n][0], "y": spawn_origins[n][1], "z": spawn_origins[n][2]}
            for n in NAMES
        ],
    }
    yaws = {n: float(task["phases"]["staging"][n]["yaw_deg"]) for n in NAMES}
    settings = settings_for(req, yaws)
    token = uuid.uuid4().hex
    settings.update(ApiServerPort=port, BenchmarkInstance=token)
    for vehicle in settings["Vehicles"].values():
        vehicle.pop("Sensors", None)
    settings_path = work / "airsim-settings.json"
    write_json(settings_path, settings)

    streaming = work / "streaming-request.json"
    t_center = task["target"]["center_ned_m"]
    write_json(streaming, {
        "schema": "capture-region-streaming-v1",
        "nonce": token,
        "result_path": str(work / "streaming-response.json"),
        "radius_m": 150.0,
        "center_world_ned_m": [t_center[0], t_center[1], 4.89],
    })

    args = launch_args_for(scene, settings_path, work / "ue.log", capture={}, streaming_request=streaming)
    args.extend(["-Multiprocess", "-unattended", f"-saveddirsuffix={saved_dir_suffix}", f"-graphicsadapter={graphics_adapter}"])
    print(f"Launching CitySample UE 5.8.3 on port={port} GPU={graphics_adapter} suffix={saved_dir_suffix}", flush=True)
    with (work / "launcher.log").open("wb") as log:
        game = subprocess.Popen(args, stdout=log, stderr=subprocess.STDOUT)
    client = None
    try:
        deadline = time.monotonic() + startup_timeout
        while time.monotonic() < deadline:
            if game.poll() is not None:
                raise RuntimeError(f"CitySample UE exited with {game.returncode}. See {work / 'ue.log'}")
            try:
                with socket.create_connection(("127.0.0.1", port), timeout=0.5):
                    break
            except OSError:
                time.sleep(0.5)
        else:
            raise TimeoutError(f"CitySample UE RPC timed out after {startup_timeout}s")

        client = air.MultirotorClient(ip="127.0.0.1", port=port, timeout_value=rpc_timeout)
        if json.loads(client.getSettingsString()).get("BenchmarkInstance") != token:
            raise RuntimeError("Connected to unexpected UE instance")
        if set(client.listVehicles()) != set(NAMES):
            raise RuntimeError(f"Expected vehicles {NAMES}, got {client.listVehicles()}")
        client.simPause(True)
        loaded = wait_ready(streaming, game, timeout=streaming_timeout)
        time.sleep(settle_seconds)
        yield client, spawn_origins, loaded["coordinate_frame"]["origin_ue_cm"]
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


def spawn_props_airsim(client, task, work):
    avail = set(client.simListAssets())
    if "DynamicBlockBeacon" not in avail:
        raise RuntimeError("DynamicBlockBeacon missing from CitySample simListAssets()")

    bw = task["backup_window"]
    cx, cy, cz = [float(v) for v in bw["center_ned_m"]]
    yaw = float(bw["yaw_deg"])
    rad = math.radians(yaw)
    rx, ry = -math.sin(rad), math.cos(rad)
    q_win = air.euler_to_quaternion(0.0, 0.0, rad)

    d_m = float(bw["depth_m"])
    w_in = float(bw["inner_width_m"])
    h_in = float(bw["inner_height_m"])
    tp = float(bw["pillar_thickness_m"])
    tb = float(bw["beam_thickness_m"])
    lat_off = 0.5 * w_in + 0.5 * tp
    vert_off = 0.5 * h_in + 0.5 * tb
    total_w = w_in + 2.0 * tp
    total_h = h_in + 2.0 * tb

    prefix = bw["actor_prefix"]
    win_rgb = [v / 255.0 for v in bw.get("color_rgb", [38, 44, 54])]
    paint_items = []

    def _spawn(name, pos, scale, quat, rgb):
        act = client.simSpawnObject(name, "DynamicBlockBeacon", air.Pose(air.Vector3r(*pos), quat), air.Vector3r(*scale), False, False)
        if not act:
            raise RuntimeError(f"Failed to spawn {name}")
        paint_items.append({"actor": act, "rgb": rgb})
        return act

    _spawn(f"{prefix}_PillarL", [cx - lat_off * rx, cy - lat_off * ry, cz], [d_m, tp, total_h], q_win, win_rgb)
    _spawn(f"{prefix}_PillarR", [cx + lat_off * rx, cy + lat_off * ry, cz], [d_m, tp, total_h], q_win, win_rgb)
    _spawn(f"{prefix}_Top", [cx, cy, cz - vert_off], [d_m, total_w, tb], q_win, win_rgb)
    _spawn(f"{prefix}_Bottom", [cx, cy, cz + vert_off], [d_m, total_w, tb], q_win, win_rgb)

    occ = task["occluder"]
    occ_rgb = [v / 255.0 for v in occ.get("color_rgb", [235, 78, 24])]
    cab_rgb = [v / 255.0 for v in occ.get("trolley_color_rgb", [42, 48, 58])]
    pose0 = occluder_pose_at(task, 0.0)
    q_zero = air.euler_to_quaternion(0.0, 0.0, 0.0)
    occ_actors = {}
    for pname, (pos, scale) in _van_parts_ned(task, pose0["center_ned_m"]).items():
        rgb = occ_rgb if pname == occ["actor_name"] else cab_rgb
        occ_actors[pname] = _spawn(pname, pos, scale, q_zero, rgb)

    _run_ue_python(client, work, "ue_paint_props", UE_PAINT_PROPS_SOURCE, {"items": paint_items})
    return occ_actors


def run_episode(client, task, work, spawn_origins, ue_origin_cm, output_dir):
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    client.simPause(True)
    client.reset()
    client.simPause(True)
    apply_collection_lighting(client, {"scene_id": "citysample", "capture": {}})

    paths = {}
    for n in NAMES:
        pts = [reference_pose_ned(task, n, TOTAL_MOTION_S * k / 24.0)[0] for k in range(25)]
        paths[n] = pts
    probe = _run_ue_python(client, work, "ue_probe_site", UE_SITE_PROBE_SOURCE, {
        "ue_origin_cm": ue_origin_cm,
        "target_ned_m": task["target"]["center_ned_m"],
        "paths": paths,
    })
    if not probe["clock_hit"]:
        raise RuntimeError("CitySample OpenSurvey_PlazaClock probe returned empty hit")
    if probe["path_hits"]:
        raise RuntimeError(f"CitySample L3-2 flight path obstructed: {probe['path_hits']}")
    print(f"CitySample probe OK: clock={probe['clock_hit']}", flush=True)

    occ_actors = spawn_props_airsim(client, task, work)
    print(f"Spawned CitySample props; van actors={occ_actors}", flush=True)

    for n in NAMES:
        client.enableApiControl(True, vehicle_name=n)
        if not client.armDisarm(True, vehicle_name=n):
            raise RuntimeError(f"Failed to arm {n}")

    capture = setup_cameras(client, task, spawn_origins)
    for step in range(20):
        stamp, agents, _ = read_observations(client, task, spawn_origins, occ_actors=occ_actors)
        command_drones(client, task, agents, 0.0, phase_state={})
        if step in (0, 10, 19):
            read_images_bgr(capture, task, spawn_origins, agents, stamp)
        client.simContinueForTime(STEP)

    c = task["criteria"]
    frames = []
    milestones = {}
    phase_state = {}
    roles = None
    occ_pos0 = None
    overlap_start_s = None
    final_hold_start_s = None
    dual_occ_frames = 0
    obs_gap_frames = 0

    max_frames = int((TOTAL_MOTION_S + 8.0) * HZ)
    video_path = output_dir / "demo_video.mp4"
    writer = DemoVideoWriter(video_path, width=DEMO_W, height=DEMO_H, nominal_hz=HZ)
    zero_ns = None
    try:
        for index in range(max_frames):
            stamp_ns, agents, occluder_pose = read_observations(client, task, spawn_origins, occ_actors=occ_actors)
            if zero_ns is None:
                zero_ns = stamp_ns
            t_s = (stamp_ns - zero_ns) / 1e9
            images_bgr = read_images_bgr(capture, task, spawn_origins, agents, stamp_ns)

            for n in NAMES:
                if agents[n]["collision"]:
                    raise RuntimeError(f"Collision reported for {n} at t={t_s:.2f}s: {agents[n]['collision_object']}")

            if roles is None:
                roles = infer_roles(task, agents)
            fm = frame_metrics(task, agents, occluder_pose=occluder_pose, roles=roles)
            if fm["dual_occupancy_now"]:
                dual_occ_frames += 1
            if not fm["any_clear_los"]:
                obs_gap_frames += 1

            if occ_pos0 is None:
                occ_pos0 = list(occluder_pose["center_ned_m"])
            elif "motion_start_t" not in phase_state and math.dist(occluder_pose["center_ned_m"], occ_pos0) >= 0.25:
                phase_state["motion_start_t"] = t_s
                print(f"Detected MovingVan_Occluder motion onset at t={t_s:.2f}s", flush=True)

            if index == 0:
                init_ok = (
                    fm["primary_steady"]
                    and fm["agents"][roles["backup_occupant"]]["dist_backup_m"] <= c["slot_pos_tol_m"]
                    and not fm["agents"][roles["incoming_relief"]]["in_backup_window"]
                )
                if not init_ok:
                    raise RuntimeError(f"Initial staging rejected: {fm['agents']}")
                milestones["initial_watch_and_window_occupied"] = {"frame": 0, "t_s": 0.0}
                print(f"Reached initial_watch_and_window_occupied at t={t_s:.2f}s", flush=True)

            if (
                "motion_start_t" in phase_state
                and "occluder_advancing_and_window_vacated" not in milestones
                and fm["backup_vacated_window"]
            ):
                phase_state["vacated_t"] = t_s
                milestones["occluder_advancing_and_window_vacated"] = {"frame": index, "t_s": t_s}
                print(f"Reached occluder_advancing_and_window_vacated at t={t_s:.2f}s", flush=True)

            if "occluder_advancing_and_window_vacated" in milestones and "approach_ready_t" not in phase_state:
                app_pt = task["phases"]["backup_approach"][roles["incoming_relief"]]["world_ned_m"]
                r_ag = agents[roles["incoming_relief"]]
                if (
                    math.dist(r_ag["position_world_ned_m"], app_pt) <= 1.0
                    and fm["agents"][roles["incoming_relief"]]["speed_mps"] <= 1.2
                ):
                    phase_state["approach_ready_t"] = t_s
                    print(f"Relief aligned outside north window at t={t_s:.2f}s", flush=True)

            if (
                "occluder_advancing_and_window_vacated" in milestones
                and "relief_entered_window_slot" not in milestones
                and fm["relief_steady"]
            ):
                milestones["relief_entered_window_slot"] = {"frame": index, "t_s": t_s}
                print(f"Reached relief_entered_window_slot at t={t_s:.2f}s", flush=True)

            overlap_hold_s = 0.0
            if "relief_entered_window_slot" in milestones and "overlap_relay_hold_complete" not in milestones:
                if fm["primary_steady"] and fm["relief_steady"]:
                    if overlap_start_s is None:
                        overlap_start_s = t_s
                    overlap_hold_s = t_s - overlap_start_s
                    if overlap_hold_s >= c["min_overlap_hold_s"]:
                        phase_state["overlap_t"] = t_s
                        milestones["overlap_relay_hold_complete"] = {"frame": index, "t_s": t_s}
                        print(f"Reached overlap_relay_hold_complete at t={t_s:.2f}s", flush=True)
                else:
                    overlap_start_s = None
            elif "overlap_relay_hold_complete" in milestones:
                overlap_hold_s = c["min_overlap_hold_s"]

            final_hold_s = 0.0
            if (
                "overlap_relay_hold_complete" in milestones
                and fm["primary_retreat_dist_m"] >= c["min_retreat_distance_m"]
                and fm["relief_steady"]
                and fm["agents"][roles["outgoing_primary"]]["speed_mps"] <= c["max_hold_speed_mps"]
                and fm["agents"][roles["backup_occupant"]]["speed_mps"] <= c["max_hold_speed_mps"]
            ):
                if final_hold_start_s is None:
                    final_hold_start_s = t_s
                final_hold_s = t_s - final_hold_start_s
                if (
                    "primary_retreated_before_occlusion_final_hold" not in milestones
                    and final_hold_s >= c["min_final_hold_s"]
                    and fm["primary_slot_occluded"]
                ):
                    milestones["primary_retreated_before_occlusion_final_hold"] = {"frame": index, "t_s": t_s}
                    print(f"Reached primary_retreated_before_occlusion_final_hold at t={t_s:.2f}s", flush=True)
            else:
                final_hold_start_s = None

            demo_bgr = render_demo_frame(
                images_bgr,
                task,
                agents,
                t_s,
                milestones,
                fm=fm,
                occluder_pose=occluder_pose,
                overlap_hold_s=overlap_hold_s,
                final_hold_s=final_hold_s,
                dual_occ_frames=dual_occ_frames,
                obs_gap_frames=obs_gap_frames,
                phase_state=phase_state,
            )
            writer.add_bgr(demo_bgr, stamp_ns, zero_ns)

            command_drones(client, task, agents, t_s, phase_state=phase_state)
            update_occluder_airsim(client, task, t_s + STEP, occ_actors=occ_actors)
            frames.append({
                "frame": index,
                "simulation_timestamp_ns": stamp_ns,
                "t_s": t_s,
                "occluder_pose": occluder_pose,
                "agents": agents,
            })

            if index % 20 == 0:
                print(
                    f"Frame {index:3d}  t={t_s:5.2f}s  milestones={len(milestones)}/{len(task['milestone_order'])}  "
                    f"van_x={occluder_pose['center_ned_m'][0]:5.2f}m  pri_occ={fm['primary_slot_occluded']}  "
                    f"sep={fm['min_pair_m']:4.2f}m  dual={dual_occ_frames}  gap={obs_gap_frames}",
                    flush=True,
                )

            if "primary_retreated_before_occlusion_final_hold" in milestones and final_hold_s >= c["min_final_hold_s"] + 0.4:
                break
            client.simContinueForTime(STEP)
    finally:
        writer.close()

    traj_payload = {
        "task_id": task["task_id"],
        "map": task["map"],
        "scene_id": task["scene_id"],
        "hz": HZ,
        "frames": frames,
    }
    write_json(output_dir / "trajectory.json", traj_payload)
    result = evaluate(task, frames)
    write_json(output_dir / "metrics.json", result)
    if not result["success"]:
        raise RuntimeError(f"Episode failed evaluation: {json.dumps(result, ensure_ascii=False)}")
    print(
        f"L3-2 PASS: {len(frames)} frames, duration={result['duration_s']:.2f}s, "
        f"dual_occ={result['dual_occupancy_frames']}, obs_gap={result['observation_gap_frames']}, "
        f"overlap={result['overlap_hold_s']:.2f}s, pri_cleared={result['t_primary_cleared_s']:.2f}s, "
        f"pri_occluded={result['t_primary_occluded_s']:.2f}s, min_sep={result['min_separation_m']:.2f}m",
        flush=True,
    )
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_BENCH_DIR)
    parser.add_argument("--spec", type=Path, default=DEFAULT_BENCH_DIR / "task_spec.json")
    parser.add_argument("--work-dir", type=Path, default=None)
    parser.add_argument("--port", type=int, default=41793)
    parser.add_argument("--graphics-adapter", type=int, default=0)
    parser.add_argument("--startup-timeout", type=int, default=1800)
    parser.add_argument("--keep-work", action="store_true")
    args = parser.parse_args()

    task = load_task_spec(args.spec)
    work = args.work_dir if args.work_dir else Path(tempfile.mkdtemp(prefix="uz_l3a_l32_s3_"))
    if args.output_dir.exists() or (args.work_dir and work.exists()):
        parser.error("Use fresh --work-dir and --output-dir paths")
    work.mkdir(parents=True, exist_ok=True)
    try:
        with owned_citysample_scene(
            task,
            work,
            graphics_adapter=args.graphics_adapter,
            port=args.port,
            startup_timeout=args.startup_timeout,
        ) as (client, spawn_origins, ue_origin_cm):
            from native_city_relay import run_city
            run_city(client, task, work, spawn_origins, ue_origin_cm, args.output_dir, _run_ue_python)
    finally:
        if not args.keep_work and work.exists():
            shutil.rmtree(work, ignore_errors=True)


if __name__ == "__main__":
    main()
