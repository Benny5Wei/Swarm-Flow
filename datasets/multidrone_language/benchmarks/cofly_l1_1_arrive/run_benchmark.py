"""Record the City Sample L1-1 landmark approach in an isolated AirSim instance."""
from __future__ import annotations

import argparse
from contextlib import contextmanager
import json
import math
from pathlib import Path
import socket
import subprocess
import sys
import time
import uuid

import cosysairsim as air

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))

from cofly_l1_1_arrive.controller import (
    HZ,
    STEP,
    add_fleet_options,
    build_approach,
    command_fleet,
    configure_fleet,
    prepare_lighting,
    read_images,
    read_observations,
    setup_cameras,
)
from cofly_l1_1_arrive.evaluator import FleetArrival, load_task_spec, write_json
from cofly_l1_1_arrive.recording import EpisodeRecording
from capture_streaming import wait_ready
from native_surface_target_ue import compare_hit
from runtime import SCENES, launch_args_for, settings_for

SURFACE_SIGHT_RADIUS_M = 0.35

UE_PROBE = """
import json
from pathlib import Path
import traceback
import unreal as u

def run(req_path):
    req = json.loads(Path(req_path).read_text())
    try:
        world = u.find_object(None, req["map"] + "." + req["map"].rsplit("/", 1)[-1])
        actors = u.GameplayStatics.get_all_actors_of_class(world, u.Actor)
        byname = {a.get_name(): a for a in actors}
        to_ignore = [byname[n] for n in req["aircraft"]]
        origin = req["origin_ue_cm"]

        def ue(pt):
            return u.Vector(origin[0] + 100 * pt[0], origin[1] + 100 * pt[1], origin[2] - 100 * pt[2])

        def trace(start, end, ignore, radius=0.0):
            args = (u.TraceTypeQuery.ECC_VISIBILITY, True, ignore, u.DrawDebugTrace.NONE, False)
            if radius:
                hit = u.SystemLibrary.sphere_trace_single(world, ue(start), ue(end), radius * 100, *args)
            else:
                hit = u.SystemLibrary.line_trace_single(world, ue(start), ue(end), *args)
            if not hit:
                return None
            item = hit.to_dict()
            actor = item.get("hit_actor")
            component = item.get("hit_component")
            impact = item["impact_point"]
            return {
                "actor": actor.get_name() if actor else None,
                "blocking_hit": item["blocking_hit"],
                "component_path": component.get_path_name() if component else None,
                "hit_item": item["hit_item"],
                "impact_world_ned_m": [(impact.x - origin[0]) / 100, (impact.y - origin[1]) / 100,
                                       (origin[2] - impact.z) / 100],
            }

        registration = req["registration"]
        result = {
            "reference_hit": trace(registration["trace_start_world_ned_m"],
                                   registration["trace_end_world_ned_m"], to_ignore),
            "sight_hits": {
                key: [trace(view["eye"], end, [byname[view["aircraft"]]]) for end in view["ends"]]
                for key, view in req["views"].items()
            },
        }
        if req["starts"]:
            result.update(route_sweep_radius_m=0.9, route_hits={}, ground_hits={})
            for name, start in req["starts"].items():
                goal = req["goals"][name]
                result["route_hits"][name] = trace(start, goal, to_ignore, result["route_sweep_radius_m"])
                for k in range(9):
                    point = [a + (b - a) * k / 8 for a, b in zip(start, goal)]
                    end = [point[0], point[1], point[2] + 30]
                    result["ground_hits"][name + "_" + str(k)] = trace(point, end, to_ignore)
    except Exception:
        result = {"error": traceback.format_exc()}
    out = Path(req["response"])
    tmp = out.with_suffix(".tmp")
    tmp.write_text(json.dumps(result, indent=2))
    tmp.replace(out)
"""


def validate_landmark_sight(measured: dict, target: dict, views: dict) -> dict:
    """Verify that the first collision hit is the registered native instance."""
    registration = target["native_surface_registration"]
    reference = compare_hit(registration, measured["reference_hit"] or {})
    if not reference["pass"]:
        raise ValueError(f"Registered reference surface changed: {reference}")
    hits_by_view = measured["sight_hits"]
    if hits_by_view.keys() != views.keys():
        raise ValueError("Incomplete landmark camera views")
    checks = {}
    for name, view in views.items():
        hits = hits_by_view[name]
        distances = []
        for point, hit in zip(view["points"], hits, strict=True):
            if (not hit or not hit["blocking_hit"]
                    or hit["component_path"] != registration["component_path"]
                    or hit["hit_item"] != registration["hit_item"]):
                raise ValueError(f"Registered surface is obstructed at {name}: {hit}")
            distance = math.dist(hit["impact_world_ned_m"], point)
            if distance > SURFACE_SIGHT_RADIUS_M:
                raise ValueError(f"Registered surface is obstructed at {name}: {distance:.3f} m from {point}")
            distances.append(distance)
        checks[name] = distances
    return {"reference": reference, "camera_errors_m": checks, "sight_radius_m": SURFACE_SIGHT_RADIUS_M}


def probe_city_scene(client, spec: dict, plan: dict, cameras: dict, output: Path, *, terminal=False) -> None:
    prefix = "terminal-" if terminal else ""
    request_path = output / f"{prefix}geometry-request.json"
    response = output / f"{prefix}scene.json"
    script = output / f"{prefix}geometry-query.py"
    target = spec["target"]
    views = {}
    starts = {}
    goals = {}
    for name, agent in cameras.items():
        camera = agent["camera"]
        phase = "terminal" if terminal else "start"
        views[f"{name}_{phase}"] = {
            "aircraft": name, "eye": camera["position_world_ned_m"],
            "points": target["anchor_samples_ned_m"],
            "simulation_timestamp_ns": camera["simulation_timestamp_ns"],
        }
        if not terminal:
            starts[name] = agent["position_world_ned_m"]
            goals[name] = plan["goals"][name]["world_ned_m"]
            views[f"{name}_planned_hover"] = {
                "aircraft": name, "eye": goals[name], "points": target["anchor_samples_ned_m"],
            }
    for view in views.values():
        eye = view["eye"]
        view["ends"] = []
        for point in view["points"]:
            # End behind the measured patch to allow hits across the cylinder's curved face.
            reach = SURFACE_SIGHT_RADIUS_M / math.dist(eye, point)
            view["ends"].append([p + (p - o) * reach for p, o in zip(point, eye, strict=True)])
    write_json(request_path, {
        "response": str(response), "map": spec["map"], "origin_ue_cm": spec["frame"]["ue_origin_cm"],
        "registration": target["native_surface_registration"], "aircraft": list(cameras),
        "starts": starts, "goals": goals, "views": views,
    })
    script.write_text(UE_PROBE + f"\nrun({str(request_path)!r})\n", encoding="utf-8")
    if not client.simRunConsoleCommand(f'py "{script}"'):
        raise RuntimeError("UE rejected City Sample geometry query")
    deadline = time.monotonic() + 30.0
    while not response.is_file() and time.monotonic() < deadline:
        time.sleep(0.05)
    if not response.is_file():
        raise TimeoutError("City Sample geometry query timed out")
    measured = json.loads(response.read_text())
    if "error" in measured:
        raise RuntimeError(measured["error"])
    try:
        measured["landmark_registration"] = validate_landmark_sight(measured, target, views)
    except ValueError as exc:
        raise RuntimeError(f"City Sample landmark registration failed. See {response}. {exc}") from exc
    write_json(response, measured)
    if terminal:
        return
    if any(measured["route_hits"].values()):
        raise RuntimeError(f"City Sample route sweep hit an obstacle. See {response}")
    for name, start in starts.items():
        for k in range(9):
            hit = measured["ground_hits"][f"{name}_{k}"]
            height = start[2] + (goals[name][2] - start[2]) * k / 8
            if hit is None or hit["impact_world_ned_m"][2] - height < spec["criteria"]["min_agl_m"]:
                raise RuntimeError(f"City Sample ground clearance failed. See {response}")


@contextmanager
def owned_city_scene(spec: dict, work: Path, args):
    scene = SCENES[spec["scene_id"]]
    origins = {n: spec["agents"][n]["start"]["world_ned_m"] for n in spec["names"]}
    headings = {n: spec["agents"][n]["start"]["yaw_deg"] for n in spec["names"]}
    capture = {}
    request = {
        "scene_id": spec["scene_id"], "capture": capture,
        "initial_state": {"mode": "airborne_formation", "heading_degrees": headings[spec["names"][0]]},
        "spawn_positions_ned_m": [{"vehicle_name": n, **dict(zip("xyz", p))} for n, p in origins.items()],
    }
    settings = settings_for(request, headings)
    nonce = uuid.uuid4().hex
    settings.update(ApiServerPort=args.port, BenchmarkInstance=nonce)
    for vehicle in settings["Vehicles"].values():
        vehicle.pop("Sensors", None)
    settings_path = work / "airsim-settings.json"
    write_json(settings_path, settings)
    stream_request = work / "streaming-request.json"
    write_json(stream_request, {
        "schema": "capture-region-streaming-v1", "nonce": nonce, "radius_m": 150.0,
        "result_path": str(work / "streaming-response.json"),
        "center_world_ned_m": spec["target"]["look_at_world_ned_m"],
    })
    ue_log = work / "ue.log"
    launcher_log = work / "launcher.log"
    saved_suffix = args.saveddirsuffix or f"cofly_l1_1_{args.port}_{nonce[:8]}"
    command = launch_args_for(scene, settings_path, ue_log, capture=capture, streaming_request=stream_request)
    command.extend(["-Multiprocess", "-unattended", f"-saveddirsuffix={saved_suffix}", f"-graphicsadapter={args.graphics_adapter}"])
    if getattr(args, "no_async_loading_thread", False):
        command.append("-NoAsyncLoadingThread")
    print(f"Starting City Sample on port {args.port}, adapter {args.graphics_adapter}", flush=True)
    with launcher_log.open("wb") as log:
        game = subprocess.Popen(command, stdout=log, stderr=subprocess.STDOUT)
    client = None
    try:
        deadline = time.monotonic() + args.startup_timeout
        while time.monotonic() < deadline:
            if game.poll() is not None:
                raise RuntimeError(f"City Sample exited during RPC startup ({game.returncode}). See {ue_log} and {launcher_log}")
            try:
                with socket.create_connection(("127.0.0.1", args.port), timeout=0.5):
                    break
            except OSError:
                time.sleep(0.5)
        else:
            raise TimeoutError(f"AirSim RPC startup timed out. See {ue_log} and {launcher_log}")
        client = air.MultirotorClient(ip="127.0.0.1", port=args.port, timeout_value=args.rpc_timeout)
        if json.loads(client.getSettingsString()).get("BenchmarkInstance") != nonce:
            raise RuntimeError("Connected to another UE instance")
        if set(client.listVehicles()) != set(origins):
            raise RuntimeError(f"Unexpected AirSim vehicle roster: {client.listVehicles()}")
        client.simPause(True)
        wait_ready(stream_request, game, timeout=args.startup_timeout)
        yield client, origins
    finally:
        try:
            if client is not None:
                client.client.close()
        finally:
            if game.poll() is None:
                game.terminate()
                try:
                    game.wait(timeout=30)
                except subprocess.TimeoutExpired:
                    game.kill()
                    game.wait()


def record_episode(client, origins: dict, spec: dict, output: Path) -> None:
    plan = build_approach(spec)
    client.reset()
    client.simPause(True)
    prepare_lighting(client, spec["scene_id"])
    for name in spec["names"]:
        client.enableApiControl(True, vehicle_name=name)
        if not client.armDisarm(True, vehicle_name=name):
            raise RuntimeError(f"Failed to arm {name}")
    capture, overview = setup_cameras(client, spec, origins)
    write_json(output / "overview-camera.json", overview)
    for idx in range(HZ):
        stamp, agents = read_observations(client, spec, origins)
        command_fleet(client, plan, agents, 0.0)
        if idx in (0, HZ - 1):
            read_images(capture, spec, origins, agents, stamp)
        client.simContinueForTime(STEP)

    scorer = FleetArrival(spec)
    with EpisodeRecording(output, spec) as recording:
        for index in range(int((plan["total_duration_s"] + 2.0) * HZ)):
            stamp, agents = read_observations(client, spec, origins)
            if index == 0:
                zero = stamp
            images = read_images(capture, spec, origins, agents, stamp)
            t_s = (stamp - zero) / 1e9
            frame = {"frame": index, "simulation_timestamp_ns": stamp, "t_s": t_s, "agents": agents}
            scorer.observe(frame)
            recording.add(images, frame, scorer)
            if index == 0:
                if not scorer.initial["pass"]:
                    raise RuntimeError(f"Invalid initial staging. See first images and {output / 'metrics.json'}")
                probe_city_scene(client, spec, plan, agents, output)
            if scorer.collisions or scorer.downwash_violations or scorer.min_agl < spec["criteria"]["min_agl_m"]:
                raise RuntimeError(f"Safety violation at {t_s:.2f}s. See {output / 'metrics.json'}")
            if scorer.hold_s >= spec["criteria"]["joint_hold_s"] + 0.5:
                probe_city_scene(client, spec, plan, agents, output, terminal=True)
                break
            command_fleet(client, plan, agents, t_s)
            client.simContinueForTime(STEP)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, required=True, help="Create this directory for the new episode.")
    parser.add_argument("--work-dir", type=Path, help="Create this directory for the Unreal settings and startup logs.")
    parser.add_argument("--spec", type=Path, default=HERE / "task_spec.json")
    parser.add_argument("--graphics-adapter", type=int, default=0)
    parser.add_argument("--port", type=int, default=41615)
    parser.add_argument("--saveddirsuffix", help="Override the unique Unreal saved-directory suffix.")
    parser.add_argument("--startup-timeout", type=int, default=420)
    parser.add_argument("--rpc-timeout", type=int, default=120)
    parser.add_argument("--no-async-loading-thread", action="store_true",
                        help="Pass -NoAsyncLoadingThread to Unreal for the Niagara startup assertion retry.")
    add_fleet_options(parser)
    args = parser.parse_args()
    spec = configure_fleet(load_task_spec(args.spec), args.drone_count, args.formation)
    output = args.output_dir.resolve()
    work = args.work_dir.resolve() if args.work_dir else output
    output.mkdir(parents=True)
    if work != output:
        work.mkdir(parents=True)
    with owned_city_scene(spec, work, args) as (client, origins):
        record_episode(client, origins, spec, output)
    print(f"{spec['task_id']} passed. Evidence at {output}", flush=True)


if __name__ == "__main__":
    main()
