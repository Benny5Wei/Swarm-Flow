"""Launch City Sample and measure the pier and approach before bypass capture."""
from contextlib import contextmanager
import json
import math
from pathlib import Path
import socket
import subprocess
import time
import uuid

import cosysairsim as air

from capture_streaming import wait_ready
from city_pier import bypass_center, pier_ned
from runtime import SCENES, launch_args_for, settings_for

_UE_PROBE = '''
import json
import math
from pathlib import Path
import unreal as ue

request = json.loads(Path(REQUEST).read_text())
world = ue.find_object(None, "/Game/Map/Big_City_LVL.Big_City_LVL")
origin = request["origin_ue_cm"]
ignore = [p for p in ue.GameplayStatics.get_all_actors_of_class(world, ue.Pawn)
          if p.get_name() in request["vehicles"]]


def to_ue(positions):
    x, y, z = positions
    return ue.Vector(origin[0] + 100 * x, origin[1] + 100 * y, origin[2] - 100 * z)


def hit(trace):
    if trace:
        data = trace.to_dict()
        actor = data["hit_actor"]
        p = data["impact_point"]
        return {"actor": actor.get_name(),
                "point_ned_m": [(p.x-origin[0])/100, (p.y-origin[1])/100, (origin[2]-p.z)/100]}
    return None


def line(start, end):
    return hit(ue.SystemLibrary.line_trace_single(
        world, to_ue(start), to_ue(end), ue.TraceTypeQuery.ECC_VISIBILITY,
        True, ignore, ue.DrawDebugTrace.NONE, False))


def sweep(start, end):
    return hit(ue.SystemLibrary.sphere_trace_single(
        world, to_ue(start), to_ue(end), 55.0, ue.TraceTypeQuery.ECC_VISIBILITY,
        True, ignore, ue.DrawDebugTrace.NONE, False))


result = {
    "pier_radial_hits": [line(a, b) for a, b in request["pier_radials"]],
    "corridor_hits": [sweep(a, b) for a, b in request["corridor_segments"]],
    "pier_sightlines": [line(a, b) for a, b in request["pier_sightlines"]],
    "overview_hits": [line(a, b) for a, b in request["overview_segments"]],
    "ground_hits": [line(a, b) for a, b in request["ground_segments"]],
}
if request.get("check_pawn_corridor"):
    result["pawn_hits"] = [
        hit(ue.SystemLibrary.sphere_trace_single_by_profile(
            world, to_ue(a), to_ue(b), 55.0, "Pawn", False, ignore, ue.DrawDebugTrace.NONE, False
        )) for a, b in request["corridor_segments"]
    ]
path = Path(request["result"])
temp = path.with_suffix(".tmp")
temp.write_text(json.dumps(result))
temp.rename(path)
'''


def probe_pier(client, task, work):
    site = task["site"]
    pier = site["pier"]
    starts = [agent["start"]["world_ned_m"] for agent in task["agents"].values()]
    goals = [agent["goal"]["world_ned_m"] for agent in task["agents"].values()]
    start = site["start_center_ned_m"]
    steps = math.ceil(math.dist(start, site["goal_center_ned_m"]))
    centers = [bypass_center(site, k / steps) for k in range(steps + 1)]
    routes = [
        [[value + p - center for value, p, center in zip(aircraft, point, start)] for point in centers]
        for aircraft in starts
    ]
    ground_z = site["ground_z_ned_m"]
    z = task["parameters"]["flight_z_ned_m"]
    target = pier_ned(site, 0.0, 0.0, z)
    radius = pier["radius_m"]
    eye = task["overview_camera"]["eye_ned_m"]
    request_path = work / "pier-probe-request.json"
    result_path = work / "pier-probe-result.json"
    request_path.write_text(json.dumps({
        "origin_ue_cm": task["frame"]["ue_origin_cm"],
        "vehicles": list(task["agents"]),
        "result": str(result_path),
        "pier_radials": [
            [pier_ned(site, (radius + 1.5) * math.cos(a), (radius + 1.5) * math.sin(a), z), target]
            for a in (0.0, math.pi / 2, math.pi, 3 * math.pi / 2)
        ],
        "corridor_segments": [segment for route in routes for segment in zip(route, route[1:])],
        "pier_sightlines": [[start, target] for start in starts],
        "overview_segments": [[eye, p] for route in routes for p in route[::4]] + [[eye, p] for p in goals],
        "ground_segments": [[p, [*p[:2], ground_z + 2.0]] for route in routes for p in route],
    }), encoding="utf-8")
    script = work / "pier-probe.py"
    script.write_text(f"REQUEST = {str(request_path)!r}\n" + _UE_PROBE, encoding="utf-8")
    if not client.simRunConsoleCommand(f'py "{script}"'):
        raise RuntimeError("City Sample rejected the pier probe")
    deadline = time.monotonic() + 45.0
    while not result_path.is_file():
        if time.monotonic() >= deadline:
            raise TimeoutError(f"Missing City Sample pier probe result at {result_path}")
        time.sleep(0.1)
    result = json.loads(result_path.read_text())
    hits = result["pier_radial_hits"] + result["pier_sightlines"]
    # FastGeo uses a numbered UObject name and an unseparated display label.
    expected = pier["actor_name"]
    aliases = {expected, expected.replace("FastGeoSurrogateActor0", "FastGeoSurrogateActor_0")}
    if any(not hit or hit["actor"] not in aliases for hit in hits):
        raise RuntimeError(f"Wrong bridge pier or obstructed sightline: {hits}")
    radii = [math.dist(hit["point_ned_m"][:2], target[:2]) for hit in hits]
    if max(abs(r - radius) for r in radii) > 0.35 or max(radii) > radius + 0.15:
        raise RuntimeError(f"Bridge pier radii differ from the surveyed site: {radii}")
    if any(result["corridor_hits"]) or any(result["overview_hits"]):
        raise RuntimeError(f"Blocked bridge pier corridor or overview sightline: {result}")
    ground_samples = [hit["point_ned_m"][2] for hit in result["ground_hits"] if hit]
    if len(ground_samples) != len(result["ground_hits"]) or any(abs(z - ground_z) > 0.4 for z in ground_samples):
        raise RuntimeError(f"Unexpected terrain height along the bypass: {ground_samples}")
    return result


@contextmanager
def owned_city_pier(task, work, *, graphics_adapter, port, startup_timeout, settle_seconds, rpc_timeout):
    site = task["site"]
    spawn = {n: agent["start"]["world_ned_m"] for n, agent in task["agents"].items()}
    yaws = {n: site["heading_deg"] for n in spawn}
    request = {
        "scene_id": task["scene_id"],
        "capture": {},
        "initial_state": {"mode": "airborne_formation", "heading_degrees": site["heading_deg"]},
        "spawn_positions_ned_m": [{"vehicle_name": n, **dict(zip("xyz", p))} for n, p in spawn.items()],
    }
    settings = settings_for(request, yaws)
    if port == 0:
        with socket.socket() as reservation:
            reservation.bind(("127.0.0.1", 0))
            port = reservation.getsockname()[1]
    token = uuid.uuid4().hex
    settings.update(ApiServerPort=port, BenchmarkInstance=token)
    for vehicle in settings["Vehicles"].values():
        vehicle.pop("Sensors", None)

    settings_path = work / "airsim-settings.json"
    settings_path.write_text(json.dumps(settings, indent=2), encoding="utf-8")
    streaming = work / "streaming-request.json"
    streaming.write_text(json.dumps({
        "schema": "capture-region-streaming-v1",
        "nonce": token,
        "result_path": str(work / "streaming-response.json"),
        "radius_m": 140.0,
        "center_world_ned_m": site["abreast_center_ned_m"],
    }), encoding="utf-8")
    args = launch_args_for(
        SCENES[request["scene_id"]], settings_path, work / "ue.log", capture={}, streaming_request=streaming
    )
    args += ["-Multiprocess", "-unattended", f"-saveddirsuffix=cofly_l1_4_{port}_{token[:8]}"]
    if graphics_adapter is not None:
        args.append(f"-graphicsadapter={graphics_adapter}")
    args.append("-NoAsyncLoadingThread")
    print(f"City Sample port={port} GPU={graphics_adapter} log={work / 'ue.log'}", flush=True)
    with (work / "launcher.log").open("wb") as log:
        game = subprocess.Popen(args, stdout=log, stderr=subprocess.STDOUT)
    client = None
    try:
        deadline = time.monotonic() + startup_timeout
        while time.monotonic() < deadline:
            if game.poll() is not None:
                raise RuntimeError(f"City Sample exited with {game.returncode}. See {work / 'ue.log'}")
            try:
                with socket.create_connection(("127.0.0.1", port), timeout=0.5):
                    break
            except OSError:
                time.sleep(0.5)
        else:
            raise TimeoutError(f"City Sample RPC startup timed out after {startup_timeout}s")
        client = air.MultirotorClient(ip="127.0.0.1", port=port, timeout_value=rpc_timeout)
        if json.loads(client.getSettingsString())["BenchmarkInstance"] != token or set(client.listVehicles()) != set(spawn):
            raise RuntimeError("Unexpected City Sample instance")
        client.simPause(True)
        loaded = wait_ready(streaming, game, timeout=startup_timeout)
        coordinate_frame = loaded["coordinate_frame"]
        if (math.dist(coordinate_frame["origin_ue_cm"], task["frame"]["ue_origin_cm"]) > 2
                or coordinate_frame["world_to_meters"] != 100 or any(coordinate_frame["world_origin_location_ue"])):
            raise RuntimeError(f"City Sample coordinate system changed: {coordinate_frame}")
        time.sleep(settle_seconds)
        yield client, spawn, coordinate_frame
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
