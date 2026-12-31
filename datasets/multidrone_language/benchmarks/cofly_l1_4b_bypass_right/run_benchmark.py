"""Record and score a right-side bypass of the City Sample plaza tree."""
import argparse
import json
import math
from pathlib import Path
import shutil
import tempfile
import sys
import time

from evaluator import DATA, body_slot_to_ned, make_task, projection, write_json
from city_pier import bypass_center, pier_coordinates, pier_ned
from city_pier_capture import _UE_PROBE, owned_city_pier
from controller import capture, overview_camera_spec


sys.path.insert(0, str(DATA / "skills/multidrone-benchmark/scripts"))
from verify_media import verify_media


def overview_candidates(task, routes):
    """Find surveyed and roadside viewpoints with every route point in frame."""
    site = task["site"]
    configured = task["overview_camera"]
    eye_stations = [
        (-3, 18, -6), (-3, 18, -9), (1, 19, -10), (-1, 23, -11),
        (3, 22, -8), (-5, 24, -8), (7, 22, -10), (-7, 27, -11),
        (0, 26, -14), (6, 25, -13), (-8, 29, -14), (10, 27, -14),
        (-3, 34, -19), (4, 33, -17), (9, 32, -18), (0, 38, -23),
        (-3, 18, 1.4), (1, 19, 1.2), (-4, 16, 1.2), (-6, 17, 0.5),
        (0, 22, 0.5), (4, 22, 1.0), (8, 24, 1.2), (0, 26, 1.4),
        (6, 25, 1.1), (-6, 30, 1.7), (-12, 21, 1.6), (-12, 23, -2.0),
        (-5, -19, -2), (0, -22, -7), (7, -22, -4), (0, -25, -11),
        (-5, 4, -24), (0, 6, -29), (6, 6, -30), (4, 2, -36),
    ]
    ground = site["ground_z_ned_m"]
    tree = site["pier"]
    endpoints = [p for route in routes for p in route] + [
        [*tree["center_ned_m"], ground], [*tree["center_ned_m"], ground - tree["height_m"]],
    ]
    candidates = [configured] + [
        {**configured, "eye_ned_m": pier_ned(site, along, right, z)} for along, right, z in eye_stations
    ]
    qualified = []
    for candidate in candidates:
        cam = overview_camera_spec({"overview_camera": candidate})
        if all(projection(p, cam["position_world_ned_m"], cam["quaternion_xyzw"], cam["hfov_deg"])["in_frame"]
               for p in endpoints):
            qualified.append(candidate)
    return qualified


def probe_tree(client, task, work):
    site = task["site"]
    tree = site["pier"]
    target = [*tree["center_ned_m"], task["parameters"]["flight_z_ned_m"]]
    contacts = tree["radial_contacts_ned_m"]
    radial_center = [*tree["center_ned_m"], contacts[0][2]]
    starts = [agent["start"]["world_ned_m"] for agent in task["agents"].values()]
    ground = site["ground_z_ned_m"]
    heading = site["heading_deg"]
    steps = math.ceil(2 * math.dist(site["start_center_ned_m"], site["goal_center_ned_m"]))
    centers = [bypass_center(site, k / steps) for k in range(steps + 1)]
    routes = [
        [body_slot_to_ned(center, heading, slot) for center in centers]
        for slot in task["formation"]["slots_body_m"].values()
    ]
    cameras = overview_candidates(task, routes)
    overview_points = [p for route in routes for p in route[::6] + route[-1:]]
    corridor = [segment for route in routes for segment in zip(route, route[1:])]
    ray_starts = [
        [p + 4.5 * (q - p) / math.dist(qs, radial_center) for p, q in zip(radial_center, qs)]
        for qs in contacts
    ]
    _, start_right = pier_coordinates(site, starts[0])
    direct_goal = pier_ned(site, 4.0, start_right, target[2])
    request_path = work / "tree-probe-request.json"
    result_path = work / "tree-probe-result.json"
    write_json(request_path, {
        "origin_ue_cm": task["frame"]["ue_origin_cm"],
        "vehicles": list(task["agents"]),
        "result": str(result_path),
        "pier_radials": [[origin, radial_center] for origin in ray_starts],
        "pier_sightlines": [[start, target] for start in starts] + [[starts[0], direct_goal]],
        "corridor_segments": corridor,
        "check_pawn_corridor": True,
        "overview_segments": [[camera["eye_ned_m"], p] for camera in cameras for p in overview_points],
        "ground_segments": [[p, [*p[:2], ground + 2.0]] for route in routes for p in route],
    })
    script = work / "tree-probe.py"
    script.write_text(f"REQUEST = {str(request_path)!r}\n" + _UE_PROBE, encoding="utf-8")
    if not client.simRunConsoleCommand(f'py "{script}"'):
        raise RuntimeError("City Sample rejected the plaza tree probe")
    deadline = time.monotonic() + 45.0
    while not result_path.is_file():
        if time.monotonic() >= deadline:
            raise TimeoutError(f"Missing City Sample tree probe result at {result_path}")
        time.sleep(0.1)
    result = json.loads(result_path.read_text(encoding="utf-8"))
    aliases = {tree["actor_name"], "FastGeoSurrogateActor_0"}
    radial_hits = result["pier_radial_hits"]
    if any(not hit or hit["actor"] not in aliases or math.dist(hit["point_ned_m"], point) > 0.20
           for hit, point in zip(radial_hits, contacts, strict=True)):
        raise RuntimeError(f"Plaza tree differs from the surveyed footprint: {radial_hits}")
    sightlines = result["pier_sightlines"]
    if any(not hit or hit["actor"] not in aliases or math.dist(hit["point_ned_m"], target) > 3.2
           for hit in sightlines):
        raise RuntimeError(f"Plaza tree sightline or direct approach changed: {sightlines}")
    for key in ("corridor_hits", "pawn_hits"):
        if len(result[key]) != len(corridor):
            raise RuntimeError(f"Incomplete plaza corridor test: {key}")
        obstacle = next((contact for contact in result[key] if contact), None)
        if obstacle:
            raise RuntimeError(f"Blocked plaza tree route ({key}): {obstacle}")
    if any(not hit or abs(hit["point_ned_m"][2] - ground) > 0.4 for hit in result["ground_hits"]):
        raise RuntimeError(f"Unexpected plaza surface beneath the bypass: {result['ground_hits']}")
    hits = result["overview_hits"]
    count = len(overview_points)
    if len(hits) != len(cameras) * count:
        raise RuntimeError(f"Missing plaza overview trace results: received {len(hits)} hits for {len(cameras)} cameras")
    observations = []
    for index, camera in enumerate(cameras):
        camera_hits = hits[index * count:(index + 1) * count]
        observations.append({"eye_ned_m": camera["eye_ned_m"], "hits": [hit for hit in camera_hits if hit]})
    result["overview_candidates"] = observations
    for index, observation in enumerate(observations):
        if not observation["hits"]:
            task["overview_camera"] = cameras[index]
            result["overview_hits"] = hits[index * count:(index + 1) * count]
            print(f"Unobstructed overview camera: {observation['eye_ned_m']}", flush=True)
            break
    else:
        raise RuntimeError(f"All in-frame plaza overview cameras were obstructed: {observations}")
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument("--graphics-adapter", type=int)
    parser.add_argument("--port", type=int, default=0)
    parser.add_argument("--startup-timeout", type=float, default=600)
    parser.add_argument("--settle-seconds", type=float, default=20.0)
    parser.add_argument("--rpc-timeout", type=float, default=300)
    args = parser.parse_args()

    output = args.output_dir.resolve()
    if output.exists():
        parser.error(f"Run already exists: {output}")
    output.parent.mkdir(parents=True, exist_ok=True)
    work = Path(tempfile.mkdtemp(prefix=".cofly-l1-4b-", dir=output.parent))
    staged = work / "result"
    print(f"Capture workspace: {work}", flush=True)
    task = make_task()
    with owned_city_pier(
        task, work, graphics_adapter=args.graphics_adapter, port=args.port,
        startup_timeout=args.startup_timeout, settle_seconds=args.settle_seconds, rpc_timeout=args.rpc_timeout,
    ) as (client, spawn, coordinate_frame):
        probe = probe_tree(client, task, work)
        capture(client, task, work, spawn, out_dir=staged)
        shutil.copytree(work / "episode" / "video", staged / "video")
        shutil.copyfile(work / "episode" / "overview-camera.json", staged / "overview-camera.json")
        for name in (*task["agents"], "overview"):
            shutil.copyfile(work / "episode" / f"initial_{name}.jpg", staged / f"initial_{name}.jpg")
        shutil.copyfile(work / "airsim-settings.json", staged / "airsim-settings.json")
        write_json(staged / "scene.json", {
            "site": task["site"], "map": task["map"], "coordinate_frame": coordinate_frame,
            "spawn_origins_ned_m": spawn, "probe": probe,
        })
    write_json(staged / "media_verification.json", verify_media(staged, ["overview", "demo"]))
    staged.rename(output)
    print(f"Published {output}", flush=True)


if __name__ == "__main__":
    main()
