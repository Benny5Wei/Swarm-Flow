"""Native Unreal measurements, synchronized flight, and evidence recording for L3 routes."""
import argparse
from contextlib import ExitStack, contextmanager
import io
import itertools
import json
import math
import os
from pathlib import Path
import shutil
import socket
import subprocess
import sys
import tempfile
import time

import cosysairsim as air
import cv2
import numpy as np

from native_routes import NAMES, NativePlan, blended_route, coordinates, evaluate, gaze_angles, inside_view, memory_sightlines, ordinal_choice, world_point

BENCHMARKS = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(BENCHMARKS / "cofly_l2_5_morph_bypass"))
sys.path.insert(0, str(BENCHMARKS / "cofly_l1_4_bypass"))
from review_probe import _run_trace_request
from run_review import AirSimCapture, city_session, write_json
from landmark_framing import projection
from runtime import VideoSink
from unrealzoo_bypass_survey import actor_colors, actors_near, measure_landmark, object_mask
from verify_media import verify_media

STEP = 0.05
FOV = 86.0
NATIVE_DRONE = "/Game/Drone_Pack/Drone_Bp/BP_Drone_customized.BP_Drone_customized"
UNREALZOO = Path(__file__).resolve().parents[4] / "downloads" / "unrealzoo"


def ue_coordinates(ned):
    return [ned[0] * 100.0, ned[1] * 100.0, -ned[2] * 100.0]


def ned_coordinates(ue):
    return [ue[0] / 100.0, ue[1] / 100.0, -ue[2] / 100.0]


def values(response):
    numbers = [float(v) for v in str(response).split()]
    if len(numbers) != 3:
        raise ValueError(f"Expected an Unreal vector, got {response!r}")
    return numbers


def wrap(angle):
    return (angle + 180.0) % 360.0 - 180.0


def step_ticks(client, count=3):
    response = client.request(f"vset /action/game/step_ticks {count}")
    if "error" in str(response).lower():
        raise RuntimeError(f"UnrealZoo rejected fixed step: {response}")
    deadline = time.monotonic() + 8.0
    while str(client.request("vget /action/game/is_paused")).strip().lower() != "true":
        if time.monotonic() >= deadline:
            raise TimeoutError("UnrealZoo fixed-step frame did not finish")
        time.sleep(0.005)


@contextmanager
def unrealzoo_session(task, work, gpu, port, timeout):
    for directory in (UNREALZOO / "runtime-packages", UNREALZOO / "unrealzoo-gym"):
        sys.path.insert(0, str(directory))
    from gym_unrealcv.envs.agent.character import Character_API

    class SurveyCharacterAPI(Character_API):
        def init_map(self):
            self.cam = self.get_camera_config()

    installation = UNREALZOO / "UnrealZoo_UE5_7_Linux_v3.1.5"
    runtime = work / "simulator"
    app = "UnrealZoo_UE5_7"
    binaries = Path(app, "Binaries", "Linux")
    (runtime / binaries).mkdir(parents=True)
    for link in (Path("Engine"), Path(app, "Content"), Path(app, "Plugins"),
                 binaries / "libmujoco.so.3.9.0", binaries / "mujoco_plugin"):
        (runtime / link).symlink_to(installation / link)
    exe = runtime / binaries / app
    shutil.copyfile(installation / binaries / app, exe)
    exe.chmod(0o700)
    if not port:
        with socket.socket() as listener:
            listener.bind(("127.0.0.1", 0))
            port = listener.getsockname()[1]
    (exe.parent / "unrealcv.ini").write_text(
        f"[UnrealCV.Core]\nPort={port}\nWidth=1280\nHeight=720\nFOV=86\nDisableSKMAnnotation=true\nEnableInput=true\nEnableRightEye=false\n",
        encoding="utf-8")
    env = os.environ.copy()
    vulkan = Path("/usr/local/lib/python3.11/dist-packages/isaacsim/extscache/omni.gpu_foundation-0.0.0+69cbf6ad.lx64.r.cp311/bin/deps")
    if vulkan.is_dir():
        env["LD_LIBRARY_PATH"] = ":".join(filter(None, (str(vulkan), env.get("LD_LIBRARY_PATH"))))
    command = [str(exe), app, task["map"], "-RenderOffScreen", "-ResX=1280", "-ResY=720", "-nosplash", "-nosound",
               "-ini:Engine:[/Script/Engine.Engine]:bUseFixedFrameRate=True,[/Script/Engine.Engine]:FixedFrameRate=60.0",
               "-ExecCmds=r.DynamicGlobalIlluminationMethod 0,r.ReflectionMethod 0,r.Shadow.Virtual.Enable 0",
               f"-saveddirsuffix=l3native_{port}", f"-abslog={work / 'ue.log'}"]
    if gpu is not None:
        command.append(f"-graphicsadapter={gpu}")
    api = None
    with (work / "launcher.log").open("wb") as log:
        proc = subprocess.Popen(command, cwd=runtime, env=env, stdout=log, stderr=subprocess.STDOUT)
    try:
        until = time.monotonic() + timeout
        log_path = work / "ue.log"
        while time.monotonic() < until:
            if proc.poll() is not None:
                raise RuntimeError(f"UnrealZoo exited with {proc.returncode}. Log {work / 'ue.log'}")
            # A TCP probe can take UnrealCV's single client slot before the survey connects.
            if log_path.is_file():
                startup = log_path.read_text(errors="replace")
                if f"Start listening on {port}" in startup and "Sampling complete" in startup:
                    break
            time.sleep(0.5)
        else:
            raise TimeoutError(f"UnrealZoo did not finish startup on {port}. See {log_path}")
        print(f"UnrealZoo {task['map']} listening; connecting tailored survey API", flush=True)
        api = SurveyCharacterAPI(port=port, ip="127.0.0.1", resolution=(1280, 720), comm_mode="tcp")
        result = api.client.request("vset /action/game/pause", timeout=10)
        if "error" in str(result).lower():
            raise RuntimeError(f"UnrealZoo rejected survey pause: {result}")
        print("Native survey connected and paused", flush=True)
        yield api
    finally:
        if api is not None:
            api.client.disconnect()
        if proc.poll() is None:
            proc.terminate()
            try:
                proc.wait(timeout=15)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait()


def xyz_camera(client, camera, point, yaw, pitch):
    x, y, z = ue_coordinates(point)
    client.request(f"vset /camera/{camera}/location {x:.3f} {y:.3f} {z:.3f}")
    client.request(f"vset /camera/{camera}/rotation {pitch:.3f} {yaw:.3f} 0.0")


def initial_landmark_aim(task, camera_position):
    landmark = task["site"]["landmark"]
    yaw, pitch = gaze_angles(camera_position, landmark["target_ned_m"])
    if not task.get("center_initial_vertical_bounds") or "bounds_ned_m" not in landmark:
        return yaw, pitch
    heading = math.radians(yaw)
    elevations = []
    for vertex in itertools.product(*landmark["bounds_ned_m"]):
        dx, dy, dz = [coordinate - origin for coordinate, origin in zip(vertex, camera_position)]
        depth = dx * math.cos(heading) + dy * math.sin(heading)
        if depth <= 0.0:
            return yaw, pitch
        elevations.append(math.degrees(math.atan2(-dz, depth)))
    return yaw, (min(elevations) + max(elevations)) / 2.0


class ZooProbe:
    def __init__(self, api, work):
        self.api, self.client = api, api.client
        self.work = work

    def trace(self, groups, stem):
        output = {}
        for key, segments in groups.items():
            if segments:
                print(f"Native survey {stem} {key}: {len(segments)} samples", flush=True)
            output[key] = [self.ray(a, b, key == "open") for a, b in segments]
        if stem.startswith("layout-"):
            write_json(self.work / f"{stem}-rays.json", {"segments_ned_m": groups, "hits": output})
        return output

    def ray(self, start, goal, swept):
        yaw, pitch = gaze_angles(start, goal)
        xyz_camera(self.client, 0, start, yaw, pitch)
        self.client.request("vset /camera/0/fov 70")
        step_ticks(self.client, 1)
        raw = self.client.request("vget /camera/0/depth npy", timeout=30)
        depth = np.load(io.BytesIO(raw)).squeeze()
        height, width = depth.shape
        distance = math.dist(start, goal)
        focal = width / (2.0 * math.tan(math.radians(35.0)))
        # Keep the depth footprint within the declared swept clearance radius.
        radius = max(1, round(focal * 0.65 / max(distance, 1.0))) if swept else 1
        patch = depth[height//2-radius:height//2+radius+1, width//2-radius:width//2+radius+1]
        finite = patch[np.isfinite(patch) & (patch > 0.0)]
        if not len(finite):
            raise RuntimeError("Native depth ray contains no finite samples")
        measured = float(np.percentile(finite, 12)) / 100.0
        return {"distance_m": measured} if measured <= distance else None

    def hull_hits(self, segments):
        name = "NativeRouteSurveyDrone"
        client = self.client
        points = {
            tuple(round(v, 2) for v in p) for segment in segments for p in segment
        }
        first = next(iter(points))
        x, y, z = ue_coordinates(first)
        self.api.new_obj_fromPath(NATIVE_DRONE, name, [x, y, z + 900.0], [0.0, 0.0, 0.0])
        hits = []
        try:
            client.request(f"vset /object/{name}/scale 0.1 0.1 0.1")
            client.request(f"vbp {name} set_random 0")
            client.request(f"vbp {name} set_interval 1000")
            client.request(f"vbp {name} set_phy 1")
            hull = json.loads(client.request(f"vbp {name} nav_update_collision"))
            if float(hull.get("ReturnValue", 0)) <= 0:
                raise RuntimeError("The native drone collision hull could not be initialized")
            for point in sorted(points):
                x, y, z = ue_coordinates(point)
                client.request(f"vbp {name} set_loc {x:.2f} {y:.2f} {z:.2f}")
                client.request(f"vbp {name} set_move 0 0 0 0")
                step_ticks(client, 1)
                response = json.loads(str(client.request(f"vbp {name} get_hit")))
                if bool(int(response.get("Hit", 0))):
                    hits.append(point)
        finally:
            client.request(f"vset /object/{name}/destroy")
            step_ticks(client, 2)
        return {"samples": len(points), "hits_ned_m": hits}


class CityProbe:
    def __init__(self, client, task, work, world, origin):
        self.client, self.task, self.work, self.world, self.origin = client, task, work, world, origin

    def trace(self, groups, stem):
        options = {"floor": [], "roof": [], "sides": [], "closed": [], "open": [],
                   "reference": [[-99, 0, -1000], [-99, 0, -1001]], "scout_seen": []}
        options.update(groups)
        result = _run_trace_request(self.client, self.task, self.work, stem, self.world, self.origin, [options])["results"][0]
        fields = {"floor": "wet", "roof": "roof", "sides": "sides", "closed": "closed", "open": "open", "scout_seen": "scout_seen"}
        return {name: result[fields[name]] for name in groups}


def line(site, a, b):
    return [world_point(site, *a), world_point(site, *b)]


def bounded_runs(samples, hits, min_width, max_width):
    """Return free runs bracketed by native obstructions on both sides."""
    runs = []
    start = None
    for i, hit in enumerate(hits):
        if hit is None:
            if start is None:
                start = i
        elif start is not None:
            if start > 0:
                low = (samples[start - 1] + samples[start]) / 2.0
                high = (samples[i - 1] + samples[i]) / 2.0
                if min_width <= high - low <= max_width:
                    runs.append(((low + high) / 2.0, high - low))
            start = None
    return runs


def search_stone_openings(task, site, probe, index):
    survey = site["search_stone_openings"]
    stations = survey["stations_s_m"]
    low, high = survey["r_range_m"]
    step = 0.75
    samples = [low + step*i for i in range(round((high-low)/step)+1)]
    rays = [line(site,(s-2.5,r),(s+2.5,r)) for s in stations for r in samples]
    evidence = probe.trace({"open":rays},f"layout-{index}-stone-grid")["open"]
    if task["maneuver"] == "reroute":
        for i, (s, row) in enumerate(zip(stations,site["rows"],strict=True)):
            hits = evidence[i*len(samples):(i+1)*len(samples)]
            gaps = bounded_runs(samples,hits,2.0,12.0)
            if len(gaps) < 2:
                raise ValueError(f"Fewer than two native openings at stone row {i+1}: {gaps}")
            for opening, (r, width) in zip(row["openings"],gaps):
                opening.update(center=[s,r],half_width_m=width/2.0)
    else:
        # The 0.65 m sweep radius has already been removed on either edge of a gap.
        gaps = bounded_runs(samples,evidence,2.6,7.3)
        if not gaps:
            raise ValueError("No native gap supports the required single-file clearance")
        for name, passage in site["passages"].items():
            side = -1 if name == "left" else 1
            choices = [r for r,_ in gaps if r*side > 0.0]
            if not choices:
                continue
            r = min(choices,key=abs)
            original_r = passage["peek_r_m"]
            for node in passage["centerline"]:
                if node[1] == original_r:
                    node[1] = r
            for station in passage["width_stations"]:
                station[1] = r
            passage["peek_r_m"] = r
            passage["witness_ned_m"] = world_point(site,stations[0]+2.0,r)


def connect_city_alley(site, probe, index, gate, lateral):
    start, limit = site["range_s_m"]
    lead = site.get("scout_exit_lead_m", 5.0)
    first_bank = math.ceil(gate + 8.0)
    banks = list(np.arange(first_bank, limit - lead + 0.01, 1.5))
    if not banks:
        return None
    approach = list(np.linspace(start, gate - 2.0, math.ceil((gate - 2.0 - start) / 1.8) + 1))
    exit_path = [gate + 2.0, *np.arange(gate + 3.5, limit, 1.5), *banks, *(station + lead for station in banks)]
    stations = sorted(set([*approach, *exit_path]))
    lanes = [lateral + 1.25 * offset for offset in range(-14, 15)]
    sections = [[(station, lane) for lane in lanes] if station not in (gate - 2.0, gate + 2.0)
                else [(station, lateral)] for station in stations]
    edges = [[(a, b) for a in first for b in second if abs(a[1] - b[1]) <= min(5.0, 2.4 * (b[0] - a[0]))]
             for first, second in itertools.pairwise(sections)]
    apron_points = [(s, r) for s in (start, *banks) for r in lanes]
    apron = [line(site, (s, r - 3.75), (s, r + 3.75)) for s, r in apron_points]
    hits = probe.trace({"open": apron}, f"layout-{index}-alley-aprons")["open"]
    clear_aprons = {point for point, hit in zip(apron_points, hits, strict=True) if hit is None}
    if not any(point[0] in banks for point in clear_aprons):
        return None
    all_edges = []
    for first in range(0, len(edges), 3):
        subdivision = []
        chunk = edges[first:first + 3]
        for a, b in itertools.chain.from_iterable(chunk):
            samples = [(s, blended_route((a, b), s)) for s in np.linspace(a[0], b[0], 4)]
            subdivision.extend(line(site, p, q) for p, q in itertools.pairwise(samples))
        hits = iter(probe.trace({"open": subdivision}, f"layout-{index}-alley-links-{first}")["open"])
        all_edges.extend([(a, b, (next(hits), next(hits), next(hits))) for a, b in layer] for layer in chunk)

    start_points = sorted((point for point in clear_aprons if point[0] == start), key=lambda p: abs(p[1] - lateral))
    for bank in banks:
        bank_index, end_index = stations.index(bank), stations.index(bank + lead)
        exit_edges = all_edges[bank_index:end_index]
        can_continue = set(sections[end_index])
        for links in reversed(exit_edges):
            can_continue = {a for a, b, hits in links if b in can_continue and not any(hits)}
        usable_banks = clear_aprons & can_continue
        if not usable_banks:
            continue
        for start_point in start_points:
            route = shortest_street_route(all_edges, start_point,
                                          lambda point: point[0] != bank or point in usable_banks, bank_index)
            if not route:
                continue
            end = shortest_street_route(exit_edges, route[-1], lambda point: True, len(exit_edges))
            if end:
                return [*route, *end[1:]]
    return None


def search_city_passage(task, site, probe, index):
    bounds = site["search_city_passages"]
    low, high = bounds["r_range_m"]
    samples = np.arange(low, high + 0.01, 0.75).tolist()
    gates = bounds["stations_s_m"]
    sweeps = [line(site, (gate - 2.5, r), (gate + 2.5, r)) for gate in gates for r in samples]
    hits = probe.trace({"open": sweeps}, f"layout-{index}-alley-throats")["open"]
    options = []
    for offset, gate in enumerate(gates):
        row = hits[offset * len(samples):(offset + 1) * len(samples)]
        for lateral, width in bounded_runs(samples, row, 2.6, 7.3):
            opposite = min(range(len(samples)), key=lambda i: abs(samples[i] + lateral))
            if row[opposite] is not None:
                options.append((gate, lateral, width, row[opposite]))
    tested = []
    for gate, lateral, width, obstruction in sorted(options, key=lambda item: abs(item[1])):
        if abs(lateral) < 0.65:
            continue
        stations = [gate + offset * 0.25 for offset in range(-8, 17)]
        side_rays = [line(site, (s, lateral), (s, lateral + side * 10.0))
                     for s in stations for side in (-1, 1)]
        reflections = [list(reversed(ray)) for ray in side_rays]
        label = f"layout-{index}-alley-{gate:+.2f}-{lateral:+.2f}"
        sides = probe.trace({"sides": [*side_rays, *reflections]}, f"{label}-sides")["sides"]
        # Streamed meshes can expose a collision face only to an inward ray.
        reach = [min((math.dist(ray[0], hit["point_ned_m"]) for hit in (direct, reverse) if hit), default=math.inf)
                 for ray, direct, reverse in zip(side_rays, sides[:len(side_rays)], sides[len(side_rays):], strict=True)]
        safety = max(task["criteria"]["min_left_channel_clearance_m"], task["criteria"]["min_right_channel_clearance_m"])
        width_sections = []
        for station, left, right in zip(stations, reach[::2], reach[1::2], strict=True):
            usable = min(left, right) - safety
            if usable >= 0.45 and left + right - 2 * safety < 5.6:
                if not width_sections or station - width_sections[-1][-1][0] > 0.5:
                    width_sections.append([])
                width_sections[-1].append([station, usable, "single"])
        checks = max(width_sections, key=lambda section: section[-1][0] - section[0][0], default=[])
        if not checks or checks[-1][0] - checks[0][0] < 0.5:
            continue
        measured_gate = (checks[0][0] + checks[-1][0]) / 2.0
        if any(abs(measured_gate - other_s) < 0.65 and abs(lateral - other_r) < 0.8 for other_s, other_r in tested):
            continue
        tested.append((measured_gate, lateral))
        route = connect_city_alley(site, probe, f"{index}-{gate:+.2f}-{lateral:+.2f}", measured_gate, lateral)
        if route is None:
            continue
        peek = measured_gate - 2.0
        peek_r = blended_route(route, peek)
        witness = world_point(site, measured_gate + 2.0, lateral)
        sightline = [[world_point(site, peek, peek_r), witness]]
        if any(probe.trace({"scout_seen": sightline}, f"{label}-view")["scout_seen"]):
            continue
        start = site["range_s_m"][0]
        finish = route[-1][0]
        site["range_s_m"][1] = finish
        name = "left" if lateral < 0.0 else "right"
        site["selected_passage"] = name
        site["passages"][name].update(
            centerline=route, peek_s_m=peek, peek_r_m=peek_r, witness_ned_m=witness,
            width_stations=[[station, lateral, kind] for station, _, kind in checks], narrow_checks=checks,
            width_class="single", exit_s_m=measured_gate + 3.0,
            windows=[[start, 3.6], [start + 1.0, 3.6], [checks[0][0] - 5.0, 0.0], [checks[-1][0] + 2.8, 0.0],
                     [finish - 6.0, 3.6], [finish, 3.6]],
        )
        return {"swept_gap_m": width, "opposite_obstruction": obstruction, "narrow_checks": checks, "scout_sightline": sightline}
    return None


def search_city_turns(site, probe, index):
    height_offset = site.get("street_survey_z_ned_m", site["origin_ned_m"][2]) - site["origin_ned_m"][2]
    cruise_lane = site.get("reroute_start_r_m", 0.0)
    furthest_departure = None
    for i, (row, band) in enumerate(zip(site["rows"],site["search_city_turns"],strict=True)):
        low, high, preferred_side = band
        samples = list(range(low, high + 1, 2))
        sides = (preferred_side, -preferred_side)
        rays = [line(site, (station, 0.0, height_offset), (station, side * 16.0, height_offset))
                for side in sides for station in samples]
        hits = probe.trace({"open": rays}, f"layout-{index}-street-bank-{i + 1}")["open"]
        branches = []
        for j, side in enumerate(sides):
            spans = bounded_runs(samples, hits[j * len(samples):(j + 1) * len(samples)], 12.0, 32.0)
            branches.extend((station, width, side) for station, width in spans)
        # A cross street with two mouths occupies a single ordinal along the avenue.
        junctions = []
        for station, width, side in sorted(branches, key=lambda entry: (-entry[1], entry[2] != preferred_side)):
            if all(abs(station - known) >= (width + span) / 2.0 for known, span, _ in junctions):
                junctions.append((station, width, side))
        junctions.sort()
        available = [entry for entry in junctions
                     if furthest_departure is None or entry[0] - entry[1] / 2.0 + 0.6 > furthest_departure]
        if len(available) < len(row["openings"]):
            raise ValueError(f"Fewer than two distinct native streets in band {i + 1}: {available}")
        for opening, (station, width, side) in zip(row["openings"], available):
            furthest_departure = station + width / 2.0 - 0.6
            opening.update(center=[station, side * 8.5], scan_s_m=station, scan_r_m=cruise_lane, half_width_m=2.8,
                           approach_s_m=station - width / 2.0 + 0.6, approach_r_m=cruise_lane,
                           after_turn=[station + 2.5, side * 8.5], departure_s_m=furthest_departure,
                           departure_r_m=cruise_lane)
    site["range_s_m"][1] = furthest_departure + 14.0


def shortest_street_route(edges, start, accepts, stop):
    reachable = {start: (abs(start[1]), [start])}
    for layer in edges[:stop]:
        following = {}
        for a, b, hits in layer:
            if any(hits) or a not in reachable or not accepts(b):
                continue
            cost, path = reachable[a]
            cost += math.dist(a, b) + 0.18 * abs(b[1])
            if b not in following or cost < following[b][0]:
                following[b] = cost, [*path, b]
        reachable = following
        if not reachable:
            return None
    return min(reachable.values())[1]


def connect_city_streets(task, site, probe, index):
    openings = [opening for row in site["rows"] for opening in row["openings"]]
    orders = ordinal_choice(task["initial_route"], task["route_update"])
    chosen = [next(opening for opening in row["openings"] if opening["ordinal"] == ordinal)
              for row, ordinal in zip(site["rows"], orders, strict=True)]
    start = site["range_s_m"][0]
    scan_end = max(opening["center"][0] for opening in openings)
    finish = max(scan_end + 7.0, chosen[-1]["departure_s_m"] + 14.0)
    staging_gap = site.get("staging_gap_m", 4.0)
    required = {opening["center"][0] + offset: opening["center"][1]
                for opening in chosen for offset in (-2.0, 0.0, 2.0, 2.5)}
    eyes = {opening["center"][0]: opening for opening in openings}
    stations = sorted({start, finish, *np.arange(start + 3.5, finish, 3.5), *eyes, *required})
    lanes = [2.125 * lane for lane in range(-6, 7)]
    points = [(s, r) for s in stations for r in lanes]
    staging = [line(site, (start, r), (start - 3.0 * staging_gap, r)) for r in lanes]
    sight_candidates = [(s, r) for s in eyes for r in lanes]
    sightlines = [line(site, point, eyes[point[0]]["center"]) for point in sight_candidates]
    lo, hi = (task["criteria"][key] for key in ("min_agl_m", "max_agl_m"))
    floor_points = [*points, *((start - t * staging_gap, r) for t in range(1, len(NAMES)) for r in lanes)]
    floor = [line(site, point, (*point, hi + 2.0)) for point in floor_points]
    survey = probe.trace({"open": staging, "floor": floor, "scout_seen": sightlines}, f"layout-{index}-avenue-nodes")
    clear = {point for point, hit in zip(floor_points, survey["floor"], strict=True) if hit and lo <= hit["distance_m"] <= hi}
    staging_lanes = {r for r, hit in zip(lanes, survey["open"], strict=True)
                     if hit is None and all((start - t * staging_gap, r) in clear for t in range(len(NAMES)))}
    visible = {point for point, hit in zip(sight_candidates, survey["scout_seen"], strict=True) if hit is None}
    layers = [[(s, r) for r in lanes if (s, r) in clear] for s in stations]
    if not staging_lanes or any(not layer for layer in layers):
        raise ValueError("Native avenue has no safe lineup or a station with no clear flight lane")
    links = [[(a, b) for a in first for b in second if abs(a[1] - b[1]) <= min(4.25, b[0] - a[0] + 0.65)]
             for first, second in itertools.pairwise(layers)]
    edges = []
    for chunk in range(0, len(links), 5):
        subdivision = []
        candidates = links[chunk:chunk + 5]
        for a, b in itertools.chain.from_iterable(candidates):
            samples = [(s, blended_route((a, b), s)) for s in np.linspace(a[0], b[0], 4)]
            subdivision.extend(line(site, p, q) for p, q in itertools.pairwise(samples))
        hits = iter(probe.trace({"open": subdivision}, f"layout-{index}-avenue-links-{chunk}")["open"])
        edges.extend([(a, b, (next(hits), next(hits), next(hits))) for a, b in layer] for layer in candidates)

    def avoids_opening(point, opening):
        s, r = opening["center"]
        return abs(point[0] - s) > 0.01 or abs(point[1] - r) > opening["half_width_m"] + 0.65

    def scout_lane(point):
        return (point[0] not in eyes or point in visible) and all(avoids_opening(point, opening) for opening in openings)

    scouts = []
    for lane in sorted(staging_lanes, key=lambda r: (abs(r), r)):
        scout = shortest_street_route(edges, (start, lane), scout_lane, stations.index(scan_end))
        if scout is not None:
            scouts.append(scout)
    if not scouts:
        raise ValueError("No measured avenue joins all four reconnaissance viewpoints")

    def flight_lane(point):
        if point[0] in required and point[1] != required[point[0]]:
            return False
        return all(avoids_opening(point, opening) for opening in openings if opening not in chosen)

    for scout in scouts:
        route = shortest_street_route(edges, scout[0], flight_lane, len(stations) - 1)
        if route is not None:
            break
    else:
        raise ValueError("No clear flight corridor joins the two selected native street mouths")
    scan_lanes = dict(scout)
    for station, opening in eyes.items():
        opening["scan_r_m"] = scan_lanes[station]
    site.update(street_scout_route=scout, street_flight_route=route, reroute_start_r_m=scout[0][1],
                reroute_end_r_m=route[-1][1], range_s_m=[start, finish])


def measure_city_frontage(site, probe, index):
    start = site["range_s_m"][0]
    lateral = site.get("reroute_start_r_m", 0.0)
    if "search_city_passages" in site:
        lateral = blended_route(site["passages"][site["selected_passage"]]["centerline"], start)
    height_offset = site.get("street_survey_z_ned_m", site["origin_ned_m"][2]) - site["origin_ned_m"][2]
    # A paired ray above vehicle height registers a persistent building or street structure.
    rays = [line(site, (start, lateral, z), (start + 42.0, lateral + r, z))
            for r in (-17.0, 17.0, -24.0, 24.0, -9.0, 9.0) for z in (height_offset - 2.0, height_offset - 4.5)]
    hits = probe.trace({"scout_seen":rays},f"layout-{index}-first-frontage")["scout_seen"]
    for a,b in zip(hits[::2],hits[1::2],strict=True):
        if not a or not b or a["actor"] != b["actor"] or not 13.0 <= a["distance_m"] <= 37.0:
            continue
        if math.dist(a["point_ned_m"][:2],b["point_ned_m"][:2]) > 2.0:
            continue
        surface = [(x+y)/2.0 for x,y in zip(a["point_ned_m"],b["point_ned_m"],strict=True)]
        site["landmark"].update(target_ned_m=surface,actor_name=a["actor"],
                                surface_extent_m=[[-1.3,1.3],[-1.3,1.3],[-2.2,2.2]])
        if "memory_view_ned_m" in site:
            site["memory_view_ned_m"] = surface
        return
    raise ValueError("Native City site has no visible building frontage at the first-frame viewpoint")


def measure_stone_profile(probe, site, actor, position, index):
    client = probe.client
    start = site["range_s_m"][0]
    target = site["landmark"]["target_ned_m"]
    colors = actor_colors(client,[actor])
    for lateral, height in ((0.0,0.0),(-3.0,0.0),(3.0,-1.5),(0.0,-3.0)):
        eye = world_point(site,start,lateral,height)
        yaw, pitch = gaze_angles(eye,target)
        xyz_camera(client,0,eye,yaw,pitch)
        client.request(f"vset /camera/0/fov {FOV}")
        step_ticks(client,2)
        object_mask(client,0,colors)
        client.request("vget /camera/0/depth npy",timeout=30)
        step_ticks(client,2)
        mask = object_mask(client,0,colors)
        rows, columns = np.nonzero(mask)
        h,w = mask.shape
        if (len(rows) < 100 or rows.min() < 5 or columns.min() < 5 or rows.max() >= h-5 or columns.max() >= w-5):
            continue
        raw = client.request("vget /camera/0/depth npy",timeout=30)
        depth = np.load(io.BytesIO(raw)).squeeze()[rows,columns]/100.0
        if not np.isfinite(depth).all() or np.any(depth <= 0.0):
            continue
        f = w/(2.0*math.tan(math.radians(FOV/2.0)))
        y,p = math.radians(yaw),math.radians(pitch)
        forward = np.array([math.cos(p)*math.cos(y),math.cos(p)*math.sin(y),-math.sin(p)])
        right = np.array([-math.sin(y),math.cos(y),0.0])
        down = np.cross(forward,right)
        points = eye + depth[:,None]*(forward + (columns[:,None]-w/2)*right/f + (rows[:,None]-h/2)*down/f)
        if "profile_radius_m" in site["landmark"]:
            native_xy = np.asarray(ned_coordinates(position)[:2])
            local = np.linalg.norm(points[:,:2]-native_xy,axis=1) <= site["landmark"]["profile_radius_m"]
            if np.count_nonzero(local) < max(100,0.55*len(points)):
                continue
            points,depth = points[local], depth[local]
        bounds = [[float(lo)-0.25,float(hi)+0.25] for lo,hi in zip(points.min(axis=0),points.max(axis=0),strict=True)]
        if math.dist([sum(v)/2 for v in bounds],target) > 6.0:
            continue
        rgb = client.request("vget /camera/0/lit png",timeout=30)
        (probe.work/f"stone-landmark-{index}.png").write_bytes(rgb)
        write_json(probe.work/f"stone-landmark-{index}.json",{"actor":actor,"eye_ned_m":eye,"bounds_ned_m":bounds})
        return bounds, float((depth*depth).sum()/f**2)
    raise ValueError(f"Front-profile survey could not isolate the native stone arch {actor}")


def measure_layout(task, site, probe, index):
    groups = {"open": [], "sides": [], "scout_seen": [], "floor": []}
    kind = task["maneuver"]
    landmark = site["landmark"]
    if isinstance(probe, ZooProbe):
        expected = landmark.get("actor_name")
        pattern = f"^{expected}$" if expected else r"(pillar|column|arch|obelisk)"
        target = landmark["target_ned_m"][:2]
        objects = actors_near(probe.client, pattern, target, 15.0)
        if not objects:
            return None
        name, position = min(objects, key=lambda candidate: math.dist(ned_coordinates(candidate[1])[:2], target))
        if "search_stone_openings" in site or landmark.get("profile_from_start"):
            bounds, area = measure_stone_profile(probe,site,name,position,index)
        else:
            native = measure_landmark(probe.client, [(name, position)], step_ticks, single_component=True)
            bottom = ned_coordinates(position)[2] if landmark.get("bottom_from_actor") else site["ground_z_ned_m"]
            bounds = [native["bounds_x_ned_m"],native["bounds_y_ned_m"],[native["top_z_ned_m"],bottom]]
            area = native["visible_plan_area_m2"]
        landmark["actor_name"] = name
        landmark["bounds_ned_m"] = bounds
        landmark["target_ned_m"] = [sum(interval) / 2.0 for interval in landmark["bounds_ned_m"]]
        landmark["native_surface_area_m2"] = area
        if task["maneuver"] == "reroute":
            site["memory_view_ned_m"] = landmark["target_ned_m"]
    if "search_city_passages" in site:
        result = search_city_passage(task, site, probe, index)
        if result is not None:
            measure_city_frontage(site, probe, index)
        return result
    if "search_stone_openings" in site:
        search_stone_openings(task,site,probe,index)
    if "search_city_turns" in site:
        search_city_turns(site,probe,index)
        if site.get("connect_native_streets"):
            connect_city_streets(task, site, probe, index)
    if site.get("measure_city_frontage"):
        measure_city_frontage(site,probe,index)
    if kind == "scout":
        for passage in site["passages"].values():
            route = passage["centerline"]
            groups["open"].extend(line(site, a, b) for a, b in itertools.pairwise(route))
            for station, _, _ in passage["width_stations"]:
                lateral = blended_route(route, station)
                groups["sides"].extend([line(site, (station, lateral), (station, lateral - 10.0)),
                                         line(site, (station, lateral), (station, lateral + 10.0))])
            groups["scout_seen"].append([world_point(site, passage["peek_s_m"], passage["peek_r_m"]), passage["witness_ned_m"]])
        result = probe.trace(groups, f"layout-{index}")
        passing = []
        offset_open = offset_side = 0
        for j, (name, passage) in enumerate(site["passages"].items()):
            number = len(passage["centerline"]) - 1
            route_hits = result["open"][offset_open:offset_open + number]
            offset_open += number
            width = len(passage["width_stations"]) * 2
            original = result["sides"][offset_side:offset_side + width]
            offset_side += width
            if any(route_hits) or result["scout_seen"][j] is not None:
                continue
            safety = max(task["criteria"]["min_left_channel_clearance_m"], task["criteria"]["min_right_channel_clearance_m"])
            checks = []
            for (station, _, expected), (left, right) in zip(passage["width_stations"], zip(original[::2], original[1::2]), strict=True):
                reach = [hit["distance_m"] if hit else 10.0 for hit in (left, right)]
                usable = min(reach) - safety
                width_class = "single" if left and right and sum(reach) - 2 * safety < 5.6 else "wide"
                if width_class != expected or usable < (0.45 if expected == "single" else 3.3):
                    break
                checks.append([station, usable, width_class])
            if len(checks) == len(passage["width_stations"]):
                passage["narrow_checks"] = checks
                passage["width_class"] = "mixed" if any(c[2] == "wide" for c in checks) else "single"
                passing.append(name)
        if len(passing) != 1:
            return None
        site["selected_passage"] = passing[0]
    elif kind == "zipper":
        s0, s1 = site["split_s_m"]
        for r in [0.0, *site["branch_r_m"]]:
            groups["open"].append(line(site, (s0-1.0, r), (s1+1.0, r)))
        result = probe.trace(groups, f"layout-{index}")
        if result["open"][0] is None or any(result["open"][1:]):
            return None
        if task.get("check_native_landmark_clearance"):
            corners = [coordinates(site, point) for point in itertools.product(*landmark["bounds_ned_m"])]
            along, right = zip(*corners)
            center_hit = s0 - 1.0 + result["open"][0]["distance_m"]
            clearance = [min(right) - site["branch_r_m"][0], site["branch_r_m"][1] - max(right)]
            required = [task["criteria"][f"min_{side}_channel_clearance_m"] for side in ("left", "right")]
            if not min(along) - 0.8 <= center_hit <= max(along) + 0.8:
                raise ValueError(f"Center ray hits before or beyond the surveyed building at station {center_hit:.2f} m")
            if any(measured < minimum for measured, minimum in zip(clearance, required)):
                raise ValueError(f"Surveyed building side clearance {clearance} falls below {required}")
            result["landmark_side_clearance_m"] = clearance
    else:
        for row in site["rows"]:
            for opening in row["openings"]:
                s, r = opening["center"]
                groups["open"].append(line(site, (s - 2.5, r), (s + 2.5, r)))
                if "search_city_turns" not in site:
                    side_distance = opening.get("side_probe_m",7.0)
                    groups["sides"].extend([line(site,(s,r),(s,r-side_distance)),line(site,(s,r),(s,r+side_distance))])
        groups["scout_seen"] = list(memory_sightlines(site))
        result = probe.trace(groups, f"layout-{index}")
        if any(result["open"]) or any(result["scout_seen"]):
            return None
        if "search_city_turns" not in site:
            for opening,(left,right) in zip((o for row in site["rows"] for o in row["openings"]),
                                             zip(result["sides"][::2],result["sides"][1::2]),strict=True):
                if not left or not right:
                    return None
                half = min(left["distance_m"],right["distance_m"]) - task["criteria"]["barrier_clearance_margin_m"]
                if half < 0.65:
                    return None
                opening["half_width_m"] = min(half,opening["half_width_m"])
    return result


def prove_route(task, probe, index):
    plan = NativePlan(task)
    release = plan.nominal_release()
    poses = [[plan.pose(name, t / 4.0, release)[0] for name in NAMES]
             for t in range(round(plan.duration(release) * 4) + 1)]
    sweep = [[a, b] for first, second in itertools.pairwise(poses) for a, b in zip(first, second) if math.dist(a, b) > 0.08]
    floor = [[p, [p[0], p[1], p[2] + task["criteria"]["max_agl_m"] + 2.0]] for group in poses[::8] for p in group]
    result = probe.trace({"open": sweep, "floor": floor}, f"full-flight-{index}")
    if isinstance(probe, ZooProbe) and not any(result["open"]):
        result["hull"] = probe.hull_hits(sweep)
    if isinstance(probe,ZooProbe) and task["maneuver"] in {"scout","reroute"}:
        lo,hi = (task["criteria"][key] for key in ("min_agl_m","max_agl_m"))
        failures = {"obstructions": [[a,b,hit] for (a,b),hit in zip(sweep,result["open"],strict=True) if hit],
                    "floor_clearance": [[a,hit] for (a,_),hit in zip(floor,result["floor"],strict=True)
                                        if not hit or not lo <= hit["distance_m"] <= hi]}
        write_json(probe.work/f"full-flight-{index}-rejections.json",failures)
    return result


def accept_site(task, probe, work):
    for index, site in enumerate(task["candidate_sites"]):
        task["site"] = site
        print(f"Native candidate {index + 1}/{len(task['candidate_sites'])} at {site['origin_ned_m']}", flush=True)
        try:
            evidence = measure_layout(task, site, probe, index)
        except ValueError as error:
            write_json(work / f"candidate-{index}.json", {"site": site, "rejection": str(error)})
            continue
        write_json(work / f"candidate-{index}.json", {"site": site, "geometry": evidence})
        if evidence is None:
            continue
        route = prove_route(task, probe, index)
        write_json(work / f"candidate-{index}-flight.json", route)
        lo, hi = (task["criteria"][key] for key in ("min_agl_m", "max_agl_m"))
        if (any(route["open"]) or route.get("hull", {}).get("hits_ned_m")
                or any(not r or not lo <= r["distance_m"] <= hi for r in route["floor"])):
            continue
        task["scene_proof"] = {"geometry": evidence, "route": route}
        task["camera_mount"] = {"pitch_deg": task.get("camera_pitch_deg", -6.0), "hfov_deg": FOV, "size_px": [1280, 720]}
        plan = NativePlan(task)
        task["agents"] = {n: {"start": {"world_ned_m": plan.pose(n, 0.0)[0], "yaw_deg": plan.pose(n, 0.0)[1]}}
                          for n in NAMES}
        eye = world_point(site, sum(site["range_s_m"]) / 2.0, -38.0, -38.0)
        target = world_point(site, sum(site["range_s_m"]) / 2.0)
        task["overview_camera"] = {"eye_ned_m": eye, "look_ned_m": target, "hfov_deg": 95.0}
        return plan
    raise RuntimeError(f"No native route meets the measured geometry and full-flight clearance. Evidence: {work}")


def compose(images, label):
    canvas = np.full((1080, 1920, 3), (24, 28, 35), dtype=np.uint8)
    canvas[:720, :1280] = cv2.resize(images["overview"], (1280, 720), interpolation=cv2.INTER_AREA)
    for i, name in enumerate(NAMES):
        y = i * 270
        canvas[y:y+270, 1280:1760] = cv2.resize(images[name], (480, 270), interpolation=cv2.INTER_AREA)
        cv2.putText(canvas, name, (1770, y + 28), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (232, 237, 248), 1, cv2.LINE_AA)
    cv2.putText(canvas, label, (30, 775), cv2.FONT_HERSHEY_SIMPLEX, 0.85, (232, 237, 248), 2, cv2.LINE_AA)
    return canvas


def save_initial(task, states, images, work):
    landmark = task["site"]["landmark"]
    target = landmark["target_ned_m"]
    if "bounds_ned_m" in landmark:
        vertices = list(itertools.product(*landmark["bounds_ned_m"]))
    else:
        vertices = [[target[0] + dx, target[1] + dy, target[2] + dz]
                    for dx, dy, dz in itertools.product(*landmark["surface_extent_m"])]
    for name, image in images.items():
        if not cv2.imwrite(str(work / f"initial_{name}.jpg"), cv2.cvtColor(image, cv2.COLOR_RGB2BGR)):
            raise RuntimeError(f"Could not write the native initial image for {name}")
    report = {}
    for name, state in states.items():
        camera = state["camera"]
        projected = [projection(p, camera["position_world_ned_m"], camera["quaternion_xyzw"], camera["hfov_deg"])
                     for p in vertices]
        if any(not p["in_frame"] for p in projected):
            raise RuntimeError(f"Native landmark is clipped in {name}'s first RGB: {projected}")
        us = [v["u"] for v in projected]
        vs = [v["v"] for v in projected]
        area = (max(us) - min(us)) * (max(vs) - min(vs))
        report[name] = {"camera": camera, "image_bounds_normalized": [min(us), min(vs), max(us), max(vs)], "area": area}
        if not (min(us) >= 0.025 and max(us) <= 0.975 and min(vs) >= 0.025 and max(vs) <= 0.975 and area >= 0.004):
            raise RuntimeError(f"Native first view fails size or framing for {name}: {report[name]}")
    write_json(work / "initial_visibility.json", report)


class CityCapture(AirSimCapture):
    def __init__(self, client, task, spawn, work, plan):
        self.client, self.task, self.spawn, self.work, self.plan = client, task, spawn, work, plan
        self.camera_offsets = dict(spawn)
        self.sizes = {}
        from image_capture import ImageCapture
        self.capture = ImageCapture(client, NAMES, mode="serial")

    def stage(self):
        for name in NAMES:
            position, yaw, pitch = self.plan.pose(name, 0.0)
            offset = np.asarray(position) - self.spawn[name]
            q = air.euler_to_quaternion(0.0, 0.0, math.radians(yaw))
            self.client.enableApiControl(True, vehicle_name=name)
            self.client.simSetVehiclePose(air.Pose(air.Vector3r(*offset), q), False, vehicle_name=name)
            if not self.client.armDisarm(True, vehicle_name=name):
                raise RuntimeError(f"Could not arm {name}")
            self.client.simSetCameraFov("0", FOV, vehicle_name=name)
            self.client.simSetCameraPose("0", air.Pose(air.Vector3r(), air.euler_to_quaternion(0.0, math.radians(pitch), 0.0)), vehicle_name=name)
        from runtime import CameraRig
        overview = self.task["overview_camera"]
        eye, look = overview["eye_ned_m"], overview["look_ned_m"]
        yaw, pitch = gaze_angles(eye, look)
        origin = CameraRig(self.client, self.spawn).offset
        pose = air.Pose(air.Vector3r(*(np.asarray(eye) - origin)), air.euler_to_quaternion(0.0, math.radians(pitch), math.radians(yaw)))
        self.client.simSetCameraPose("overview", pose, vehicle_name="Drone1")
        self.client.simSetCameraFov("overview", overview["hfov_deg"], vehicle_name="Drone1")
        for _ in range(40):
            _, states = self.states()
            self.command(0.0, states, None)
            self.step()

    def command(self, time_s, agents, release):
        for name in NAMES:
            position, yaw, pitch = self.plan.pose(name, time_s, release)
            future = self.plan.pose(name, time_s + STEP, release)[0]
            velocity = (np.asarray(future) - position) / STEP + 2.1 * (np.asarray(position) - agents[name]["position_world_ned_m"])
            speed = np.linalg.norm(velocity)
            if speed > 8.0:
                velocity *= 8.0 / speed
            self.client.moveByVelocityAsync(*map(float, velocity), 0.3, drivetrain=air.DrivetrainType.MaxDegreeOfFreedom,
                yaw_mode=air.YawMode(is_rate=False, yaw_or_rate=yaw), vehicle_name=name)
            self.client.simSetCameraPose("0", air.Pose(air.Vector3r(), air.euler_to_quaternion(0.0, math.radians(pitch), 0.0)), vehicle_name=name)

    def step(self):
        self.client.simContinueForTime(STEP)


class ZooCapture:
    def __init__(self, api, task, plan, work):
        self.api, self.client, self.task, self.plan = api, api.client, task, plan
        self.work = work
        self.clock_ns = 1_000_000_000
        self.previous = None
        self.cameras = {"overview": 0}
        self.camera_aims = {}
        self.first_image = True

    def stage(self):
        overview = self.task["overview_camera"]
        eye, target = overview["eye_ned_m"], overview["look_ned_m"]
        yaw, pitch = gaze_angles(eye, target)
        xyz_camera(self.client, 0, eye, yaw, pitch)
        self.client.request(f"vset /camera/0/fov {overview['hfov_deg']}")
        for i, name in enumerate(NAMES):
            position, yaw, pitch = self.plan.pose(name, 0.0)
            x, y, z = ue_coordinates(position)
            self.api.new_obj_fromPath(NATIVE_DRONE, name, [x, y, z + 150.0 * i], [0.0, yaw, 0.0])
            self.client.request(f"vset /object/{name}/scale 0.1 0.1 0.1")
            self.client.request(f"vset /object/{name}/location {x:.3f} {y:.3f} {z:.3f}")
            self.client.request(f"vset /object/{name}/rotation 0.0 {yaw:.2f} 0.0")
            self.client.request(f"vbp {name} set_random 0")
            self.client.request(f"vbp {name} set_interval 1000")
            self.client.request(f"vbp {name} set_phy 1")
            hull = json.loads(self.client.request(f"vbp {name} nav_update_collision"))
            if float(hull.get("ReturnValue", 0)) <= 0:
                raise RuntimeError(f"UnrealZoo could not initialize {name}'s collision hull")
            self.client.request(f"vbp {name} set_move 0 0 0 0")
            self.client.request(f"vbp {name} set_cam 0 40 0 0 {pitch:.1f} 90.0")
            self.client.request(f"vbp {name} set_app {i}")
        step_ticks(self.client, 12)
        tokens = str(self.client.request("vget /cameras")).split()
        for name in NAMES:
            self.cameras[name] = next(i for i, token in enumerate(tokens) if f"CID-{name}-" in token)
            self.client.request(f"vset /camera/{self.cameras[name]}/fov {FOV}")
        self.settle_starts()

    def settle_starts(self):
        starts = {name: self.plan.pose(name, 0.0) for name in NAMES}
        criteria = self.task["criteria"]
        position_limit = criteria.get("start_slot_error_m", 0.75)
        heading_limit = min(4.0, criteria.get("start_heading_error_deg", 12.0))
        speed_limit = criteria.get("start_speed_mps", 0.45)
        aligned_ticks, readings = 0, []
        for i in range(160):
            _, agents = self.states()
            status = {}
            for name, agent in agents.items():
                target, yaw, _ = starts[name]
                status[name] = {"position_error_m": math.dist(target, agent["position_world_ned_m"]),
                                "expected_position_ned_m": target, "observed_position_ned_m": agent["position_world_ned_m"],
                                "yaw_deg": agent["yaw_deg"], "target_yaw_deg": yaw,
                                "yaw_error_deg": abs(wrap(yaw - agent["yaw_deg"])),
                                "speed_mps": math.hypot(*agent["velocity_world_ned_mps"]), "collision": agent["collision"]}
            readings.append(status)
            aligned = all(s["position_error_m"] <= position_limit and s["yaw_error_deg"] <= heading_limit
                          and s["speed_mps"] <= speed_limit and not s["collision"] for s in status.values())
            aligned_ticks = aligned_ticks + 1 if aligned else 0
            if aligned_ticks == 3:
                break
            if i == 0 or (i + 1) % 40 == 0:
                print(f"Native staging step {i + 1}: position error {max(s['position_error_m'] for s in status.values()):.2f}m, "
                      f"heading error {max(s['yaw_error_deg'] for s in status.values()):.2f}deg", flush=True)
            self.command(0.0, agents, None)
            self.step()
        write_json(self.work / "initial_alignment.json", {"settled": aligned_ticks == 3, "observations": readings})
        if aligned_ticks != 3:
            raise RuntimeError(f"Native vehicles failed to settle at their surveyed start poses: {readings[-1]}")
        for name in NAMES:
            self.client.request(f"vbp {name} set_move 0 0 0 0")
            _, yaw, pitch = starts[name]
            self.camera_aims[name] = (yaw, pitch)

    def states(self):
        states = {}
        requests = [rpc for name in NAMES for rpc in (f"vget /object/{name}/location", f"vget /object/{name}/rotation", f"vbp {name} get_hit")]
        responses = self.client.request(requests, timeout=30)
        for i, name in enumerate(NAMES):
            loc, rot, collision = responses[3 * i:3 * i + 3]
            position = ned_coordinates(values(loc))
            _, yaw, _ = values(rot)
            hit = json.loads(str(collision))
            previous = self.previous[name] if self.previous else position
            states[name] = {"position_world_ned_m": position, "velocity_world_ned_mps": [(a - b) / STEP for a,b in zip(position, previous)],
                            "yaw_deg": yaw, "collision": bool(int(hit.get("Hit", 0)))}
        self.previous = {n: s["position_world_ned_m"] for n, s in states.items()}
        return self.clock_ns, states

    def images(self, agents, stamp):
        images = {}
        trials = {}
        for name, camera in self.cameras.items():
            if name not in agents:
                payload = self.client.request(f"vget /camera/{camera}/lit bmp", timeout=30)
                images[name] = cv2.cvtColor(self.api.decoder.decode_img(payload, "bmp", False), cv2.COLOR_BGR2RGB)
                continue
            target_yaw, target_pitch = self.camera_aims[name]
            if self.first_image:
                initial_eye = ned_coordinates(values(self.client.request(f"vget /camera/{camera}/location")))
                target_yaw, target_pitch = initial_landmark_aim(self.task, initial_eye)
            pitch_cmd, yaw_cmd = target_pitch, target_yaw
            readings = []
            for _ in range(3 if self.first_image else 1):
                self.client.request(f"vset /camera/{camera}/rotation {pitch_cmd:.3f} {yaw_cmd:.3f} 0.0")
                payload = self.client.request(f"vget /camera/{camera}/lit bmp", timeout=30)
                py, ya, ro = values(self.client.request(f"vget /camera/{camera}/rotation"))
                readings.append({"command_pyr_deg": [pitch_cmd, yaw_cmd, 0.0], "observed_pyr_deg": [py, ya, ro]})
                pitch_error, yaw_error = wrap(target_pitch - py), wrap(target_yaw - ya)
                if max(abs(pitch_error), abs(yaw_error)) <= 2.0:
                    break
                pitch_cmd += pitch_error
                yaw_cmd = wrap(yaw_cmd + yaw_error)
            image = self.api.decoder.decode_img(payload, "bmp", False)
            images[name] = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
            position = ned_coordinates(values(self.client.request(f"vget /camera/{camera}/location")))
            pitch, yaw, roll = map(math.radians, (py, ya, ro))
            q = air.euler_to_quaternion(roll, pitch, yaw)
            agents[name]["camera"] = {"position_world_ned_m": position, "quaternion_xyzw": [q.x_val, q.y_val, q.z_val, q.w_val],
                                      "hfov_deg": FOV, "size_px": [image.shape[1], image.shape[0]], "simulation_timestamp_ns": stamp}
            if self.first_image:
                body_after = values(self.client.request(f"vget /object/{name}/rotation"))[1]
                trials[name] = {"target_pyr_deg": [target_pitch, target_yaw, 0.0], "camera_position_ned_m": position,
                                "body_before_yaw_deg": agents[name]["yaw_deg"], "body_after_yaw_deg": body_after,
                                "attempts": readings}
        if self.first_image:
            write_json(self.work / "initial_camera_readback.json", trials)
            self.first_image = False
        return images

    def command(self, time_s, agents, release):
        tracking = self.task.get("flight_tracking")
        for name in NAMES:
            target, heading, pitch = self.plan.pose(name, time_s, release)
            future = self.plan.pose(name, time_s + STEP, release)[0]
            position = np.asarray(agents[name]["position_world_ned_m"])
            measured_velocity = np.asarray(agents[name]["velocity_world_ned_mps"])
            position_error = np.asarray(target) - position
            if tracking:
                past = self.plan.pose(name, max(0.0, time_s - STEP), release)[0]
                reference_velocity = (np.asarray(future) - past) / (STEP + min(STEP, time_s))
                velocity = (tracking["cruise_feedforward_gain"] * reference_velocity + 2.2 * position_error
                            + tracking["velocity_error_gain"] * (reference_velocity - measured_velocity))
            else:
                velocity = (np.asarray(future) - target) / STEP + 2.2 * position_error - 0.16 * measured_velocity
            current = agents[name]["yaw_deg"]
            yaw = math.radians(current)
            fwd = (velocity[0] * math.cos(yaw) + velocity[1] * math.sin(yaw)) / 8.5
            right = (-velocity[0] * math.sin(yaw) + velocity[1] * math.cos(yaw)) / 8.5
            controls = np.clip([fwd, right, -velocity[2] / 3.0, wrap(heading - current) / 25.0], -1.0, 1.0)
            self.client.request(f"vbp {name} set_move " + " ".join(f"{v:.4f}" for v in controls))
            self.camera_aims[name] = (heading, pitch)

    def step(self):
        step_ticks(self.client)
        self.clock_ns += round(STEP * 1e9)


def terminal_hover(frames, criteria):
    """Use elapsed simulator time and the observed fleet motion to end recording."""
    last = frames[-1]
    start = last["t_s"] - criteria["joint_hold_s"]
    for frame in reversed(frames):
        if frame["t_s"] < start - 1e-8:
            return True
        for name, row in frame["agents"].items():
            if math.hypot(*row["velocity_world_ned_mps"]) > criteria["max_hold_speed_mps"]:
                return False
            target = last["agents"][name]["position_world_ned_m"]
            if math.dist(row["position_world_ned_m"], target) > 0.5:
                return False
    return False


def archive_capture(task, plan, capture, work, survey_only):
    capture.stage()
    stamp0, agents = capture.states()
    images = capture.images(agents, stamp0)
    save_initial(task, agents, images, work)
    if survey_only:
        return
    release = None
    seen_since = None
    frames = []
    with ExitStack() as stack:
        samples = {**images, "demo": compose(images, task["task_id"])}
        videos = {}
        for name, image in samples.items():
            h, w = image.shape[:2]
            videos[name] = VideoSink(work / "video" / name, w, h, nominal_hz=20)
            stack.callback(videos[name].close)
        timeline = stack.enter_context((work / "trajectory.jsonl").open("w", encoding="utf-8"))
        criteria = task["criteria"]
        deadline = criteria.get("max_mission_duration_s", math.inf)
        for i in itertools.count():
            if i:
                stamp, agents = capture.states()
                images = capture.images(agents, stamp)
            else:
                stamp = stamp0
            t = (stamp - stamp0) / 1e9
            if frames and stamp <= frames[-1]["simulation_timestamp_ns"]:
                raise RuntimeError("Native flight clock did not advance between observations")
            frame = {"frame": i, "simulation_timestamp_ns": stamp, "t_s": t, "agents": agents}
            if any(s["collision"] for s in agents.values()):
                timeline.write(json.dumps(frame, allow_nan=False) + "\n")
                raise RuntimeError(f"Physical collision at t={t:.2f}s in {work}")
            if release is None and plan.kind == "scout":
                seen_since = (t if seen_since is None else seen_since) if plan.observe(agents) else None
                if seen_since is not None and t - seen_since >= task["criteria"]["vantage_hold_s"]:
                    release = t + STEP
                    frame["scout_report"] = {"side": task["site"]["selected_passage"], "width_class": plan.pick["width_class"]}
            if release is None and plan.kind == "reroute" and t >= plan.nominal_release():
                if all(not inside_view(s, task["site"]["memory_view_ned_m"]) for s in agents.values()):
                    frame["route_update"] = task["route_update"]
                    if "update_prompt_zh" in task:
                        frame["route_update_prompt_zh"] = task["update_prompt_zh"]
                    release = t + STEP
            if "route_update" in frame:
                cv2.imwrite(str(work / "midflight_update.jpg"), cv2.cvtColor(images[NAMES[0]], cv2.COLOR_RGB2BGR))
            label = f"{task['task_id']} {task['scene_slot']}  t={t:.2f}s"
            if plan.kind == "reroute" and release is not None:
                update = task["route_update"]
                label += "  " + task.get("update_prompt_en", f"Segment {update['segment']} -> opening {update['ordinal']}")
            images["demo"] = compose(images, label)
            for name, img in images.items():
                videos[name].add(img.tobytes(), stamp, stamp0, raw_rgb=True)
            frames.append(frame)
            timeline.write(json.dumps(frame, separators=(",", ":"), allow_nan=False) + "\n")
            planned_end = plan.duration(release)
            if (release is not None or plan.kind == "zipper") and t >= planned_end and terminal_hover(frames, criteria):
                break
            if t >= min(deadline, planned_end + 20.0):
                break
            capture.command(t, agents, release)
            capture.step()
    write_json(work / "trajectory.json", {"frames": frames})
    result = evaluate(task, frames)
    write_json(work / "metrics.json", result)
    write_json(work / "media_verification.json", verify_media(work, ["overview", "demo"]))
    shutil.copyfile(work / "video" / "demo" / "video.mp4", work / "demo_video.mp4")
    if not result["success"]:
        raise RuntimeError(f"Trajectory failed native L3 evaluation: {result['checks']}")


def main(spec_path):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--spec", type=Path, default=spec_path)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--graphics-adapter", type=int)
    parser.add_argument("--port", type=int, default=0)
    parser.add_argument("--startup-timeout", type=float, default=600.0)
    parser.add_argument("--survey-only", action="store_true")
    parser.add_argument("--offline-verify", action="store_true")
    args = parser.parse_args()
    output = args.output_dir.resolve()
    if args.offline_verify:
        task = json.loads((output / "task_spec.json").read_text())
        frames = json.loads((output / "trajectory.json").read_text())["frames"]
        result = evaluate(task, frames)
        print(json.dumps(result, ensure_ascii=False))
        raise SystemExit(not result["success"])
    if output.exists():
        parser.error(f"Output directory exists: {output}")
    output.parent.mkdir(parents=True, exist_ok=True)
    work = Path(tempfile.mkdtemp(prefix=f".native-l3-{spec_path.parent.name}-", dir=output.parent))
    task = json.loads(args.spec.read_text())
    print(f"Native L3 capture workspace {work}", flush=True)
    if task["backend"] == "airsim":
        with city_session(task, work, args.graphics_adapter, args.port, args.startup_timeout) as (client, spawn, world, origin):
            plan = accept_site(task, CityProbe(client, task, work, world, origin), work)
            task["origin_ue_cm"] = origin
            write_json(work / "task_spec.json", task)
            write_json(work / "task.json", task)
            archive_capture(task, plan, CityCapture(client, task, spawn, work, plan), work, args.survey_only)
    else:
        with unrealzoo_session(task, work, args.graphics_adapter, args.port, args.startup_timeout) as api:
            plan = accept_site(task, ZooProbe(api, work), work)
            write_json(work / "task_spec.json", task)
            write_json(work / "task.json", task)
            archive_capture(task, plan, ZooCapture(api, task, plan, work), work, args.survey_only)
    work.rename(output)
