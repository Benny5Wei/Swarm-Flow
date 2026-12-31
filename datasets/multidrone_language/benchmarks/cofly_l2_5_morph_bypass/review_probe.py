"""Unreal collision sweep payload for candidate native corridor placements."""
from itertools import combinations, pairwise, product
import json
import math
import time

from review_corridor import (CorridorPlan, TRANSIT_RADIUS_M, centerline_offset, corridor_coordinates, corridor_point,
                             interpolate_offset, safe_aircraft_separation)

_PROBE = """
import json
from pathlib import Path
import unreal as ue

req = json.loads(Path(REQUEST).read_text())
world = ue.find_object(None, req["world"])
pawns = ue.GameplayStatics.get_all_actors_of_class(world, ue.Pawn)
ignored = [p for p in pawns if p.get_name() in req["vehicles"]]
origin = req["origin_ue_cm"]
if origin is None:
    starts = ue.GameplayStatics.get_all_actors_of_class(world, ue.PlayerStart)
    start = min(starts, key=lambda a: a.get_actor_location().length())
    v = start.get_actor_location()
    origin = [v.x, v.y, v.z]

def v(p):
    return ue.Vector(origin[0]+p[0]*100, origin[1]+p[1]*100, origin[2]-p[2]*100)

def blocking_bounds(names):
    if not names:
        return {}
    bounds = {}
    for actor in ue.GameplayStatics.get_all_actors_of_class(world, ue.BlockingVolume):
        name = actor.get_name()
        matches = [key for key in names if key in (name, actor.get_actor_label()) or name.startswith(key + "_")]
        if matches:
            center, extent = actor.get_actor_bounds(True)
            point = [(center.x-origin[0])/100, (center.y-origin[1])/100, (origin[2]-center.z)/100]
            half = [extent.x/100, extent.y/100, extent.z/100]
            for key in matches:
                box = [[p-e, p+e] for p,e in zip(point, half)]
                if key in bounds:
                    box = [[min(a, c), max(b, d)] for (a, b), (c, d) in zip(bounds[key], box)]
                bounds[key] = box
    return bounds

def info(hit):
    if not hit:
        return None
    h = hit.to_dict()
    p = h["impact_point"]
    actor = h.get("hit_actor")
    return {
        "actor": actor.get_name() if actor else None,
        "point_ned_m": [(p.x-origin[0])/100, (p.y-origin[1])/100, (origin[2]-p.z)/100],
        "distance_m": float(h["distance"])/100,
    }

def line(seg, ignore_actors=ignored):
    return info(ue.SystemLibrary.line_trace_single(
        world, v(seg[0]), v(seg[1]), ue.TraceTypeQuery.ECC_VISIBILITY, True,
        ignore_actors, ue.DrawDebugTrace.NONE, False))

def sweep(seg, radius_cm):
    return info(ue.SystemLibrary.sphere_trace_single(
        world, v(seg[0]), v(seg[1]), radius_cm, ue.TraceTypeQuery.ECC_VISIBILITY,
        True, ignored, ue.DrawDebugTrace.NONE, False))

results = []
for row in req["candidates"]:
    results.append({
        "wet": [line(s) for s in row["floor"]],
        "roof": [line(s) for s in row["roof"]],
        "sides": [line(s) for s in row["sides"]],
        "closed": [sweep(s, row.get("closed_radius_cm", req["radius_cm"])) for s in row["closed"]],
        "open": [sweep(s, req["radius_cm"]) for s in row["open"]],
        "reference": line(row["reference"]),
        "scout_seen": [line(s) for s in row["scout_seen"]],
        "validation_rays": [line(s) for s in row.get("validation_rays", ())],
        "landmark_rays": [line(s) for s in row.get("landmark_rays", ())],
        "view_rays": [line(ray, [pawn for pawn in ignored if pawn.get_name() == vehicle])
                      for vehicle, ray in row.get("view_rays", ())],
        "aperture": [sweep(s, row["aperture_radius_cm"]) for s in row.get("aperture", ())],
        "aperture_center": [sweep(s, row["aperture_radius_cm"]) for s in row.get("aperture_center", ())],
        "bridge_column": [line(s) for s in row.get("bridge_column", ())],
        "exterior": [line(s) for s in row.get("exterior", ())],
    })
path = Path(req["result"])
temp = path.with_suffix(".tmp")
temp.write_text(json.dumps({"origin_ue_cm": origin, "results": results,
                            "blocking_volumes_ned_m": blocking_bounds(req.get("native_collision_actors", ())) }))
temp.rename(path)
"""


def prepare_candidate(task, site):
    length = site["length_m"]
    _, _, z = site["origin_ned_m"]

    def point(s, r, height=None):
        return corridor_point(site, s, r + centerline_offset(site, s), height)

    slices = site.get("corridor_section_s_m", [0.5, length * 0.25, length * 0.5, length * 0.75, length - 0.5])
    side_r = site["side_trace_extent_m"]
    oval = task["maneuver"] == "scout"
    required_width = task["criteria"]["min_wide_formation_span_m"]
    stage_s = site.get("start_s_m", -24.0 if task["maneuver"] == "zipper" else -18.0)
    knots = site.get("centerline_r_samples", []) + site.get("centerline_z_samples", [])
    exit_s = length + 8.0
    if task["maneuver"] == "zipper":
        exit_s = min(exit_s, site.get("goal_s_m", length + 22.0) + site.get("zipper_gap_m", 4.5))
    nodes = sorted(set([-6.5, *[s for s, _ in knots if -6.5 < s < exit_s],
                        exit_s]))
    open_segments = [[point(a, 0.0), point(b, 0.0)] for a, b in zip(nodes, nodes[1:])]
    measure_exact_route = site.get("verify_measured_route", False)
    verify_actual_scout_paths = site.get("precise_scout_paths", False)
    if not measure_exact_route and not verify_actual_scout_paths:
        open_segments.extend([[point(stage_s - 1.0, r), point(stage_s + 4.0, r)] for r in (-3.0, 3.0)])
    if task["maneuver"] == "zipper":
        # The merged column stays on the centerline through the lead drone's final slot.
        goal = site.get("goal_s_m", length + 22.0)
        end = goal + site.get("zipper_gap_m", 4.5)
        stations = [exit_s, *(s for s, _ in knots if exit_s < s < end), end]
        open_segments.extend([point(a, 0.0), point(b, 0.0)] for a, b in zip(stations, stations[1:]))
    elif not measure_exact_route and not verify_actual_scout_paths:
        open_segments.extend([[point(length + 15.0, r), point(length + 20.0, r)] for r in (-3.0, 3.0)])
    near = point(stage_s, 0.0)
    anchor = corridor_point(site, *site["reference_anchor_local"])
    if oval:
        closed_segments = [[point(-8.0, site["blocked_lane_r_m"] + r), point(length + 6.0, site["blocked_lane_r_m"] + r)]
                           for r in (-1.0, 0.0, 1.0)]
        witness = point(site.get("witness_s_m", -1.0), site.get("witness_r_m", site["blocked_lane_r_m"]))
        scout_active_s = stage_s + site.get("scout_start_ahead_m", 4.5)
        scout_start = point(scout_active_s, interpolate_offset(site.get("scout_bypass_offsets_m"), scout_active_s))
        peek_s = site["scout_peek_s_m"]
        peek = point(peek_s, interpolate_offset(site.get("scout_bypass_offsets_m"), peek_s))
        scout_seen = [[scout_start if site.get("verify_scout_route") else near, witness], [peek, witness]]
    else:
        closed_segments = [[point(0.4, r), point(length - 0.4, r)] for r in (-required_width / 2, required_width / 2)]
        scout_seen = []
    row = {
        "floor": [[point(s, 0.0), point(s, 0.0, z + site.get("floor_trace_range_m", 60.0))] for s in [
            stage_s, *slices, site.get("goal_s_m", length + 16.0),
        ]],
        "roof": [[point(s, 0.0), point(s, 0.0, z - 10.0)] for s in slices],
        "sides": [[point(s, 0.0), point(s, r)] for s in slices for r in (-side_r, side_r)],
        "open": open_segments,
        "closed": closed_segments,
        "reference": [near, anchor],
        "scout_seen": scout_seen,
    }
    if task.get("survey_formation_endpoints"):
        plan = CorridorPlan(dict(task, site=site))
        endpoints = (*plan.targets(0.0).values(), *plan.targets(plan.duration()).values())
        trace_depth = site.get("floor_trace_range_m", 60.0)
        row["floor"].extend([p, [p[0], p[1], p[2] + trace_depth]] for p in endpoints)
    if measure_exact_route:
        wall_clearance = task["criteria"]["wall_clearance_m"]
        row["closed_radius_cm"] = 100.0 * min(site.get("wall_clearance_r_m", [wall_clearance]))
    if site.get("verify_bridge_aperture"):
        row["aperture_radius_cm"] = task["criteria"]["wall_clearance_m"] * 100.0
        row["aperture"] = [[point(s, 0.0), point(s, offset)] for s in slices for offset in (-side_r, side_r)]
        row["aperture_center"] = [[point(0.5, 0.0), point(length - 0.5, 0.0)]]
        if site.get("verify_exterior_sky"):
            goal = site["goal_s_m"] - 2.0 * site["zipper_gap_m"]
            row["exterior"] = [[point(s, 0.0), point(s, 0.0, z - 12.0)] for s in (stage_s, goal)]
    if "bridge_column_seed_ned_m" in site:
        x, y = site["bridge_column_seed_ned_m"]
        row["bridge_column"] = [
            [[x + dx, y + dy, height], [x, y, height]]
            for height in (z, z - 1.25) for dx, dy in ((-5.0, 0.0), (5.0, 0.0), (0.0, -5.0), (0.0, 5.0))
        ]
    return row


def narrow_surface_pair(site, side, left_clearance, right_clearance, wide_span):
    pairs = list(zip(side[::2], side[1::2]))
    paired_widths = [
        sum(hit["distance_m"] for hit in pair) if all(pair) else math.inf for pair in pairs
    ]
    span = wide_span + left_clearance + right_clearance
    for index, (a, b) in enumerate(pairwise(paired_widths)):
        if max(a, b) >= span:
            continue
        pair = pairs[index]
        column = site.get("bridge_column_ned_m")
        if column is not None and not any(
            math.dist(hit["point_ned_m"][:2], column) <= 2.8 for hit in pair + pairs[index + 1]
        ):
            continue
        return pair
    return None


def assess_candidate(task, site, probe):
    criteria = task["criteria"]
    floor, side = probe["wet"], probe["sides"]
    if "bridge_column_seed_ned_m" in site:
        hits = probe["bridge_column"]
        if len(hits) != 8 or not all(hits):
            return None
        points = [hit["point_ned_m"][:2] for hit in hits]
        if not all(1.0 <= math.dist(a, b) <= 3.6 for a, b in zip(points[::2], points[1::2])):
            return None
        if any(math.dist(a, b) > 0.55 for a, b in zip(points[:4], points[4:])):
            return None
        site = dict(site, bridge_column_ned_m=[sum(axis) / len(axis) for axis in zip(*points)])
    if site.get("verify_bridge_aperture"):
        if any(probe["aperture_center"]) or any(probe.get("exterior", ())):
            return None
        clearance = criteria["wall_clearance_m"]
        side = [dict(hit, distance_m=hit["distance_m"] + clearance) if hit else None for hit in probe["aperture"]]
    depth = [h["distance_m"] for h in floor if h]
    if (len(depth) != len(floor) or min(depth) < criteria["min_agl_m"]
            or max(depth) > criteria.get("max_agl_m", math.inf) or any(probe["open"])):
        return None
    measured = site.get("verify_measured_route", False)
    reference = probe["reference"]
    if not measured and (not reference or not reference["actor"]):
        return None
    if site.get("verify_scout_route"):
        reference_error = math.dist(reference["point_ned_m"], site["reference_center_ned_m"])
        if reference_error > site.get("reference_max_error_m", 15.0):
            return None
    left = min((x["distance_m"] if x else site["side_trace_extent_m"]) for x in side[::2])
    right = min((x["distance_m"] if x else site["side_trace_extent_m"]) for x in side[1::2])
    required_left, required_right = site.get("wall_clearance_r_m", [criteria["wall_clearance_m"]] * 2)
    if left < required_left + 0.12 or right < required_right + 0.12:
        return None
    if site.get("require_roof") and (not all(probe["roof"]) or min(h["distance_m"] for h in probe["roof"]) < TRANSIT_RADIUS_M):
        return None
    if task["maneuver"] == "scout":
        staged, peek = probe["scout_seen"]
        if not all(probe["closed"]) or not staged or peek is not None:
            return None
    elif not any(probe["closed"]) or left + right >= criteria["min_wide_formation_span_m"] + required_left + required_right:
        return None
    elif not any(a[0] and a[1] and b[0] and b[1] for a, b in zip(
            list(zip(side[::2], side[1::2]))[:-1], list(zip(side[::2], side[1::2]))[1:])):
        return None
    floor_height = site["origin_ned_m"][2] + min(depth)
    if site.get("centerline_z_samples"):
        floor_height = min(hit["point_ned_m"][2] for hit in floor)
    accepted = dict(site, bounds_r_m=[-left, right], ground_z_ned_m=floor_height,
                    landmark_actor=reference["actor"] if reference else None, scout_probe=probe["scout_seen"])
    if site.get("verify_scout_route"):
        accepted["landmark_surface_ned_m"] = reference["point_ned_m"]
    if measured:
        pair = narrow_surface_pair(site, side, required_left, required_right, criteria["min_wide_formation_span_m"])
        if pair is None or not all(hit["actor"] for hit in pair):
            return None
        visible = pair
        if "opening_surface_side" in site:
            visible = [pair[site["opening_surface_side"]]]
        accepted["entrance_surfaces"] = [hit["point_ned_m"] for hit in visible]
        accepted["landmark_actor"] = [hit["actor"] for hit in pair]
    return accepted


def _run_trace_request(client, task, work, stem, world, origin_ue_cm, rows):
    request = work / f"{stem}-request.json"
    result = work / f"{stem}-result.json"
    source = work / f"{stem}.py"
    request.write_text(json.dumps({
        "origin_ue_cm": origin_ue_cm, "world": world, "vehicles": list(task["agents"]),
        "result": str(result), "radius_cm": TRANSIT_RADIUS_M * 100.0, "candidates": rows,
        "native_collision_actors": task.get("native_collision_actors", ()) if stem.startswith("route-") else (),
    }), encoding="utf-8")
    source.write_text(f"REQUEST = {str(request)!r}\n" + _PROBE, encoding="utf-8")
    if not client.simRunConsoleCommand(f'py "{source}"'):
        raise RuntimeError(f"Unreal rejected the {stem} survey")
    deadline = time.monotonic() + 90.0
    while not result.is_file():
        if time.monotonic() >= deadline:
            raise TimeoutError(f"Missing corridor survey result: {result}")
        time.sleep(0.2)
    return json.loads(result.read_text())


def surface_rays(starts, targets):
    rays = []
    for start, target in product(starts, targets):
        scale = 0.35 / math.dist(start, target)
        endpoint = [b + scale * (b - a) for a, b in zip(start, target, strict=True)]
        rays.append([start, endpoint])
    return rays


def trace_initial_views(client, task, work, world, feature, views):
    row = {key: [] for key in ("floor", "roof", "sides", "closed", "open", "scout_seen")}
    row["reference"] = views[0][1]
    row["view_rays"] = views
    report = _run_trace_request(client, task, work, f"initial-{feature}-rays", world, task["origin_ue_cm"], [row])
    return report["results"][0]["view_rays"]


def crosses_expanded_volume(segment, bounds, clearance):
    start, end = segment
    low, high = 0.0, 1.0
    for a, b, (minimum, maximum) in zip(start, end, bounds, strict=True):
        minimum, maximum = minimum - clearance, maximum + clearance
        if a == b:
            if not minimum <= a <= maximum:
                return False
            continue
        near, far = sorted(((minimum - a) / (b - a), (maximum - a) / (b - a)))
        low, high = max(low, near), min(high, far)
        if low > high:
            return False
    return True


def dense_morph_ground_points(plan):
    windows = plan.site.get("morph_dense_ground_s_m", ())
    if not windows:
        return set()
    points = set()
    subdivisions = math.ceil((plan.goal - plan.start) / 0.015)
    for index in range(subdivisions + 1):
        along = plan.start + (plan.goal - plan.start) * index / subdivisions
        for point in plan._morph_targets(along).values():
            station, _ = corridor_coordinates(plan.site, point)
            if any(start <= station <= end for start, end in windows):
                points.add(tuple(round(value, 2) for value in point))
    return points


def survey_morph_ground(client, task, work, world, origin_ue_cm, candidates):
    if not candidates:
        return set()
    coverage = []
    for site in candidates:
        plan = CorridorPlan({**task, "site": site})
        coverage.append(dense_morph_ground_points(plan))
    points = set().union(*coverage)
    contexts = task.get("morph_ground_context", ())
    if isinstance(contexts, dict):
        contexts = (contexts,)
    for context in contexts:
        along, lateral = context["along_s_m"], context["lateral_r_m"]
        step = context["step_m"]
        if not math.isfinite(step) or step <= 0.0:
            raise ValueError("Morph ground survey spacing must be finite and positive")
        along_count = math.ceil((along[1] - along[0]) / step)
        lateral_count = math.ceil((lateral[1] - lateral[0]) / step)
        for i, j in product(range(along_count + 1), range(lateral_count + 1)):
            s = min(along[1], along[0] + i * step)
            r = min(lateral[1], lateral[0] + j * step)
            point = corridor_point(candidates[0], s, r, context["z_ned_m"])
            points.add(tuple(round(value, 2) for value in point))
    points = sorted(points)
    if not points:
        return set(range(len(candidates)))
    row = {key: [] for key in ("roof", "sides", "open", "closed", "scout_seen")}
    row["reference"] = [points[0], points[0]]
    row["floor"] = [[point, [point[0], point[1], point[2] + 60.0]] for point in points]
    evidence = _run_trace_request(client, task, work, "morph-ground", world, origin_ue_cm, [row])
    limits = task["criteria"]
    valid_points = {point for point, hit in zip(points, evidence["results"][0]["wet"], strict=True)
                    if hit is not None and limits["min_agl_m"] <= hit["distance_m"] <= limits.get("max_agl_m", math.inf)}
    return {index for index, samples in enumerate(coverage) if samples <= valid_points}


def verify_full_route(client, task, work, world, origin_ue_cm, index):
    plan = CorridorPlan(task)
    release = plan.nominal_release()
    site = task["site"]
    exact_route = site.get("verify_measured_route") or site.get("verify_scout_route")
    if exact_route:
        for step in range(math.ceil(plan.duration(release) * 20.0) + 1):
            positions = plan.targets(step / 20.0, release)
            for first, second in combinations(positions, 2):
                if not safe_aircraft_separation(positions[first], positions[second], task["criteria"]["min_separation_m"]):
                    return [{"planned_separation_failure": [first, second], "time_s": step / 20.0}]
    path_speed_limit = task.get("flight_control", {}).get("morph_path_speed_limit_mps")
    sample_step = min(0.45, TRANSIT_RADIUS_M / path_speed_limit) if path_speed_limit else 0.45
    samples = [plan.targets(i * sample_step, release) for i in range(math.ceil(plan.duration(release) / sample_step) + 1)]
    row = prepare_candidate(task, site)
    row["open"] = [
        [head[n], tail[n]] for head, tail in zip(samples, samples[1:]) for n in plan.names
        if math.dist(head[n], tail[n]) > 0.01
    ]
    if exact_route:
        floor_points = {tuple(round(v, 2) for v in p) for sample in samples for p in sample.values()}
        if plan.mode == "morph":
            floor_points.update(dense_morph_ground_points(plan))
        for a, b in row["open"]:
            count = math.ceil(math.dist(a, b) / 0.75)
            for step in range(1, count):
                portion = step / count
                floor_points.add(tuple(round(x + portion * (y - x), 2) for x, y in zip(a, b, strict=True)))
        depth = site.get("floor_trace_range_m", 60.0)
        row["floor"] = [[p, [p[0], p[1], p[2] + depth]] for p in sorted(floor_points)]
    if site.get("verify_measured_route"):
        row["scout_seen"] = surface_rays(samples[0].values(), site["entrance_surfaces"])
    if site.get("verify_scout_route"):
        witness = row["scout_seen"][0][1]
        row["validation_rays"] = [[start, witness] for start in samples[0].values()]
        row["landmark_rays"] = surface_rays(samples[0].values(), [site["landmark_surface_ned_m"]])
    survey = _run_trace_request(client, task, work, f"route-{index}", world, origin_ue_cm, [row])
    report = survey["results"][0]
    failures = [{"segment_ned_m": segment, "hit": hit}
                for segment, hit in zip(row["open"], report["open"], strict=True) if hit]
    blocking_volumes = survey.get("blocking_volumes_ned_m", {})
    for name in task.get("native_collision_actors", ()):
        if name not in blocking_volumes:
            failures.append({"native_collision_actor_unresolved": name})
            continue
        bounds = blocking_volumes[name]
        failures.extend({"segment_ned_m": segment, "blocking_volume": name, "bounds_ned_m": bounds}
                        for segment in row["open"] if crosses_expanded_volume(segment, bounds, TRANSIT_RADIUS_M))
    if exact_route:
        criteria = task["criteria"]
        for segment, hit in zip(row["floor"], report["wet"], strict=True):
            if hit is None or not criteria["min_agl_m"] <= hit["distance_m"] <= criteria.get("max_agl_m", math.inf):
                failures.append({"floor_probe_ned_m": segment, "hit": hit})
    if site.get("verify_measured_route"):
        for segment, hit in zip(row["scout_seen"], report["scout_seen"], strict=True):
            if hit is None or math.dist(hit["point_ned_m"], segment[1]) > 2.0:
                failures.append({"entrance_sightline_ned_m": segment, "hit": hit})
    if site.get("verify_scout_route"):
        for segment, hit in zip(row["validation_rays"], report["validation_rays"], strict=True):
            if hit is None:
                failures.append({"witness_visible_before_departure_ned_m": segment})
        for segment, hit in zip(row["landmark_rays"], report["landmark_rays"], strict=True):
            if hit is None or math.dist(hit["point_ned_m"], segment[1]) > 2.0:
                failures.append({"landmark_occluded_at_departure_ned_m": segment, "hit": hit})
    if exact_route and not failures:
        site["floor_samples_ned_m"] = [hit["point_ned_m"] for hit in report["wet"]]
    return failures


def measured_corridor_candidates(task):
    for zone in task.get("native_corridor_windows", []):
        layouts = product(zone["centers_xy_ned_m"], zone["flight_z_ned_m"], zone["heading_deg"], zone["length_m"])
        for (x, y), z, heading, length in layouts:
            theta = math.radians(heading)
            site = {
                "origin_ned_m": [x - length * math.cos(theta) / 2, y - length * math.sin(theta) / 2, z],
                "heading_deg": heading, "length_m": length, "side_trace_extent_m": 12.0,
                "reference_anchor_local": [length / 2, zone.get("reference_side_m", 6.0), z],
                "verify_measured_route": True,
            }
            if "bridge_column_ned_m" in zone:
                site["bridge_column_ned_m"] = zone["bridge_column_ned_m"]
            if "bridge_column_seed_ned_m" in zone:
                site["bridge_column_seed_ned_m"] = zone["bridge_column_seed_ned_m"]
            if "after_exit_climb_m" in zone:
                climb = zone["after_exit_climb_m"]
                starts = length - zone.get("climb_before_exit_m", 0.0)
                ends = length + zone.get("climb_complete_after_exit_m", 2.5)
                site["centerline_z_samples"] = [[starts, 0.0], [ends, -climb]]
            if "altitude_offsets_m" in zone:
                site["centerline_z_samples"] = zone["altitude_offsets_m"]
            if "start_s_m" in zone:
                site["start_s_m"] = zone["start_s_m"]
            if "goal_beyond_exit_m" in zone:
                site["goal_s_m"] = length + zone["goal_beyond_exit_m"]
            for key in ("batch_merge_start_s_m", "batch_abreast_gap_m", "batch_file_gap_m"):
                if key in zone:
                    site[key] = zone[key]
            if "approach_offsets_m" in zone:
                for offset in zone["approach_offsets_m"]:
                    yield dict(site, centerline_r_samples=[[-17.0, offset], [-3.0, 0.0]])
            yield site
            for offset in zone.get("merge_out_offsets_m", []):
                yield dict(site, centerline_r_samples=[[length + 1.0, 0.0], [length + 12.0, offset]])


def measured_alley_sections(settings, criteria, scan_grid, measurements):
    measured_rows = {}
    wall = criteria["wall_clearance_m"]
    maximum = criteria["min_wide_formation_span_m"] + 2.0 * wall
    for (heading, lane, altitude, station), row in zip(scan_grid, measurements, strict=True):
        bridge = settings.get("bridge_aperture", False)
        if bridge:
            if any(row["aperture_center"]) or not all(row["roof"]):
                continue
            a, b = row["aperture"]
        else:
            a, b = row["sides"]
        if not a or not b or not a["actor"] or not b["actor"]:
            continue
        width = a["distance_m"] + b["distance_m"] + (2.0 * wall if bridge else 0.0)
        if not 2.0 * (wall + 0.20) <= width < maximum:
            continue
        displacement = (b["distance_m"] - a["distance_m"]) / 2.0
        if heading == 0:
            midpoint = [station, lane + displacement, altitude]
        elif heading == 90:
            midpoint = [lane - displacement, station, altitude]
        else:
            theta = math.radians(heading)
            c, s = math.cos(theta), math.sin(theta)
            lateral = lane + displacement
            midpoint = [station * c - lateral * s, station * s + lateral * c, altitude]
        floor = next(iter(row.get("wet", ())), None)
        grounded = floor is not None and criteria["min_agl_m"] <= floor["distance_m"] <= criteria.get("max_agl_m", math.inf)
        measured_rows.setdefault((heading, lane, altitude), {})[station] = (width, midpoint, grounded)

    step = settings["step_m"]
    sections = []
    for (heading, _, _), samples in measured_rows.items():
        for start in sorted(samples):
            marks = (start, start + step, start + 2 * step)
            if not all(mark in samples for mark in marks):
                continue
            widths, centers, ground_support = zip(*(samples[mark] for mark in marks), strict=True)
            if any(math.dist(a, b) > step * 1.3 for a, b in pairwise(centers)):
                continue
            sections.append((sum(ground_support), min(widths), heading, centers))
    ranked = sorted(sections, key=lambda row: (row[0], row[1]), reverse=True)
    return [(width, heading, centers) for _, width, heading, centers in ranked]


def alley_grid(settings):
    step = settings["step_m"]
    x_bounds, y_bounds = settings["x_range_ned_m"], settings["y_range_ned_m"]
    heights = settings["flight_z_ned_m"]
    for heading in settings.get("headings_deg", (0, 90)):
        if heading in (0, 90):
            along, across = (x_bounds, y_bounds) if heading == 0 else (y_bounds, x_bounds)
            for lane, altitude, station in product(range(*across, step), heights, range(*along, step)):
                x, y = (station, lane) if heading == 0 else (lane, station)
                yield (heading, lane, altitude, station), [x, y, altitude]
            continue
        theta = math.radians(heading)
        c, s = math.cos(theta), math.sin(theta)
        along, across = zip(*[(x * c + y * s, -x * s + y * c) for x, y in product(x_bounds, y_bounds)])
        along_steps = range(math.floor(min(along)), math.ceil(max(along)) + 1, step)
        across_steps = range(math.floor(min(across)), math.ceil(max(across)) + 1, step)
        for lane, altitude, station in product(across_steps, heights, along_steps):
            x, y = station * c - lane * s, station * s + lane * c
            if x_bounds[0] <= x < x_bounds[1] and y_bounds[0] <= y < y_bounds[1]:
                yield (heading, lane, altitude, station), [x, y, altitude]


def scan_native_alley(client, task, work, world, origin_ue_cm):
    settings = task["native_alley_scan"]
    step = settings["step_m"]
    scan_grid = []
    rows = []
    bridge = settings.get("bridge_aperture", False)
    for key, point in alley_grid(settings):
        heading, _, altitude, _ = key
        x, y, _ = point
        theta = math.radians(heading)
        lateral_x, lateral_y = -math.sin(theta), math.cos(theta)
        endpoints = [[x + offset * lateral_x, y + offset * lateral_y, altitude] for offset in (-12.0, 12.0)]
        row = {name: [] for name in ("floor", "roof", "open", "closed", "scout_seen")}
        row["reference"] = [point, point]
        row["sides"] = [[point, end] for end in endpoints]
        if settings.get("rank_ground_support"):
            row["floor"] = [[point, [x, y, altitude + 36.0]]]
        if bridge:
            row["aperture_radius_cm"] = task["criteria"]["wall_clearance_m"] * 100.0
            row["aperture"] = row["sides"]
            row["aperture_center"] = [[point, [x + 0.05, y, altitude]]]
            row["roof"] = [[point, [x, y, altitude - 10.0]]]
        rows.append(row)
        scan_grid.append(key)
    surface_samples = _run_trace_request(client, task, work, "alley-scan", world, origin_ue_cm, rows)
    sections = measured_alley_sections(settings, task["criteria"], scan_grid, surface_samples["results"])
    accepted = []
    cells = set()
    for _, heading, centers in sections:
        for direction in (heading, heading + 180):
            track = centers if direction == heading else centers[::-1]
            origin = track[0]
            cell = (direction, *(round(value / step) for value in origin[:2]), origin[2])
            if cell in cells:
                continue
            cells.add(cell)
            length = 2.0 * step
            site = {"origin_ned_m": origin, "heading_deg": direction, "length_m": length, "side_trace_extent_m": 12.0,
                    "reference_anchor_local": [step, 6.0, origin[2]], "verify_measured_route": True,
                    "start_s_m": -16.0, "goal_s_m": length + 14.0,
                    "morph_column_gap_m": 3.75, "opening_surface_side": 0}
            if bridge:
                site.update(require_roof=True, verify_bridge_aperture=True, verify_exterior_sky=True,
                            zipper_gap_m=3.35)
            axis = [[round(v, 4) for v in corridor_coordinates(site, point)] for point in track]
            placements = (settings.get("bridge_staging_m", [(-26.0, 26.0)]) if bridge else
                          settings.get("morph_staging_m", [(-16.0, 14.0)]))
            staging_offsets = settings.get("staging_offsets_m", [0.0, -3.0, 3.0])
            for (start, exit_distance), shift in product(placements, staging_offsets):
                candidate = dict(site, start_s_m=start, goal_s_m=length + exit_distance,
                                 centerline_r_samples=[[start, shift], [-4.0, 0.0], *axis])
                if not bridge and start > -15.0:
                    candidate["morph_merge_s_m"] = [start + 0.6, -4.5]
                accepted.append(candidate)
            if len(accepted) >= settings.get("candidate_count_limit", 72):
                return accepted
    return accepted


def select_site(client, task, work, world, origin_ue_cm):
    if "native_alley_scan" in task:
        settings = task["native_alley_scan"]
        candidates = scan_native_alley(client, task, work, world, origin_ue_cm)
        if settings.get("try_site_seeds"):
            candidates[:0] = task["candidate_sites"]
        if not candidates:
            raise RuntimeError(f"No paired native alley surfaces met the required width: {work / 'alley-scan-result.json'}")
    else:
        candidates = list(measured_corridor_candidates(task))
    for sample in task["candidate_sites"] if not candidates else ():
        candidates.append(sample)
        for lateral in sample.get("exit_offsets_m", []):
            start = sample["length_m"] + 0.6
            end = sample["goal_s_m"]
            knots = [pair for pair in sample["centerline_r_samples"] if pair[0] <= start]
            knots.extend([[end - 1.0, lateral], [end + sample.get("zipper_gap_m", 4.5), lateral]])
            candidates.append(dict(sample, centerline_r_samples=knots))
    if any(candidate.get("morph_dense_ground_s_m") for candidate in candidates):
        valid_ground = survey_morph_ground(client, task, work, world, origin_ue_cm, candidates)
        print(f"{len(valid_ground)}/{len(candidates)} candidates pass the dense native ground survey", flush=True)
        if not valid_ground:
            raise RuntimeError(f"No candidate met the dense native ground survey: {work / 'morph-ground-result.json'}")
        candidates = [candidate for index, candidate in enumerate(candidates) if index in valid_ground]
    measured = _run_trace_request(
        client, task, work, "survey", world, origin_ue_cm,
        [prepare_candidate(task, candidate) for candidate in candidates]
    )
    for index, (candidate, evidence) in enumerate(zip(candidates, measured["results"], strict=True)):
        accepted = assess_candidate(task, candidate, evidence)
        if accepted is None:
            continue
        task["site"] = accepted
        full_route_hits = verify_full_route(client, task, work, world, measured["origin_ue_cm"], index)
        if full_route_hits:
            print(f"Candidate {index} full-route rejects {len(full_route_hits)} swept segments, first={full_route_hits[0]}", flush=True)
            continue
        return {"site": accepted, "probe": evidence, "origin_ue_cm": measured["origin_ue_cm"],
                "route_probe": str(work / f"route-{index}-result.json")}
    raise RuntimeError(f"No native route met the narrowness/sightline/full-route clearance checks. Survey: {work / 'survey-result.json'}")
