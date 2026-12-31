"""Measure the native alley walls and sweep the reference route inside Unreal."""
import json
import math
from pathlib import Path
import traceback

import unreal as u


def run(req_path):
    req = json.loads(Path(req_path).read_text())
    ans = {"stamp": req["stamp"]}
    try:
        world = u.find_object(None, "/Game/Map/Big_City_LVL.Big_City_LVL")
        pawns = list(u.GameplayStatics.get_all_actors_of_class(world, u.Pawn))
        origin = req["ue_origin_cm"]

        def ned_to_ue(point):
            x, y, z = point
            return u.Vector(origin[0] + x * 100.0, origin[1] + y * 100.0, origin[2] - z * 100.0)

        def trace(start, end, radius_cm=0.0):
            endpoints = (world, ned_to_ue(start), ned_to_ue(end))
            trace_args = (u.TraceTypeQuery.ECC_VISIBILITY, True, pawns, u.DrawDebugTrace.NONE, False)
            if radius_cm:
                hit = u.SystemLibrary.sphere_trace_single(*endpoints, radius_cm, *trace_args)
            else:
                hit = u.SystemLibrary.line_trace_single(*endpoints, *trace_args)
            if not hit:
                return None
            hit = hit.to_dict()
            actor = hit["hit_actor"]
            point = hit["impact_point"]
            ned = [(point.x - origin[0]) / 100.0, (point.y - origin[1]) / 100.0,
                   (origin[2] - point.z) / 100.0]
            return {"actor": actor.get_actor_label() if actor else None, "point_ned_m": ned}

        widths = []
        for center, left, right in req["wall_cross_sections"]:
            sides = [trace(center, left), trace(center, right)]
            width = math.dist(*(side["point_ned_m"] for side in sides)) if all(sides) else None
            widths.append({"center_ned_m": center, "walls": sides, "width_m": width})
        ans["wall_cross_sections"] = widths

        start_walls = [[], []]
        for center, left, right in req["entrance_cross_sections"]:
            for walls, edge in zip(start_walls, (left, right)):
                hit = trace(center, edge)
                if hit is not None:
                    walls.append(hit["point_ned_m"])

        path_hits = []
        ground_clearances = []
        start_ground_levels = []
        first_view = {}
        forward_axis = req["forward_xy"]
        max_side_ratio = req["camera_tangent_half_fov"]
        for name, path in req["paths"].items():
            for start, end in zip(path[:-1], path[1:]):
                if start != end:
                    hit = trace(start, end, radius_cm=80.0)
                    if hit:
                        path_hits.append({"drone": name, "start_ned_m": start, "end_ned_m": end, "hit": hit})
            for index, point in enumerate(path):
                x, y, z = point
                ground = trace(point, [x, y, z + 15.0])
                if ground is None:
                    raise RuntimeError(f"No AGL measurement beneath {point}")
                ground_z = ground["point_ned_m"][2]
                ground_clearances.append(ground_z - z)
                if index == 0:
                    start_ground_levels.append(ground_z)

            eye = path[0]
            first_view[name] = []
            for walls in start_walls:
                for anchor in walls:
                    dx, dy = anchor[0] - eye[0], anchor[1] - eye[1]
                    forward = dx * forward_axis[0] + dy * forward_axis[1]
                    side = abs(-dx * forward_axis[1] + dy * forward_axis[0])
                    if forward <= 0.0 or side > forward * max_side_ratio:
                        continue
                    hit = trace(eye, anchor)
                    if hit is None or math.dist(hit["point_ned_m"], anchor) <= 0.35:
                        first_view[name].append(anchor)
                        break

        ans.update(path_hits=path_hits, route_agl_range_m=[min(ground_clearances), max(ground_clearances)],
                   ground_z_samples=len(ground_clearances), ground_z_ned_m=sum(start_ground_levels) / len(start_ground_levels),
                   first_fpv_native_anchors_ned_m=first_view)
    except Exception:
        ans["error"] = traceback.format_exc()
    Path(req["response"]).write_text(json.dumps(ans, indent=2), encoding="utf-8")
