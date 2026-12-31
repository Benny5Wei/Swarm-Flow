"""City Sample original vehicle registration and fixed-step native scene queries."""
from __future__ import annotations

import json
from pathlib import Path
import time

UE_VEHICLES = r"""
import json
import math
from pathlib import Path
import re
import traceback
import unreal as u


def pose_offset(local, rotation):
    basis = (u.MathLibrary.get_forward_vector(rotation), u.MathLibrary.get_right_vector(rotation),
             u.MathLibrary.get_up_vector(rotation))
    return [sum(v.x * p for v, p in zip(basis, local)), sum(v.y * p for v, p in zip(basis, local)),
            -sum(v.z * p for v, p in zip(basis, local))]


def neutral_rig(actor):
    movement = actor.get_component_by_class(u.ChaosWheeledVehicleMovementComponent)
    mesh = actor.get_component_by_class(u.SkeletalMeshComponent)
    if movement is None or mesh is None:
        raise RuntimeError(f"Stock vehicle {actor.get_name()} has no original wheeled rig")
    actor.set_actor_tick_enabled(False)
    movement.deactivate()
    movement.set_component_tick_enabled(False)
    for component in actor.get_components_by_class(u.PrimitiveComponent):
        component.set_simulate_physics(False)
    mesh.set_all_bodies_simulate_physics(False)
    mesh.set_physics_blend_weight(0.0)
    mesh.set_animation_mode(u.AnimationMode.ANIMATION_SINGLE_NODE)
    mesh.set_animation(None)
    mesh.set_render_static(True)
    actor.set_actor_rotation(u.Rotator(), True)
    actor_transform = actor.get_actor_transform()
    mesh_transform = mesh.get_world_transform()

    def actor_point(world):
        local = u.MathLibrary.inverse_transform_location(actor_transform, world)
        return [local.x / 100.0, local.y / 100.0, local.z / 100.0]

    def local_point(vector):
        return actor_point(u.MathLibrary.transform_location(mesh_transform, vector))

    def envelope(center, extent, convert):
        corners = [convert(u.Vector(center.x + sx*extent.x, center.y + sy*extent.y, center.z + sz*extent.z))
                   for sx in (-1, 1) for sy in (-1, 1) for sz in (-1, 1)]
        axes = list(zip(*corners))
        lows, highs = [min(axis) for axis in axes], [max(axis) for axis in axes]
        return [(a+b)/2 for a,b in zip(lows,highs)], [b-a for a,b in zip(lows,highs)], lows[2]

    def plausible(size):
        return 3.0 <= size[0] <= 15.0 and 1.2 <= size[1] <= 3.4 and 1.0 <= size[2] <= 4.0

    asset = mesh.get_skinned_asset()
    imported = asset.get_imported_bounds()
    body_center, dimensions, tire_plane = envelope(imported.origin, imported.box_extent, local_point)
    bounds_source = "imported_mesh"
    if not plausible(dimensions):
        runtime = asset.get_bounds()
        body_center, dimensions, _ = envelope(runtime.origin, runtime.box_extent, local_point)
        bounds_source = "runtime_mesh"
    if not plausible(dimensions):
        center, extent, _ = u.SystemLibrary.get_component_bounds(mesh)
        body_center, dimensions, _ = envelope(center, extent, actor_point)
        bounds_source = "neutral_render_component"
    if not plausible(dimensions):
        center, extent = actor.get_actor_bounds(True)
        body_center, dimensions, _ = envelope(center, extent, actor_point)
        bounds_source = "neutral_vehicle_collision"
    if not plausible(dimensions):
        raise RuntimeError(f"Stock vehicle {actor.get_name()} has no valid native body envelope: {dimensions}")

    def wheel_center(bone):
        index = mesh.get_bone_index(bone)
        if index < 0:
            raise RuntimeError(f"Stock vehicle {actor.get_name()} has no bone {bone}")
        point = u.Vector(0, 0, 0)
        while index >= 0:
            point = u.MathLibrary.transform_location(mesh.get_ref_pose_transform(index), point)
            parent = mesh.get_parent_bone(mesh.get_bone_name(index))
            index = mesh.get_bone_index(parent)
        return local_point(point)

    try:
        setups = movement.get_editor_property("wheel_setups")
    except Exception as error:
        if "Failed to find property 'wheel_setups'" not in str(error):
            raise
        setups = []
    wheels = []
    for setup in setups:
        bone = setup.get_editor_property("bone_name")
        radius = u.get_default_object(setup.get_editor_property("wheel_class")).get_editor_property("wheel_radius") / 100
        if 0.15 <= radius <= 0.85:
            wheels.append({"bone": str(bone), "center_local_m": wheel_center(bone), "radius_m": radius})
    if len(wheels) < 4:
        # Cooked City Sample retains the rendered wheel bones and imported tire envelope.
        corners = {}
        wheel_names = []
        for index in range(mesh.get_num_bones()):
            bone = mesh.get_bone_name(index)
            name = str(bone)
            if not re.search(r"wheel|tire|tyre", name, flags=re.IGNORECASE):
                continue
            wheel_names.append(name)
            x, y, z = wheel_center(bone)
            front, side = x - body_center[0], y - body_center[1]
            radius = z - tire_plane
            if not (abs(front) >= 0.18 * dimensions[0] and abs(side) >= 0.24 * dimensions[1]
                    and 0.15 <= radius <= 0.85):
                continue
            key = (front > 0, side > 0)
            pivot = bool(re.search(r"turn|steer|pivot|hub", name, flags=re.IGNORECASE))
            rank = (pivot, math.hypot(front, side))
            candidate = {"bone": name, "center_local_m": [x, y, z], "radius_m": radius}
            if key not in corners or rank < corners[key][0]:
                corners[key] = (rank, candidate)
        wheels = [wheel for _, wheel in corners.values()]
        if len(wheels) != 4:
            raise RuntimeError(f"Cannot recover original wheel contacts for {actor.get_name()}: {wheel_names}")
    if len(wheels) < 4:
        raise RuntimeError(f"Stock vehicle {actor.get_name()} lacks four original wheel contacts")
    return {"wheel_geometry": wheels, "body_center_local_m": body_center, "dimensions_m": dimensions,
            "body_bounds_source": bounds_source}


def road_pose(xy, yaw, wheels, ground):
    flat = u.Rotator(yaw=yaw)
    local = [wheel["center_local_m"] for wheel in wheels]
    xy_offsets = [pose_offset(point, flat) for point in local]
    samples = [ground(xy[0] + delta[0], xy[1] + delta[1]) + center[2] - wheel["radius_m"]
               for delta, center, wheel in zip(xy_offsets, local, wheels)]
    count = len(local)
    means = [sum(axis) / count for axis in zip(*local)]
    dx = [point[0] - means[0] for point in local]
    dy = [point[1] - means[1] for point in local]
    xx, yy, xy2 = sum(t*t for t in dx), sum(t*t for t in dy), sum(a*b for a,b in zip(dx,dy))
    det = xx*yy - xy2*xy2
    if det <= 1e-5:
        raise RuntimeError("Native wheel geometry does not define a road plane")
    xz = sum(a*b for a,b in zip(dx,samples))
    yz = sum(a*b for a,b in zip(dy,samples))
    slope_x = (xz*yy - yz*xy2) / det
    slope_y = (yz*xx - xz*xy2) / det
    pitch, roll = -math.degrees(math.atan(slope_x)), math.degrees(math.atan(slope_y))
    rotation = u.Rotator(pitch=pitch, yaw=yaw, roll=roll)
    offsets = [pose_offset(point, rotation) for point in local]
    z_targets = [ground(xy[0]+delta[0], xy[1]+delta[1]) - delta[2] - wheel["radius_m"]
                 for delta, wheel in zip(offsets, wheels)]
    z = sum(z_targets) / count - 0.012
    gap = [value - z for value in z_targets]
    if max(map(abs, gap)) > 0.10 or abs(roll) > 5.0 or abs(pitch) > 7.0:
        raise RuntimeError(f"Uneven native road at {xy}: wheel contact {gap}, pitch {pitch:.2f}, roll {roll:.2f}")
    return [*xy, z], rotation


def stock_vehicle(world, pattern, lane):
    registry = u.AssetRegistryHelpers.get_asset_registry()
    names = set()
    for asset in registry.get_all_assets(True):
        name = str(asset.asset_name).removesuffix("_C")
        if re.fullmatch(pattern, name, re.IGNORECASE):
            names.add(str(asset.package_name) + "." + name + "_C")
    for source in sorted(names, key=lambda s: ("sandbox" not in s.lower(), s)):
        native = u.load_class(None, source)
        if native is None or not isinstance(u.get_default_object(native), u.Actor):
            continue
        before = {a.get_name() for a in u.GameplayStatics.get_all_actors_of_class(world, native)}
        player = u.GameplayStatics.get_player_controller(world, 0)
        u.SystemLibrary.execute_console_command(world, "EnableCheats", player)
        u.SystemLibrary.execute_console_command(world, "Summon " + native.get_path_name(), player)
        added = [a for a in u.GameplayStatics.get_all_actors_of_class(world, native) if a.get_name() not in before]
        if len(added) == 1:
            actor = added[0]
            if actor.get_class().get_path_name() != source:
                raise RuntimeError("Unexpected vehicle class from the City Sample registry")
            actor.set_actor_location(lane, False, True)
            return actor
        if added:
            raise RuntimeError("Ambiguous stock vehicle identity")
    raise RuntimeError(f"No available stock vehicle matching {pattern}: {sorted(names)[:8]}")


def run(request_path):
    req = json.loads(Path(request_path).read_text())
    try:
        world = u.find_object(None, "/Game/Map/Big_City_LVL.Big_City_LVL")
        actors = {actor.get_name(): actor for actor in u.GameplayStatics.get_all_actors_of_class(world, u.Actor)}
        origin = req["origin"]
        cfg = req["site"]

        def ue(point):
            return u.Vector(origin[0] + 100 * point[0], origin[1] + 100 * point[1], origin[2] - 100 * point[2])

        def ned(pos):
            return [(pos.x - origin[0]) / 100, (pos.y - origin[1]) / 100, (origin[2] - pos.z) / 100]

        vehicles = {name: actors[name] for name in req["vehicles"]}
        if req["initialize"]:
            # Prefer distinct existing vehicles, then try the original packaged classes.
            for pattern, lane in zip(cfg["stock_vehicle_name_patterns"], req["lanes"], strict=True):
                choices = []
                for name, actor in actors.items():
                    cls = actor.get_class().get_name().removesuffix("_C")
                    if name in vehicles or not re.fullmatch(pattern, cls, re.IGNORECASE):
                        continue
                    if not actor.get_actor_enable_collision():
                        continue
                    choices.append((math.dist(ned(actor.get_actor_location()), lane), name))
                actor = actors[min(choices)[1]] if choices else stock_vehicle(world, pattern, ue(lane))
                vehicles[actor.get_name()] = actor
        pawns = u.GameplayStatics.get_all_actors_of_class(world, u.Pawn)
        camera_pawns = [actor for actor in pawns if not isinstance(actor, u.WheeledVehiclePawn)
                        and not actor.get_class().get_path_name().startswith("/Game/Vehicle/")]
        ground_ignored = list(pawns) + list(vehicles.values())

        def native_hit(a, b, ignore, trace_complex=True):
            hit = u.SystemLibrary.line_trace_single(world, ue(a), ue(b), u.TraceTypeQuery.ECC_VISIBILITY,
                                                     trace_complex, ignore, u.DrawDebugTrace.NONE, False)
            if hit:
                row = hit.to_dict()
                actor = row.get("hit_actor")
                return {"actor": actor.get_name() if actor else None, "point_ned_m": ned(row["impact_point"])}

        def ground(x, y):
            nominal = cfg["ground_z_ned_m"]
            hit = native_hit([x, y, nominal - 1.2], [x, y, nominal + 2.5], ground_ignored)
            if hit is None or abs(hit["point_ned_m"][2] - nominal) > 0.65:
                raise RuntimeError(f"No continuous native road surface at {[x, y]}: {hit}")
            return hit["point_ned_m"][2]

        def view_hit(eye, target):
            direction = [b - a for a, b in zip(eye, target)]
            distance = math.hypot(*direction)
            end = [point + 0.85 * axis / distance for point, axis in zip(target, direction)]
            hits = [hit for mode in (True, False) if (hit := native_hit(eye, end, camera_pawns, mode))]
            return min(hits, key=lambda hit: math.dist(eye, hit["point_ned_m"]), default=None)

        def descent_clearance(points):
            for a, b in zip(points, points[1:]):
                if math.dist(a, b) < 0.005:
                    continue
                hit = u.SystemLibrary.sphere_trace_single_by_profile(world, ue(a), ue(b), 60.0, "Pawn", False,
                                                                       camera_pawns, u.DrawDebugTrace.NONE, False)
                if not hit:
                    hit = u.SystemLibrary.sphere_trace_single(world, ue(a), ue(b), 60.0, u.TraceTypeQuery.ECC_VISIBILITY,
                                                               True, camera_pawns, u.DrawDebugTrace.NONE, False)
                if hit:
                    hit_data = hit.to_dict()
                    actor = hit_data.get("hit_actor")
                    return {"clear": False, "actor": actor.get_name() if actor else None,
                            "point_ned_m": ned(hit_data["impact_point"])}
            return {"clear": True}

        bridge = cfg["structure_center_ned_m"]
        roof_hit = native_hit([bridge[0], bridge[1], bridge[2] - 20.0], [bridge[0], bridge[1], bridge[2] + 8.0],
                              ground_ignored)
        if not roof_hit or roof_hit["point_ned_m"][2] > cfg["ground_z_ned_m"] - 2.0:
            raise RuntimeError("No original bridge surface was registered above the lane")
        roof = roof_hit["point_ned_m"]
        readings = {}
        yaw = req["heading_deg"]
        rad = math.radians(yaw)
        axis = (math.cos(rad), math.sin(rad))
        rigs = {name: neutral_rig(actor) if req["initialize"] else req["vehicles"][name]["native_rig"]
                for name, actor in vehicles.items()}

        def native_body(position, rotation, rig):
            return [a + b for a, b in zip(position, pose_offset(rig["body_center_local_m"], rotation))]

        def box_hit(a, b, size, rotation, ignored):
            if math.dist(a, b) < 1e-4:
                b = [b[0] + 0.03 * axis[0], b[1] + 0.03 * axis[1], b[2]]
            half = u.Vector(size[0] * 50 - 2, size[1] * 50 - 2, size[2] * 50 - 8)
            return (u.SystemLibrary.box_trace_single_by_profile(world, ue(a), ue(b), half, rotation,
                        "Vehicle", False, ignored, u.DrawDebugTrace.NONE, False)
                    or u.SystemLibrary.box_trace_single(world, ue(a), ue(b), half, rotation,
                        u.TraceTypeQuery.ECC_VISIBILITY, True, ignored, u.DrawDebugTrace.NONE, False))

        if req["initialize"]:
            planned_starts = None
            errors = []
            for shift in cfg.get("lane_shift_candidates_m", [0.0]):
                starts = []
                try:
                    for (name, actor), lane in zip(vehicles.items(), req["lanes"], strict=True):
                        rig = rigs[name]
                        start_xy = [lane[0] - shift*axis[1], lane[1] + shift*axis[0]]
                        intervals = math.ceil(cfg["drive_distance_m"] / 1.8)
                        previous = None
                        for index in range(intervals + 1):
                            distance = cfg["drive_distance_m"] * index / intervals
                            xy = [a + distance*b for a,b in zip(start_xy,axis)]
                            position, rotation = road_pose(xy, yaw, rig["wheel_geometry"], ground)
                            center = native_body(position, rotation, rig)
                            if box_hit(previous if previous is not None else center, center, rig["dimensions_m"], rotation, camera_pawns + list(vehicles.values())):
                                raise RuntimeError(f"original vehicle lane is occupied at {position}")
                            previous = center
                            if index == 0:
                                starts.append((position, rotation))
                except RuntimeError as error:
                    errors.append(f"shift {shift}: {error}")
                    continue
                planned_starts = starts
                break
            if planned_starts is None:
                raise RuntimeError(f"No clear pair of native vehicle lanes: {errors}")
            for actor, (position, rotation) in zip(vehicles.values(), planned_starts, strict=True):
                actor.set_actor_location_and_rotation(ue(position), rotation, False, True)

        for name, actor in vehicles.items():
            rig = rigs[name]
            wheels = rig["wheel_geometry"]
            length, width, height = rig["dimensions_m"]
            location = ned(actor.get_actor_location())
            current_rotation = actor.get_actor_rotation()
            ds = req["advances_m"].get(name, 0.0)
            xy = [location[0]+ds*axis[0], location[1]+ds*axis[1]]
            pose_goal, rotation = road_pose(xy, yaw, wheels, ground)
            center_start = native_body(location, current_rotation, rig)
            center_goal = native_body(pose_goal, rotation, rig)
            impact = box_hit(center_start, center_goal, rig["dimensions_m"], rotation, camera_pawns + [actor])
            if not impact:
                # The measured full-body sweeps above authorize this fixed-step pose.
                # The stock Chaos root hull includes suspension clearance under the wheels.
                actor.set_actor_location_and_rotation(ue(pose_goal), rotation, False, True)
            observed = ned(actor.get_actor_location())
            actual = actor.get_actor_rotation()
            angle_error = max(abs((getattr(actual, field) - getattr(rotation, field) + 180) % 360 - 180)
                              for field in ("pitch", "yaw", "roll"))
            position_error = math.dist(observed, pose_goal)
            advance = sum((actual_position - previous) * direction
                          for actual_position, previous, direction in zip(observed, location, axis))
            center = native_body(observed, actual, rig)
            support = []
            for wheel in wheels:
                delta = pose_offset(wheel["center_local_m"], actual)
                x, y, z = (a + b for a, b in zip(observed, delta))
                tire = z + wheel["radius_m"]
                support.append({"bone":wheel["bone"], "tire_ground_z_ned_m":tire, "road_z_ned_m":ground(x,y)})
            corners = [[value + delta for value, delta in zip(center, pose_offset(
                        [s * d / 2 for s, d in zip((sx,sy,sz),rig["dimensions_m"])], actual))]
                       for sx in (-1, 1) for sy in (-1, 1) for sz in (-1, 1)]
            top = min(corner[2] for corner in corners) - 0.08
            overhead = []
            for longitudinal in (-0.42, 0.0, 0.42):
                for lateral in (-0.35, 0.0, 0.35):
                    x, y, _ = [a + b for a, b in zip(center, pose_offset([longitudinal * length, lateral * width, 0.0], actual))]
                    hit = native_hit([x, y, top], [x, y, top - 13.0], ground_ignored)
                    if hit:
                        overhead.append(hit)
            rays = {}
            for drone, eye in req["eyes"].items():
                rays[drone] = [view_hit(eye, [center[0], center[1], center[2] + dz * height])
                               for dz in (-0.23, 0.0, 0.23)]
            obstruction = None
            if impact:
                hit = impact.to_dict()
                obstacle = hit.get("hit_actor")
                normal = hit["impact_normal"]
                obstruction = {"actor": obstacle.get_name() if obstacle else None,
                               "point_ned_m": ned(hit["impact_point"]), "normal_ned": [normal.x, normal.y, -normal.z]}
            readings[name] = {
                "name": name, "asset": actor.get_class().get_path_name(), "center_ned_m": center, "root_ned_m": observed,
                "length_m": length, "width_m": width, "height_m": height, "body_corners_ned_m":corners,
                "yaw_deg": actual.yaw, "pitch_deg": actual.pitch, "roll_deg": actual.roll,
                "identity_readback": not req["vehicles"] or actor.get_class().get_path_name() == req["vehicles"][name]["asset"],
                "body_sweep_blocked": bool(impact) or position_error > 0.012 or angle_error > 0.35,
                "body_sweep_hit": obstruction, "road_pose_error_deg": angle_error, "road_pose_error_m": position_error,
                "requested_advance_m": ds, "actual_advance_m": advance,
                "grounded": all(abs(c["tire_ground_z_ned_m"]-c["road_z_ned_m"]) <= 0.10 for c in support),
                "wheel_contacts": support, "native_rig": rig, "sight_rays": rays, "overhead_structure_hits": overhead,
            }
        bridge_profile = None
        if req["initialize"] and "roof_entry_m" in cfg:
            entry, exit = cfg["roof_entry_m"], cfg["roof_exit_m"]
            across = (-axis[1], axis[0])
            lanes = [(row["center_ned_m"][0] - bridge[0]) * across[0]
                     + (row["center_ned_m"][1] - bridge[1]) * across[1] for row in readings.values()]
            offsets = sorted({round(offset + gap, 2) for offset in lanes for gap in (-3.5, 0.0, 3.5)})
            samples = []
            for i in range(math.ceil(exit - entry) + 1):
                forward = min(entry + i, exit)
                for lateral in offsets:
                    x, y = [bridge[j] + forward * axis[j] + lateral * across[j] for j in (0, 1)]
                    hit = native_hit([x, y, roof[2] - 18.0], [x, y, cfg["ground_z_ned_m"] - 2.0], ground_ignored)
                    if hit and hit["actor"] and abs(hit["point_ned_m"][2] - roof[2]) <= 2.5:
                        samples.append(hit)
            if not samples:
                raise RuntimeError("No original bridge surface was measured under the overflight lanes")
            bridge_profile = {
                "highest_z_ned_m": min(hit["point_ned_m"][2] for hit in samples),
                "actors": sorted({hit["actor"] for hit in samples}),
                "sample_count": len(samples),
            }
        result = {"stamp": req["stamp"], "vehicles": readings, "roof_ned_m": roof,
                  "bridge_profile": bridge_profile,
                  "descent_clearance": {name: descent_clearance(points) for name, points in req.get("descents", {}).items()},
                  "ground": {name: native_hit(point, [point[0], point[1], point[2] + 50.0], camera_pawns)
                             for name, point in req["drones"].items()}}
    except Exception:
        result = {"stamp": req["stamp"], "error": traceback.format_exc()}
    output = Path(req["response"])
    tmp = output.with_suffix(".tmp")
    tmp.write_text(json.dumps(result))
    tmp.replace(output)
"""


class NativeVehicles:
    def __init__(self, client, work, origin, config):
        self.client = client
        self.work = work
        self.origin = origin
        self.config = config
        self.poses = {}
        self.script = work / "native_vehicles.py"
        request = work / "native_vehicles_request.json"
        self.response = work / "native_vehicles_state.json"
        self.request_path = request
        self.script.write_text(UE_VEHICLES + f"\nrun({str(request)!r})\n")

    def spawn(self, lanes, heading_deg):
        self.heading_deg = heading_deg
        self.lanes = lanes
        state = self.measure({}, {}, {}, initialize=True)
        if len(state["vehicles"]) != 2:
            raise RuntimeError("The scene must contain two distinct stock vehicles")
        for name, row in state["vehicles"].items():
            if not 3.0 <= row["length_m"] <= 15.0 or not 1.2 <= row["width_m"] <= 3.4:
                raise RuntimeError(f"The original vehicle has no plausible rendered body bounds: {row}")
            self.poses[name] = {"name": name, "asset": row["asset"], "length_m": row["length_m"]}
            self.poses[name]["native_rig"] = row["native_rig"]
        return state

    def measure(self, advances, eyes, drones, *, initialize=False, descents=None):
        stamp = time.monotonic_ns()
        request = {
            "stamp": stamp, "origin": self.origin, "site": self.config, "vehicles": self.poses, "advances_m": advances,
            "eyes": eyes, "drones": drones, "descents": descents or {}, "initialize": initialize, "heading_deg": self.heading_deg,
            "response": str(self.response), "lanes": self.lanes,
        }
        self.request_path.write_text(json.dumps(request), encoding="utf-8")
        if not self.client.simRunConsoleCommand(f'py "{self.script}"'):
            raise RuntimeError("City Sample rejected the native vehicle query")
        deadline = time.monotonic() + 45.0
        while time.monotonic() < deadline:
            if self.response.exists():
                result = json.loads(self.response.read_text())
                if result["stamp"] == stamp:
                    if "error" in result:
                        raise RuntimeError(result["error"])
                    return result
            time.sleep(0.02)
        raise TimeoutError("City Sample native vehicle query timed out")
