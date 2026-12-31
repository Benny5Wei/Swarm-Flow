"""Native City Sample cooperative search for a person beside the sidewalk."""
from __future__ import annotations

import argparse
import itertools
import json
import math
from pathlib import Path
import sys
import time

import cv2
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[2]))
from cofly_l2_6_hold_and_orbit.city_scene import CityFleet, owned_city
from cofly_l3_4_interrupt_resume.native_patrol_capture import DemoVideo, write_json
from cofly_l3_1_high_low_search.evaluator import projection

STEP = 0.1
WATCH = ("Drone1", "Drone2")
SEARCH = "Drone3"
CHECK = "Drone4"


class CitySearch:
    def __init__(self, task):
        self.task = task
        self.config = task["city_search"]
        self.phase = "search"
        self.stamp = None
        self.report = None
        self.since = None
        self.verify_s = self.hold_s = 0.0
        self.safety = self.overwatch = self.start = True
        self.trajectory_milestones = {}
        self.min_sep = math.inf

    def observe(self, frame):
        stamp = frame["simulation_timestamp_ns"]
        people, rows = frame["person"], frame["agents"]
        points = {n: a["position_world_ned_m"] for n, a in rows.items()}
        if self.stamp is not None:
            self.safety &= 0 < (stamp - self.stamp) / 1e9 <= self.task["criteria"]["max_sample_gap_s"]
        for name, row in rows.items():
            self.safety &= not row["collision"] and row["ground_clearance_m"] >= self.task["criteria"]["min_agl_m"]
            self.safety &= row["camera"]["simulation_timestamp_ns"] == stamp
        for a, b in itertools.combinations(points.values(), 2):
            self.min_sep = min(self.min_sep, math.dist(a, b))
            vertical = abs(a[2] - b[2])
            lateral = math.dist(a[:2], b[:2])
            self.safety &= self.min_sep >= self.task["criteria"]["min_separation_m"]
            if vertical >= self.task["criteria"]["downwash_z_same_layer_m"]:
                self.safety &= vertical >= self.task["criteria"]["downwash_h_dw_m"] or lateral >= self.task["criteria"]["downwash_r_dw_m"]

        if self.stamp is None:
            self.start &= all(math.dist(points[n], self.config["staging"][n]) <= 0.65 and rows[n]["camera"]["search_area_framed"]
                              and math.hypot(*rows[n]["velocity_world_ned_mps"]) <= 0.45 for n in rows)
            if self.start:
                self.trajectory_milestones["initial_staging"] = frame["t_s"]
        self.stamp = stamp
        self.overwatch &= all(math.dist(self.config["staging"][n], points[n]) <= 1.5
                              and rows[n]["camera"]["search_area_framed"] for n in WATCH)
        if self.phase == "search" and rows[SEARCH]["camera"]["person_visible"]:
            if math.dist(points[SEARCH], self.config["staging"][SEARCH]) >= 6.0:
                self.report = points[SEARCH]
                self.phase = "vacate"
                self.trajectory_milestones["search_report"] = frame["t_s"]
        elif self.phase == "vacate":
            if math.dist(points[SEARCH], self.report) >= 5.0 and math.dist(points[SEARCH], people["center_ned_m"]) >= 7.0:
                self.phase = "inspect"
                self.trajectory_milestones["search_sector_clear"] = frame["t_s"]
        elif self.phase == "inspect":
            close = (rows[CHECK]["camera"]["person_visible"] and rows[CHECK]["camera"]["person_height_px"] >= 35
                     and math.dist(points[CHECK], people["center_ned_m"]) <= 8.0
                     and rows[CHECK]["ground_clearance_m"] <= 7.0
                     and math.hypot(*rows[CHECK]["velocity_world_ned_mps"]) <= 0.45)
            if close:
                self.since = stamp if self.since is None else self.since
                self.verify_s = (stamp - self.since) / 1e9
                if self.verify_s >= 1.0:
                    self.phase = "meet"
                    self.since = None
                    self.trajectory_milestones["low_altitude_person_verified"] = frame["t_s"]
            else:
                self.since = None
        elif self.phase == "meet":
            together = all(any(math.dist(points[name], points[watcher]) <= 6.0 and abs(points[name][2] - points[watcher][2]) <= 1.2
                               for watcher in WATCH) for name in (SEARCH, CHECK))
            stable = all(math.hypot(*row["velocity_world_ned_mps"]) <= 0.45 for row in rows.values())
            if together and stable:
                self.since = stamp if self.since is None else self.since
                self.hold_s = (stamp - self.since) / 1e9
                if self.hold_s >= 1.5:
                    self.trajectory_milestones.setdefault("post_confirmation_meeting", frame["t_s"])
            else:
                self.since = None
                self.hold_s = 0.0

    def result(self):
        checks = {"initial_clear_search_area": bool(self.start), "high_overwatch_continuous": bool(self.overwatch),
                  "search_handoff": "search_sector_clear" in self.trajectory_milestones,
                  "low_altitude_visual_confirmation": self.verify_s >= 1.0,
                  "post_confirmation_meeting": self.hold_s >= 1.5, "continuous_flight_safety": bool(self.safety)}
        return {"task_id": self.task["task_id"], "success": all(checks.values()), "checks": checks,
                "verification_s": self.verify_s, "meeting_hold_s": self.hold_s, "minimum_separation_m": self.min_sep,
                "milestones": self.trajectory_milestones}


def evaluate(task, trajectory):
    scorer = CitySearch(task)
    for frame in trajectory["frames"]:
        scorer.observe(frame)
    return scorer.result()


UE_PERSON = r"""
import json, math
from pathlib import Path
import traceback
import unreal as u

PERSON_ASSETS = {"BP_CrowdCharacter", "BP_CrowdCharacter_Sandbox", "BP_CitySamplePlayerCharacter"}
PERSON_CLASSES = {name+"_C" for name in PERSON_ASSETS}


def pedestrian_mesh(actor):
    return next((component for component in actor.get_components_by_class(u.SkeletalMeshComponent)
                if component.get_skeletal_mesh_asset() is not None),None)


def place_native_person(world, native, location, inventory):
    begin = getattr(u.GameplayStatics,"begin_deferred_actor_spawn_from_class",None)
    finish = getattr(u.GameplayStatics,"finish_spawning_actor",None)
    if begin is not None and finish is not None:
        inventory["placement_api"] = "GameplayStatics deferred spawn"
        transform = u.Transform(location=location)
        actor = begin(world,native,transform,u.SpawnActorCollisionHandlingMethod.DONT_SPAWN_IF_COLLIDING)
        if actor is not None:
            return finish(actor,transform)

    # The packaged City build exposes the runtime console even without AI Blueprint helpers.
    inventory["placement_api"] = "native class console summon"
    before = {a.get_name() for a in u.GameplayStatics.get_all_actors_of_class(world,native)}
    player = u.GameplayStatics.get_player_controller(world,0)
    u.SystemLibrary.execute_console_command(world,"EnableCheats",player)
    u.SystemLibrary.execute_console_command(world,"Summon "+native.get_path_name(),player)
    new = [a for a in u.GameplayStatics.get_all_actors_of_class(world,native) if a.get_name() not in before]
    inventory["console_created_actors"] = [a.get_name() for a in new]
    if len(new) != 1:
        return None
    actor, = new
    actor.set_actor_location(location,False,True)
    actual = actor.get_actor_location()
    if math.dist((actual.x,actual.y,actual.z),(location.x,location.y,location.z)) > 45.0:
        raise RuntimeError("Native pedestrian did not reach its registered sidewalk position")
    return actor


def select_person(world, people, req, ue, ned, inventory):
    target = req["person_spawn_ned_m"]
    nearby = []
    for actor in people.values():
        if actor.get_class().get_name() in PERSON_CLASSES:
            pos = ned(actor.get_actor_location())
            distance = math.dist(pos[:2],target[:2])
            if distance <= 2.0 and abs(pos[2]-target[2]) <= 1.5 and pedestrian_mesh(actor) is not None:
                nearby.append((distance,actor.get_name(),actor))
    if nearby:
        _,_,actor = min(nearby)
        return actor,"existing_native_actor"

    registry = u.AssetRegistryHelpers.get_asset_registry()
    class_paths = set()
    related = set()
    for asset in registry.get_all_assets(True):
        name = str(asset.asset_name)
        package = str(asset.package_name)
        if name in PERSON_ASSETS or name in PERSON_CLASSES:
            class_paths.add(package+"."+(name if name in PERSON_CLASSES else name+"_C"))
        elif any(word in name.lower() for word in ("crowd", "pedestrian", "character")) and name.startswith("BP_"):
            related.add(package+"."+name)
    inventory["source_class_paths"] = sorted(class_paths)
    inventory["related_packaged_blueprints"] = sorted(related)
    inventory["loaded_mass_spawners"] = sorted(a.get_class().get_path_name() for a in people.values()
                                                if "MassCrowdSpawner" in a.get_class().get_name())

    for path in sorted(class_paths, key=lambda p: ("BP_CitySamplePlayerCharacter" not in p, p)):
        native = u.load_class(None,path)
        if native is None or not isinstance(u.get_default_object(native),u.Pawn):
            continue
        actor = place_native_person(world,native,ue(target),inventory)
        if actor is not None:
            inventory["native_spawn_class"] = actor.get_class().get_path_name()
            return actor,"original_packaged_blueprint"
    raise RuntimeError("No loaded or spawnable native pedestrian was found for this sidewalk")


def main(path):
    req = json.loads(Path(path).read_text())
    inventory = {}
    try:
        world = u.find_object(None, "/Game/Map/Big_City_LVL.Big_City_LVL")
        people = {a.get_name(): a for a in u.GameplayStatics.get_all_actors_of_class(world, u.Actor)}
        drones = [people[n] for n in req["starts"] if n in people]
        origin = req["origin"]

        def ue(p):
            return u.Vector(origin[0]+100*p[0], origin[1]+100*p[1], origin[2]-100*p[2])

        def ned(p):
            return [(p.x-origin[0])/100, (p.y-origin[1])/100, (origin[2]-p.z)/100]

        if req["initialize"]:
            if req["person"]:
                actor, source = people[req["person"]], "original_packaged_blueprint"
            else:
                actor, source = select_person(world, people, req, ue, ned, inventory)
            inventory["source"] = source
            inventory["actor_class"] = actor.get_class().get_path_name()
            inventory["actor_pose_ned_m"] = ned(actor.get_actor_location())
            if pedestrian_mesh(actor) is None:
                inventory["loading_actor"] = actor.get_name()
                raise RuntimeError("Native pedestrian has no active skeletal asset")
            if math.dist(inventory["actor_pose_ned_m"], req["person_spawn_ned_m"]) > 2.5:
                raise RuntimeError("Native pedestrian moved outside the surveyed sidewalk")
            controller = actor.get_controller() if isinstance(actor,u.Pawn) else None
            if controller is not None:
                controller.unpossess()
            actor.set_actor_tick_enabled(False)
        else:
            actor = people[req["person"]]

        def hit(a, b, radius=0.0):
            args = (u.TraceTypeQuery.ECC_VISIBILITY, True, drones, u.DrawDebugTrace.NONE, False)
            value = u.SystemLibrary.sphere_trace_single(world, ue(a), ue(b), radius*100, *args) if radius else (
                u.SystemLibrary.line_trace_single(world, ue(a), ue(b), *args))
            if value:
                row = value.to_dict()
                return row["hit_actor"].get_name(), ned(row["impact_point"])

        center_ue, extent = actor.get_actor_bounds(False)
        center = ned(center_ue)
        def sight(eye, target):
            visible_hit = hit(eye, target)
            if visible_hit is not None:
                return visible_hit
            # City Sample characters can ignore Visibility. Only an unobstructed
            # ray may then query the actor's native Pawn collision capsule.
            contact = u.SystemLibrary.line_trace_single_by_profile(
                world, ue(eye), ue(target), "Pawn", False, drones, u.DrawDebugTrace.NONE, False
            )
            if contact:
                row = contact.to_dict()
                return row["hit_actor"].get_name(), ned(row["impact_point"])

        people_rays = {n: [sight(eye, [center[0], center[1], center[2]+shift]) for shift in (-0.34, 0.0, 0.34)]
                       for n, eye in req["eyes"].items()}
        ground = {n: hit(p, [p[0], p[1], p[2]+40.0]) for n,p in req["agents"].items()}
        paths = {}
        if req["initialize"]:
            paths = {n: [hit(a,b,0.75) for a,b in zip(line,line[1:])] for n,line in req["paths"].items()}
        result = {"stamp": req["stamp"], "person": {"name": actor.get_name(), "center_ned_m": center,
                  "height_m": 2.0*extent.z/100}, "rays": people_rays, "ground": ground, "paths": paths}
    except Exception:
        result = {"stamp": req["stamp"], "error": traceback.format_exc()}
    if req["initialize"]:
        result["native_person_inventory"] = inventory
    output = Path(req["result"])
    temp = output.with_suffix(".tmp")
    temp.write_text(json.dumps(result))
    temp.replace(output)
"""


class NativePerson:
    def __init__(self, client, work, origin, config):
        self.client, self.origin, self.config = client, origin, config
        paths = [work / name for name in ("person-request.json", "person-probe.py", "person-response.json")]
        self.request, script, self.response = paths
        script.write_text(UE_PERSON + f"\nmain({str(self.request)!r})\n")
        self.command = f'py "{script}"'
        self.person = None

    def read(self, eyes, agents, *, initialize=False):
        stamp = time.monotonic_ns()
        self.request.write_text(json.dumps({"origin": self.origin, "person": self.person,
                                           "person_spawn_ned_m": self.config["person_spawn_ned_m"],
                                           "starts": self.config["staging"], "paths": self.config["paths"],
                                           "eyes": eyes, "agents": agents, "initialize": initialize, "stamp": stamp,
                                           "result": str(self.response)}))
        if not self.client.simRunConsoleCommand(self.command):
            raise RuntimeError("City Sample rejected the person survey")
        deadline = time.monotonic() + 45.0
        while time.monotonic() < deadline:
            if self.response.exists():
                state = json.loads(self.response.read_text())
                if state["stamp"] == stamp:
                    if "error" in state and not initialize:
                        raise RuntimeError(state["error"])
                    if "person" in state:
                        self.person = state["person"]["name"]
                    return state
            time.sleep(0.02)
        raise TimeoutError("City Sample person survey timed out")


def optics(rows, scene, area):
    person = scene["person"]
    x, y, z = person["center_ned_m"]
    for name, row in rows.items():
        camera = row["camera"]
        w, h = camera["size_px"]
        def project(point):
            return projection(point, camera["position_world_ned_m"], camera["quaternion_xyzw"], camera["hfov_deg"], w / h)
        around = [project(area), project([area[0]-3, area[1], area[2]]), project([area[0]+3, area[1], area[2]])]
        camera["search_area_framed"] = all(point["in_frame"] for point in around)
        head, foot = project([x, y, z-0.5*person["height_m"]]), project([x, y, z+0.5*person["height_m"]])
        camera["person_height_px"] = h * abs(head["v"]-foot["v"]) if head["in_frame"] and foot["in_frame"] else 0.0
        hits = sum(ray is not None and ray[0] == person["name"] for ray in scene["rays"][name])
        camera["person_visible"] = bool(hits >= 2 and camera["person_height_px"] >= 18)
        floor = scene["ground"][name]
        row["ground_clearance_m"] = floor[1][2] - row["position_world_ned_m"][2] if floor else 0.0


def command(fleet, rows, goals, focus):
    yaws, pitches = {}, {}
    for name, row in rows.items():
        dx, dy, dz = np.asarray(focus[name]) - row["position_world_ned_m"]
        yaws[name] = math.degrees(math.atan2(dy, dx))
        pitches[name] = round(-math.degrees(math.atan2(dz, math.hypot(dx, dy))), 1)
    fleet.set_pitches(pitches)
    fleet.command(rows, goals, yaws, goals, STEP, maximum_speed=3.4)


def record(client, origin, task, work, output):
    config = task["city_search"]
    area, staging = config["search_area_ned_m"], config["staging"]
    native = NativePerson(client, work, origin, config)
    preflight = native.read({}, staging, initialize=True)
    # City Sample assigns crowd meshes asynchronously. Advance the same actor
    # before takeoff and require the actual skeletal asset to become available.
    initial_inventory = preflight.get("native_person_inventory", {})
    for _ in range(15):
        pending = preflight.get("native_person_inventory", {}).get("loading_actor")
        if not pending:
            break
        native.person = pending
        client.simContinueForTime(STEP)
        preflight = native.read({}, staging, initialize=True)
    if initial_inventory.get("loading_actor"):
        preflight["placement"] = initial_inventory
    write_json(output / "scene.json", preflight)
    if "error" in preflight:
        raise RuntimeError(f"Native person probe failed; see {output / 'scene.json'}\n{preflight['error']}")
    if any(hit is not None for line in preflight["paths"].values() for hit in line):
        raise RuntimeError(f"Native air corridor obstructed; see {output / 'scene.json'}")
    if not 1.25 <= preflight["person"]["height_m"] <= 2.3:
        raise RuntimeError("Native pedestrian has invalid measured bounds")
    fleet = CityFleet(client, staging, config["overview"], -24.0, 75.0)
    scorer = CitySearch(task)
    points = {name: np.asarray(pos) for name, pos in staging.items()}
    stable_samples = 0
    for _ in range(math.ceil(18 / STEP)):
        _, rows = fleet.observations()
        settled = all(
            math.dist(row["position_world_ned_m"], staging[name]) <= 0.24
            and math.hypot(*row["velocity_world_ned_mps"]) <= 0.18
            for name, row in rows.items()
        )
        stable_samples = stable_samples + 1 if settled else 0
        if stable_samples * STEP >= 0.5:
            break
        command(fleet, rows, points, dict.fromkeys(rows, area))
    else:
        raise RuntimeError("The four drones did not settle at their surveyed search viewpoints")
    payload = {"frames": []}
    video = DemoVideo(output / "demo_video.mp4")
    zero = None
    stopped_search = 0

    try:
        for index in range(650):
            stamp, rows = fleet.observations()
            zero = stamp if zero is None else zero
            now = (stamp - zero) / 1e9
            bgr = {name: cv2.cvtColor(image, cv2.COLOR_RGB2BGR) for name,image in fleet.images(stamp, rows).items()}
            eyes = {name: row["camera"]["position_world_ned_m"] for name, row in rows.items()}
            scene = native.read(eyes, {name: row["position_world_ned_m"] for name,row in rows.items()})
            optics(rows, scene, area)
            frame = {"frame": index, "t_s": now, "simulation_timestamp_ns": stamp, "agents": rows, "person": scene["person"]}
            payload["frames"].append(frame)
            scorer.observe(frame)
            video.add(frame, bgr, "Cofly-S L3-1 Sidewalk search", scorer.phase)
            if index == 0:
                for name, image in bgr.items():
                    cv2.imwrite(str(output / f"first_{name}.png"), image)
            if scorer.result()["success"] or not scorer.safety or not scorer.start:
                break
            scout = rows[SEARCH]
            at_end = math.dist(scout["position_world_ned_m"], config["search_goal_ned_m"]) < 0.3
            stopped_search = stopped_search + 1 if scorer.phase == "search" and at_end else 0
            if stopped_search * STEP >= 3.0:
                write_json(output / "search_occlusion.json", scene)
                break
            goals = dict(points)
            focus = dict.fromkeys(rows, area)
            goals[SEARCH] = np.asarray(config["search_goal_ned_m"] if scorer.phase == "search" else config["vacate_goal_ned_m"])
            if scorer.phase == "inspect":
                goals[CHECK] = np.asarray(config["inspect_goal_ned_m"])
                focus[CHECK] = scene["person"]["center_ned_m"]
            if scorer.phase == "meet":
                for name in (SEARCH, CHECK):
                    goal = np.asarray(config["meet_slots"][name])
                    current = np.asarray(rows[name]["position_world_ned_m"])
                    goals[name] = np.r_[current[:2], goal[2]] if current[2] > goal[2] + 1.0 else goal
            command(fleet, rows, goals, focus)
    finally:
        video.close()
        write_json(output / "trajectory.json", payload)
        write_json(output / "metrics.json", scorer.result())
    if not scorer.result()["success"]:
        raise RuntimeError(f"Native City Sample search failed its observed checks; see {output / 'metrics.json'}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--spec", type=Path, default=HERE / "task_spec.json")
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--work-dir", type=Path, required=True)
    parser.add_argument("--port", type=int, required=True)
    parser.add_argument("--graphics-adapter", type=int, default=0)
    parser.add_argument("--startup-timeout", type=float, default=420.0)
    args = parser.parse_args()
    task = json.loads(args.spec.read_text())
    config = task["city_search"]
    args.output_dir.mkdir(parents=True, exist_ok=False)
    write_json(args.output_dir / "task_spec.json", task)
    with owned_city(args.work_dir.resolve(), task["names"], config["staging"], 25.0, config["search_area_ned_m"],
                    args.port, args.graphics_adapter, args.startup_timeout) as (client, origin):
        record(client, origin, task, args.work_dir.resolve(), args.output_dir)
