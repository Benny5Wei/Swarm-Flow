"""Run and score fixed-step patrols against native UnrealZoo scenery."""
import argparse
import json
import math
from pathlib import Path
import sys

import cv2
import numpy as np

from .native_capture import DemoVideo, NativeFleet, STEP, owned_scene, pitch_yaw, quat, write_json
from cofly_l2_7_dropout_takeover.motor_loss import observed_motor_loss, survey_landing_surface

NAMES = ("Drone1", "Drone2", "Drone3", "Drone4")
SWAP_GROUPS = (NAMES[:2], NAMES[2:])


def load_task_spec(path):
    return json.loads(Path(path).read_text())


def load_trajectory(path):
    with Path(path).open() as stream:
        return json.load(stream)


def load_registry_task(path):
    from .native_census import census_route

    task = load_task_spec(path)
    mission = task["mission"]
    routes = {"orbit":orbit_route,"swap":swap_route}
    positions, aims, _ = routes.get(mission["mode"],census_route)(task).steps[0]
    task["agents"] = {n:{"start":{"world_ned_m":p,"yaw_deg":pitch_yaw(p,aims[n])[1]}} for n,p in positions.items()}
    eye,look = mission["overview"]
    task["overview_camera"] = {"eye_ned_m":eye,"look_ned_m":look,"hfov_deg":92.0}
    task["camera_mount"] = {"pitch_deg":pitch_yaw(positions[task["names"][0]],aims[task["names"][0]])[0],"hfov_deg":92.0}
    return task


def lerp(a, b, amount):
    return (np.asarray(a) + amount * (np.asarray(b) - a)).tolist()


def visible(camera, point, margin=0.0):
    if not camera:
        return False
    point = np.asarray(point)
    delta = point - camera["position_world_ned_m"]
    q = np.asarray(camera["quaternion_xyzw"])
    axis = -q[:3]
    cross = 2.0*np.cross(axis,delta)
    forward, right, down = delta + q[3]*cross + np.cross(axis,cross)
    half_width = forward * math.tan(math.radians(camera["hfov_deg"]/2.0)) * (1 - margin)
    width, height = camera["size_px"]
    return forward > 0.0 and abs(right) < half_width and abs(down) < half_width*height/width


def ranges(frames, check, seconds):
    needed = math.ceil(seconds / STEP) + 1
    count = 0
    for frame in frames:
        count = count + 1 if check(frame) else 0
        if count >= needed:
            return True
    return False


def hover(row, point, standoff=None):
    return (
        math.hypot(*row["velocity_world_ned_mps"]) <= 0.5
        and visible(row.get("camera"), point, 0.15)
        and (standoff is None or math.dist(row["position_world_ned_m"], point) <= standoff)
    )


class Route:
    def __init__(self, starts, looks):
        self.steps = [(starts, looks, "START")]
        self.visits = []

    @property
    def last(self):
        return self.steps[-1]

    def go(self, destinations, look=None, status="TRANSIT", speed=3.5):
        starts, aims, _ = self.last
        goals = starts | destinations
        look = aims | (look or {})
        distance = max(math.dist(starts[n], p) for n, p in goals.items())
        steps = max(10, math.ceil(distance / speed / STEP * 1.6))
        for i in range(1, steps+1):
            f = i/steps
            f = f*f*(3-2*f)
            self.steps.append(({n: lerp(p, goals[n], f) for n, p in starts.items()}, look, status))

    def hold(self, seconds, status):
        p, look, _ = self.last
        self.steps.extend([(p, look, status)] * round(seconds/STEP))

    def observe(self, name, site, goal, look, seconds=2.2):
        self.go({name: goal}, {name: look})
        self.visits.append((len(self.steps), name, site))
        self.hold(seconds, "OBSERVE")


def polar(center, radius, ang, z):
    ang = math.radians(ang)
    return [center[0]+radius*math.cos(ang), center[1]+radius*math.sin(ang), z]


def orbit_route(task, halfway=None):
    spec = task["mission"]
    if halfway is None:
        halfway = spec.get("loss_arc_deg", 60)
    center, radius, z = spec["center"], spec["radius"], spec["orbit_z"]
    a0 = spec["start_angle"]
    point = lambda offset, r=radius: polar(center, r, a0+offset, z)
    start = dict(zip(NAMES, [point(0,radius+20), point(120,radius+20),
                            point(240,radius+20), point(32,radius+24)], strict=True))
    route = Route(start, dict.fromkeys(NAMES, center))
    route.hold(1.2, "START")
    route.go(dict(zip(NAMES[:3],[point(0),point(120),point(240)],strict=True)), status="APPROACH")
    rate = math.degrees(3.1 / radius)
    for i in range(1, math.ceil(120/rate/STEP)+1):
        deg = min(120.0,i*rate*STEP)
        positions = {NAMES[0]: point(min(deg,halfway)), NAMES[1]:point(120+deg), NAMES[2]:point(240+deg), NAMES[3]:start[NAMES[3]]}
        if deg >= halfway and not hasattr(route, "fault"):
            route.fault = (len(route.steps), NAMES[0])
        route.steps.append((positions, dict.fromkeys(NAMES, center), "ORBIT"))
    route.go({NAMES[1]:point(245,radius+7), NAMES[2]:point(365,radius+7),
              NAMES[3]:point(halfway+12,radius+17)}, status="CLEAR")
    route.go({NAMES[2]:point(halfway,radius+8)}, status="RESUME")
    route.go({NAMES[2]:point(halfway, radius+0.7)}, status="RESUME")
    remaining = 120-halfway
    for i in range(1, math.ceil(remaining/rate/STEP)+1):
        p, looks, _ = route.last
        route.steps.append((p | {NAMES[2]:point(halfway+min(remaining,i*rate*STEP),radius+0.7)}, looks, "ORBIT"))
    route.go({NAMES[2]:point(145,radius+7)}, status="CLEAR")
    near = spec["feature"]
    route.go({NAMES[3]: point(halfway+12,spec["verify_radius"])}, {NAMES[3]: near}, "VERIFY", 2.0)
    route.hold(2.8, "VERIFY")
    return route


def swap_route(task):
    spec = task["mission"]
    a, b = spec["targets"]
    first_a, other_a = a["eyes"]
    first_b, other_b = b["eyes"]
    starts = dict(zip(NAMES, [first_a, lerp(first_a,[first_a[0],first_a[1]+5,first_a[2]],1),
                              first_b, lerp(first_b,[first_b[0],first_b[1]-5,first_b[2]],1)], strict=True))
    looks = dict(zip(NAMES, [a["center"],a["center"],b["center"],b["center"]], strict=True))
    route = Route(starts, looks)
    route.hold(2.8, "RGB ROUND 1")
    cruise = float(spec["cruise_z"])
    active = NAMES[:3]
    route.go({n: [starts[n][0],starts[n][1],cruise-5*idx] for idx,n in enumerate(active)}, status="SWAP")
    if "failure_eye" in spec:
        route.go({NAMES[3]:spec["failure_eye"]},status="SWAP")
        route.hold(1.5,"SWAP")
    route.fault = (len(route.steps), NAMES[3])
    route.hold(0.5, "SWAP")
    round2 = {NAMES[0]:other_b,NAMES[1]:[other_b[0],other_b[1]+5,other_b[2]],NAMES[2]:other_a}
    look2 = {NAMES[0]:b["center"],NAMES[1]:b["center"],NAMES[2]:a["center"]}
    # Transfer at assigned heights and hold lateral spacing before descending.
    for idx,n in enumerate(active):
        p = round2[n]
        route.go({n:[p[0],p[1],cruise-5*idx]}, {n:look2[n]}, "SWAP")
    for n in active:
        route.go({n:round2[n]}, {n:look2[n]}, "RGB ROUND 2")
    route.hold(2.6, "RGB ROUND 2")
    rally = np.asarray(spec["rally"],dtype=float)
    for n,offset in zip(active, ([0,0,0],[4,0,0],[2,3.5,0]), strict=True):
        goal = (rally+offset).tolist()
        old = route.last[0][n]
        route.go({n:[old[0],old[1],cruise]}, status="RALLY")
        route.go({n:[goal[0],goal[1],cruise]}, status="RALLY")
        route.go({n:goal}, status="RALLY")
    route.hold(6.5, "RALLY")
    return route


def evaluation_frames(trajectory):
    return trajectory if isinstance(trajectory, list) else trajectory.get("frames", [])


def safety(frames, names, clearance):
    if len(frames) < 2 or any(set(f["agents"]) != set(names) for f in frames):
        return False
    for previous, frame in zip(frames, frames[1:]):
        if not 0 < frame["simulation_timestamp_ns"]-previous["simulation_timestamp_ns"] <= 150_000_000:
            return False
    for frame in frames:
        rows = list(frame["agents"].values())
        for i, a in enumerate(rows):
            if a.get("collision"):
                return False
            for b in rows[:i]:
                x,y,z = np.abs(np.asarray(a["position_world_ned_m"])-b["position_world_ned_m"])
                if math.sqrt(x*x+y*y+z*z) < clearance or (math.hypot(x,y) < 1.4 and abs(z) < 4.0):
                    return False
    return True


def fault_from(frames):
    events = [event for row in frames for event in row.get("events", []) if event["event_type"] == "logical_node_dropout"]
    return events[0] if len(events) == 1 and observed_motor_loss(frames, events[0]) else None


def dir_angle(origin, p):
    return math.degrees(math.atan2(p[1]-origin[1],p[0]-origin[0]))


def orbit_checks(task, frames, fault):
    if fault is None:
        return {"power_loss":False}
    spec = task["mission"]
    center, radius = spec["center"], spec["radius"]
    sectors = [set() for _ in range(180)]
    last = {}
    completed = None
    for i, frame in enumerate(frames):
        for name, row in frame["agents"].items():
            p = row["position_world_ned_m"]
            angle = dir_angle(center,p)
            old = last.pop(name,None)
            if not radius-1.3 <= math.dist(p[:2],center[:2]) <= radius+1.6 or not visible(row.get("camera"),center):
                continue
            last[name] = angle
            if old is None:
                continue
            delta = (angle-old+180) % 360-180
            if not 0.06 <= delta <= 8.0:
                continue
            for s in range(math.floor(old/2),math.floor((old+delta)/2)+1):
                sectors[s%180].add(name)
        if completed is None and all(sectors):
            completed = i
    failed = fault["agent"]
    active = set(frames[0]["agents"]) - {failed}
    continued = sum(failed in s for s in sectors) in range(10,47)
    near = spec["feature"]
    verify = completed is not None and ranges(
        frames[completed+1:],
        lambda f: any(hover(f["agents"][n],near,spec["verify_distance"]) for n in active)
        and all(math.hypot(*f["agents"][n]["velocity_world_ned_mps"]) <= 0.5 for n in active),
        1.5,
    )
    return {"power_loss":True,"360_coverage":completed is not None,
            "overlap_within_40deg":sum(len(s)>1 for s in sectors)*2<=40,
            "mid_orbit_loss":continued,"close_same_feature_after_clear":verify}


def qualifying_views(frames, names, target, radius):
    views = {}
    for n in names:
        tick = 0
        for f in frames:
            row = f["agents"][n]
            if hover(row, target, radius):
                tick += 1
                if tick == 11:
                    views[n] = dir_angle(target,row["position_world_ned_m"])
            else:
                tick = 0
    return views


def swap_checks(task, frames, fault):
    if fault is None:
        return {"power_loss":False}
    targets = task["mission"]["targets"]
    active = set(frames[0]["agents"]) - {fault["agent"]}
    checks = {"power_loss":True}
    for i, target in enumerate(targets):
        point = target["center"]
        before = qualifying_views(frames[:fault["frame"]], SWAP_GROUPS[i], point, 34)
        after = qualifying_views(frames[fault["frame"]+1:], set(SWAP_GROUPS[1-i]) & active, point, 34)
        checks[f"visible_two_rounds_{i+1}"] = any(abs((a-b+180)%360-180)>=18 for a in before.values() for b in after.values())
    rally = task["mission"]["rally"]
    def triangle(frame):
        rows = [frame["agents"][n] for n in active]
        p = [row["position_world_ned_m"] for row in rows]
        edges = [math.dist(p[i],p[j]) for i,j in ((0,1),(0,2),(1,2))]
        return (max(math.dist(rally,v) for v in p) <= 7.0 and max(edges) <= 7.0
                and min(edges) >= 2.5 and max(edges)/min(edges) <= 1.5
                and all(math.hypot(*row["velocity_world_ned_mps"]) <= 0.5 for row in rows))
    checks["survivor_triangle_1_5s"] = ranges(frames[fault["frame"]+1:],triangle,1.5)
    return checks


def evaluate(task, trajectory):
    frames = evaluation_frames(trajectory)
    mode = task["mission"]["mode"]
    names = task["names"]
    checks = {"collision_separation_and_samples":safety(frames,names,task["mission"].get("separation",2.5))}
    if frames:
        fault = fault_from(frames)
        if mode == "orbit":
            checks.update(orbit_checks(task,frames,fault))
        elif mode == "swap":
            checks.update(swap_checks(task,frames,fault))
        else:
            from .native_census import census_checks
            checks.update(census_checks(task,frames,fault,task["mission"].get("surveyed_counts",[])))
    milestones = {name:{"passed":bool(checks.get(name))} for name in task.get("phase_order",())}
    return {"task_id":task["task_id"],"success":all(checks.values()),"checks":checks,
            "frames":len(frames),"milestones":milestones}


def landing_samples(fleet, route):
    index,name = route.fault
    pos = route.steps[index][0][name]
    samples = []
    for dx,dy in ((0.0,0.0),(-0.55,0.0),(0.55,0.0),(0.0,-0.55),(0.0,0.55)):
        point = [pos[0]+dx,pos[1]+dy,pos[2]]
        samples.append([*point[:2],survey_landing_surface(fleet.client,point,lambda: fleet.step(2))])
    return samples


def run(task, output, work, port, gpu, timeout, *, survey_only=False):
    from .native_census import camera_offsets_body, census_route, observed, preflight, recall_target, visible_start_targets

    mode = task["mission"]["mode"]
    counting = mode not in {"orbit","swap"}
    if mode == "orbit":
        route = orbit_route(task)
    elif mode == "swap":
        route = swap_route(task)
    output.mkdir(parents=True, exist_ok=False)
    with owned_scene(task["map"],work,port,gpu,timeout) as api:
        fleet = NativeFleet(api)
        native = task["mission"].get("actor_check")
        if native and not set(native).issubset(fleet.actors("|".join(native))):
            raise RuntimeError("A configured native landmark is absent from the loaded map")
        colors = {}
        if counting:
            colors, surveyed, start_colors = preflight(task,fleet,output)
            task["mission"]["surveyed_counts"] = surveyed
            write_json(output/"task_spec.json",task)
            if mode != "recovery" and recall_target([len(row) for row in surveyed], task["mission"]["query"]) is None:
                raise RuntimeError("The measured census has no unique recall destination")
            if survey_only:
                return {"task_id":task["task_id"],"success":True,"survey_count":list(map(len,surveyed))}
            route = census_route(task)
        loss_samples = []
        if mode == "orbit":
            site_errors = []
            for arc in dict.fromkeys((task["mission"].get("loss_arc_deg", 60), 60, 50, 73, 43, 82)):
                route = orbit_route(task,arc)
                try:
                    loss_samples = landing_samples(fleet,route)
                except RuntimeError as exc:
                    site_errors.append(str(exc))
                else:
                    break
            if not loss_samples:
                raise RuntimeError(f"No clear fall area on native orbit: {site_errors}")
        elif mode == "recovery" and task["mission"].get("alternate_fault_eyes"):
            mission = task["mission"]
            for point in [mission["fault_eye"], *mission["alternate_fault_eyes"]]:
                mission["fault_eye"] = point
                route = census_route(task)
                try:
                    loss_samples = landing_samples(fleet, route)
                except RuntimeError as exc:
                    if "Could not verify a clear native loss-of-lift surface" not in str(exc):
                        raise
                    continue
                if max(p[2] for p in loss_samples) - min(p[2] for p in loss_samples) <= 0.95:
                    break
            else:
                raise RuntimeError("No continuous rooftop or ground surface at the surveyed loss sites")
        elif hasattr(route,"fault"):
            loss_samples = landing_samples(fleet,route)
        starts, looks, _ = route.steps[0]
        fleet.spawn(starts, looks,task["mission"]["overview"])
        if counting:
            initial = fleet.read(task["names"],0)
            task["mission"]["camera_offsets_body_m"] = camera_offsets_body(initial["agents"])
            route = census_route(task)
            write_json(output/"task_spec.json",task)
        frames = []
        visits = {i:(n,s) for i,n,s in route.visits}
        ledger = []
        stations = task["mission"].get("stations")
        recall = None
        video = DemoVideo(output/"demo_video.mp4")
        try:
            for index,(goals, look, status) in enumerate(route.steps):
                frame = fleet.read(task["names"], index)
                if getattr(route,"fault",(None,None))[0] == index:
                    failed = route.fault[1]
                    xy = frame["agents"][failed]["position_world_ned_m"][:2]
                    ground = min(loss_samples,key=lambda row: math.dist(xy,row[:2]))
                    if math.dist(xy,ground[:2]) > 0.7:
                        raise RuntimeError(f"Loss of lift outside surveyed native landing area: {xy}")
                    frame["events"] = [fleet.inject(frame,failed,ground[2])]
                images = fleet.images()
                if index in visits:
                    name,station = visits[index]
                    mask = fleet.object_mask(name)
                    tokens = observed(fleet,stations[station],name,colors[station],images[name],mask)
                    frame["observations"] = [{"agent":name,"station":station,"tokens":tokens}]
                    if recall is None:
                        ledger.append(tokens)
                    if mode == "recovery" and len(ledger) == len(stations):
                        frame["reported_total"] = sum(map(len,ledger))
                    cv2.imwrite(str(output/f"observation-{index}-{name}.png"),images[name])
                    cv2.imwrite(str(output/f"observation-{index}-{name}-mask.png"),mask)
                if counting and mode != "recovery" and recall is None and index == len(route.steps)-1:
                    answer = recall_target([len(row) for row in ledger],task["mission"]["query"])
                    if answer is not None:
                        revised = census_route(task,answer)
                        route.steps.extend(revised.steps[index+1:])
                        visits.update({i:(n,s) for i,n,s in revised.visits if i > index})
                        recall = index
                        frame["recall_order"] = task["mission"]["recall_prompt_zh"]
                if recall is not None:
                    status = task["mission"]["recall_prompt"]
                if index == 0:
                    for name,image in images.items():
                        cv2.imwrite(str(output/f"first-{name}.png"),image)
                    if counting:
                        for name in task["names"]:
                            mask = fleet.object_mask(name)
                            cv2.imwrite(str(output/f"first-{name}-mask.png"),mask)
                            if not visible_start_targets(fleet,name,start_colors,mask):
                                raise RuntimeError(f"Initial FPV of {name} does not frame the surveyed native landmark")
                frames.append(frame)
                video.add(frame,images,task["task_id"],status)
                if index+1 < len(route.steps):
                    fleet.command(frame,goals,route.steps[index+1][0],look,aim_from_camera=counting)
        finally:
            video.close()
    write_json(output/"trajectory.json",frames)
    write_json(output/"task_spec.json",task)
    metrics = evaluate(task,frames)
    write_json(output/"metrics.json",metrics)
    print(json.dumps(metrics,ensure_ascii=False))
    return metrics


def main(spec):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--spec", type=Path, default=spec)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--work-dir", type=Path, required=True)
    parser.add_argument("--port", type=int, required=True)
    parser.add_argument("--graphics-adapter", type=int, required=True)
    parser.add_argument("--startup-timeout", type=float, default=300.0)
    parser.add_argument("--survey-only", action="store_true")
    args = parser.parse_args()
    task = load_task_spec(args.spec)
    metrics = run(task,args.output_dir,args.work_dir,args.port,args.graphics_adapter,args.startup_timeout,survey_only=args.survey_only)
    sys.exit(0 if metrics["success"] else 1)


def evaluator_main(score_directory):
    parser = argparse.ArgumentParser(description="Score captured native mission telemetry")
    parser.add_argument("directory",type=Path)
    parser.add_argument("--spec",type=Path)
    args = parser.parse_args()
    result = score_directory(args.directory,args.spec)
    print(json.dumps(result,ensure_ascii=False))
    sys.exit(0 if result["success"] else 1)
