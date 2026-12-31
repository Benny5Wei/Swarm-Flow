"""Native-object observation, remembered destination and ledger scoring."""
from collections import Counter
import math

import cv2
import numpy as np

from .native_mission import Route, STEP, hover, ranges, visible
from .native_capture import floats, ned, pitch_yaw, wrap, write_json


OBSERVATION_HOLD_S = 3.2


def recall_target(counts, rule):
    if rule == "third":
        return 2 if len(counts) >= 3 else None
    if rule == "three":
        selected = [i for i,c in enumerate(counts) if c == 3]
    else:
        value = {"least": min, "most": max}[rule](counts)
        selected = [i for i,c in enumerate(counts) if c == value]
    return selected[0] if len(selected) == 1 else None


def reorder_xy(point, z):
    return [point[0],point[1],z]


def fly_to(route, name, target, look, cruise, *, under_roof=False):
    position = route.last[0][name]
    if not under_roof and math.dist(position[:2], target[:2]) > 12.0:
        route.go({name:reorder_xy(position,cruise)}, {name:look})
        route.go({name:reorder_xy(target,cruise)}, {name:look}, speed=5.0)
    route.go({name:target}, {name:look})


def camera_offsets_body(agents):
    offsets = {}
    for name, row in agents.items():
        camera = row["camera"]["position_world_ned_m"]
        dx,dy,dz = (a-b for a,b in zip(camera,row["position_world_ned_m"],strict=True))
        yaw = math.radians(row["yaw_deg"])
        c,s = math.cos(yaw),math.sin(yaw)
        offsets[name] = [c*dx+s*dy,-s*dx+c*dy,dz]
    return offsets


def body_at_camera(eye, look, offset):
    _, yaw = pitch_yaw(eye,look)
    c,s = math.cos(math.radians(yaw)),math.sin(math.radians(yaw))
    x,y,z = offset
    return [eye[0]-c*x+s*y,eye[1]-s*x-c*y,eye[2]-z]


def census_route(task, target_index=None):
    spec = task["mission"]
    stations = spec["stations"]
    names = task["names"]
    mode = spec["mode"]
    offsets = spec.get("camera_offsets_body_m",{})
    route = Route(dict(zip(names,spec["starts"],strict=True)),dict.fromkeys(names,spec["start_cue"]))
    route.hold(1.4,"START")
    owner = names[0]
    handoff = spec.get("handoff_after",1)
    cruise = spec["cruise_z"]
    for i, station in enumerate(stations):
        target = body_at_camera(station["eye"],station["look"],offsets.get(owner,(0,0,0)))
        fly_to(route,owner,target,station["look"],cruise,under_roof=station.get("under_roof_approach",False))
        route.hold(OBSERVATION_HOLD_S,"OBSERVE")
        route.visits.append((len(route.steps)-1, owner, i))
        route.hold(0.4,"OBSERVE")
        if i != handoff or mode == "memory":
            continue
        if mode == "relay":
            handoff = body_at_camera(station["relay_eye"],station["look"],offsets.get(names[1],(0,0,0)))
            fly_to(route,names[1],handoff,station["look"],cruise-5)
            route.hold(1.4,"HANDOFF")
            fly_to(route,owner,spec["starts"][0],spec["start_cue"],cruise)
        else:
            drop = spec.get("fault_eye",station["eye"])
            fly_to(route,owner,drop,spec["away_look"],cruise)
            route.hold(0.7,"TURN")
            route.fault = (len(route.steps)-1,owner)
            route.hold(3.6,"RECOVER")
        owner = names[1]
    if mode == "recovery":
        rally = spec["rally"]
        for n,goal in zip(names[1:],rally,strict=True):
            fly_to(route,n,goal,spec["away_look"],cruise)
        route.hold(2.4,"RALLY")
    else:
        destination = dict(zip(names,spec["away"],strict=True))
        for n in reversed(names):
            fly_to(route,n,destination[n],spec["away_look"],cruise)
        route.hold(2.0,"TURN AWAY")
        if target_index is not None:
            route.recall = len(route.steps)-1
            route.hold(0.8,"RECALL")
            target = stations[target_index]
            checker = names[-1]
            for point in spec.get("recall_via",[]):
                route.go({checker:point},{checker:target["look"]},"RECALL")
            body = body_at_camera(target["eye"],target["look"],offsets.get(checker,(0,0,0)))
            fly_to(route,checker,body,target["look"],cruise)
            route.hold(OBSERVATION_HOLD_S,"VERIFY")
            route.visits.append((len(route.steps)-1,checker,target_index))
            route.hold(1.8,"VERIFY")
    return route


def assigned_actors(fleet, stations):
    candidates = {}
    memberships = {}
    for i, station in enumerate(stations):
        if "actor_region" in station:
            pattern, bounds = station["actor_region"]
            if pattern not in memberships:
                memberships[pattern] = fleet.actors(pattern)
            candidates[i] = sorted(name for name,p in memberships[pattern].items()
                                   if all(lo <= v <= hi for v,(lo,hi) in zip(p,bounds,strict=True)))
        else:
            candidates[i] = station["actors"]
        if not candidates[i]:
            raise RuntimeError(f"No native actors at census station {i+1}: {station}")
    all_names = [a for group in candidates.values() for a in group]
    if len(all_names) != len(set(all_names)):
        raise RuntimeError("Native census regions overlap")
    fixed_names = [name for i,station in enumerate(stations) if "actor_region" not in station for name in candidates[i]]
    if fixed_names:
        missing = set(fixed_names) - fleet.actors("^(?:" + "|".join(fixed_names) + ")$").keys()
        if missing:
            raise RuntimeError(f"Configured native census actors are absent: {sorted(missing)}")
    return candidates


def fan_tokens(colors, image, mask):
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    angles = np.linspace(0.0, 2.0 * np.pi, 64, endpoint=False)
    cosines, sines = np.cos(angles), np.sin(angles)
    seen = []
    for name, color in colors.items():
        area = np.all(mask == color, axis=2)
        ys, xs = np.where(area)
        if len(ys) < 120:
            continue
        left, right, top, bottom = xs.min(), xs.max(), ys.min(), ys.max()
        _, (width, height), _ = cv2.minAreaRect(np.column_stack((xs, ys)).astype(np.float32))
        span = min(width,height)
        if span < 24 or left == 0 or top == 0 or right == gray.shape[1] - 1 or bottom == gray.shape[0] - 1:
            continue
        img = gray[top:bottom + 1, left:right + 1]
        housing = area[top:bottom + 1, left:right + 1]
        smooth = cv2.GaussianBlur(img, (5, 5), 1.1)
        dx = cv2.Sobel(smooth, cv2.CV_32F, 1, 0)
        dy = cv2.Sobel(smooth, cv2.CV_32F, 0, 1)
        proposals = []
        for low, high in ((22, 60), (42, 105), (65, 150)):
            edges = cv2.Canny(smooth, low, high, L2gradient=True)
            contours, _ = cv2.findContours(edges, cv2.RETR_LIST, cv2.CHAIN_APPROX_NONE)
            proposals.extend(cv2.fitEllipse(contour) for contour in contours if len(contour) >= max(16, 0.45 * span))
        # The circle vote can still propose a rim whose edge contour is split by the blades.
        circles = cv2.HoughCircles(cv2.medianBlur(img, 5), cv2.HOUGH_GRADIENT, 1.0, round(0.5 * span),
                                   param1=92, param2=33, minRadius=round(0.20 * span), maxRadius=round(0.47 * span))
        if circles is not None:
            proposals.extend(((x, y), (2.0 * radius, 2.0 * radius), 0.0) for x, y, radius in circles[0])

        verified = []
        for (x, y), (width, height), rotation in proposals:
            a, b = width / 2.0, height / 2.0
            minor, major = min(a, b), max(a, b)
            if minor < 0.15 * span or major > 0.49 * span or minor < 0.60 * major:
                continue
            px, py = round(x), round(y)
            if not (0 <= px < img.shape[1] and 0 <= py < img.shape[0] and housing[py, px]):
                continue
            angle = math.radians(rotation)
            c, s = math.cos(angle), math.sin(angle)
            rim_x = x + c * a * cosines - s * b * sines
            rim_y = y + s * a * cosines + c * b * sines
            columns, rows = np.rint(rim_x).astype(int), np.rint(rim_y).astype(int)
            if (rows.min() < 0 or rows.max() >= img.shape[0] or columns.min() < 0 or columns.max() >= img.shape[1]
                    or np.count_nonzero(housing[rows, columns]) < 58):
                continue
            nx = c * cosines / a - s * sines / b
            ny = s * cosines / a + c * sines / b
            length = np.hypot(nx, ny)
            nx, ny = nx / length, ny / length
            band = max(2, round(0.065 * major))
            offsets = np.arange(-band, band + 1)[:, None]
            columns = np.clip(np.rint(rim_x + offsets * nx).astype(int), 0, img.shape[1] - 1)
            rows = np.clip(np.rint(rim_y + offsets * ny).astype(int), 0, img.shape[0] - 1)
            gx, gy = dx[rows, columns], dy[rows, columns]
            gradient = np.hypot(gx, gy)
            normal = np.abs(gx * nx + gy * ny)
            support = np.any(housing[rows, columns] & (gradient >= 30) & (normal >= 0.87 * gradient), axis=0)
            coverage = np.count_nonzero(support)
            if coverage >= 42 and all(np.count_nonzero(quadrant) >= 7 for quadrant in np.split(support, 4)):
                verified.append((coverage, x, y, major))

        rims = []
        for _, x, y, radius in sorted(verified, reverse=True):
            if all(math.hypot(x - px, y - py) > 0.85 * max(radius, previous) for px, py, previous in rims):
                rims.append((x, y, radius))
        seen.extend(f"{name}:{i + 1}" for i in range(len(rims)))
    return sorted(seen)


def observed(fleet, stage, camera, colors, image, mask=None):
    if mask is None:
        mask = fleet.object_mask(camera)
    if stage.get("counter") == "fan":
        return fan_tokens(colors,image,mask)
    visible_actors = fleet.visible(camera,colors,image,stage.get("counter") == "red",mask_img=mask)
    if stage.get("counter") == "one_house":
        return ["house"] if visible_actors else []
    return visible_actors


def station_views(station):
    eye, look = station["eye"], station["look"]
    delta_x, delta_y = eye[0] - look[0], eye[1] - look[1]
    for angle, scale, z in station.get("survey_angles", [
        (0,1.0,eye[2]), (28,1.0,eye[2]-2), (-28,1.0,eye[2]-2),
        (0,0.82,eye[2]-3), (58,1.05,eye[2]), (-58,1.05,eye[2]),
        (100,1.0,eye[2]-2), (-100,1.0,eye[2]-2), (165,1.15,eye[2]-2),
    ]):
        radians = math.radians(angle)
        c, s = math.cos(radians), math.sin(radians)
        yield [look[0] + scale*(c*delta_x-s*delta_y), look[1] + scale*(s*delta_x+c*delta_y), z]


class CensusCamera:
    def __init__(self, fleet):
        self.fleet = fleet
        self.last_eye = None
        self.last_image = None

    def capture(self, eye, look):
        fleet = self.fleet
        pitch, yaw = pitch_yaw(eye,look)
        # UnrealCV's rotation parser requires decimal strings, including near axis-aligned views.
        for _ in range(2):
            fleet.place_camera([round(v,4) for v in eye],round(pitch,4),round(yaw,4))
            actual_eye = ned(floats(fleet.client.request("vget /camera/0/location",timeout=30)))
            actual_pitch,actual_yaw,_ = floats(fleet.client.request("vget /camera/0/rotation",timeout=30))
            if (math.dist(eye,actual_eye) <= 0.15 and abs(wrap(pitch-actual_pitch)) <= 1.0
                    and abs(wrap(yaw-actual_yaw)) <= 1.0):
                break
        else:
            raise RuntimeError(f"Census camera pose did not settle at {eye}: {actual_eye}, {actual_pitch}, {actual_yaw}")
        for _ in range(3):
            fleet.client.request("vget /camera/0/lit bmp",timeout=30)
            fleet.object_mask("overview")
            fleet.step(3)
            image = fleet.images()["overview"]
            moved = self.last_eye is not None and math.dist(actual_eye,self.last_eye) >= 4.0
            if not moved or float(cv2.absdiff(image,self.last_image).mean()) >= 1.5:
                mask = fleet.object_mask("overview")
                if mask is None or mask.shape != image.shape:
                    raise RuntimeError(f"Invalid native census object mask at {actual_eye}")
                self.last_eye, self.last_image = actual_eye, image
                return image, mask, actual_eye
        raise RuntimeError(f"Census camera returned the previous view after moving to {actual_eye}")


def select_station(task, index, camera, colors, output):
    station = task["mission"]["stations"][index]
    counter = station.get("counter")
    scanned = []
    for eye in station_views(station):
        image,mask,actual_eye = camera.capture(eye,station["look"])
        tokens = observed(camera.fleet,station,"overview",colors,image,mask)
        # A sliver behind a nearer pillar disappears with normal FPV tracking error.
        # Reject the camera pose in preflight while leaving flight scoring unchanged.
        min_width = station.get("min_projected_width_px")
        if min_width and any(
            np.count_nonzero(np.all(mask == colors[name], axis=2).any(axis=0)) < min_width
            for name in tokens
        ):
            scanned.append((actual_eye, []))
            continue
        scanned.append((actual_eye,tokens))
        if len(scanned) == 1:
            cv2.imwrite(str(output/f"survey-count-{index+1}.png"),image)
            cv2.imwrite(str(output/f"survey-mask-{index+1}.png"),mask)
        if tokens and (counter == "one_house" or counter is None and len(tokens) == len(colors)):
            break
    if counter == "fan":
        repetitions = Counter(tuple(tokens) for _,tokens in scanned if tokens)
        expected = set(max((tokens for tokens,n in repetitions.items() if n >= 2),key=len,default=()))
    else:
        expected = set().union(*(tokens for _,tokens in scanned)) if counter else set(colors)
    matching_eyes = [eye for eye,tokens in scanned if tokens and set(tokens) == expected]
    if counter in {"red","fan"} and len(matching_eyes) < 2:
        matching_eyes = []
    for eye in matching_eyes:
        if "relay_eye" in station and task["mission"]["mode"] == "relay":
            secondary = [p + b - a for p,a,b in zip(eye,station["eye"],station["relay_eye"],strict=True)]
            relay_rgb,relay_mask,relay_eye = camera.capture(secondary,station["look"])
            if not observed(camera.fleet,station,"overview",colors,relay_rgb,relay_mask):
                continue
            station["relay_eye"] = relay_eye
        # Rotating blades can briefly obscure the rim. Require the same full
        # set in two fresh captures before committing to a fan viewpoint.
        confirmations = 0
        required = 2 if counter == "fan" else 1
        for _ in range(4 if counter == "fan" else 1):
            image,mask,actual_eye = camera.capture(eye,station["look"])
            if set(observed(camera.fleet,station,"overview",colors,image,mask)) == expected:
                confirmations += 1
                if confirmations == required:
                    break
        if confirmations < required:
            continue
        station["eye"] = actual_eye
        cv2.imwrite(str(output/f"survey-count-{index+1}.png"),image)
        cv2.imwrite(str(output/f"survey-mask-{index+1}.png"),mask)
        return sorted(expected), scanned
    return [], scanned


def visible_start_targets(fleet, camera, colors, mask=None):
    if mask is None:
        mask = fleet.object_mask(camera)
    return [token for token in fleet.visible(camera,colors,minimum_area=80,mask_img=mask)
            if not np.all(mask[[0,-1]] == colors[token],axis=2).any()
            and not np.all(mask[:,[0,-1]] == colors[token],axis=2).any()]


def select_staging(task, camera, first_colors, output):
    mission = task["mission"]
    starts = mission["starts"]
    cue = mission["start_cue"]
    colors = camera.fleet.colors([mission["start_actor"]]) if "start_actor" in mission else first_colors
    offsets = [[0,0,0],[0,0,-3],[0,0,-6]]
    if "start_actor" not in mission:
        eye = mission["stations"][0]["eye"]
        distance = math.dist(eye[:2],cue[:2])
        offsets.append([eye[i] + 7*(eye[i]-cue[i])/max(1,distance) - starts[0][i] for i in (0,1)]
                       + [min(eye[2]-1,starts[0][2]) - starts[0][2]])
    for offset in offsets:
        flown, images = [], []
        for start in starts:
            probe = [a+b for a,b in zip(start,offset,strict=True)]
            rgb,mask,actual_eye = camera.capture(probe,cue)
            if not visible_start_targets(camera.fleet,"overview",colors,mask):
                cv2.imwrite(str(output/f"survey-first-rejected-{len(flown)+1}.png"),rgb)
                break
            flown.append(actual_eye)
            images.append(rgb)
        if len(flown) == len(starts):
            mission["starts"] = flown
            for name,rgb in zip(task["names"],images,strict=True):
                cv2.imwrite(str(output/f"survey-first-{name}.png"),rgb)
            return colors
    raise RuntimeError(f"No complete native starting landmark in all cameras aimed at {cue}")


def preflight(task, fleet, output):
    stations = task["mission"]["stations"]
    actors = assigned_actors(fleet,stations)
    colors = {i:fleet.colors(names) for i,names in actors.items()}
    camera = CensusCamera(fleet)
    counts, scans = [], []
    for i in range(len(stations)):
        tokens, scanned = select_station(task,i,camera,colors[i],output)
        scans.append({"station":i+1,"actors":actors[i],"views":scanned,"selected":tokens})
        write_json(output/"census-survey.json",scans)
        if not tokens:
            raise RuntimeError(f"No complete, repeatable native census at station {i+1}. See census-survey.json")
        counts.append(tokens)
    return colors,counts,select_staging(task,camera,colors[0],output)


def near_station(row, station):
    return math.dist(row["position_world_ned_m"], station["eye"]) <= 4.0


def census_checks(task, frames, fault, truth):
    spec = task["mission"]
    stations = spec["stations"]
    observations = [(f,item) for f in frames for item in f.get("observations",[])]
    recall_prompt = spec.get("recall_prompt_zh")
    recall_orders = [f for f in frames if recall_prompt and f.get("recall_order") == recall_prompt]
    recall = recall_orders[0]["frame"] if len(recall_orders)==1 else len(frames)
    before = [(f,item) for f,item in observations if f["frame"] < recall]
    observed_order = [item["station"] for _,item in before]
    names = task["names"]
    observers = [item["agent"] for _,item in before]
    expected_observers = [names[0] if spec["mode"] == "memory" or i <= spec["handoff_after"] else names[1] for i in range(len(stations))]
    def verified(f,item):
        i,n = item["station"],item["agent"]
        if not 0 <= i < len(stations) or n not in names or len(item["tokens"]) != len(set(item["tokens"])):
            return False
        s = stations[i]
        return ranges(frames[max(0,f["frame"]-10):f["frame"]+1],
                      lambda x: near_station(x["agents"][n],s) and hover(x["agents"][n],s["look"]),0.7)
    exact = len(truth)==len(stations) and all(
        0 <= item["station"] < len(truth)
        and set(item["tokens"]) == set(truth[item["station"]])
        and verified(f,item)
        for f,item in before
    )
    checks = {"in_order_without_recounts": observed_order == list(range(len(stations))),
              "rgb_counts_match_native_census": exact,
              "correct_inspectors":observers == expected_observers}
    if spec["mode"] == "recovery":
        correct_break = len(before) == len(stations) and fault is not None and (
            before[spec["handoff_after"]][0]["frame"] < fault["frame"] < before[spec["handoff_after"]+1][0]["frame"]
        )
        checks["system_failure_then_next_station"] = bool(correct_break and fault["agent"] == names[0])
        reports = [f["reported_total"] for f in frames if "reported_total" in f]
        checks["correct_census_total"] = exact and reports == [sum(map(len,truth))]
        checks["survivors_rally"] = ranges(frames[-40:],lambda f: all(
            math.dist(f["agents"][n]["position_world_ned_m"],p) <= 1.5
            and math.hypot(*f["agents"][n]["velocity_world_ned_mps"]) <= 0.5
            for n,p in zip(names[1:],spec["rally"],strict=True)),1.5)
        return checks
    answer = recall_target([len(t) for t in truth], spec["query"]) if truth else None
    checker = names[-1]
    hidden = len(recall_orders)==1 and recall >= 10 and ranges(frames[recall-10:recall+1], lambda f: all(
        not visible(f["agents"][n].get("camera"),s["look"]) for n in names for s in stations), 0.8)
    arrived = next((i for f in frames[recall+1:] for i,s in enumerate(stations) if near_station(f["agents"][checker],s)),None)
    after = [(f,item) for f,item in observations if f["frame"] > recall]
    checks["answer_unique_and_prior_scene_hidden"] = answer is not None and hidden
    checks["first_revisit_and_verify"] = answer is not None and arrived==answer and len(after)==1 and (
        after[0][1]["station"] == answer and after[0][1]["agent"] == checker
        and set(after[0][1]["tokens"]) == set(truth[answer]) and verified(*after[0])
    )
    if spec["mode"] == "relay" and len(before) == len(stations):
        i = spec["handoff_after"]
        checks["observed_handoff_overlap"] = ranges(frames[before[i][0]["frame"]:before[i+1][0]["frame"]],
            lambda f: all(visible(f["agents"][n].get("camera"),stations[i]["look"]) for n in names[:2]),0.8)
    return checks
