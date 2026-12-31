"""Record native deck and platform relays with UnrealZoo and measured masks."""
from __future__ import annotations

import math
from pathlib import Path
import sys

import cv2
import numpy as np

from native_relay import RelayScorer

BENCHMARKS = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(BENCHMARKS))
from cofly_l3_4_interrupt_resume.native_patrol_capture import DemoVideo, NativeFleet, STEP, floats, ned, pitch_yaw, quat, write_json
from cofly_l3_2_occlusion_relay.evaluator import projection


def choose_native_assets(fleet, config, aim):
    objects = str(fleet.client.request("vget /objects")).split()
    targets = config.get("target_actors", ())
    if not targets:
        options = sorted(n for n in objects if n.startswith(config["target_prefix"]))
        poses = fleet.client.request([f"vget /object/{name}/location" for name in options])
        positions = {name: ned(floats(value)) for name, value in zip(options, poses, strict=True)}
        distances = sorted((math.dist(point, aim), name) for name, point in positions.items())
        targets = [name for distance, name in distances[:3] if distance <= config["target_max_distance_m"]]
        if not targets:
            raise RuntimeError(f"No nearby native platform; nearest measured candidates: {distances[:5]}")
    blockers = [name for name in objects if any(name.startswith(prefix) for prefix in config["blocker_prefixes"])]
    if not targets or not blockers:
        raise RuntimeError("Missing surveyed native target or static occluding structures")
    registered = fleet.register(targets)
    blocker_colors = fleet.colors(blockers)
    return tuple(targets), registered, blocker_colors


def survey_camera(position, aim):
    """Match the mounted FPV lens measured on the scaled UnrealZoo drone."""
    pitch, yaw = pitch_yaw(position, aim)
    angle = math.radians(yaw)
    lens = np.asarray(position) + [2.185 * math.cos(angle), 2.185 * math.sin(angle), 0.221]
    return lens, pitch, yaw


def choose_native_route(fleet, names, aim, targets, blocker_colors, criteria, preferred=()):
    visible, covered = [], []
    positions = list(preferred)
    for height in (5.0, 10.0, 17.0, 24.0):
        for angle in range(0, 360, 30):
            radians = math.radians(angle)
            positions.append(np.asarray(aim) + [19.0 * math.cos(radians), 19.0 * math.sin(radians), -height])
    quality = {}
    for position in positions:
        eye, pitch, yaw = survey_camera(position, aim)
        fleet.place_camera(eye, pitch, yaw)
        # Discard the previous pose's mask after moving the survey camera.
        fleet.client.request("vget /camera/0/object_mask png", timeout=30)
        row = {"camera": {"position_world_ned_m": eye, "quaternion_xyzw": quat(pitch, yaw),
                          "hfov_deg": 92.0, "size_px": [1280, 720]}}
        sample_optics(fleet, "overview", row, aim, targets, blocker_colors)
        native = row["camera"]
        if native["landmark_visible"]:
            visible.append(position)
            quality[tuple(position)] = native["native_target_patch_fraction"]
        elif native["native_occlusion"]:
            covered.append(position)
            quality[tuple(position)] = native["native_blocker_patch_fraction"]
    visible.sort(key=lambda point: -quality[tuple(point)])
    attempts = 0
    for first in visible:
        for final in sorted(covered, key=lambda point: (-quality[tuple(point)], math.dist(first, point))):
            distance = math.dist(first, final)
            if not criteria["min_retreat_distance_m"] + 1.0 <= distance <= 26.0:
                continue
            choices = [point for point in visible if math.dist(point, first) >= 6.0 and math.dist(point, final) >= 6.0]
            if len(choices) < 2:
                continue
            second = choices[0]
            third = next((p for p in choices if math.dist(p, second) >= 6.0), None)
            if third is None:
                continue
            if min(math.dist(third, first), math.dist(third, second)) < 6.0:
                continue
            ray = final - first
            if any(math.dist(point, first + np.clip((point - first) @ ray / (ray @ ray), 0.0, 1.0) * ray) < 4.0
                   for point in (second, third)):
                continue
            corridor = np.linspace(first, final, max(3, math.ceil(distance / 3.0) + 1))
            ground = fleet.survey_ground([*corridor, second, third])
            attempts += 1
            if all(fleet.ground_under(point, ground) - point[2] >= criteria["min_agl_m"]
                   for point in (*corridor, second, third)):
                return dict(zip(names, (first, second, third), strict=True)), [final], ground
            if attempts >= 12:
                break
        if attempts >= 12:
            break
    raise RuntimeError(f"{targets} has {len(visible)} clear and {len(covered)} obstructed native views, with no clear handover route")


def sample_optics(fleet, name, row, aim, targets, blocker_colors):
    camera = row["camera"]
    camera["landmark_visible"] = False
    camera["native_occlusion"] = False
    position = camera["position_world_ned_m"]
    width, height = camera["size_px"]
    point = projection(aim, position, camera["quaternion_xyzw"], camera["hfov_deg"], width / height)
    if not point["in_frame"]:
        return
    raw = fleet.client.request(f"vget /camera/{fleet.cameras[name]}/object_mask png", timeout=30)
    image = cv2.imdecode(np.frombuffer(raw, dtype=np.uint8), cv2.IMREAD_COLOR)
    if image is None:
        raise RuntimeError(f"Missing occluder mask for {name}")
    x, y = round(point["u"] * (width - 1)), round(point["v"] * (height - 1))
    radius = round(np.clip(700.0 / math.dist(position, aim), 14, 43))
    region = image[max(0, y - radius):y + radius + 1, max(0, x - radius):x + radius + 1]
    colors, counts = np.unique(region.reshape(-1, 3), axis=0, return_counts=True)
    patches = {tuple(color): int(count) / sum(counts) for color, count in zip(colors, counts, strict=True)}
    target_fraction = sum(patches.get(tuple(fleet.actor_colors[actor]), 0.0) for actor in targets)
    hits = sorted(actor for actor, color in blocker_colors.items() if patches.get(tuple(color), 0.0) >= 0.14)
    blocker_fraction = sum(patches[tuple(blocker_colors[actor])] for actor in hits)
    camera["native_target_patch_fraction"] = float(target_fraction)
    camera["native_blocker_patch_fraction"] = float(blocker_fraction)
    camera["landmark_visible"] = bool(target_fraction >= 0.14)
    camera["occluding_native_actors"] = hits
    camera["native_occlusion"] = bool(not camera["landmark_visible"] and blocker_fraction >= 0.40)


def run_uz(api, task, output):
    output = Path(output)
    output.mkdir(parents=True, exist_ok=False)
    config = task["native_relay"]
    names = task["roster"]
    outgoing = names[0]
    aim = task["target"]["center_ned_m"]
    starts = {n: np.array(p, dtype=float) for n, p in config["start_ned_m"].items()}
    route = [np.array(p, dtype=float) for p in config["outgoing_path_ned_m"]]
    fleet = NativeFleet(api)
    fleet.client.request("vset /action/game/pause", timeout=90)
    if str(fleet.client.request("vget /action/game/is_paused", timeout=90)).strip().lower() != "true":
        raise RuntimeError("UnrealZoo did not enter fixed-step pause before the native relay survey")
    targets, registered, blocker_colors = choose_native_assets(fleet, config, aim)
    if "target_prefix" in config:
        failures = []
        for actor in targets:
            aim = registered[actor]
            try:
                starts, route, ground = choose_native_route(fleet, names, aim, (actor,), blocker_colors, task["criteria"])
            except RuntimeError as exc:
                failures.append(str(exc))
            else:
                targets = (actor,)
                break
        else:
            raise RuntimeError("Native platform survey: " + " | ".join(failures))
        task["target"]["center_ned_m"] = aim
        task["target"]["center_ue_cm"] = [100.0 * aim[0], 100.0 * aim[1], -100.0 * aim[2]]
    else:
        starts, route, ground = choose_native_route(fleet, names, aim, targets, blocker_colors, task["criteria"],
                                                    (*starts.values(), *route))
    write_json(output / "scene.json", {"target_ned_m": aim, "registered_targets_ned_m": registered,
                                      "starts": {n: p.tolist() for n, p in starts.items()},
                                      "outgoing_path_ned_m": [p.tolist() for p in route]})
    fleet.spawn(starts, dict.fromkeys(names, aim), (config["overview_eye_ned_m"], aim))
    rows = {"task_id": task["task_id"], "registered_targets_ned_m": registered, "frames": []}
    scorer = RelayScorer(task)
    video = DemoVideo(output / "demo_video.mp4")
    waypoint = 0
    departed = False
    leg_start = starts[outgoing]
    leg_duration = 1.0
    leg_time = math.inf
    try:
        for index in range(round(config["duration_s"] / STEP)):
            frame = fleet.read(names, index, ground)
            for name, row in frame["agents"].items():
                sample_optics(fleet, name, row, aim, targets, blocker_colors)
            images = fleet.images()
            if index == 0:
                for name, image in images.items():
                    cv2.imwrite(str(output / f"first_{name}.png"), image)
            rows["frames"].append(frame)
            scorer.observe(frame)
            result = scorer.result()
            video.add(frame, images, "Cofly-S L3-2 Native relay", f"Joint view {scorer.best_overlap_s:.1f}s")
            if result["success"] or not scorer.safe or not scorer.initial_visible or not scorer.coverage:
                break
            now = frame["t_s"]
            if not departed and scorer.best_overlap_s >= task["criteria"]["min_overlap_hold_s"] + 0.3:
                departed = True
                leg_time = now
                leg_duration = max(2.0, math.dist(leg_start, route[waypoint]) / 2.5)
            if departed and now >= leg_time + leg_duration and waypoint < len(route) - 1:
                leg_start = route[waypoint]
                waypoint += 1
                leg_time = now
                leg_duration = max(2.0, math.dist(leg_start, route[waypoint]) / 2.5)
            goals, following = dict(starts), dict(starts)
            if departed:
                for goals_at, time_at in ((goals, now), (following, now + STEP)):
                    fraction = max(0.0, min(1.0, (time_at - leg_time) / leg_duration))
                    weight = fraction * fraction * (3.0 - 2.0 * fraction)
                    goals_at[outgoing] = leg_start + weight * (route[waypoint] - leg_start)
            fleet.command(frame, goals, following, dict.fromkeys(names, aim))
    finally:
        video.close()
        write_json(output / "task_spec.json", task)
        write_json(output / "metrics.json", scorer.result())
        write_json(output / "trajectory.json", rows)
    if not scorer.result()["success"]:
        raise RuntimeError(f"Native relay did not satisfy measured criteria; see {output / 'metrics.json'}")
