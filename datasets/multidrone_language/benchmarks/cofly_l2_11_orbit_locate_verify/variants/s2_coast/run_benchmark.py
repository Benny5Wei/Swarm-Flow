"""Survey native City Sample facade signs, then fly and score one complete inspection."""
import argparse
import json
import math
from pathlib import Path
import sys

import cosysairsim as air
import cv2
import numpy as np

from controller import FacadeMission
from evaluator import TASK_SPEC_PATH, evaluate, project
from survey_facades import survey, SURVEY_CENTER
from cofly_l2_6_hold_and_orbit.city_scene import CityFleet, owned_city, probe_site


def facade_approaches(rows):
    # Work around the two neighboring buildings while keeping the orbit axis
    # on the surveyed building and the verifier at the original window.
    for scene in rows[:8]:
        building = scene["building"]
        x, y, z = building["center"]
        for climb in (8.0, 5.0, 14.0):
            for dx, dy in ((-7, 0), (-9, 0), (-5, 3), (-6, 5), (-8, 5), (-10, 3), (-5, 0)):
                if any(abs(d) >= e for d, e in zip((dx, dy), building["extent"][:2])):
                    continue
                axis = [x + dx, y + dy, z]
                site = {**scene, "building": {**building, "center": axis, "survey_center": [x, y, z]}}
                for setback in (50.0, 52.0, 48.0, 54.0, 46.0, 56.0):
                    yield site, FacadeMission(site, climb=climb, setback=setback)


def choose_facade(client, work, origin, rows, names):
    for idx, (scene, mission) in enumerate(facade_approaches(rows)):
        candidate_work = work / f"facade-candidate-{idx}"
        candidate_work.mkdir()
        paths = {n: [mission.pose(n, t)[0].tolist() for t in np.arange(0.0, mission.total_duration + 0.7, 0.65)] for n in names}
        scene["orbit_radius_m"] = mission.radius
        scene["orbit_z_ned_m"] = mission.height
        scene["verify_goal_ned_m"] = mission.goal.tolist()
        scene["starts_ned_m"] = {n: mission.start[n].tolist() for n in names}
        inside_sign = mission.sign.copy()
        inside_sign[:2] -= mission.normal * 0.3
        x, y, z = mission.center.tolist()
        rays = {"roof": [[[x, y, z - 90], [x, y, z + 4]]],
                "verifier_sign": [[mission.goal.tolist(), inside_sign.tolist()]],
                "scout_sign": [[mission.ring(mission.sign_az + angle, mission.radius, mission.height).tolist(),
                                inside_sign.tolist()] for angle in range(-40, 41, 5)]}
        try:
            hits = probe_site(client, candidate_work, origin, paths, rays)
        except RuntimeError as error:
            print(f"Invalid facade route {scene['building']['name']}: {error}", flush=True)
            continue
        hit, = hits["verifier_sign"]
        owner_match = hit is not None and (
            hit["object"] in (scene["sign"]["owner"], scene["building"]["name"])
            or scene["sign"].get("registered_surface") and hit["actor"].startswith("FastGeoSurrogate")
        )
        if hits["roof"][0] and owner_match and hit["fraction"] >= 0.87 and any(
            ray and ray["object"] == hit["object"] and ray["fraction"] >= 0.95 for ray in hits["scout_sign"]
        ):
            return scene, mission
    raise RuntimeError("No independently accessible building and native mounted sign passed the live route probes")


def see_sign(client, name, camera, scene):
    center = scene["sign"]["center"]
    camera_to_sign = np.asarray(camera["position_world_ned_m"][:2]) - center[:2]
    if float(np.dot(camera_to_sign, scene["outward_xy"])) <= 0.25:
        return None
    result = project(camera, center)
    if result is None:
        return None
    u, v, depth = result
    if depth > scene["orbit_radius_m"] + max(scene["building"]["extent"][:2]) + 5.0:
        return None
    response, = client.simGetImages([air.ImageRequest("0", air.ImageType.DepthPlanar, True, False)], vehicle_name=name)
    if response.time_stamp != camera["simulation_timestamp_ns"]:
        raise RuntimeError(f"{name} sign depth and RGB are unsynchronized")
    row, col = int(round(v * response.height / camera["size_px"][1])), int(round(u * response.width / camera["size_px"][0]))
    depths = np.asarray(response.image_data_float).reshape(response.height, response.width)
    actual = float(np.median(depths[max(0,row-1):row+2, max(0,col-1):col+2]))
    if abs(actual - depth) <= 0.8:
        sign = scene["sign"]
        return sign["asset"] + "#" + sign["owner"] + "/" + sign["component"]
    return None


def hold_before_recording(fleet, mission, step):
    """Wait for both physical vehicles to stop, including residual spawn motion."""
    targets = mission.start
    yaws = {name: mission.pose(name, 0.0)[1] for name in targets}
    stable = 0
    for _ in range(math.ceil(12.0 / step)):
        _, agents = fleet.observations()
        if any(row["collision"] for row in agents.values()):
            raise RuntimeError("Collision during facade staging")
        settled = all(
            math.dist(row["position_world_ned_m"], targets[name]) <= 0.12
            and math.hypot(*row["velocity_world_ned_mps"]) <= 0.15
            for name, row in agents.items()
        )
        stable = stable + 1 if settled else 0
        if stable * step >= 0.5:
            return
        fleet.command(agents, targets, yaws, targets, step)
    raise RuntimeError("Facade inspection did not reach a stable two-vehicle hover")


def record(client, origins, spec, scene, mission, out):
    names = spec["names"]
    for name in names:
        point, yaw = mission.pose(name, 0)
        pos = point - origins[name]
        rot = air.euler_to_quaternion(0.0, 0.0, math.radians(yaw))
        client.simSetVehiclePose(air.Pose(air.Vector3r(*pos.tolist()), rot), False, vehicle_name=name)
    center = mission.center.copy()
    center[2] = mission.height
    overview = {"eye_ned_m": (center + [0.0, 0.0, -2.25 * mission.radius]).tolist(),
                "look_at_ned_m": center.tolist(), "hfov_deg": 96.0}
    cfg = spec["camera_mount"]
    fleet = CityFleet(client, origins, overview, cfg["pitch_deg"], cfg["hfov_deg"])
    scout_pitch = -math.degrees(math.atan2(mission.sign[2] - mission.height, mission.radius))
    fleet.set_pitches({names[0]: scout_pitch, names[1]: cfg["pitch_deg"]})
    hz = spec["parameters"]["record_hz"]
    step = 1.0 / hz
    hold_before_recording(fleet, mission, step)
    writer = cv2.VideoWriter(str(out / "demo_video.mp4"), cv2.VideoWriter_fourcc(*"mp4v"), hz, (1920, 1080))
    if not writer.isOpened():
        raise RuntimeError("Could not open demo recording")
    frames = []
    report = None
    try:
        for index in range(int(mission.total_duration * hz) + 1):
            t = index * step
            stamp, agents = fleet.observations()
            images = fleet.images(stamp, agents)
            if not frames:
                base_stamp = stamp
                for name, image in images.items():
                    cv2.imwrite(str(out / f"first_{name}.png"), cv2.cvtColor(image, cv2.COLOR_RGB2BGR))
            for n, row in agents.items():
                row["visible_sign_id"] = see_sign(client, n, row["camera"], scene)
            frame = {"frame": index, "simulation_timestamp_ns": stamp, "t_s": (stamp - base_stamp) / 1e9, "agents": agents}
            mark = agents["Drone1"]["visible_sign_id"]
            if report is None and mark is not None and mission.orbit_begin <= t <= mission.survey_end:
                report = {"agent": "Drone1", "sign_id": mark}
                frame["report"] = report
            canvas = np.zeros((1080, 1920, 3), np.uint8)
            canvas[:720, :1280] = cv2.resize(images["overview"], (1280, 720))
            for slot, name in enumerate(names):
                canvas[360*slot:360*(slot+1), 1280:] = cv2.resize(images[name], (640, 360))
            cv2.putText(canvas, f"{spec['task_id']} | t={frame['t_s']:.2f}s", (24, 770),
                        cv2.FONT_HERSHEY_SIMPLEX, 1.0, (255, 255, 255), 2)
            writer.write(cv2.cvtColor(canvas, cv2.COLOR_RGB2BGR))
            frames.append(frame)
            if any(row["collision"] for row in agents.values()):
                break
            current = {n: mission.pose(n, t, report is not None) for n in names}
            fleet.command(agents, {n: pose[0] for n, pose in current.items()}, {n: pose[1] for n, pose in current.items()},
                          {n: mission.pose(n, t + step, report is not None)[0] for n in names}, step)
    finally:
        writer.release()
    return {"surveyed_scene": scene, "frames": frames}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--spec", type=Path, default=TASK_SPEC_PATH)
    parser.add_argument("--survey-json", type=Path)
    parser.add_argument("--survey-center-ned-m", type=float, nargs=3, default=SURVEY_CENTER)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--work-dir", type=Path, required=True)
    parser.add_argument("--graphics-adapter", type=int, default=0)
    parser.add_argument("--port", type=int, default=41811)
    parser.add_argument("--startup-timeout", type=float, default=2400.0)
    args = parser.parse_args()
    spec = json.loads(args.spec.read_text())
    names = spec["names"]
    x, y, z = args.survey_center_ned_m
    origins = {names[0]: [x+75.0, y-4.0, z-35.0], names[1]: [x+75.0, y+4.0, z-35.0]}
    args.output_dir.mkdir(parents=True, exist_ok=False)
    with owned_city(args.work_dir, names, origins, 180.0, args.survey_center_ned_m, args.port,
                    args.graphics_adapter, args.startup_timeout) as (client, origin):
        results = json.loads(args.survey_json.read_text()) if args.survey_json else survey(client, args.work_dir, origin, args.survey_center_ned_m)
        scene, mission = choose_facade(client, args.work_dir, origin,
                                      results["candidates"] or spec["registered_facades"], names)
        trajectory = record(client, origins, spec, scene, mission, args.output_dir)
    metrics = evaluate(spec, trajectory)
    for name, item in (("task_spec", spec), ("trajectory", trajectory), ("metrics", metrics)):
        (args.output_dir / f"{name}.json").write_text(json.dumps(item, ensure_ascii=False, indent=2))
    print(json.dumps(metrics, ensure_ascii=False))
    sys.exit(0 if metrics["success"] else 1)


if __name__ == "__main__":
    main()
