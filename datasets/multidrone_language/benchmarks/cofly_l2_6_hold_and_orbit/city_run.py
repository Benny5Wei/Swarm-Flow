"""Run the City Sample variants of the hold, orbit and rejoin task."""
import argparse
import json
import math
from pathlib import Path
import sys

import numpy as np

from city_scene import CityFleet, owned_city, probe_site

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[3]))
sys.path.insert(0, str(HERE / "variants/s3_industrial_plant"))
from city_video import CityOverview, PerimeterViews, TrajectoryViews, compose_frame, survey_overview, verify_video
from controller import HoldAndOrbitPlanner
from evaluator import evaluate
from tools.cofly_eval.video_compose import FaststartVideoWriter


def yaw_pitch(q):
    x, y, z, w = q
    yaw = math.atan2(2 * (w*z + x*y), 1 - 2 * (y*y + z*z))
    pitch = math.asin(max(-1.0, min(1.0, 2 * (w*y - z*x))))
    return math.degrees(yaw), math.degrees(pitch)


def probe_overwatch(client, work, origin, spec, planner):
    landmark = spec["site"]["landmark"]
    center = landmark["center_ned_m"]
    target = [*center[:2], landmark["target_z_ned_m"]]
    steps = np.linspace(0.0, planner.total_duration, 151)
    paths = {name: [planner.sample(t)[name]["pos_ned_m"].tolist() for t in steps]
             for name in spec["agents"]}
    sweep = np.linspace(planner.deploy_end, planner.orbit_end, 31)
    rays = {
        "native_target": [[start, target] for start in spec["initial_state"]["spawn_positions_ned_m"].values()],
        "overwatch_target": [[planner.ow_pos[n].tolist(), target] for n in planner.ow_names],
        "overwatch_mobile": [[planner.ow_pos[n].tolist(), planner.sample(t)[m]["pos_ned_m"].tolist()]
                             for t in sweep for n in planner.ow_names for m in planner.mob_names],
    }
    result = probe_site(client, work, origin, paths, rays)
    facade_points = []
    for label in ("native_target", "overwatch_target"):
        aimed_rays = rays[label]
        if any(
            h is None or h["actor"] != landmark["name"]
            or (1.0-h["fraction"])*math.dist(eye,target) > landmark["radius_m"]
            for h,(eye,target) in zip(result[label],aimed_rays,strict=True)
        ):
            raise RuntimeError(f"City Sample {label} surface not visible: {result[label]}")
        for h,(eye,point) in zip(result[label],aimed_rays,strict=True):
            facade_points.append(np.asarray(eye) + h["fraction"] * (np.asarray(point)-eye))
    mobile = result["overwatch_mobile"]
    visible = sum(h is None or h["fraction"] > 0.98 for h in mobile) / len(mobile)
    if visible < spec["criteria"]["min_mobile_in_frame_fraction"]:
        raise RuntimeError(f"City Sample overwatch clear sightline fraction {visible:.2f}")
    return paths,facade_points


def flight_phase(planner, time_s):
    if time_s < planner.deploy_end:
        return "DEPLOY"
    if time_s < planner.inspection_start:
        return "FIRST ARC"
    if time_s < planner.inspection_end:
        return "INSPECTION HOLD"
    if time_s < planner.orbit_end:
        return "RESUME ORBIT"
    return "REJOIN AND HOVER"


def record(client, spec, planner, out, overview):
    starts = spec["initial_state"]["spawn_positions_ned_m"]
    fleet = CityFleet(client, starts, spec["overview_camera"], -10.0, spec["parameters"]["fov_h_deg"])
    eyes, target, roof, path = overview
    covered = spec["scene_slot"] == "S2"
    hz = spec["parameters"]["record_hz"]
    step = 1.0 / hz
    video = out / "demo_video.mp4"
    fleet.stage(starts, spec["site"]["heading_deg"], out / "staging.json")
    fleet.set_pitches({n: row["cam_pitch_deg"] for n,row in planner.sample(0.0).items()})
    stamp, agents = fleet.observations()
    rejected = []
    for eye in eyes:
        camera_rig = CityOverview(client,starts,eye,target,roof)
        try:
            images = fleet.images(stamp,agents)
            camera_rig.inspect(images["overview"], agents, stamp, 0.0, True, covered=covered)
        except RuntimeError as error:
            rejected.append(str(error))
            print(f"Rejected overview at {eye.tolist()}: {error}",flush=True)
        else:
            break
    else:
        raise RuntimeError(f"No calibrated overview passed the first synchronized RGB and depth check: {rejected}")
    perimeter = PerimeterViews(camera_rig, stamp, covered=covered)
    print("Exterior bearings", [v["bearing_deg"] for v in perimeter.views.values()], flush=True)
    writer = FaststartVideoWriter(video, nominal_hz=int(hz), has_minimap=True)
    views = TrajectoryViews(starts, path, roof, hz)
    frames = []
    last_frame = int(planner.total_duration * hz)
    try:
        for index in range(last_frame + 1):
            t = index * step
            ref = planner.sample(t)
            fleet.set_pitches({n: row["cam_pitch_deg"] for n, row in ref.items()})
            stamp, agents = fleet.observations()
            if index == 0:
                first_stamp = stamp
            time_s = (stamp - first_stamp) / 1e9
            if any(row["collision"] for row in agents.values()):
                (out / "collision.json").write_text(json.dumps({"time_s": time_s, "agents": agents}, indent=2))
                raise RuntimeError(f"Read a collision during recorded flight at {time_s:.3f}s")
            images = fleet.images(stamp, agents)
            overview_camera, projected = camera_rig.inspect(
                images["overview"], agents, stamp, time_s, index in (0, last_frame), covered=covered)
            images.update(perimeter.capture(stamp))
            overview_camera["exterior_views"] = perimeter.views
            rows = {}
            for n, state in agents.items():
                camera = state["camera"]
                yaw, _ = yaw_pitch(state["quaternion_xyzw"])
                cam_yaw, cam_pitch = yaw_pitch(camera["quaternion_xyzw"])
                rows[n] = {
                    "pos_ned_m": state["position_world_ned_m"],
                    "vel_ned_mps": state["velocity_world_ned_mps"],
                    "yaw_deg": yaw, "hit": state["collision"],
                    "cam_pos_ned_m": camera["position_world_ned_m"],
                    "cam_rot_deg": [cam_pitch, cam_yaw, 0.0],
                }
            canvas = compose_frame(images, rows, projected, views, index, time_s, index == last_frame,
                                   phase=flight_phase(planner, t))
            writer.add_bgr(canvas, stamp, first_stamp)
            frames.append({"frame": index, "time_s": time_s, "simulation_timestamp_ns": stamp,
                           "agents": rows, "overview_camera": overview_camera})
            next_ref = planner.sample(t + step)
            fleet.command(agents, {n: row["pos_ned_m"] for n, row in ref.items()},
                          {n: row["yaw_deg"] for n, row in ref.items()},
                          {n: row["pos_ned_m"] for n, row in next_ref.items()}, step)
            if index % (10 * int(hz)) == 0:
                print(f"Recorded {time_s:.1f}/{planner.total_duration:.1f} s", flush=True)
    finally:
        writer.close()
    verify_video(video, frames)
    return {"variant_id": spec["variant_id"], "frames": frames}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--spec", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--work-dir", type=Path)
    parser.add_argument("--port", type=int, default=41590)
    parser.add_argument("--graphics-adapter", type=int, default=0)
    parser.add_argument("--startup-timeout", type=float, default=2400.0)
    parser.add_argument("--offline-verify", action="store_true")
    args = parser.parse_args()
    spec = json.loads(args.spec.read_text())
    planner = HoldAndOrbitPlanner(spec)
    if args.offline_verify:
        score = evaluate(planner.build_synthetic_trajectory(), spec)
    else:
        if args.output_dir is None or args.work_dir is None:
            parser.error("live recording requires --output-dir and --work-dir")
        args.output_dir.mkdir(parents=True, exist_ok=False)
        starts, site = spec["initial_state"]["spawn_positions_ned_m"], spec["site"]
        with owned_city(args.work_dir, spec["agents"], starts, site["heading_deg"],
                        site["landmark"]["center_ned_m"], args.port, args.graphics_adapter, args.startup_timeout,
                        perimeter=True) as (client, origin):
            paths,facade_points = probe_overwatch(client,args.work_dir,origin,spec,planner)
            if spec["scene_slot"] == "S2":
                pillar = site["landmark"]
                target = np.array([*pillar["center_ned_m"][:2], pillar["target_z_ned_m"]])
                track = np.asarray([p for route in paths.values() for p in route])
                overview = ([target + [0, 0, -49.0]], target, target, track)
            else:
                overview = survey_overview(client, args.work_dir, origin, site["landmark"], paths, facade_points)
            trajectory = record(client, spec, planner, args.output_dir, overview)
        score = evaluate(trajectory, spec)
        for name, payload in (("trajectory", trajectory), ("metrics", score), ("task_spec", spec)):
            (args.output_dir / f"{name}.json").write_text(json.dumps(payload, ensure_ascii=False, indent=2))
    print(json.dumps(score, ensure_ascii=False))
    sys.exit(0 if score["success"] else 1)


if __name__ == "__main__":
    main()
