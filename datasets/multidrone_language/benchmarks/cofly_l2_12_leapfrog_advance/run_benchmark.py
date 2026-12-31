"""Record the four-drone leapfrog task on a native City Sample street."""
import argparse
from pathlib import Path
import json
import sys
import time

import cv2

from controller import HZ, STEP, TOTAL_MOTION_S, command_drones, render_demo_frame
from evaluator import NAMES, evaluate, load_task_spec, write_json

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from cofly_l1_1_arrive.controller import prepare_lighting, read_images, read_observations, setup_cameras
from cofly_l1_1_arrive.recording import EpisodeRecording
from cofly_l1_1_arrive.run_benchmark import owned_city_scene


PROBE = r"""
import json
from pathlib import Path
import unreal as u

def probe_city_route(directory, phase):
    base = Path(directory)
    task = json.loads((base / "task_spec.json").read_text())
    request = json.loads((base / f"{phase}-scene-request.json").read_text())
    origin = task["frame"]["ue_origin_cm"]
    world = u.find_object(None, "/Game/Map/Big_City_LVL.Big_City_LVL")
    pawns = list(u.GameplayStatics.get_all_actors_of_class(world, u.Pawn))
    args = (u.TraceTypeQuery.ECC_VISIBILITY, True, pawns, u.DrawDebugTrace.NONE, False)

    def point(p):
        return u.Vector(origin[0] + p[0]*100, origin[1] + p[1]*100, origin[2] - p[2]*100)

    def trace(a, b):
        hit = u.SystemLibrary.line_trace_single(world, a, b, *args)
        return hit.to_dict() if hit else None

    def sight(eye, anchor):
        a, p = point(eye), point(anchor)
        ray = p - a
        hit = trace(a, p + ray * (60 / ray.length()))
        if hit is None:
            return None
        component = hit["hit_component"]
        return {"error_m": (hit["impact_point"] - p).length()/100,
                "component": component.get_path_name() if component else None}

    anchors = task["landmarks"]["dest_landmark"]["anchor_samples_ned_m"]
    report = {
        "simulation_timestamp_ns": request["simulation_timestamp_ns"],
        "visibility": {name: [sight(eye, anchor) for anchor in anchors]
                       for name, eye in request["eyes"].items()},
    }
    if phase == "initial":
        report.update(obstacles=[], ground_clearance_m=[])
        for name in task["names"]:
            route = [task["planner_reference"][key][name]["world_ned_m"]
                     for key in ("staging", "step1", "step2", "step3", "rally")]
            for a, b in zip(route, route[1:]):
                if u.SystemLibrary.sphere_trace_single(world, point(a), point(b), 90, *args):
                    report["obstacles"].append([name, a, b])
                for i in range(9):
                    x, y, z = [v + (w-v)*i/8 for v, w in zip(a, b)]
                    hit = trace(point([x,y,z]), point([x,y,z+60]))
                    clearance = (point([x,y,z]).z-hit["impact_point"].z)/100 if hit else 0
                    report["ground_clearance_m"].append(clearance)
        site = task["site"]["side_street_sight"]
        goal = point(site["look_at_ned_m"])
        report["side_street"] = {}
        for view in ("blocked_from_ned_m", "clear_from_ned_m"):
            hit = trace(point(site[view]), goal)
            report["side_street"][view] = hit["hit_component"].get_path_name() if hit else None
    path = base / ("scene.json" if phase == "initial" else "terminal-scene.json")
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(report))
    tmp.replace(path)
"""


def validate_probe(task, report, expected_views, *, terminal):
    visible = report["visibility"]
    required = task["criteria"]["min_visible_anchors"]
    if visible.keys() != expected_views.keys() or any(
        sum(hit is not None and bool(hit["component"]) and hit["error_m"] <= 0.65 for hit in hits) < required
        for hits in visible.values()
    ):
        raise ValueError("The native facade is obscured from a required camera")
    if terminal:
        return
    if report["obstacles"] or min(report["ground_clearance_m"]) < task["criteria"]["min_agl_m"]:
        raise ValueError("The reference route fails the continuous sweep or ground clearance")
    street = report["side_street"]
    if not street["blocked_from_ned_m"] or street["clear_from_ned_m"]:
        raise ValueError("The two hold points do not show the measured side-street occlusion change")


def probe_route(client, task, output, agents, stamp, *, terminal=False):
    phase = "terminal" if terminal else "initial"
    eyes = {f"{name}_{phase}": agent["camera"]["position_world_ned_m"] for name, agent in agents.items()}
    if not terminal:
        eyes.update({f"{name}_planned_rally": pose["world_ned_m"]
                     for name, pose in task["planner_reference"]["rally"].items()})
    write_json(output / f"{phase}-scene-request.json", {"eyes": eyes, "simulation_timestamp_ns": stamp})
    script = output / f"{phase}-scene-query.py"
    script.write_text(PROBE + f"\nprobe_city_route({str(output)!r}, {phase!r})\n", encoding="utf-8")
    if not client.simRunConsoleCommand(f'py "{script}"'):
        raise RuntimeError("UE rejected route probe")
    path = output / ("terminal-scene.json" if terminal else "scene.json")
    deadline = time.monotonic() + 60
    while not path.is_file():
        if time.monotonic() >= deadline:
            raise TimeoutError(f"Missing {path}, inspect UE log")
        time.sleep(0.1)
    report = json.loads(path.read_text())
    try:
        validate_probe(task, report, eyes, terminal=terminal)
    except ValueError as exc:
        raise RuntimeError(f"{exc}. See {path}") from exc


class LeapfrogRecording(EpisodeRecording):
    @property
    def phase_state(self):
        milestones = self.score["milestones"]
        return {
            f"step{step}_t": milestones[key]["t_s"]
            for step, key in enumerate(self.spec["milestone_order"][1:4], start=1)
            if key in milestones
        }

    def _montage(self, images, frame, elapsed):
        bgr = {n: cv2.cvtColor(img, cv2.COLOR_RGB2BGR) for n, img in images.items()}
        if len(self.frames) % 2 == 0:
            self.score = evaluate(self.spec, self.frames + [frame])
        score = self.score
        holds = list(score.get("swap_hold_durations_s", [])) + [0, 0]
        demo = render_demo_frame(
            bgr, self.spec, frame["agents"], elapsed, score.get("milestones", {}),
            step1_hold_s=score.get("step1_hold_s", 0), swap1_hold_s=holds[0], swap2_hold_s=holds[1],
            rally_hold_s=score.get("rally_hold_s", 0), role_swaps=score.get("role_swaps", 0),
            phase_state=self.phase_state,
        )
        return cv2.cvtColor(demo, cv2.COLOR_BGR2RGB)

    def __exit__(self, *exc):
        self.stack.__exit__(*exc)
        if not self.frames:
            return
        write_json(self.output / "trajectory.json", {"task_id": self.spec["task_id"], "frames": self.frames})
        frames = json.loads((self.output / "trajectory.json").read_text())["frames"]
        result = evaluate(self.spec, frames)
        if exc[1] is not None:
            result["success"] = False
            result["recording_error"] = str(exc[1])
        write_json(self.output / "metrics.json", result)
        if exc[0] is None:
            self.verify_media()
            if not result["success"]:
                raise RuntimeError(f"Failed leapfrog replay: {result['checks']}")


def capture(client, origins, task, output):
    client.reset()
    client.simPause(True)
    prepare_lighting(client, task["scene_id"])
    for name in NAMES:
        client.enableApiControl(True, vehicle_name=name)
        if not client.armDisarm(True, vehicle_name=name):
            raise RuntimeError(f"Failed to arm {name}")
    capture_device, overview = setup_cameras(client, task, origins)
    write_json(output / "overview-camera.json", overview)
    for _ in range(2 * HZ):
        stamp, agents = read_observations(client, task, origins)
        command_drones(client, task, agents, 0.0)
        client.simContinueForTime(STEP)
    with LeapfrogRecording(output, task) as recording:
        for idx in range(int(2 * TOTAL_MOTION_S * HZ)):
            stamp, agents = read_observations(client, task, origins)
            images = read_images(capture_device, task, origins, agents, stamp)
            if idx == 0:
                zero = stamp
            elapsed = (stamp - zero) / 1e9
            frame = dict(frame=idx, simulation_timestamp_ns=stamp, t_s=elapsed, agents=agents)
            recording.add(images, frame, frame)
            if idx == 0:
                probe_route(client, task, output, agents, stamp)
            if any(ag["collision"] for ag in agents.values()):
                raise RuntimeError(f"Collision at {elapsed:.2f}s")
            rally = recording.score["milestones"].get("destination_abreast_rally_hold")
            if rally and elapsed >= rally["t_s"] + 0.4:
                probe_route(client, task, output, agents, stamp, terminal=True)
                break
            command_drones(client, task, agents, elapsed, recording.phase_state)
            client.simContinueForTime(STEP)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--spec", type=Path, default=HERE / "task_spec.json")
    parser.add_argument("--graphics-adapter", type=int, required=True)
    parser.add_argument("--port", type=int, default=41712)
    parser.add_argument("--startup-timeout", type=int, default=2200)
    parser.add_argument("--settle-seconds", type=float, default=60.0)
    parser.add_argument("--rpc-timeout", type=int, default=120)
    args = parser.parse_args()
    args.saveddirsuffix = f"cofly_l2_12_{args.port}"
    output = args.output_dir.resolve()
    output.mkdir(parents=True)
    task = load_task_spec(args.spec)
    write_json(output / "task_spec.json", task)
    with owned_city_scene(task, output, args) as (client, origins):
        # World Partition can report ready before the first render has finished loading meshes.
        time.sleep(args.settle_seconds)
        capture(client, origins, task, output)
    print(f"L2-12 City Sample passed: {output}")


if __name__ == "__main__":
    main()
