"""Milestone-triggered flight and scoring for patrols of native landmarks."""
from __future__ import annotations

import argparse
import itertools
import json
import math
from pathlib import Path

import cv2
import numpy as np

from native_patrol_capture import DemoVideo, NativeFleet, STEP, UZ_ROOT, owned_scene, write_json

PAIR_A = ("Drone1", "Drone2")
PAIR_B = ("Drone3", "Drone4")
NAMES = PAIR_A + PAIR_B
PAIRS = (PAIR_A, PAIR_B)
EVENT_TYPE = "interrupt_instruction"


def normal(vector):
    vector = np.asarray(vector, dtype=float)
    return vector / math.hypot(*vector)


def station_aim(site, actor_positions):
    if "aim_ned_m" in site:
        return np.asarray(site["aim_ned_m"], dtype=float)
    points = [actor_positions[name] for name in site["actors"]]
    aim = np.mean(points, axis=0)
    aim[2] -= site.get("aim_height_m", 0.0)
    return aim


def geometry(spec, actor_positions):
    config = spec["native_patrol"]
    stages = [{**site, "kind": "patrol", "pair": PAIRS[index % 2]}
              for index, site in enumerate(config["stations"])]
    resolved = []
    base_side = normal(config["shore_side_xy"])
    form_axis = np.array([-base_side[1], base_side[0]])
    if config.get("reverse_formation"):
        # Keep the returning pair on the bridge side of the waiting pair.
        form_axis = -form_axis
    for stage in stages:
        aim = station_aim(stage, actor_positions)
        direction = normal(stage.get("shore_side_xy", config["shore_side_xy"]))
        resolved.append({**stage, "aim": aim, "side": direction, "form_axis": form_axis})
    if config["interrupt_enabled"]:
        interrupt = config["interrupt"]
        reference = resolved[interrupt["after"] - 1]
        aim = station_aim(interrupt, actor_positions) if "actors" in interrupt or "aim_ned_m" in interrupt else reference["aim"]
        direction = normal(interrupt.get("shore_side_xy", reference["side"]))
        actors = interrupt.get("actors", reference["actors"])
        if "surface_actor_prefixes" in interrupt and "actors" not in interrupt:
            actors = [name for name in actor_positions if name.startswith(tuple(interrupt["surface_actor_prefixes"]))]
        resolved.insert(interrupt["after"], {
            **interrupt,
            "actors": actors,
            "kind": "interrupt",
            "pair": reference["pair"],
            "aim": aim,
            "side": direction,
            "form_axis": form_axis,
        })
    return resolved


class PatrolScorer:
    """Track actual first visits, insertion cadence, and chronological resumption."""

    def __init__(self, spec, actor_positions):
        self.spec = spec
        self.stages = geometry(spec, actor_positions)
        self.index = 0
        self.since = None
        self.last_stamp = None
        self.initial_ok = False
        self.timeline_ok = True
        self.ordered = True
        self.min_sep = math.inf
        self.min_agl = math.inf
        self.safe = True
        self.event_ok = True
        self.visibility_gap = set()
        self.interrupt_origin = {}
        self.repeat_since = None
        self.checkpoints = []
        self.returned = False

    def visit(self, stage, agent, stamp):
        camera = agent.get("camera", {})
        if camera.get("simulation_timestamp_ns") != stamp:
            return False
        if not set(stage["actors"]) & set(camera.get("visible_actors", ())):
            return False
        delta = np.asarray(camera["position_world_ned_m"]) - stage["aim"]
        x, y, z, w = camera["quaternion_xyzw"]
        forward = np.array([1.0 - 2.0 * (y * y + z * z), 2.0 * (x * y + w * z), 2.0 * (x * z - w * y)])
        if float(-delta @ forward) < math.cos(math.radians(14.0)) * np.linalg.norm(delta):
            return False
        horizontal = math.hypot(*delta[:2])
        if horizontal <= 0:
            return False
        return (
            8.0 <= horizontal <= 40.0
            and float(delta[:2] @ stage["side"]) >= 0.55 * horizontal
            and 1.0 <= -delta[2] <= 27.0
            and math.hypot(*agent["velocity_world_ned_mps"]) <= 0.55
        )

    def observe(self, frame, *, emit_event=False):
        criteria = self.spec["criteria"]
        stamp = frame["simulation_timestamp_ns"]
        agents = frame["agents"]
        event = None
        if set(agents) != set(NAMES):
            raise ValueError("Patrol requires synchronized samples from all four aircraft")
        self.timeline_ok &= self.last_stamp is None or 0 < (stamp - self.last_stamp) / 1e9 <= criteria["max_sample_gap_s"]
        for agent in agents.values():
            self.timeline_ok &= agent.get("camera", {}).get("simulation_timestamp_ns") == stamp
            pos = agent["position_world_ned_m"]
            agl = agent["ground_z_ned_m"] - pos[2]
            self.min_agl = min(self.min_agl, agl)
            self.safe &= not agent["collision"] and agl >= criteria["min_agl_m"]
        for a, b in itertools.combinations(agents.values(), 2):
            p, q = a["position_world_ned_m"], b["position_world_ned_m"]
            self.min_sep = min(self.min_sep, math.dist(p, q))
            dz, horizontal = abs(p[2] - q[2]), math.dist(p[:2], q[:2])
            self.safe &= math.dist(p, q) >= criteria["min_separation_m"]
            if dz >= criteria["downwash_z_same_layer_m"]:
                self.safe &= dz >= criteria["downwash_h_dw_m"] or horizontal >= criteria["downwash_r_dw_m"]
        if self.last_stamp is None:
            expected = set(self.stages[0]["actors"])
            self.initial_ok = all(expected & set(a["camera"].get("visible_actors", ())) for a in agents.values())
        self.last_stamp = stamp
        if self.index == len(self.stages):
            hold = all(math.hypot(*a["velocity_world_ned_mps"]) <= 0.55 for a in agents.values())
            if hold:
                self.since = stamp if self.since is None else self.since
                self.returned = (stamp - self.since) / 1e9 >= criteria["rally_hold_s"]
            else:
                self.since = None
                self.returned = False
        else:
            stage = self.stages[self.index]
            ready = all(self.visit(stage, agents[name], stamp) for name in stage["pair"])
            if stage["kind"] == "interrupt":
                for name in stage["pair"]:
                    visible = agents[name]["camera"].get("visible_actors", ())
                    if not set(stage["actors"]) & set(visible):
                        self.visibility_gap.add(name)
                ready &= self.visibility_gap == set(stage["pair"])
                ready &= all(math.dist(agents[n]["position_world_ned_m"], self.interrupt_origin[n]) >= 3.0
                             for n in stage["pair"])
            later = [site for site in self.stages[self.index + 1:] if site["kind"] == "patrol"]
            if any(all(self.visit(site, agents[name], stamp) for name in site["pair"])
                   for site in later if set(site["actors"]).isdisjoint(stage["actors"])):
                self.ordered = False
            repeats = any(all(self.visit(site, agents[name], stamp) for name in stage["pair"])
                          for site in self.stages[:self.index] if site["kind"] == "patrol"
                          and set(site["actors"]).isdisjoint(stage["actors"]))
            if stage["kind"] == "patrol" and repeats:
                self.repeat_since = stamp if self.repeat_since is None else self.repeat_since
                self.ordered &= (stamp - self.repeat_since) / 1e9 < criteria["patrol_hold_s"]
            else:
                self.repeat_since = None
            if ready:
                self.since = stamp if self.since is None else self.since
                if (stamp - self.since) / 1e9 >= criteria["patrol_hold_s"]:
                    self.checkpoints.append({"id": stage["id"], "kind": stage["kind"], "t_s": frame["t_s"]})
                    self.index += 1
                    self.since = None
                    if self.index < len(self.stages) and self.stages[self.index]["kind"] == "interrupt":
                        self.interrupt_origin = {n: agents[n]["position_world_ned_m"] for n in stage["pair"]}
                        event = {
                            "event_type": EVENT_TYPE,
                            "after_checkpoint": stage["id"],
                            "frame": frame["frame"],
                            "simulation_timestamp_ns": stamp,
                            "instruction_zh": self.stages[self.index]["instruction_zh"],
                        }
            else:
                self.since = None
        if emit_event and event:
            frame.setdefault("events", []).append(event)
        events = [entry for entry in frame.get("events", ()) if entry.get("event_type") == EVENT_TYPE]
        self.event_ok &= events == ([event] if event else [])

    def result(self):
        checks = {
            "first_landmark_visible": self.initial_ok,
            "no_out_of_order_inspection": self.ordered,
            "ordered_patrol_completed": self.ordered and self.index == len(self.stages),
            "terminal_hover": self.returned,
            "continuous_safety": self.safe and self.timeline_ok,
        }
        if self.spec["native_patrol"]["interrupt_enabled"]:
            checks["milestone_interrupt_exact"] = self.event_ok
            checks["reacquired_after_leaving_view"] = any(row["kind"] == "interrupt" for row in self.checkpoints)
            checks["resumed_at_next_unvisited"] = any(
                first["kind"] == "interrupt" and second["kind"] == "patrol"
                for first, second in zip(self.checkpoints, self.checkpoints[1:])
            )
        else:
            checks["original_patrol"] = self.event_ok
        return {
            "task_id": self.spec["task_id"],
            "success": all(checks.values()),
            "checks": checks,
            "checkpoints": self.checkpoints,
            "min_separation_m": self.min_sep,
            "minimum_agl_m": self.min_agl,
        }


def evaluate(spec, trajectory):
    scorer = PatrolScorer(spec, trajectory["registered_actors_ned_m"])
    for frame in trajectory["frames"]:
        scorer.observe(frame)
    return scorer.result()


def positions_for_stage(stage, distance, z_ned_m, previous=None):
    side = stage["side"]
    anchor = stage["aim"][:2] + (distance + stage.get("distance_bonus_m", 0.0)) * side
    slots = {name: np.array([*(anchor + offset * stage["form_axis"]), z_ned_m])
             for name, offset in zip(NAMES, (-6.3, -2.1, 2.1, 6.3))}
    if stage["kind"] == "interrupt" and previous is not None:
        for name in NAMES:
            if name not in stage["pair"]:
                slots[name] = previous[name]
    return slots


def bounded_step(start, end, fraction):
    fraction = min(max(fraction, 0.0), 1.0)
    progress = fraction ** 3 * (10.0 + fraction * (-15.0 + 6.0 * fraction))
    return start + progress * (end - start)


def record(api, spec, output):
    config = spec["native_patrol"]
    fleet = NativeFleet(api)
    actors = {actor for stage in config["stations"] for actor in stage["actors"]}
    interruption = config["interrupt"]
    if config["interrupt_enabled"] and "surface_actor_prefixes" in interruption:
        interruption["actors"], interruption["aim_ned_m"] = fleet.find_native_patch(
            interruption["surface_actor_prefixes"], interruption["aim_ned_m"], interruption["surface_radius_m"],
        )
    if config["interrupt_enabled"]:
        actors.update(interruption.get("actors", ()))
    write_json(output / "task_spec.json", spec)
    registered = fleet.register(sorted(actors))
    scorer = PatrolScorer(spec, registered)
    first, *_, last = scorer.stages
    floor = config["flight_z_ned_m"]
    starts = positions_for_stage(first, config["observation_distance_m"] + config.get("start_extra_distance_m", 8.0), floor)
    planned = [starts]
    for stage in scorer.stages:
        planned.append(positions_for_stage(stage, config["observation_distance_m"], floor, planned[-1]))
    survey = []
    for source, target in zip(planned, planned[1:]):
        for name in NAMES:
            steps = max(1, math.ceil(math.dist(source[name], target[name]) / 5.0))
            survey.extend(np.linspace(source[name], target[name], steps + 1))
    ground = fleet.survey_ground(survey)
    if min(ground.values()) - floor < spec["criteria"]["min_agl_m"]:
        raise RuntimeError("A surveyed flight corridor is below the required clearance")
    overview_eye = np.asarray(config["overview_eye_ned_m"])
    fleet.spawn(starts, dict.fromkeys(NAMES, first["aim"]), (overview_eye, (first["aim"] + last["aim"]) / 2))
    video = DemoVideo(output / "demo_video.mp4")
    trajectory = {"registered_actors_ned_m": registered, "frames": [],
                  "ground_samples_ned_m": [[*xy, z] for xy, z in ground.items()]}
    active = -1
    moving_stage = 0
    boundary = 0.0
    origin = starts
    destinations = starts
    looks = dict.fromkeys(NAMES, first["aim"])
    travel_s = 1.0
    try:
        for index in range(round(config["duration_s"] / STEP)):
            frame = fleet.read(NAMES, index, ground)
            now = frame["t_s"]
            images = fleet.images()
            if index == 0:
                for name, image in images.items():
                    cv2.imwrite(str(output / f"first_{name}.png"), image)
            scorer.observe(frame, emit_event=True)
            trajectory["frames"].append(frame)
            video.add(frame, images, "Cofly-S L3-4 Native patrol", f"{scorer.index}/{len(scorer.stages)}")
            if not scorer.safe or not scorer.initial_ok or not scorer.ordered:
                break
            if scorer.returned:
                break
            if active != scorer.index and scorer.index < len(scorer.stages):
                active = scorer.index
                moving_stage = active
                stage = scorer.stages[active]
                origin = {name: np.asarray(frame["agents"][name]["position_world_ned_m"]) for name in NAMES}
                destinations = planned[active + 1]
                looks = dict.fromkeys(NAMES, stage["aim"])
                boundary = now
                travel_s = max(3.0, max(math.dist(origin[n], destinations[n]) for n in NAMES) / 4.0)
                if stage["kind"] == "interrupt":
                    # Look away while leaving the just-inspected view before turning back.
                    looks = {name: stage["aim"] if name not in stage["pair"] else
                             origin[name] + 20.0 * np.r_[stage["side"], 0.0] for name in NAMES}
                    travel_s = max(travel_s, 3.5)
            if scorer.stages[moving_stage]["kind"] == "interrupt" and now >= boundary + 2.4:
                looks = dict.fromkeys(NAMES, scorer.stages[moving_stage]["aim"])
            if scorer.index == len(scorer.stages):
                goals = goals_next = destinations
            else:
                goals = {n: bounded_step(origin[n], destinations[n], (now - boundary) / travel_s) for n in NAMES}
                goals_next = {n: bounded_step(origin[n], destinations[n], (now + STEP - boundary) / travel_s) for n in NAMES}
            fleet.command(frame, goals, goals_next, looks)
    finally:
        video.close()
        write_json(output / "trajectory.json", trajectory)
        write_json(output / "metrics.json", scorer.result())
    if not scorer.result()["success"]:
        raise RuntimeError(f"Native patrol failed its observed checks; see {output / 'metrics.json'}")


def main(default_spec):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--spec", type=Path, default=default_spec)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--work-dir", type=Path, required=True)
    parser.add_argument("--port", type=int, required=True)
    parser.add_argument("--graphics-adapter", type=int, default=0)
    parser.add_argument("--startup-timeout", type=float, default=180.0)
    parser.add_argument("--uz-packages", type=Path, default=UZ_ROOT)
    parser.add_argument("--ablate", action="store_true", help="Run the original patrol without the inserted instruction.")
    args = parser.parse_args()
    spec = json.loads(args.spec.read_text())
    if args.ablate:
        spec["native_patrol"]["interrupt_enabled"] = False
        spec["milestone_order"].remove("interrupt")
        spec["phase_order"].remove("interrupt")
        del spec["milestones_zh_by_key"]["interrupt"]
        spec["milestones_zh"] = list(spec["milestones_zh_by_key"].values())
    args.output_dir.mkdir(parents=True, exist_ok=False)
    write_json(args.output_dir / "task_spec.json", spec)
    with owned_scene(spec["map"], args.work_dir.resolve(), args.port, args.graphics_adapter, args.startup_timeout, args.uz_packages) as api:
        record(api, spec, args.output_dir)
