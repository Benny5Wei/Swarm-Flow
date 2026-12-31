"""Offline regression tests for the single-landmark arrival contract."""
from copy import deepcopy
import math
from pathlib import Path
import sys
import unittest

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))

from cofly_l1_1_arrive.controller import build_approach, configure_fleet, reference_pose
from cofly_l1_1_arrive.evaluator import evaluate, load_task_spec, yaw_quat
from cofly_l1_1_arrive.run_benchmark import validate_landmark_sight

SPECS = [
    HERE / "task_spec.json",
    HERE / "variants/s2_cargo_port/task_spec.json",
    HERE / "variants/s3_pyramid/task_spec.json",
]


def sample_frames(spec: dict, delays: dict | None = None) -> list:
    plan = build_approach(spec)
    dt = 1 / spec["parameters"]["record_hz"]
    pitch = spec["camera_mount"]["pitch_deg"]
    delays = delays or {}
    frames = []
    for i in range(math.ceil((plan["total_duration_s"] + max(delays.values(), default=0.0)) / dt) + 1):
        stamp = 1_000_000_000 + round(i * dt * 1e9)
        agents = {}
        for name in spec["names"]:
            t = i * dt - delays.get(name, 0)
            position, yaw = reference_pose(plan, name, t)
            following, _ = reference_pose(plan, name, t + dt)
            agents[name] = {
                "position_world_ned_m": position.tolist(),
                "velocity_world_ned_mps": ((following - position) / dt).tolist(),
                "quaternion_xyzw": yaw_quat(yaw),
                "collision": False,
                "camera": {
                    "position_world_ned_m": position.tolist(),
                    "quaternion_xyzw": yaw_quat(yaw, pitch),
                    "size_px": spec["camera_mount"]["size_px"],
                    "hfov_deg": spec["camera_mount"]["hfov_deg"],
                    "simulation_timestamp_ns": stamp,
                },
            }
        frames.append({"frame": i, "simulation_timestamp_ns": stamp, "t_s": i * dt, "agents": agents})
    return frames


class FleetArrivalTests(unittest.TestCase):
    def test_default_fleets_match_recorded_approaches(self):
        for path in SPECS:
            spec = load_task_spec(path)
            count = 2 if spec["scene_slot"] == "S2" else 3
            self.assertEqual(len(spec["names"]), count)
            self.assertEqual(configure_fleet(spec), spec)
            expanded = configure_fleet(spec, 4, "surveyed")
            self.assertEqual(expanded["agents"], spec["staging"]["surveyed_agents"])
            restored = configure_fleet(expanded, count, spec["staging"]["formation"])
            self.assertEqual(restored, spec)

    def test_variable_fleet_reaches_the_same_landmark(self):
        for path in SPECS:
            for count in (2, 3, 4):
                for formation in ("surveyed", "staggered"):
                    with self.subTest(path=path, count=count, formation=formation):
                        spec = configure_fleet(load_task_spec(path), count, formation)
                        frames = sample_frames(spec)
                        self.assertEqual(len(spec["agents"]), count)
                        self.assertTrue(evaluate(spec, frames)["success"])
                        frames[0]["agents"][spec["names"][-1]]["collision"] = True
                        self.assertFalse(evaluate(spec, frames)["success"])

    def test_city_landmark_requires_unobstructed_registered_surface(self):
        target = load_task_spec()["target"]
        registration = target["native_surface_registration"]
        points = target["anchor_samples_ned_m"]
        views = {"Drone1_start": {"points": points}, "Drone1_terminal": {"points": points}}

        def sample_hit(point):
            return {
                "blocking_hit": True,
                "component_path": registration["component_path"],
                "hit_item": registration["hit_item"],
                "impact_world_ned_m": point,
            }

        measured = {
            "reference_hit": sample_hit(registration["impact_world_ned_m"]),
            "sight_hits": {name: [sample_hit(point) for point in points] for name in views},
        }
        self.assertEqual(validate_landmark_sight(measured, target, views)["camera_errors_m"].keys(), views.keys())

        wrong_instance = deepcopy(measured)
        wrong_instance["sight_hits"]["Drone1_terminal"][0]["hit_item"] += 1
        with self.assertRaisesRegex(ValueError, "obstructed at Drone1_terminal"):
            validate_landmark_sight(wrong_instance, target, views)

        wrong_point = deepcopy(measured)
        wrong_point["sight_hits"]["Drone1_start"][0]["impact_world_ned_m"][0] += 0.4
        with self.assertRaisesRegex(ValueError, "obstructed at Drone1_start"):
            validate_landmark_sight(wrong_point, target, views)

        missing_reference = deepcopy(measured)
        missing_reference["reference_hit"] = None
        with self.assertRaisesRegex(ValueError, "reference surface changed"):
            validate_landmark_sight(missing_reference, target, views)

    def test_all_scene_references_and_staggered_arrival(self):
        for path in SPECS:
            spec = load_task_spec(path)
            with self.subTest(task_id=spec["task_id"]):
                for delay in (0.0, 2.0):
                    result = evaluate(spec, sample_frames(spec, {spec["names"][0]: delay}))
                    self.assertTrue(result["success"], result)
                    self.assertEqual(result["milestones_reached"], spec["milestone_order"])

    def test_staging_does_not_depend_on_aircraft_labels(self):
        spec = load_task_spec()
        frames = sample_frames(spec)
        for frame in frames:
            a = frame["agents"]
            first, last = spec["names"][0], spec["names"][-1]
            a[first], a[last] = a[last], a[first]
        self.assertTrue(evaluate(spec, frames)["success"])

    def test_first_frame_backwards_is_rejected(self):
        spec = load_task_spec()
        frames = sample_frames(spec)
        frames[0]["agents"]["Drone1"]["camera"]["quaternion_xyzw"] = yaw_quat(0)
        result = evaluate(spec, frames)
        self.assertFalse(result["checks"]["initial_staging"])
        self.assertFalse(result["success"])

    def test_terminal_departure_cancels_an_earlier_hover(self):
        spec = load_task_spec()
        frames = sample_frames(spec)
        frames[-1]["agents"][spec["names"][-1]]["velocity_world_ned_mps"] = [1.2, 0.0, 0.0]
        result = evaluate(spec, frames)
        self.assertGreaterEqual(result["max_continuous_hold_s"], 2.0)
        self.assertFalse(result["checks"]["joint_hover_hold"])
        self.assertFalse(result["success"])

    def test_single_aircraft_stays_behind(self):
        spec = load_task_spec()
        frames = sample_frames(spec)
        source = frames[0]["agents"]["Drone1"]
        for frame in frames:
            drone = deepcopy(source)
            drone["camera"]["simulation_timestamp_ns"] = frame["simulation_timestamp_ns"]
            frame["agents"]["Drone1"] = drone
        result = evaluate(spec, frames)
        self.assertFalse(result["checks"]["fleet_approaches_landmark"])
        self.assertFalse(result["success"])

    def test_safety_and_cadence(self):
        spec = load_task_spec()
        frames = sample_frames(spec)
        frames[2]["agents"]["Drone3"]["collision"] = True
        frames[3]["agents"]["Drone1"]["position_world_ned_m"] = frames[3]["agents"]["Drone2"]["position_world_ned_m"]
        del frames[-18:-13]
        result = evaluate(spec, frames)
        self.assertFalse(result["checks"]["collision_free"])
        self.assertFalse(result["checks"]["min_separation_ok"])
        self.assertFalse(result["checks"]["timestamps_valid"])
        self.assertFalse(result["success"])

    def test_missing_or_nonfinite_state_is_a_data_error(self):
        spec = load_task_spec()
        frames = sample_frames(spec)
        frames[3]["agents"]["Drone2"]["velocity_world_ned_mps"][0] = float("nan")
        with self.assertRaisesRegex(ValueError, "finite"):
            evaluate(spec, frames)
        del frames[3]["agents"]["Drone2"]
        with self.assertRaisesRegex(ValueError, "synchronized sample"):
            evaluate(spec, frames)


if __name__ == "__main__":
    unittest.main()
