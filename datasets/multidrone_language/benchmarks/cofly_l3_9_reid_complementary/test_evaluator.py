"""Replay protection for measured native vehicle re-identification."""
from copy import deepcopy
import json
import math
from pathlib import Path
from types import SimpleNamespace
import unittest

import numpy as np

from cofly_l3_9_reid_complementary.evaluator import euler_zyx_to_quat
from cofly_l3_9_reid_complementary.run_native_reid import (
    look_angles, observe_descent_candidates, vehicle_speed, view_position,
)
from native_reid import evaluate

HERE = Path(__file__).resolve().parent
SPECS = [HERE / path for path in (
    "task_spec.json", "variants/s2_citysample/task_spec.json", "variants/s3_industrial_plant/task_spec.json",
)]


def fixture(task, pace=1.6):
    config = task["native_reid"]
    frames = []
    vehicles = {"long": {"length_m": 5.6}, "short": {"length_m": 4.2}}
    names = task["names"]
    target = "long" if config["selection"] == "longer" else "short"
    entry, exit = config["roof_entry_m"], config["roof_exit_m"]
    road = config["ground_z_ned_m"]
    anchor = config["structure_center_ned_m"]
    heading = math.radians(config["heading_deg"])
    axis = (math.cos(heading), math.sin(heading))
    side = (-axis[1], axis[0])
    start = entry - 18.0
    final_travel = max(config["minimum_vehicle_travel_m"] + 1.0, exit - start + 19.0)
    bridge = {"highest_z_ned_m": road - 9.0, "actors": ["native_deck"], "sample_count": 40}
    count = 20 + round(final_travel / (pace * 0.1)) + 26
    previous = 0.0

    def point(along, lateral, z):
        return [anchor[k] + along * axis[k] + lateral * side[k] for k in range(2)] + [z]

    for index in range(count):
        stamp = 1_000_000_000 + 100_000_000 * index
        progress = min(final_travel, max(0.0, (index - 11) * pace * 0.1))
        speed = (progress - previous) / 0.1
        previous = progress
        along = start + progress
        lost = entry + 1.0 <= along <= entry + 6.0
        before = index <= 12
        covered = entry <= along <= exit
        observations = {
            actor: {"name": actor, "length_m": data["length_m"], "center_ned_m": point(along, y, road - 1.0),
                    "yaw_deg": config["heading_deg"], "identity_readback": True,
                    "body_sweep_blocked": False, "grounded": True,
                    "overhead_structure_hits": [{"actor": "native_deck"}] if covered else []}
            for (actor, data), y in zip(vehicles.items(), (-2.1, 2.1), strict=True)
        }
        agents = {}
        for i, name in enumerate(names):
            drone_s = along + (12.0 if i == 0 else -12.0)
            above = entry <= drone_s <= exit
            floor_z = bridge["highest_z_ned_m"] if above else road
            station = point(drone_s, 0.0, floor_z - 5.2)
            seen = [] if lost else list(vehicles) if before else [target]
            agents[name] = {"position_world_ned_m": station, "velocity_world_ned_mps": [speed * v for v in axis] + [0.0],
                            "ground_clearance_m": 5.2, "collision": False,
                            "native_surface_below": {"actor": "native_deck" if above else "native_road",
                                                     "point_ned_m": point(drone_s, 0.0, floor_z)},
                            "camera": {"position_world_ned_m": station, "simulation_timestamp_ns": stamp,
                                       "selected_vehicle": seen[0] if seen else None,
                                       "native_occlusion_vehicles": list(vehicles) if lost else [],
                                       "visible_vehicles": {actor: {"complete": True, "framing_heading_error_deg": 0.0}
                                                            for actor in seen}}}
        frames.append({"frame": index, "t_s": index / 10.0, "simulation_timestamp_ns": stamp,
                       "vehicles": observations, "agents": agents})
    return {"registered_vehicles": vehicles, "bridge_profile": bridge, "frames": frames}


class ReidentificationTests(unittest.TestCase):
    def test_three_native_observation_sequences(self):
        for path in SPECS:
            with self.subTest(path=path):
                spec = json.loads(path.read_text())
                result = evaluate(spec, fixture(spec))
                self.assertTrue(result["success"], result)

    def test_looking_away_without_native_occlusion_fails(self):
        task = json.loads(SPECS[0].read_text())
        data = fixture(task)
        for row in data["frames"]:
            for agent in row["agents"].values():
                agent["camera"]["native_occlusion_vehicles"] = []
        self.assertFalse(evaluate(task, data)["checks"]["continuous_native_occlusion"])

    def test_switching_the_rear_camera_to_the_other_vehicle_fails(self):
        task = json.loads(SPECS[1].read_text())
        data = fixture(task)
        for row in data["frames"][22:]:
            row["agents"]["Drone2"]["camera"]["selected_vehicle"] = "short"
        self.assertFalse(evaluate(task, data)["checks"]["same_vehicle_simultaneous_front_and_rear_hold"])

    def test_reidentification_waits_until_the_vehicles_leave_the_bridge(self):
        task = json.loads(SPECS[0].read_text())
        data = fixture(task)
        for frame in data["frames"][22:]:
            frame["vehicles"]["long"]["overhead_structure_hits"] = [{"actor": "native_deck"}]
        covered = evaluate(task, data)
        self.assertTrue(covered["checks"]["continuous_native_occlusion"])
        self.assertFalse(covered["checks"]["same_vehicle_identified_after_occlusion"])
        for frame in data["frames"][-70:]:
            frame["vehicles"]["long"]["overhead_structure_hits"] = []
        self.assertTrue(evaluate(task, data)["success"])

    def test_one_camera_under_the_bridge_fails_even_after_correct_reidentification(self):
        task = json.loads(SPECS[0].read_text())
        data = fixture(task)
        frame = next(f for f in data["frames"] if f["agents"]["Drone1"]["native_surface_below"]["actor"] == "native_deck")
        drone = frame["agents"]["Drone1"]
        drone["position_world_ned_m"] = drone["position_world_ned_m"].copy()
        drone["position_world_ned_m"][2] = data["bridge_profile"]["highest_z_ned_m"] + 1.0
        self.assertFalse(evaluate(task, data)["checks"]["both_drones_crossed_above_native_bridge"])

    def test_stationary_photography_cannot_replace_tracking_the_moving_vehicle(self):
        task = json.loads(SPECS[2].read_text())
        data = fixture(task, pace=0.4)
        for frame in data["frames"]:
            for drone in frame["agents"].values():
                drone["velocity_world_ned_mps"] = [0.0, 0.0, 0.0]
        result = evaluate(task, data)
        self.assertFalse(result["checks"]["same_vehicle_continuous_front_and_rear_tracking"])
        self.assertFalse(result["success"])

    def test_a_blocked_vehicle_or_teleport_fails(self):
        task = json.loads(SPECS[2].read_text())
        data = fixture(task)
        teleported = deepcopy(data)
        teleported["frames"][17]["vehicles"]["long"]["center_ned_m"][0] += 10.0
        self.assertFalse(evaluate(task, teleported)["checks"]["vehicle_sweep_and_motion_safe"])
        data["frames"][18]["vehicles"]["long"]["body_sweep_blocked"] = True
        self.assertFalse(evaluate(task, data)["checks"]["vehicle_sweep_and_motion_safe"])

    def test_s2_keeps_the_surveyed_bridge_altitude_after_both_crossings(self):
        config = json.loads(SPECS[1].read_text())["native_reid"]
        axis, right = np.eye(3)[:2]
        target = np.array([17.0, 3.6, 4.3])
        height = config["ground_z_ned_m"] - config["view_height_agl_m"]
        names = ("Drone1", "Drone2")
        agents = {name: {"position_world_ned_m": view_position(target, axis, right, name, -9.0).tolist(),
                         "velocity_world_ned_mps": [0.5, 0.0, 0.0]} for name in names}
        vehicles = {"truck": {"overhead_structure_hits": []}}
        scorer = SimpleNamespace(interruption=True, crossed_bridge=set(names))
        self.assertFalse(observe_descent_candidates(agents, vehicles, scorer, axis, right, target, height, .5, config))
        s1 = json.loads(SPECS[0].read_text())["native_reid"]
        permitted = observe_descent_candidates(agents, vehicles, scorer, axis, right, target, height, .5, s1)
        self.assertEqual(set(permitted), set(names))

    def test_gimbal_compensates_body_pitch_during_vehicle_braking(self):
        config = json.loads(SPECS[0].read_text())["native_reid"]
        agent = {"position_world_ned_m": [0.0, 0.0, 0.0], "quaternion_xyzw": euler_zyx_to_quat(0, 6, 0),
                 "camera": {"position_world_ned_m": [0.45, 0.0, 0.0]}}
        target = np.array([8.0, 0.0, 4.0])
        _, stabilized = look_angles({"Drone2": agent}, target, stabilize=True)
        expected_world_pitch = -math.degrees(math.atan2(4.0, 8.0 - .45))
        self.assertAlmostEqual(stabilized["Drone2"] + 6.0, expected_world_pitch)
        self.assertAlmostEqual(vehicle_speed(config, .2, .5), math.sqrt(2.0 * .30 * .2))


if __name__ == "__main__":
    unittest.main()
