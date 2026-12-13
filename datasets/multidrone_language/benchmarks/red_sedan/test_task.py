"""Discriminating cases for the two-agent end condition, using analytic poses."""
import copy
import math
import unittest

from task import NAMES, evaluate, make_task


def fixture():
    task = make_task()
    frames = []
    for i in range(14):
        stamp = 1_000_000_000 + i * 100_000_000
        agents = {}
        for name in NAMES:
            pose = task["agents"][name]["goal" if i else "start"]
            angle = math.radians(pose["yaw_deg"]) / 2
            q = [0, 0, math.sin(angle), math.cos(angle)]
            agents[name] = {
                "position_world_ned_m": pose["world_ned_m"], "quaternion_xyzw": q,
                "velocity_world_ned_mps": [0, 0, 0], "collision": False,
                "camera": {"position_world_ned_m": pose["world_ned_m"], "quaternion_xyzw": q,
                           "hfov_deg": 75, "size_px": [640, 360], "red_pixels_in_car_roi": 5000,
                           "first_hit_actor": [task["car"]["label"]] * 5, "simulation_timestamp_ns": stamp},
            }
        frames.append({"simulation_timestamp_ns": stamp, "agents": agents})
    return task, frames


class ScoreTests(unittest.TestCase):
    def test_success_and_duration(self):
        task, frames = fixture()
        result = evaluate(task, frames)
        self.assertTrue(result["success"])
        self.assertAlmostEqual(result["joint_terminal_hold_s"], 1.2)

    def test_role_swap(self):
        task, frames = fixture()
        for f in frames[1:]:
            a = f["agents"]
            a["Drone1"], a["Drone2"] = a["Drone2"], a["Drone1"]
        self.assertFalse(evaluate(task, frames)["success"])

    def test_heading_visibility_speed_and_contact(self):
        task, base = fixture()
        for i, field, value, camera in (
            (-1, "quaternion_xyzw", [0, 0, 0, 1], False),
            (0, "first_hit_actor", ["other"] * 5, True),
            (0, "red_pixels_in_car_roi", 0, True),
            (-1, "velocity_world_ned_mps", [0, 0, 0.3], False),
            (4, "collision", True, False),
            (2, "simulation_timestamp_ns", 1, True),
        ):
            with self.subTest(field=field):
                frames = copy.deepcopy(base)
                row = frames[i]["agents"]["Drone1"]
                (row["camera"] if camera else row)[field] = value
                self.assertFalse(evaluate(task, frames)["success"])

    def test_joint_hold_and_gaps(self):
        task, frames = fixture()
        self.assertFalse(evaluate(task, frames[:-4])["success"])
        frames[6]["agents"]["Drone2"]["velocity_world_ned_mps"] = [1, 0, 0]
        self.assertFalse(evaluate(task, frames)["success"])
        task, frames = fixture()
        del frames[7]
        self.assertFalse(evaluate(task, frames)["success"])

    def test_midflight_separation(self):
        task, frames = fixture()
        frames[1]["agents"]["Drone2"]["position_world_ned_m"] = frames[1]["agents"]["Drone1"]["position_world_ned_m"]
        self.assertFalse(evaluate(task, frames)["success"])


if __name__ == "__main__":
    unittest.main()
