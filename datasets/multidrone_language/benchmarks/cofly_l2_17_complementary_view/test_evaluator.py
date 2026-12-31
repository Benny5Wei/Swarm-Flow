"""L2-17 regression tests for each scene's two-camera trajectory contract."""
import itertools
import json
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from cofly_l2_17_complementary_view.controller import simulate_reference_trajectory
from cofly_l2_17_complementary_view.evaluator import evaluate, load_spec, resolve_winning_bay, yaw_quat


class ComplementaryViewTests(unittest.TestCase):
    suite = Path(__file__).parent

    def setUp(self):
        self.spec = load_spec(self.suite / "task_spec.json")

    def score(self, traj):
        result = evaluate(self.spec, traj)
        json.dumps(result, allow_nan=False)
        return result

    def test_prompt_and_assignment(self):
        self.assertLessEqual(len(self.spec["prompt_zh"]), 55)
        self.assertNotRegex(self.spec["prompt_zh"], r"Drone\d|红标|白标")
        self.assertEqual(len(self.spec["public_rubric_zh"]), len(self.spec["phase_order"]))
        self.assertEqual(len(self.spec["milestones_zh"]), len(self.spec["phase_order"]))
        states = [(b["cab_color"], b["rear_door_state"]) for b in self.spec["bays"]]
        self.assertCountEqual(states, [("Red", "Closed"), ("Red", "Open"), ("Yellow", "Open")])
        for permutation in itertools.permutations(states):
            for b, (color, door) in zip(self.spec["bays"], permutation):
                b.update(cab_color=color, rear_door_state=door)
            result = self.score(simulate_reference_trajectory(self.spec))
            self.assertTrue(result["success"], result)
            self.assertEqual(result["winning_bay"], resolve_winning_bay(self.spec)["bay_id"])

    def test_actual_flight_and_swapped_roles(self):
        traj = json.loads((self.suite / "trajectory.json").read_text())
        result = self.score(traj)
        self.assertTrue(result["success"], result)
        self.assertEqual(result["collisions"], [])
        for frame in traj["frames"]:
            agents = frame["agents"]
            agents["Drone1"], agents["Drone2"] = agents["Drone2"], agents["Drone1"]
        swapped = self.score(traj)
        self.assertTrue(swapped["success"], swapped)
        self.assertEqual(swapped["rear_scanner"], result["front_scanner"])

    def test_reject_bad_telemetry_and_premature_convergence(self):
        for case in ("nan", "missing", "sky", "collision", "close", "peek", "early", "gap", "terminal"):
            with self.subTest(case=case):
                frames = json.loads((self.suite / "trajectory.json").read_text())["frames"]
                agent = frames[0]["agents"]["Drone1"]
                if case == "nan":
                    agent["camera"]["position_world_ned_m"][0] = float("nan")
                elif case == "missing":
                    del agent["camera"]
                elif case == "sky":
                    for frame in frames:
                        frame["agents"]["Drone1"]["camera"]["quaternion_xyzw"] = yaw_quat(0, 90)
                elif case == "collision":
                    agent["collision"] = True
                elif case == "close":
                    pos = frames[0]["agents"]["Drone2"]["position_world_ned_m"].copy()
                    pos[0] += 1.99
                    agent["position_world_ned_m"] = pos
                elif case in ("peek", "early"):
                    height = 3 if case == "peek" else 7
                    frames[2]["agents"]["Drone1"]["position_world_ned_m"] = [
                        *self.spec["yard"]["center_xy_ned_m"], self.spec["site"]["ground_z_ned_m"] - height,
                    ]
                elif case == "gap":
                    del frames[10]
                else:
                    frames[-1]["agents"]["Drone1"]["velocity_world_ned_mps"][0] = 1
                self.assertFalse(self.score(frames)["success"])

    def test_reject_wrong_truck(self):
        traj = simulate_reference_trajectory(self.spec)
        winner = resolve_winning_bay(self.spec)
        for bay in self.spec["bays"]:
            if bay != winner:
                for frame in traj["frames"][-30:]:
                    for a in frame["agents"].values():
                        a["position_world_ned_m"][:2] = bay["center_ned_m"][:2]
                self.assertFalse(self.score(traj)["checks"]["overhead_joint_hold"])


if __name__ == "__main__":
    unittest.main()
