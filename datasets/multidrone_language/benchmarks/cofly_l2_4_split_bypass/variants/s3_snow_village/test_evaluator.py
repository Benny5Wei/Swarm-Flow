"""Unit tests for L2-4 S3 (snow_village) role-agnostic evaluator."""

from __future__ import annotations

import copy
from pathlib import Path
import sys
import unittest


_HERE = Path(__file__).resolve().parent
if str(_HERE) not in sys.path:
    sys.path.insert(0, str(_HERE))

from controller import SplitBypassPlanner  # noqa: E402
from evaluator import NAMES, default_task_spec, evaluate  # noqa: E402


class SnowVillageEvaluatorTests(unittest.TestCase):
    def setUp(self) -> None:
        self.spec = default_task_spec()
        self.planner = SplitBypassPlanner(self.spec)
        self.traj = self.planner.build_synthetic_trajectory(hz=20.0)

    def test_prompt_and_schema_contract(self) -> None:
        self.assertEqual(self.spec["variant_id"], "L2-4__s3_snow_village")
        self.assertEqual(self.spec["scene_slot"], "S3")
        self.assertEqual(self.spec["map"], "PostSoviet_Village")
        self.assertLessEqual(len(self.spec["prompt_zh"]), 55)

    def test_nominal_trajectory_passes(self) -> None:
        metrics = evaluate(self.traj, self.spec)
        self.assertTrue(metrics["success"], metrics)
        self.assertEqual(metrics["score"], 1.0)

    def test_role_swapped_drones_pass(self) -> None:
        swapped = copy.deepcopy(self.traj)
        perm = {"Drone1": "Drone4", "Drone2": "Drone3", "Drone3": "Drone1", "Drone4": "Drone2"}
        for frame in swapped["frames"]:
            frame["agents"] = {perm[k]: v for k, v in frame["agents"].items()}
        metrics = evaluate(swapped, self.spec)
        self.assertTrue(metrics["success"], metrics)

    def test_all_four_same_side_fails_split(self) -> None:
        bad = copy.deepcopy(self.traj)
        for frame in bad["frames"]:
            for n in NAMES:
                p = frame["agents"][n]["pos_ned_m"]
                if abs(p[1] - self.spec["site"]["landmark"]["center_ned_m"][1]) < 6.0 and p[0] < -1516.68:
                    p[0] += 21.0
        metrics = evaluate(bad, self.spec)
        self.assertFalse(metrics["success"])
        self.assertFalse(metrics["checks"]["split_two_vs_two_around_barn"])

    def test_no_rejoin_abreast_fails(self) -> None:
        bad = copy.deepcopy(self.traj)
        last = bad["frames"][-1]["agents"]
        for i, n in enumerate(NAMES):
            last[n]["pos_ned_m"][1] = -1184.0 + (i - 1.5) * 4.0
            last[n]["pos_ned_m"][0] = -1516.68
        metrics = evaluate(bad, self.spec)
        self.assertFalse(metrics["success"])
        self.assertFalse(metrics["checks"]["rejoin_abreast_north_of_barn"])

    def test_inter_drone_collision_fails(self) -> None:
        bad = copy.deepcopy(self.traj)
        mid = len(bad["frames"]) // 2
        bad["frames"][mid]["agents"]["Drone2"]["pos_ned_m"] = list(
            bad["frames"][mid]["agents"]["Drone1"]["pos_ned_m"]
        )
        metrics = evaluate(bad, self.spec)
        self.assertFalse(metrics["success"])
        self.assertFalse(metrics["checks"]["inter_drone_separation"])


if __name__ == "__main__":
    unittest.main()
