"""Unit tests for L2-6 S2 (ridge_ruins) hold-and-orbit role-agnostic evaluator."""

from __future__ import annotations

import copy
from pathlib import Path
import sys
import unittest


_HERE = Path(__file__).resolve().parent
if str(_HERE) not in sys.path:
    sys.path.insert(0, str(_HERE))

from controller import HoldAndOrbitPlanner  # noqa: E402
from evaluator import NAMES, default_task_spec, evaluate  # noqa: E402


class RidgeRuinsEvaluatorTests(unittest.TestCase):
    def setUp(self) -> None:
        self.spec = default_task_spec()
        self.planner = HoldAndOrbitPlanner(self.spec)
        self.traj = self.planner.build_synthetic_trajectory(hz=20.0)

    def test_prompt_and_schema_contract(self) -> None:
        self.assertEqual(self.spec["variant_id"], "L2-6__s2_ridge_ruins")
        self.assertEqual(self.spec["scene_slot"], "S2")
        self.assertEqual(self.spec["map"], "AncientRuins")
        self.assertLessEqual(len(self.spec["prompt_zh"]), 55)

    def test_nominal_trajectory_passes(self) -> None:
        metrics = evaluate(self.traj, self.spec)
        self.assertTrue(metrics["success"], metrics)
        self.assertEqual(metrics["score"], 1.0)

    def test_role_swapped_drones_pass(self) -> None:
        swapped = copy.deepcopy(self.traj)
        perm = {"Drone1": "Drone3", "Drone2": "Drone4", "Drone3": "Drone1", "Drone4": "Drone2"}
        for frame in swapped["frames"]:
            frame["agents"] = {perm[k]: v for k, v in frame["agents"].items()}
        metrics = evaluate(swapped, self.spec)
        self.assertTrue(metrics["success"], metrics)

    def test_clockwise_orbit_fails_ccw(self) -> None:
        bad = copy.deepcopy(self.traj)
        cy = float(self.spec["site"]["landmark"]["center_ned_m"][1])
        for frame in bad["frames"]:
            for n in ("Drone2", "Drone3"):
                # Mirror Y across pillar y=5 to reverse CCW -> CW
                y = frame["agents"][n]["pos_ned_m"][1]
                frame["agents"][n]["pos_ned_m"][1] = cy + (cy - y)
        metrics = evaluate(bad, self.spec)
        self.assertFalse(metrics["success"])
        self.assertFalse(metrics["checks"]["mobile_orbit_ccw_half_plus"])

    def test_overwatch_looking_away_fails_in_frame(self) -> None:
        bad = copy.deepcopy(self.traj)
        for frame in bad["frames"][200:350]:
            for n in ("Drone1", "Drone4"):
                frame["agents"][n]["cam_rot_deg"][1] = 175.0
        metrics = evaluate(bad, self.spec)
        self.assertFalse(metrics["success"])
        self.assertFalse(metrics["checks"]["overwatch_pillar_in_frame"])

    def test_inter_drone_collision_fails(self) -> None:
        bad = copy.deepcopy(self.traj)
        mid = len(bad["frames"]) // 2
        bad["frames"][mid]["agents"]["Drone3"]["pos_ned_m"] = list(
            bad["frames"][mid]["agents"]["Drone2"]["pos_ned_m"]
        )
        metrics = evaluate(bad, self.spec)
        self.assertFalse(metrics["success"])
        self.assertFalse(metrics["checks"]["inter_drone_separation"])


if __name__ == "__main__":
    unittest.main()
