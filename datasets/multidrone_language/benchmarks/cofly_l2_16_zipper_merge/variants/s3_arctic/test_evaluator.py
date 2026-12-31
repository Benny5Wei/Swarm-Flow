"""Unit tests for CoFly-S L2-16 S3 (Arctic ice-bay zipper merge)."""
from __future__ import annotations

import copy
from pathlib import Path
import re
import sys
import unittest

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

from controller import render_demo_frame, simulate_reference_trajectory  # noqa: E402
from evaluator import evaluate, heading_axes, load_spec  # noqa: E402


class L216S3ArcticTests(unittest.TestCase):
    def setUp(self):
        self.spec = load_spec()

    def test_prompt_and_schema_hygiene(self):
        self.assertEqual(self.spec["parent_task_id"], "L2-16")
        self.assertEqual(self.spec["variant_id"], "s3_arctic")
        self.assertEqual(self.spec["scene_slot"], "S3")
        self.assertEqual(self.spec["task_id"], "L2-16__s3_arctic")
        self.assertEqual(self.spec["scene_id"], "arctic")
        self.assertEqual(self.spec["backend"], "unrealzoo")
        self.assertEqual(self.spec["map"], "Arctic")
        self.assertLessEqual(len(self.spec["prompt_zh"]), 55)
        for txt in [self.spec["prompt_zh"]] + self.spec["milestones_zh"]:
            self.assertNotIn("`", txt)
            self.assertNotRegex(txt, r"Drone\d")
            self.assertIsNone(re.search(r"\[\s*-?\d+", txt))

    def test_positive_nominal_and_hud(self):
        traj = simulate_reference_trajectory(self.spec)
        res = evaluate(self.spec, traj)
        self.assertTrue(res["success"], res)
        self.assertEqual(res["merged_side_pattern"], ["L", "R", "L", "R"])

        mid = traj["frames"][len(traj["frames"]) // 2]
        dummy = {n: np.zeros((168, 300, 3), dtype=np.uint8) for n in self.spec["names"]}
        dummy["overview"] = np.zeros((720, 1280, 3), dtype=np.uint8)
        hud = render_demo_frame(
            dummy, self.spec, mid["agents"], mid["t_s"],
            active_milestone="zipper_merge_complete", trails_xy={n: [] for n in self.spec["names"]},
        )
        self.assertEqual(hud.shape, (1080, 1920, 3))

    def test_positive_role_agnostic_right_first_merge(self):
        traj = simulate_reference_trajectory(self.spec, first_side="R")
        res = evaluate(self.spec, traj)
        self.assertTrue(res["success"], res)
        self.assertEqual(res["merged_side_pattern"], ["R", "L", "R", "L"])

    def test_negative_non_alternating_merge_fails(self):
        traj = simulate_reference_trajectory(self.spec)
        frames = copy.deepcopy(traj["frames"])
        for fr in frames:
            if fr["t_s"] >= 6.0:
                p2 = list(fr["agents"]["Drone2"]["position_world_ned_m"])
                p3 = list(fr["agents"]["Drone3"]["position_world_ned_m"])
                fr["agents"]["Drone2"]["position_world_ned_m"] = p3
                fr["agents"]["Drone3"]["position_world_ned_m"] = p2
        traj["frames"] = frames
        res = evaluate(self.spec, traj)
        self.assertFalse(res["success"])
        self.assertFalse(res.get("checks", {}).get("zipper_merge_before_gate", False))

    def test_negative_late_merge_after_gate_fails(self):
        spec_mod = copy.deepcopy(self.spec)
        spec_mod["corridor"]["gate_s_m"] = 12.0
        traj = simulate_reference_trajectory(self.spec)
        res = evaluate(spec_mod, traj)
        self.assertFalse(res["success"])
        self.assertFalse(res.get("checks", {}).get("zipper_merge_before_gate", False))

    def test_negative_uneven_spacing_fails(self):
        traj = simulate_reference_trajectory(self.spec)
        fwd, _ = heading_axes(float(self.spec["corridor"]["heading_deg"]))
        for fr in traj["frames"]:
            if fr["t_s"] >= 5.0:
                p4 = fr["agents"]["Drone4"]["position_world_ned_m"]
                fr["agents"]["Drone4"]["position_world_ned_m"] = [p4[0] - 6.0 * fwd[0], p4[1] - 6.0 * fwd[1], p4[2]]
        res = evaluate(self.spec, traj)
        self.assertFalse(res["success"])
        self.assertFalse(res.get("checks", {}).get("zipper_merge_before_gate", False))


if __name__ == "__main__":
    unittest.main()
