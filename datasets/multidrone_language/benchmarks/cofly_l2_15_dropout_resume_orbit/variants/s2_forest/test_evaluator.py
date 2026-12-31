"""Unit tests for CoFly-S L2-15 S2 (Forest lookout tower mid-flight dropout & breakpoint resume)."""
from __future__ import annotations

import copy
from pathlib import Path
import re
import sys
import unittest

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

from controller import ORBIT_END_S, TOTAL_END_S, render_demo_frame, simulate_reference_trajectory  # noqa: E402
from evaluator import evaluate, load_spec  # noqa: E402


class L215S2ForestTests(unittest.TestCase):
    def setUp(self):
        self.spec = load_spec()

    def test_prompt_and_schema_hygiene(self):
        self.assertEqual(self.spec["parent_task_id"], "L2-15")
        self.assertEqual(self.spec["variant_id"], "s2_forest")
        self.assertEqual(self.spec["scene_slot"], "S2")
        self.assertEqual(self.spec["task_id"], "L2-15__s2_forest")
        self.assertEqual(self.spec["scene_id"], "forest")
        self.assertEqual(self.spec["backend"], "airsim")
        self.assertEqual(self.spec["map"], "/Game/SwarmFlow/Field/Forest")
        self.assertLessEqual(len(self.spec["prompt_zh"]), 55)
        for txt in [self.spec["prompt_zh"]] + self.spec["milestones_zh"]:
            self.assertNotIn("`", txt)
            self.assertNotRegex(txt, r"Drone\d")
            self.assertIsNone(re.search(r"\[\s*-?\d+", txt))

    def test_positive_nominal_and_hud(self):
        traj = simulate_reference_trajectory(self.spec)
        res = evaluate(self.spec, traj)
        self.assertTrue(res["success"], res)
        self.assertGreaterEqual(res["covered_union_deg"], 359.0)
        self.assertLessEqual(res["uncovered_gap_deg"], 1.0)
        self.assertEqual(res["dropped_drone"], "Drone3")

        mid = traj["frames"][len(traj["frames"]) // 2]
        dummy = {n: np.zeros((225, 400, 3), dtype=np.uint8) for n in self.spec["names"]}
        dummy["overview"] = np.zeros((720, 1280, 3), dtype=np.uint8)
        hud = render_demo_frame(
            dummy, self.spec, mid["agents"], mid["t_s"],
            covered_deg=240.0, gap_deg=120.0, drop_d="Drone3",
            active_milestone="safe_park_and_handoff", trails_xy={n: [] for n in self.spec["names"]},
        )
        self.assertEqual(hud.shape, (1080, 1920, 3))

    def test_positive_role_agnostic_alt_dropout_drone(self):
        traj = simulate_reference_trajectory(self.spec, dropout_drone="Drone1")
        res = evaluate(self.spec, traj)
        self.assertTrue(res["success"], res)
        self.assertEqual(res["dropped_drone"], "Drone1")
        self.assertEqual(set(res["survivors"]), {"Drone2", "Drone3"})

    def test_negative_unresumed_breakpoint_gap_fails(self):
        traj = simulate_reference_trajectory(self.spec)
        # Freeze Drone1 and Drone2 shortly after dropout so breakpoint gap [185..240] stays uncovered
        frames = copy.deepcopy(traj["frames"])
        cutoff = next(i for i, fr in enumerate(frames) if fr["t_s"] >= 20.0)
        freeze = {n: copy.deepcopy(frames[cutoff]["agents"][n]) for n in ("Drone1", "Drone2")}
        for fr in frames[cutoff:]:
            for n in ("Drone1", "Drone2"):
                fr["agents"][n]["position_world_ned_m"] = list(freeze[n]["position_world_ned_m"])
                fr["agents"][n]["velocity_world_ned_mps"] = [0.0, 0.0, 0.0]
        traj["frames"] = frames
        res = evaluate(self.spec, traj)
        self.assertFalse(res["success"])
        self.assertFalse(res["checks"]["breakpoint_resume_coverage"])

    def test_negative_missing_event_or_no_park_fails(self):
        traj_no_ev = simulate_reference_trajectory(self.spec)
        traj_no_ev["events"] = []
        res1 = evaluate(self.spec, traj_no_ev)
        self.assertFalse(res1["success"])
        self.assertFalse(res1["checks"]["dropout_triggered_valid"])

        traj_no_park = simulate_reference_trajectory(self.spec)
        t2d = self.spec["target"]["target_2d_ned_m"]
        # Force Drone3 to stay on ring near center instead of parking outside safe_park_min_radius_m
        for fr in traj_no_park["frames"]:
            if fr["t_s"] >= 16.7:
                fr["agents"]["Drone3"]["position_world_ned_m"] = [t2d[0] - 8.5, t2d[1], -10.5]
        res2 = evaluate(self.spec, traj_no_park)
        self.assertFalse(res2["success"])
        self.assertFalse(res2["checks"]["safe_park_hold"])

    def test_negative_collision_fails(self):
        traj = simulate_reference_trajectory(self.spec)
        traj["frames"][50]["agents"]["Drone1"]["collision"] = True
        res = evaluate(self.spec, traj)
        self.assertFalse(res["success"])
        self.assertFalse(res["checks"]["collision_free"])


if __name__ == "__main__":
    unittest.main()
