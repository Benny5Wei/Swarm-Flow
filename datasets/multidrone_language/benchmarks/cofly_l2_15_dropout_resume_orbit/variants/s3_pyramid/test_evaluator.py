"""Unit tests for CoFly-S L2-15 S3 (Pyramid WestObelisk mid-flight dropout & breakpoint resume)."""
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
from evaluator import evaluate, load_spec  # noqa: E402


class L215S3PyramidTests(unittest.TestCase):
    def setUp(self):
        self.spec = load_spec()

    def test_prompt_and_schema_hygiene(self):
        self.assertEqual(self.spec["parent_task_id"], "L2-15")
        self.assertEqual(self.spec["variant_id"], "s3_pyramid")
        self.assertEqual(self.spec["scene_slot"], "S3")
        self.assertEqual(self.spec["task_id"], "L2-15__s3_pyramid")
        self.assertEqual(self.spec["scene_id"], "pyramid")
        self.assertEqual(self.spec["backend"], "unrealzoo")
        self.assertEqual(self.spec["map"], "Pyramid")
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
        traj = simulate_reference_trajectory(self.spec, dropout_drone="Drone2")
        res = evaluate(self.spec, traj)
        self.assertTrue(res["success"], res)
        self.assertEqual(res["dropped_drone"], "Drone2")
        self.assertEqual(set(res["survivors"]), {"Drone1", "Drone3"})

    def test_negative_unresumed_breakpoint_gap_fails(self):
        traj = simulate_reference_trajectory(self.spec)
        frames = copy.deepcopy(traj["frames"])
        cutoff = next(i for i, fr in enumerate(frames) if fr["t_s"] >= 18.0)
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
        for fr in traj_no_park["frames"]:
            if fr["t_s"] >= 14.8:
                fr["agents"]["Drone3"]["position_world_ned_m"] = [t2d[0], t2d[1] - 10.2, -13.0]
        res2 = evaluate(self.spec, traj_no_park)
        self.assertFalse(res2["success"])
        self.assertFalse(res2["checks"]["safe_park_hold"])

    def test_negative_collision_fails(self):
        traj = simulate_reference_trajectory(self.spec)
        traj["frames"][40]["agents"]["Drone1"]["collision"] = True
        res = evaluate(self.spec, traj)
        self.assertFalse(res["success"])
        self.assertFalse(res["checks"]["collision_free"])

    def test_industrial_slots_handle_any_failure_and_reject_camera_return(self):
        task_root = HERE.parents[1]
        for path in (task_root / "task_spec.json", task_root / "variants/s2_forest/task_spec.json"):
            spec = load_spec(path)
            for failed in spec["names"]:
                with self.subTest(slot=spec["scene_slot"], failed=failed):
                    traj = simulate_reference_trajectory(spec, dropout_drone=failed)
                    res = evaluate(spec, traj)
                    self.assertTrue(res["success"], res)
                    self.assertEqual(res["covered_union_deg"], 360.0)
                    frame = traj["frames"][-1]
                    camera = dict(frame["agents"][res["survivors"][0]]["camera"])
                    frame["agents"][failed]["camera"] = camera
                    self.assertFalse(evaluate(spec, traj)["checks"]["dropout_triggered_valid"])


if __name__ == "__main__":
    unittest.main()
