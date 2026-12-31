"""Check this variant's metadata and the active corridor scoring contract."""
import json
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "cofly_l2_5_morph_bypass"))
from test_review_corridor import planned_frames, specification
from review_corridor import evaluate


class ReviewedCityVariantTests(unittest.TestCase):
    def test_config_and_nominal_maneuver(self):
        spec = json.loads(Path(__file__).with_name("task_spec.json").read_text(encoding="utf-8"))
        self.assertEqual(spec["scene_id"], "citysample")
        self.assertEqual(spec["map"], "/Game/Map/Big_City_LVL")
        self.assertEqual(spec["scene_slot"], 'S1')
        self.assertLessEqual(len(spec["prompt_zh"]), 55)
        self.assertTrue(spec["candidate_sites"])
        for index, site in enumerate(spec["candidate_sites"]):
            with self.subTest(candidate=index):
                altitude = site["origin_ned_m"][2]
                task = dict(spec, site=dict(site, ground_z_ned_m=altitude + 5.0, bounds_r_m=[-3.1, 3.1]))
                score = evaluate(task, planned_frames(task))
                self.assertTrue(score["success"], score)

    def test_no_capture_can_pass_with_a_collision(self):
        spec = json.loads(Path(__file__).with_name("task_spec.json").read_text(encoding="utf-8"))
        task = specification(spec["maneuver"])
        frames = planned_frames(task)
        frames[100]["agents"]["Drone1"]["collision"] = True
        self.assertFalse(evaluate(task, frames)["success"])


if __name__ == "__main__":
    unittest.main()
