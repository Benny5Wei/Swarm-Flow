"""Check this variant's metadata and the active corridor scoring contract."""
import json
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "cofly_l2_5_morph_bypass"))
from test_review_corridor import planned_frames, specification
from review_corridor import evaluate
from review_probe import prepare_candidate
from scout_survey import prepare_task


class ReviewedCityVariantTests(unittest.TestCase):
    def test_new_scout_sites_use_current_obstruction_probe(self):
        spec = json.loads(Path(__file__).with_name("task_spec.json").read_text(encoding="utf-8"))
        prepare_task(spec)
        self.assertNotIn("survey_provenance", spec)
        self.assertGreater(len(spec["candidate_sites"]), 1)
        site = spec["candidate_sites"][0]
        scout_start_ray, peek_ray = prepare_candidate(spec, site)["scout_seen"]
        self.assertEqual(scout_start_ray[1], peek_ray[1])
        self.assertNotEqual(scout_start_ray[0], peek_ray[0])
        self.assertLess(site["origin_ned_m"][2], -4.9)
        spec["site"] = dict(site, ground_z_ned_m=site["origin_ned_m"][2] + 5.0,
                            bounds_r_m=[-6.65, 12.0], scout_probe=[{"actor": "FixtureWall"}, None])
        score = evaluate(spec, planned_frames(spec))
        self.assertTrue(score["success"], score)

    def test_config_and_nominal_maneuver(self):
        spec = json.loads(Path(__file__).with_name("task_spec.json").read_text(encoding="utf-8"))
        self.assertEqual(spec["scene_id"], 'soulcity')
        self.assertEqual(spec["scene_slot"], 'S1')
        self.assertLessEqual(len(spec["prompt_zh"]), 55)
        self.assertTrue(spec["candidate_sites"])
        task = specification(spec["maneuver"])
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
