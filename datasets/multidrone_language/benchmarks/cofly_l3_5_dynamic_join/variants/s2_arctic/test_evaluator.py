"""Unit tests for CoFly-S L3-5 S2 (Arctic Dynamic Join & Workload Rebalance)."""
from __future__ import annotations

import copy
import math
from pathlib import Path
import sys
import unittest

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

from controller import (  # noqa: E402
    build_dynamic_join_schedule,
    overview_camera_spec,
    simulate_reference_trajectory,
)
from evaluator import (  # noqa: E402
    evaluate,
    inward_yaw_deg,
    load_task_spec,
    orbit_point_ned,
    projection,
    yaw_quat,
)


class L35S2ArcticTests(unittest.TestCase):
    def setUp(self):
        self.spec = load_task_spec()
        self.plan = build_dynamic_join_schedule(self.spec)
        self.frames, self.join_ev, self.handoffs = simulate_reference_trajectory(self.spec, self.plan)

    def test_prompt_and_milestones_short_and_clean(self):
        self.assertLessEqual(len(self.spec["prompt_zh"]), 55)
        self.assertEqual(self.spec["parent_task_id"], "L3-5")
        self.assertEqual(self.spec["scene_slot"], "S2")
        self.assertEqual(self.spec["scene_id"], "fishing_village")
        self.assertEqual(len(self.spec["milestones_zh"]), len(self.spec["milestone_order"]))
        for text in (self.spec["prompt_zh"], *self.spec["milestones_zh"]):
            for tok in ("Drone1", "Drone2", "Drone3", "GroupA", "GroupB", "`"):
                self.assertNotIn(tok, text)

    def test_positive_reference_and_event_free_pass(self):
        res = evaluate(self.spec, self.frames, join_event=self.join_ev, handoff_events=self.handoffs)
        self.assertTrue(res["success"], res)
        self.assertEqual(res["milestones_reached"], self.spec["milestone_order"])
        self.assertEqual(res["max_concurrency_observed"], 1)
        self.assertGreaterEqual(res["rally_hold_s"], 1.5)
        self.assertGreaterEqual(res["min_separation_m"], 2.0)

        ev_free = copy.deepcopy(self.frames)
        for fr in ev_free:
            for k in ("join_event", "handoff_1", "handoff_2", "handoff_event", "events"):
                fr.pop(k, None)
        res_free = evaluate(self.spec, ev_free)
        self.assertTrue(res_free["success"], res_free)

        ov = overview_camera_spec(self.spec)
        for fr in self.frames[::15]:
            for n, ag in fr["agents"].items():
                pr = projection(ag["position_world_ned_m"], ov["position_world_ned_m"], ov["quaternion_xyzw"], ov["hfov_deg"], 16.0 / 9.0)
                self.assertTrue(pr["in_frame"], f"{n} exited overview at t={fr['t_s']:.2f}s")

    def test_positive_permuted_drone_ids_pass(self):
        mapping = {"Drone1": "Drone2", "Drone2": "Drone3", "Drone3": "Drone1"}
        perm_frames = copy.deepcopy(self.frames)
        for fr in perm_frames:
            fr["agents"] = {mapping[k]: v for k, v in fr["agents"].items()}
        perm_join = copy.deepcopy(self.join_ev)
        perm_join["drone"] = mapping[perm_join["drone"]]
        perm_handoffs = copy.deepcopy(self.handoffs)
        for ho in perm_handoffs:
            ho["drone"] = mapping[ho["drone"]]
        res = evaluate(self.spec, perm_frames, join_event=perm_join, handoff_events=perm_handoffs)
        self.assertTrue(res["success"], res)
        self.assertEqual(res["inferred_roles"]["reinforcement"], "Drone1")

    def test_negative_duplicate_wrong_group_and_collision_fail(self):
        # 1) Duplicate work on T1
        frames_dup = copy.deepcopy(self.frames)
        t1_c = self.spec["targets"]["T1"]["center_2d_ned_m"]
        h1_idx = self.handoffs[0]["frame"]
        for fr in frames_dup[h1_idx + 10:h1_idx + 35]:
            fr["agents"]["Drone3"]["position_world_ned_m"] = [t1_c[0] - 8.0, t1_c[1], -24.5]
        ho_dup = copy.deepcopy(self.handoffs)
        ho_dup[0]["assigned_target"] = "T1"
        res_dup = evaluate(self.spec, frames_dup, join_event=self.join_ev, handoff_events=ho_dup)
        self.assertFalse(res_dup["success"])
        self.assertFalse(res_dup["checks"]["zero_duplicate_work"])

        # 2) Handoff 2 selects GroupA instead of GroupB
        ho_bad = copy.deepcopy(self.handoffs)
        ho_bad[1]["selected_group"] = "GroupA"
        res_bad = evaluate(self.spec, self.frames, join_event=self.join_ev, handoff_events=ho_bad)
        self.assertFalse(res_bad["success"])
        self.assertFalse(res_bad["checks"]["handoff_2_assist_most_remaining"])

        # 3) Truncated rally hold fails
        res_short = evaluate(self.spec, self.frames[:-20], join_event=self.join_ev, handoff_events=self.handoffs)
        self.assertFalse(res_short["success"])
        self.assertFalse(res_short["checks"]["full_rally_hold"])

        # 4) Airborne collision fails
        frames_col = copy.deepcopy(self.frames)
        frames_col[len(frames_col) // 2]["agents"]["Drone2"]["collision"] = True
        res_col = evaluate(self.spec, frames_col, join_event=self.join_ev, handoff_events=self.handoffs)
        self.assertFalse(res_col["success"])
        self.assertFalse(res_col["checks"]["collision_free"])


if __name__ == "__main__":
    unittest.main(verbosity=2)
