"""Positive and adversarial negative unit tests for CoFly-S L3-5 (Dynamic Join & Workload Rebalance)."""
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


class L35DynamicJoinTests(unittest.TestCase):
    def setUp(self):
        self.spec = load_task_spec()
        self.plan = build_dynamic_join_schedule(self.spec)
        self.frames, self.join_ev, self.handoffs = simulate_reference_trajectory(self.spec, self.plan)

    def test_prompt_and_milestones_short_and_clean(self):
        self.assertLessEqual(len(self.spec["prompt_zh"]), 60)
        self.assertEqual(len(self.spec["milestones_zh"]), len(self.spec["milestone_order"]))
        forbidden = ("Drone1", "Drone2", "Drone3", "GroupA", "GroupB", "`")
        for text in (self.spec["prompt_zh"], *self.spec["milestones_zh"]):
            for tok in forbidden:
                self.assertNotIn(tok, text, f"Forbidden token {tok!r} in {text!r}")

    def test_positive_autonomous_entry_over_150_ccw_rotated_rally_and_event_free_pass(self):
        """Positive autonomous test: event-free, custom entry azimuth, >150 deg CCW orbit, rotated east rally."""
        # Subcase A: Trajectory with ZERO join/handoff/progress_check JSON events passes via trajectory inference
        ev_free = copy.deepcopy(self.frames)
        for fr in ev_free:
            for k in ("join_event", "handoff_1", "handoff_2", "handoff_event", "events"):
                fr.pop(k, None)
        res_free = evaluate(self.spec, ev_free)
        self.assertTrue(res_free["success"], res_free)

        # Subcase B: Custom entry azimuth, 175 deg CCW orbit (>150 old cap!), r=10.5m, rotated east abreast rally
        spec = self.spec
        frames = []
        zero = 1_000_000_000_000
        step_ns = 100_000_000

        def _mk(idx, pos_map, yaw_map):
            stamp = zero + idx * step_ns
            agents = {}
            for n in ("Drone1", "Drone2", "Drone3"):
                p = list(pos_map[n])
                y = float(yaw_map[n])
                prev_p = frames[-1]["agents"][n]["position_world_ned_m"] if frames else p
                vel = [(p[k] - prev_p[k]) / 0.1 for k in range(3)] if frames else [0.0, 0.0, 0.0]
                agents[n] = {
                    "position_world_ned_m": p,
                    "velocity_world_ned_mps": vel,
                    "quaternion_xyzw": yaw_quat(y),
                    "collision": False,
                    "camera": {
                        "position_world_ned_m": p,
                        "quaternion_xyzw": yaw_quat(y, 4.0),
                        "hfov_deg": 86.0,
                        "size_px": [1280, 720],
                        "simulation_timestamp_ns": stamp,
                    },
                }
            frames.append({"frame": idx, "simulation_timestamp_ns": stamp, "t_s": idx * 0.1, "agents": agents})

        def _orbit_pt(tid, r_m, az_deg):
            ts = spec["targets"][tid]
            return orbit_point_ned(ts["center_2d_ned_m"], r_m, az_deg, ts["orbit_z_ned_m"])

        # Frame 0 staging
        s0 = {n: spec["agents"][n]["start"]["world_ned_m"] for n in ("Drone1", "Drone2", "Drone3")}
        _mk(0, s0, {"Drone1": 0.0, "Drone2": 0.0, "Drone3": 0.0})

        # Phase 1: D1 orbits T1 (r=10.5m, CCW 175 deg from az=200), D2 orbits T2 (r=11.0m, CCW 170 deg from az=20),
        # while D3 joins through corridor at t=2.0..3.5s and then orbits T5 (175 deg CCW)
        r1_p1 = _orbit_pt("T1", 10.5, 200.0)
        r2_p1 = _orbit_pt("T2", 11.0, 20.0)
        for k in range(1, 15):
            u = k / 14.0
            p1 = [s0["Drone1"][j] + u * (r1_p1[j] - s0["Drone1"][j]) for j in range(3)]
            p2 = [s0["Drone2"][j] + u * (r2_p1[j] - s0["Drone2"][j]) for j in range(3)]
            _mk(len(frames), {"Drone1": p1, "Drone2": p2, "Drone3": s0["Drone3"]}, {
                "Drone1": inward_yaw_deg(spec["targets"]["T1"]["center_2d_ned_m"], p1[:2]),
                "Drone2": inward_yaw_deg(spec["targets"]["T2"]["center_2d_ned_m"], p2[:2]),
                "Drone3": 0.0,
            })
        # Orbit T1 and T2 concurrently while D3 joins from x=-6 to x=35 at t=1.6..3.2 (while T1 & T2 are active)
        for k in range(1, 36):
            u = k / 35.0
            az1 = 200.0 - u * 175.0
            az2 = 20.0 - u * 170.0
            p1 = _orbit_pt("T1", 10.5, az1)
            p2 = _orbit_pt("T2", 11.0, az2)
            p3 = [-6.0 + min(1.0, u / 0.55) * 41.0, 56.0, -14.0]
            _mk(len(frames), {"Drone1": p1, "Drone2": p2, "Drone3": p3}, {
                "Drone1": inward_yaw_deg(spec["targets"]["T1"]["center_2d_ned_m"], p1[:2]),
                "Drone2": inward_yaw_deg(spec["targets"]["T2"]["center_2d_ned_m"], p2[:2]),
                "Drone3": 0.0,
            })
        p1_end = _orbit_pt("T1", 10.5, 25.0)
        # D2 moves T2 -> T3, D3 moves to T5 start (then settles 3 frames on ring)
        t3_start = _orbit_pt("T3", 11.0, 45.0)
        t5_start = _orbit_pt("T5", 11.0, 300.0)
        p2_end = _orbit_pt("T2", 11.0, -150.0)
        p3_join_end = list(frames[-1]["agents"]["Drone3"]["position_world_ned_m"])
        for k in range(1, 25):
            u = k / 24.0
            p2 = [p2_end[j] + u * (t3_start[j] - p2_end[j]) for j in range(3)]
            p3 = [p3_join_end[j] + u * (t5_start[j] - p3_join_end[j]) for j in range(3)]
            _mk(len(frames), {"Drone1": p1_end, "Drone2": p2, "Drone3": p3}, {
                "Drone1": 0.0,
                "Drone2": inward_yaw_deg(spec["targets"]["T3"]["center_2d_ned_m"], p2[:2]),
                "Drone3": inward_yaw_deg(spec["targets"]["T5"]["center_2d_ned_m"], p3[:2]),
            })
        for _ in range(3):
            _mk(len(frames), {"Drone1": p1_end, "Drone2": t3_start, "Drone3": t5_start}, {
                "Drone1": 0.0,
                "Drone2": inward_yaw_deg(spec["targets"]["T3"]["center_2d_ned_m"], t3_start[:2]),
                "Drone3": inward_yaw_deg(spec["targets"]["T5"]["center_2d_ned_m"], t5_start[:2]),
            })
        # D2 orbits T3, D3 orbits T5
        for k in range(1, 36):
            u = k / 35.0
            p2 = _orbit_pt("T3", 11.0, 45.0 - u * 175.0)
            p3 = _orbit_pt("T5", 11.0, 300.0 - u * 175.0)
            _mk(len(frames), {"Drone1": p1_end, "Drone2": p2, "Drone3": p3}, {
                "Drone1": 0.0,
                "Drone2": inward_yaw_deg(spec["targets"]["T3"]["center_2d_ned_m"], p2[:2]),
                "Drone3": inward_yaw_deg(spec["targets"]["T5"]["center_2d_ned_m"], p3[:2]),
            })
        p2_t3_end = _orbit_pt("T3", 11.0, -130.0)
        p3_t5_end = _orbit_pt("T5", 11.0, 125.0)
        # D3 moves T5 -> T4, settles 3 frames, and orbits T4 (175 deg CCW)
        t4_start = _orbit_pt("T4", 11.0, 10.0)
        for k in range(1, 25):
            u = k / 24.0
            p3 = [p3_t5_end[j] + u * (t4_start[j] - p3_t5_end[j]) for j in range(3)]
            _mk(len(frames), {"Drone1": p1_end, "Drone2": p2_t3_end, "Drone3": p3}, {
                "Drone1": 0.0,
                "Drone2": 0.0,
                "Drone3": inward_yaw_deg(spec["targets"]["T4"]["center_2d_ned_m"], p3[:2]),
            })
        for _ in range(3):
            _mk(len(frames), {"Drone1": p1_end, "Drone2": p2_t3_end, "Drone3": t4_start}, {
                "Drone1": 0.0,
                "Drone2": 0.0,
                "Drone3": inward_yaw_deg(spec["targets"]["T4"]["center_2d_ned_m"], t4_start[:2]),
            })
        for k in range(1, 36):
            u = k / 35.0
            p3 = _orbit_pt("T4", 11.0, 10.0 - u * 175.0)
            _mk(len(frames), {"Drone1": p1_end, "Drone2": p2_t3_end, "Drone3": p3}, {
                "Drone1": 0.0,
                "Drone2": 0.0,
                "Drone3": inward_yaw_deg(spec["targets"]["T4"]["center_2d_ned_m"], p3[:2]),
            })
        p3_t4_end = _orbit_pt("T4", 11.0, -165.0)
        # All 3 converge to a rotated abreast line inside east rally_zone (centroid [115, 44, -13], yaw=155 deg)
        rot_yaw = 155.0
        ux, uy = -math.sin(math.radians(rot_yaw)), math.cos(math.radians(rot_yaw))
        cx, cy, cz = 115.0, 44.0, -13.0
        ral_pts = {
            "Drone1": [cx - 4.5 * ux, cy - 4.5 * uy, cz],
            "Drone2": [cx, cy, cz],
            "Drone3": [cx + 4.5 * ux, cy + 4.5 * uy, cz],
        }
        cur_pts = {"Drone1": p1_end, "Drone2": p2_t3_end, "Drone3": p3_t4_end}
        for k in range(1, 25):
            u = k / 24.0
            # Route Drone1 around T3's exclusion zone via east corridor before rallying
            if u < 0.5:
                v = u / 0.5
                p1_cur = [p1_end[0] + v * (116.9 - p1_end[0]), p1_end[1], cz]
            else:
                v = (u - 0.5) / 0.5
                p1_cur = [116.9 + v * (ral_pts["Drone1"][0] - 116.9), p1_end[1] + v * (ral_pts["Drone1"][1] - p1_end[1]), cz]
            pm = {
                "Drone1": p1_cur,
                "Drone2": [cur_pts["Drone2"][j] + u * (ral_pts["Drone2"][j] - cur_pts["Drone2"][j]) for j in range(3)],
                "Drone3": [cur_pts["Drone3"][j] + u * (ral_pts["Drone3"][j] - cur_pts["Drone3"][j]) for j in range(3)],
            }
            _mk(len(frames), pm, {n: rot_yaw for n in cur_pts})
        for _ in range(20):
            _mk(len(frames), ral_pts, {n: rot_yaw for n in ral_pts})

        res_auto = evaluate(spec, frames)
        self.assertTrue(res_auto["success"], res_auto)

    def test_positive_dynamic_join_handoffs_and_overview_framing(self):
        ov = overview_camera_spec(self.spec)
        for fr in self.frames[::10]:
            for n, ag in fr["agents"].items():
                pr = projection(
                    ag["position_world_ned_m"],
                    ov["position_world_ned_m"],
                    ov["quaternion_xyzw"],
                    ov["hfov_deg"],
                    16.0 / 9.0,
                )
                self.assertTrue(pr["in_frame"], f"{n} exited overview at t={fr['t_s']:.2f}s (u={pr['u']}, v={pr['v']})")

        res = evaluate(self.spec, self.frames, join_event=self.join_ev, handoff_events=self.handoffs)
        self.assertTrue(res["success"], res)
        self.assertEqual(res["join_validation"], "ok")
        self.assertEqual(res["handoff_1_validation"], "ok")
        self.assertEqual(res["handoff_2_validation"], "ok")
        self.assertEqual(res["milestones_reached"], self.spec["milestone_order"])
        self.assertEqual(res["missing_towers"], [])
        self.assertEqual(res["duplicate_work_violations"], [])
        self.assertEqual(res["max_concurrency_observed"], 1)
        self.assertGreaterEqual(res["rally_hold_s"], 1.5)
        self.assertGreaterEqual(res["min_separation_m"], 2.0)
        self.assertEqual(res["downwash_violations"], 0)
        self.assertEqual(res["targets_summary"]["T1"]["completed_by"], "Drone1")
        self.assertEqual(res["targets_summary"]["T2"]["completed_by"], "Drone2")
        self.assertEqual(res["targets_summary"]["T3"]["completed_by"], "Drone2")
        self.assertEqual(res["targets_summary"]["T5"]["completed_by"], "Drone3")
        self.assertEqual(res["targets_summary"]["T4"]["completed_by"], "Drone3")

    def test_negative_reinforcement_duplicates_started_or_completed_tower_fails(self):
        frames = copy.deepcopy(self.frames)
        t1_c = self.spec["targets"]["T1"]["center_2d_ned_m"]
        # Force Drone3 to intrude into T1 (already started/completed by Drone1)
        h1_idx = self.handoffs[0]["frame"]
        for fr in frames[h1_idx + 20:h1_idx + 80]:
            fr["agents"]["Drone3"]["position_world_ned_m"] = [t1_c[0] - 8.0, t1_c[1], -9.0]

        handoffs = copy.deepcopy(self.handoffs)
        handoffs[0]["assigned_target"] = "T1"
        res = evaluate(self.spec, frames, join_event=self.join_ev, handoff_events=handoffs)
        self.assertFalse(res["success"])
        self.assertFalse(res["checks"]["zero_duplicate_work"])
        self.assertFalse(res["checks"]["join_and_handoff_1_valid"])
        self.assertGreater(len(res["duplicate_work_violations"]), 0)

    def test_negative_handoff_2_wrong_group_not_most_remaining_fails(self):
        # Subcase A: handoff_2 claims GroupA when GroupB actually has more remaining tasks
        handoffs = copy.deepcopy(self.handoffs)
        handoffs[1]["selected_group"] = "GroupA"
        res = evaluate(self.spec, self.frames, join_event=self.join_ev, handoff_events=handoffs)
        self.assertFalse(res["success"])
        self.assertFalse(res["checks"]["handoff_2_assist_most_remaining"])

        # Subcase B: In an alternate workload where GroupA has T4 (remaining=1) and GroupB finishes T2 & T3 (remaining=0),
        # choosing GroupB as selected_group must also fail.
        alt_spec = copy.deepcopy(self.spec)
        alt_spec["initial_assignments"] = {"GroupA": ["T1", "T4"], "GroupB": ["T2", "T3", "T5"]}
        handoffs_b = copy.deepcopy(self.handoffs)
        # Update progress checks to reflect alt_spec honestly while wrongly selecting GroupB on handoff_2
        handoffs_b[0]["progress_check"]["GroupA"] = {
            "assigned": ["T1", "T4"], "completed": [], "in_progress": ["T1"], "unstarted": ["T4"], "taken_earlier": [], "remaining_count": 2,
        }
        handoffs_b[0]["progress_check"]["GroupB"] = {
            "assigned": ["T2", "T3", "T5"], "completed": [], "in_progress": ["T2"], "unstarted": ["T3", "T5"], "taken_earlier": [], "remaining_count": 3,
        }
        handoffs_b[1]["selected_group"] = "GroupB"
        res_b = evaluate(alt_spec, self.frames, join_event=self.join_ev, handoff_events=handoffs_b)
        self.assertFalse(res_b["success"])
        self.assertFalse(res_b["checks"]["handoff_2_assist_most_remaining"])

    def test_negative_original_group_aborts_mid_orbit_when_joiner_arrives_fails(self):
        frames = copy.deepcopy(self.frames)
        t1_c = self.spec["targets"]["T1"]["center_2d_ned_m"]
        j_idx = self.join_ev["frame"]
        # Push Drone1 +3.5 m radially off T1 mid-orbit right as Drone3 joins
        for fr in frames[j_idx + 2:j_idx + 22]:
            p = fr["agents"]["Drone1"]["position_world_ned_m"]
            dx, dy = p[0] - t1_c[0], p[1] - t1_c[1]
            r = math.hypot(dx, dy)
            fr["agents"]["Drone1"]["position_world_ned_m"] = [p[0] + 3.5 * dx / r, p[1] + 3.5 * dy / r, p[2]]

        res = evaluate(self.spec, frames, join_event=self.join_ev, handoff_events=self.handoffs)
        self.assertFalse(res["success"])
        self.assertFalse(res["checks"]["original_groups_uninterrupted"])
        self.assertGreater(res["targets_summary"]["T1"]["aborted_attempts"], 0)

    def test_negative_omitted_tower_t4_fails(self):
        plan = copy.deepcopy(self.plan)
        t5_end = orbit_point_ned(
            self.spec["targets"]["T5"]["center_2d_ned_m"],
            self.spec["targets"]["T5"]["orbit_radius_m"],
            self.spec["targets"]["T5"]["start_az_ned_deg"] + self.spec["targets"]["T5"]["target_arc_deg"],
            self.spec["targets"]["T5"]["orbit_z_ned_m"],
        )
        t5_yaw = inward_yaw_deg(self.spec["targets"]["T5"]["center_2d_ned_m"], t5_end[:2])
        new_segs = []
        for seg in plan["schedules"]["Drone3"]:
            if seg["target_id"] == "T4":
                new_segs.append({
                    "kind": "hold", "t0": seg["t0"], "t1": seg["t1"],
                    "p0": t5_end, "p1": t5_end, "yaw0": t5_yaw, "yaw1": t5_yaw,
                    "target_id": None, "label": "SKIP T4",
                })
            else:
                new_segs.append(seg)
        plan["schedules"]["Drone3"] = new_segs
        frames, join_ev, handoffs = simulate_reference_trajectory(self.spec, plan)
        res = evaluate(self.spec, frames, join_event=join_ev, handoff_events=handoffs)
        self.assertFalse(res["success"])
        self.assertFalse(res["checks"]["all_towers_orbited_zero_omission"])
        self.assertIn("T4", res["missing_towers"])

    def test_negative_concurrency_gt_one_at_same_tower_fails(self):
        frames = copy.deepcopy(self.frames)
        t2_c = self.spec["targets"]["T2"]["center_2d_ned_m"]
        j_idx = self.join_ev["frame"]
        # Force Drone3 inside T2's 16 m occupancy zone while Drone2 is orbiting T2
        for fr in frames[j_idx:j_idx + 25]:
            fr["agents"]["Drone3"]["position_world_ned_m"] = [t2_c[0] + 6.0, t2_c[1] + 6.0, -8.5]

        res = evaluate(self.spec, frames, join_event=self.join_ev, handoff_events=self.handoffs)
        self.assertFalse(res["success"])
        self.assertFalse(res["checks"]["concurrency_within_cap"])
        self.assertGreater(res["max_concurrency_observed"], 1)

    def test_negative_early_join_or_wrong_group_assisted_without_json_fails(self):
        # Subcase A: Event-free trajectory passes cleanly (progress_check JSON not required)
        no_ev_frames = copy.deepcopy(self.frames)
        for fr in no_ev_frames:
            for k in ("join_event", "handoff_1", "handoff_2", "handoff_event", "events"):
                fr.pop(k, None)
        self.assertTrue(evaluate(self.spec, no_ev_frames)["success"])

        # Subcase B: Reinforcement joins and enters T5 BEFORE original groups start orbiting Phase 1
        early_frames = copy.deepcopy(no_ev_frames)
        t5_c = self.spec["targets"]["T5"]["center_2d_ned_m"]
        for fr in early_frames[2:15]:
            fr["agents"]["Drone3"]["position_world_ned_m"] = [t5_c[0] - 12.0, t5_c[1], -15.5]
        res_early = evaluate(self.spec, early_frames)
        self.assertFalse(res_early["success"])
        self.assertFalse(res_early["checks"]["join_and_handoff_1_valid"])

        # Subcase C: Wrong selected_group on handoff_2 when provided
        bad_ho = copy.deepcopy(self.handoffs)
        bad_ho[1]["selected_group"] = "GroupA"
        res_wrong = evaluate(self.spec, self.frames, join_event=self.join_ev, handoff_events=bad_ho)
        self.assertFalse(res_wrong["success"])
        self.assertFalse(res_wrong["checks"]["handoff_2_assist_most_remaining"])

    def test_negative_missing_or_short_rally_fails(self):
        # Truncate tail frames so terminal rally hold is < 1.5 s
        truncated = self.frames[:-30]
        res_short = evaluate(self.spec, truncated, join_event=self.join_ev, handoff_events=self.handoffs)
        self.assertFalse(res_short["success"])
        self.assertFalse(res_short["checks"]["full_rally_hold"])
        self.assertLess(res_short["rally_hold_s"], 1.5)

        # Move Drone3 out of rally zone during terminal hold
        frames_out = copy.deepcopy(self.frames)
        for fr in frames_out[-45:]:
            fr["agents"]["Drone3"]["position_world_ned_m"] = [96.0, 62.0, -12.0]
        res_out = evaluate(self.spec, frames_out, join_event=self.join_ev, handoff_events=self.handoffs)
        self.assertFalse(res_out["success"])
        self.assertFalse(res_out["checks"]["full_rally_hold"])

    def test_negative_spacing_breach_and_airborne_collision_fail(self):
        # Spacing breach (< 2.0 m separation)
        frames_sep = copy.deepcopy(self.frames)
        p1 = frames_sep[-10]["agents"]["Drone1"]["position_world_ned_m"]
        frames_sep[-10]["agents"]["Drone2"]["position_world_ned_m"] = [p1[0], p1[1] + 1.1, p1[2]]
        res_sep = evaluate(self.spec, frames_sep, join_event=self.join_ev, handoff_events=self.handoffs)
        self.assertFalse(res_sep["success"])
        self.assertFalse(res_sep["checks"]["separation_and_downwash_safe"])
        self.assertLess(res_sep["min_separation_m"], 2.0)

        # Airborne collision
        frames_col = copy.deepcopy(self.frames)
        frames_col[300]["agents"]["Drone3"]["collision"] = True
        res_col = evaluate(self.spec, frames_col, join_event=self.join_ev, handoff_events=self.handoffs)
        self.assertFalse(res_col["success"])
        self.assertFalse(res_col["checks"]["collision_free"])
        self.assertIn("Drone3", res_col["collisions"])

    def test_positive_permuted_drone_ids_and_swapped_groups_pass(self):
        """Positive permutation: swap GroupA, GroupB, and late-joining reinforcement drone IDs."""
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
        self.assertEqual(res["inferred_roles"]["groups"], {"GroupA": "Drone2", "GroupB": "Drone3"})
        self.assertEqual(res["inferred_roles"]["reinforcement"], "Drone1")
        self.assertEqual(res["targets_summary"]["T1"]["completed_by"], "Drone2")
        self.assertEqual(res["targets_summary"]["T2"]["completed_by"], "Drone3")
        self.assertEqual(res["targets_summary"]["T3"]["completed_by"], "Drone3")
        self.assertEqual(res["targets_summary"]["T5"]["completed_by"], "Drone1")
        self.assertEqual(res["targets_summary"]["T4"]["completed_by"], "Drone1")


if __name__ == "__main__":
    unittest.main(verbosity=2)
