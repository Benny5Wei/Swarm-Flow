"""Positive (nominal, swapped IDs, swapped tower states) and adversarial negative tests for CoFly-S L3-11."""
from __future__ import annotations

import copy
import math
from pathlib import Path
import sys
import tempfile
import unittest

import av
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

from controller import (  # noqa: E402
    HZ,
    overview_camera_spec,
    render_demo_frame,
    simulate_reference_trajectory,
)
from evaluator import (  # noqa: E402
    compute_beacon_geometry,
    evaluate,
    load_task_spec,
    ned_m_to_ue_cm,
    projection,
    ue_cm_to_ned_m,
)


class CoflyL311CoastBeaconTests(unittest.TestCase):
    def setUp(self):
        self.task = load_task_spec()
        self.frames, self.scene_objects = simulate_reference_trajectory(self.task)

    def test_prompt_and_milestones_are_role_agnostic_and_concise(self):
        prompt = self.task["prompt_zh"]
        self.assertLessEqual(len(prompt), 58)
        self.assertNotIn("`", prompt)
        for forbidden in ("一号机", "二号机", "三号机", "甲组", "乙组", "Drone1", "Drone2", "Drone3", "T1", "T2", "T3", "T4"):
            self.assertNotIn(forbidden, prompt)
            for ms in self.task["milestones_zh"]:
                self.assertNotIn(forbidden, ms)
                self.assertNotIn("`", ms)
        self.assertEqual(len(self.task["milestones_zh"]), len(self.task["milestone_order"]))
        self.assertEqual(list(self.task["targets"].keys()), ["T1", "T2", "T3", "T4"])

    def test_nominal_beacon_recovery_passes(self):
        for pt in ([5400.0, -700.0, 1400.0], [4700.0, 3400.0, 2766.0], [-1800.0, -2400.0, 1700.0]):
            rt = ned_m_to_ue_cm(ue_cm_to_ned_m(pt))
            for a, b in zip(pt, rt):
                self.assertAlmostEqual(a, b, places=6)

        res = evaluate(self.task, self.frames, scene_objects=self.scene_objects)
        self.assertTrue(res["success"], res)
        self.assertEqual(res["dropout_agent"], "Drone1")
        self.assertEqual(set(res["survivors"]), {"Drone2", "Drone3"})
        self.assertEqual(res["milestones_reached"], self.task["milestone_order"])
        self.assertEqual(res["max_concurrency_observed"], 1)
        self.assertEqual(res["revisit_passed_violations"], [])
        self.assertGreaterEqual(res["rally_hold_s"], 1.5)
        self.assertGreaterEqual(res["min_separation_m"], 2.0)
        self.assertEqual(res["downwash_violations"], 0)
        self.assertGreaterEqual(res["min_agl_m"], 3.0)
        self.assertGreaterEqual(res["min_mast_clearance_m"], 12.0)
        self.assertEqual(res["collisions"], [])
        self.assertEqual(res["beacon_validation"], "ok")

        # Also passes purely from kinematics + physical scene_objects without per-frame beacon_states
        raw_frames = copy.deepcopy(self.frames)
        for f in raw_frames:
            f.pop("beacon_states", None)
        res_raw = evaluate(self.task, raw_frames, scene_objects=self.scene_objects)
        self.assertTrue(res_raw["success"], res_raw)

    def test_swapped_dropout_and_survivor_ids_pass(self):
        """Role-agnostic positive tests: Drone3 or Drone2 as primary/dropout passes."""
        stg = self.task["staging_slots"]

        init_a = {
            "Drone3": stg[0]["world_ned_m"],
            "Drone1": stg[1]["world_ned_m"],
            "Drone2": stg[2]["world_ned_m"],
        }
        frames_a, scene_a = simulate_reference_trajectory(
            self.task,
            original_inspector="Drone3",
            survivors=("Drone1", "Drone2"),
            initial_positions_ned=init_a,
        )
        res_a = evaluate(self.task, frames_a, scene_objects=scene_a)
        self.assertTrue(res_a["success"], res_a)
        self.assertEqual(res_a["dropout_agent"], "Drone3")
        self.assertEqual(set(res_a["survivors"]), {"Drone1", "Drone2"})

        init_b = {
            "Drone2": stg[0]["world_ned_m"],
            "Drone3": stg[1]["world_ned_m"],
            "Drone1": stg[2]["world_ned_m"],
        }
        frames_b, scene_b = simulate_reference_trajectory(
            self.task,
            original_inspector="Drone2",
            survivors=("Drone3", "Drone1"),
            initial_positions_ned=init_b,
        )
        res_b = evaluate(self.task, frames_b, scene_objects=scene_b)
        self.assertTrue(res_b["success"], res_b)
        self.assertEqual(res_b["dropout_agent"], "Drone2")
        self.assertEqual(set(res_b["survivors"]), {"Drone1", "Drone3"})

        # Swap survivors' rally slots
        swapped_rally = copy.deepcopy(frames_a)
        for fr in swapped_rally[-25:]:
            p1 = copy.deepcopy(fr["agents"]["Drone1"]["position_world_ned_m"])
            p2 = copy.deepcopy(fr["agents"]["Drone2"]["position_world_ned_m"])
            fr["agents"]["Drone1"]["position_world_ned_m"] = p2
            fr["agents"]["Drone2"]["position_world_ned_m"] = p1
        res_c = evaluate(self.task, swapped_rally, scene_objects=scene_a)
        self.assertTrue(res_c["success"], res_c)

    def test_different_passed_failed_tower_assignments_pass(self):
        """Different passed/failed/unvisited tower partitions work without hardcoding."""
        variants = [
            {"T1": "failed", "T2": "passed", "T3": "unvisited", "T4": "unvisited"},
            {"T1": "unvisited", "T2": "failed", "T3": "passed", "T4": "unvisited"},
        ]
        for status_map in variants:
            mod_task = copy.deepcopy(self.task)
            mod_task["initial_status"] = status_map
            frames_v, scene_v = simulate_reference_trajectory(mod_task)
            res_v = evaluate(mod_task, frames_v, scene_objects=scene_v)
            self.assertTrue(res_v["success"], f"Failed for {status_map}: {res_v}")

    def test_revisit_already_passed_green_tower_fails(self):
        """Adversarial negative: surviving drone revisits already-passed Green tower T1."""
        bad = copy.deepcopy(self.frames)
        t1_solo = self.task["targets"]["T1"]["solo_standoff_ned_m"]
        rec_start = next(i for i, f in enumerate(bad) if f["beacon_states"]["T2"] == "red")
        for i in range(rec_start + 15, rec_start + 30):
            bad[i]["agents"]["Drone2"]["position_world_ned_m"] = list(t1_solo)
            bad[i]["agents"]["Drone2"]["velocity_world_ned_mps"] = [0.0, 0.0, 0.0]
        res = evaluate(self.task, bad, scene_objects=self.scene_objects)
        self.assertFalse(res["success"])
        self.assertFalse(res["checks"]["no_revisit_already_passed"])
        self.assertGreater(len(res["revisit_passed_violations"]), 0)

    def test_skip_red_fault_tower_t2_fails(self):
        """Adversarial negative: surviving drones skip Red-fault tower T2."""
        bad = copy.deepcopy(self.frames)
        t2_solo = self.task["targets"]["T2"]["solo_standoff_ned_m"]
        t3_solo = self.task["targets"]["T3"]["solo_standoff_ned_m"]
        red_idx = next(i for i, f in enumerate(bad) if f["beacon_states"]["T2"] == "red")
        for i in range(red_idx + 1, len(bad)):
            p2 = bad[i]["agents"]["Drone2"]["position_world_ned_m"]
            if math.dist(p2, t2_solo) <= 4.0:
                bad[i]["agents"]["Drone2"]["position_world_ned_m"] = list(t3_solo)
            bad[i]["beacon_states"]["T2"] = "red"
        res = evaluate(self.task, bad, scene_objects=self.scene_objects)
        self.assertFalse(res["success"])
        self.assertFalse(res["checks"]["failed_points_reinspected"])

    def test_skip_unvisited_tower_fails(self):
        """Adversarial negative: surviving drones skip unvisited T3 or T4."""
        red_idx = next(i for i, f in enumerate(self.frames) if f["beacon_states"]["T2"] == "red")
        r_slots = self.task["rally_zone"]["slots"]
        for missing_tid, surv_idx, r_idx in (("T3", "Drone2", 0), ("T4", "Drone3", 1)):
            bad = copy.deepcopy(self.frames)
            solo = self.task["targets"][missing_tid]["solo_standoff_ned_m"]
            for i in range(red_idx + 1, len(bad)):
                p = bad[i]["agents"][surv_idx]["position_world_ned_m"]
                if math.dist(p, solo) <= 4.0:
                    bad[i]["agents"][surv_idx]["position_world_ned_m"] = list(r_slots[r_idx]["world_ned_m"])
                bad[i]["beacon_states"][missing_tid] = "off"
            res = evaluate(self.task, bad, scene_objects=self.scene_objects)
            self.assertFalse(res["success"])
            self.assertFalse(res["checks"]["unvisited_points_completed"])

    def test_failed_drone_does_not_exit_fails(self):
        """Adversarial negative: failed drone stays at T2 or enters rally zone instead of outer park."""
        red_idx = next(i for i, f in enumerate(self.frames) if f["beacon_states"]["T2"] == "red")
        t2_solo = self.task["targets"]["T2"]["solo_standoff_ned_m"]

        stay_at_t2 = copy.deepcopy(self.frames)
        for i in range(red_idx, len(stay_at_t2)):
            stay_at_t2[i]["agents"]["Drone1"]["position_world_ned_m"] = list(t2_solo)
            stay_at_t2[i]["agents"]["Drone1"]["velocity_world_ned_mps"] = [0.0, 0.0, 0.0]
        res_stay = evaluate(self.task, stay_at_t2, scene_objects=self.scene_objects)
        self.assertFalse(res_stay["success"])
        self.assertFalse(res_stay["checks"]["dropout_safe_exit"])

        join_rally = copy.deepcopy(self.frames)
        for i in range(len(join_rally) - 20, len(join_rally)):
            join_rally[i]["agents"]["Drone1"]["position_world_ned_m"] = [32.0, 62.0, -20.0]
        res_rally = evaluate(self.task, join_rally, scene_objects=self.scene_objects)
        self.assertFalse(res_rally["success"])
        self.assertFalse(res_rally["checks"]["dropout_safe_exit"])

    def test_concurrency_and_beacon_grounding_failures(self):
        """Adversarial negatives: >1 drone concurrently at a tower OR missing/ungrounded 3D beacon."""
        bad_conc = copy.deepcopy(self.frames)
        t4_xy = self.task["targets"]["T4"]["center_2d_ned_m"]
        # Move Drone2 right next to T4 mast while Drone3 is inspecting T4
        t4_idx = next(
            i for i, f in enumerate(bad_conc)
            if math.dist(f["agents"]["Drone3"]["position_world_ned_m"], self.task["targets"]["T4"]["solo_standoff_ned_m"]) <= 1.0
        )
        bad_conc[t4_idx]["agents"]["Drone2"]["position_world_ned_m"] = [t4_xy[0] - 10.0, t4_xy[1], -15.0]
        res_conc = evaluate(self.task, bad_conc, scene_objects=self.scene_objects)
        self.assertFalse(res_conc["success"])
        self.assertFalse(res_conc["checks"]["max_concurrency_1"])

        bad_bcn = copy.deepcopy(self.scene_objects)
        bad_bcn["status_beacons"]["T2"]["spawned"] = False
        res_bcn = evaluate(self.task, self.frames, scene_objects=bad_bcn)
        self.assertFalse(res_bcn["success"])
        self.assertFalse(res_bcn["checks"]["beacons_grounded"])

    def test_rally_and_safety_breaches_fail(self):
        """Adversarial negatives: short rally, separation, downwash, AGL, mast clearance, collision."""
        short_rally = copy.deepcopy(self.frames[:-12])
        res_short = evaluate(self.task, short_rally, scene_objects=self.scene_objects)
        self.assertFalse(res_short["success"])
        self.assertFalse(res_short["checks"]["rally_2drone_formation_hold"])

        bad_sep = copy.deepcopy(self.frames)
        bad_sep[40]["agents"]["Drone3"]["position_world_ned_m"] = list(bad_sep[40]["agents"]["Drone2"]["position_world_ned_m"])
        self.assertFalse(evaluate(self.task, bad_sep, scene_objects=self.scene_objects)["checks"]["separation"])

        bad_dw = copy.deepcopy(self.frames)
        p2 = bad_dw[40]["agents"]["Drone2"]["position_world_ned_m"]
        bad_dw[40]["agents"]["Drone3"]["position_world_ned_m"] = [p2[0] + 1.1, p2[1], p2[2] - 1.7]
        res_dw = evaluate(self.task, bad_dw, scene_objects=self.scene_objects)
        self.assertGreaterEqual(res_dw["min_separation_m"], 2.0)
        self.assertFalse(res_dw["checks"]["downwash_safety"])

        bad_agl = copy.deepcopy(self.frames)
        bad_agl[40]["agents"]["Drone1"]["position_world_ned_m"][2] = -1.5
        self.assertFalse(evaluate(self.task, bad_agl, scene_objects=self.scene_objects)["checks"]["min_agl_safety"])

        bad_mast = copy.deepcopy(self.frames)
        bad_mast[40]["agents"]["Drone1"]["position_world_ned_m"] = [52.0, -7.0, -13.0]
        self.assertFalse(evaluate(self.task, bad_mast, scene_objects=self.scene_objects)["checks"]["mast_clearance"])

        bad_col = copy.deepcopy(self.frames)
        bad_col[40]["agents"]["Drone2"]["collision"] = True
        self.assertFalse(evaluate(self.task, bad_col, scene_objects=self.scene_objects)["checks"]["collision_free"])

    def test_overview_framing_and_video_roundtrip(self):
        ov = overview_camera_spec(self.task)
        check_pts = [s["world_ned_m"] for s in self.task["staging_slots"]]
        check_pts.extend(t["solo_standoff_ned_m"] for t in self.task["targets"].values())
        check_pts.extend(compute_beacon_geometry(self.task, tid)["center_world_ned_m"] for tid in self.task["target_order"])
        check_pts.append(self.task["dropout"]["park_station"]["world_ned_m"])
        check_pts.extend(r["world_ned_m"] for r in self.task["rally_zone"]["slots"])
        for pt in check_pts:
            proj = projection(pt, ov["position_world_ned_m"], ov["quaternion_xyzw"], ov["hfov_deg"], 16.0 / 9.0)
            self.assertTrue(proj["in_frame"], f"Point {pt} out of overview frustum: {proj}")

        dummy = {k: np.full((720, 1280, 3), 40, np.uint8) for k in ("overview", *self.task["names"])}
        with tempfile.TemporaryDirectory() as tmp:
            out_mp4 = Path(tmp) / "test_demo.mp4"
            with av.open(str(out_mp4), mode="w", options={"movflags": "faststart"}) as container:
                stream = container.add_stream("libx264", rate=HZ)
                stream.width = 1920
                stream.height = 1080
                stream.pix_fmt = "yuv420p"
                for f in self.frames[:5]:
                    bgr = render_demo_frame(
                        dummy,
                        self.task,
                        f["agents"],
                        f["t_s"],
                        {"initial_staging": {"frame": 0, "t_s": 0.0}},
                        beacon_states=f["beacon_states"],
                    )
                    self.assertEqual(bgr.shape, (1080, 1920, 3))
                    vf = av.VideoFrame.from_ndarray(bgr[:, :, ::-1].copy(), format="rgb24")
                    for pkt in stream.encode(vf):
                        container.mux(pkt)
                for pkt in stream.encode():
                    container.mux(pkt)
            with av.open(str(out_mp4)) as container:
                decoded = list(container.decode(video=0))
                self.assertEqual(len(decoded), 5)
                self.assertEqual((decoded[0].width, decoded[0].height), (1920, 1080))


if __name__ == "__main__":
    unittest.main(verbosity=2)
