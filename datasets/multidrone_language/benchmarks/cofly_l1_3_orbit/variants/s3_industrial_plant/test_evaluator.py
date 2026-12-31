"""Unit tests for CoFly-S L1-3 S3 (Map_ChemicalPlant_1 striped chimney CCW ring orbit)."""
from __future__ import annotations

import copy
import math
from pathlib import Path
import sys
import tempfile
import unittest

import av
import numpy as np

THIS_DIR = Path(__file__).resolve().parent
if str(THIS_DIR) not in sys.path:
    sys.path.insert(0, str(THIS_DIR))

from controller import (  # noqa: E402
    DemoVideoWriter,
    STEP,
    build_orbit_plan,
    configure_fleet,
    overview_camera_spec,
    reference_pose,
    render_demo_frame,
    simulate_reference_trajectory,
    wait_for_ring_deployment,
)
from evaluator import evaluate, frame_geometry, load_task_spec, wrap_deg  # noqa: E402


class L13S3IndustrialPlantTests(unittest.TestCase):
    def setUp(self) -> None:
        self.spec = load_task_spec(THIS_DIR / "task_spec.json")
        self.plan = build_orbit_plan(self.spec)

    def test_schema_and_prompt_contract(self) -> None:
        self.assertEqual(self.spec["parent_task_id"], "L1-3")
        self.assertEqual(self.spec["variant_id"], "s3_industrial_plant")
        self.assertEqual(self.spec["scene_slot"], "S3")
        self.assertEqual(self.spec["task_id"], "L1-3__s3_industrial_plant")
        self.assertEqual(self.spec["scene_id"], "industrial_plant")
        self.assertEqual(self.spec["backend"], "unrealzoo")
        self.assertEqual(self.spec["map"], "Map_ChemicalPlant_1")
        self.assertLessEqual(len(self.spec["prompt_zh"]), 55)
        self.assertGreater(len(self.spec["prompt_zh"]), 10)
        self.assertEqual(len(self.spec["milestones_zh"]), 3)

    def test_variable_fleet_and_uneven_orbit(self) -> None:
        self.assertEqual(configure_fleet(self.spec, None, None), self.spec)
        self.assertEqual(configure_fleet(self.spec, 3, "surveyed"), self.spec)
        self.assertEqual(len(self.spec["names"]), 3)
        for count in (2, 3, 4):
            for formation in ("surveyed", "staggered"):
                with self.subTest(count=count, formation=formation):
                    spec = configure_fleet(self.spec, count, formation)
                    frames = simulate_reference_trajectory(spec, build_orbit_plan(spec))
                    result = evaluate(spec, frames)
                    self.assertTrue(result["success"], result)
                    if count == 3:
                        self.assertGreater(result["max_orbit_spacing_error_deg"], 15)
                    frames[len(frames) // 2]["agents"][spec["names"][-1]]["collision"] = True
                    self.assertFalse(evaluate(spec, frames)["success"])

    def test_positive_nominal_reference_and_hud(self) -> None:
        frames = simulate_reference_trajectory(self.spec, self.plan)
        res = evaluate(self.spec, frames)
        self.assertTrue(res["success"], res)
        self.assertEqual(res["milestones_reached"], list(self.spec["milestone_order"]))
        self.assertGreaterEqual(res["min_orbit_angle_deg"], 355.0)
        self.assertLessEqual(res["max_orbit_angle_deg"], 390.0)
        self.assertLessEqual(res["max_reverse_angle_deg"], 8.0)
        self.assertGreaterEqual(res["joint_terminal_hold_s"], 1.5)
        self.assertGreaterEqual(res["target_in_frame_fraction"], 0.85)
        self.assertGreaterEqual(res["min_separation_m"], 2.5)
        self.assertEqual(res["downwash_violations"], 0)

        imgs = {k: np.full((720, 1280, 3), 64, dtype=np.uint8) for k in ("overview", *self.spec["names"])}
        geom = frame_geometry(self.spec, frames[-1]["agents"])
        with tempfile.TemporaryDirectory() as tmpdir:
            mp4 = Path(tmpdir) / "smoke.mp4"
            writer = DemoVideoWriter(mp4, width=1920, height=1080, nominal_hz=10)
            for idx in (0, len(frames) // 2, len(frames) - 1):
                f = frames[idx]
                trails = {n: [fr["agents"][n]["position_world_ned_m"][:2] for fr in frames[:idx + 1]] for n in self.spec["names"]}
                bgr = render_demo_frame(imgs, self.spec, self.plan, f["agents"], f["t_s"], res["milestones"], geom=geom, min_orbit_deg=360.0 if idx > 0 else 0.0, hold_s=2.0, trails_xy=trails)
                self.assertEqual(bgr.shape, (1080, 1920, 3))
                writer.add_bgr(bgr, f["simulation_timestamp_ns"], frames[0]["simulation_timestamp_ns"])
            writer.close()
            with av.open(str(mp4)) as container:
                self.assertEqual(container.streams.video[0].width, 1920)
                self.assertEqual(container.streams.video[0].height, 1080)

    def test_positive_role_permuted_and_autonomous_radius_altitude_variation(self) -> None:
        spec = configure_fleet(self.spec, 4, "surveyed")
        perm = {"Drone1": "Drone4", "Drone2": "Drone1", "Drone3": "Drone2", "Drone4": "Drone3"}
        frames = simulate_reference_trajectory(
            spec,
            build_orbit_plan(spec),
            role_permutation=perm,
            orbit_radius_override_m=10.8,
            orbit_z_override_m=87.4,
        )
        res = evaluate(spec, frames)
        self.assertTrue(res["success"], res)
        self.assertGreater(res["milestones"]["ring_deployment"]["locked_orbit_radius_m"], 10.2)

    def test_negatives_clockwise_short_hold_and_predeployed_ring(self) -> None:
        cw_frames = simulate_reference_trajectory(self.spec, self.plan)
        cx, cy = self.spec["target"]["center_2d_ned_m"]
        for fr in cw_frames:
            for ag in fr["agents"].values():
                p = ag["position_world_ned_m"]
                p[1] = 2.0 * cy - p[1]
                ag["camera"]["position_world_ned_m"][1] = p[1]
        res_cw = evaluate(self.spec, cw_frames)
        self.assertFalse(res_cw["success"])

        last_t = self.plan["times"]["t4"] + 0.5 * self.spec["criteria"]["joint_hold_s"]
        short_frames = simulate_reference_trajectory(self.spec, self.plan)[:int(last_t / STEP) + 1]
        res_short = evaluate(self.spec, short_frames)
        self.assertFalse(res_short["success"])
        self.assertFalse(res_short["checks"]["joint_terminal_hold"])

        pre_frames = copy.deepcopy(simulate_reference_trajectory(self.spec, self.plan))
        for idx, n in enumerate(self.spec["names"]):
            ang = math.radians(idx * 90.0)
            pre_frames[0]["agents"][n]["position_world_ned_m"] = [cx + 9.0 * math.cos(ang), cy + 9.0 * math.sin(ang), 88.0]
        res_pre = evaluate(self.spec, pre_frames)
        self.assertFalse(res_pre["success"])
        self.assertFalse(res_pre["checks"]["initial_staging"])

    def test_orbit_waits_for_measured_ring_deployment(self) -> None:
        times = dict(self.plan["times"])
        name = self.spec["names"][0]
        wait_for_ring_deployment(self.plan, times["t3"], times["t3"] + 1.0)
        _, _, phase = reference_pose(self.plan, name, times["t3"] + 1.5 * STEP)
        self.assertEqual(phase, "RING LOCK")
        self.assertAlmostEqual(self.plan["times"]["t4"] - times["t4"], 2 * STEP)
        self.assertTrue(evaluate(self.spec, simulate_reference_trajectory(self.spec, self.plan))["success"])
        with self.assertRaises(RuntimeError):
            wait_for_ring_deployment(self.plan, times["t3"] + 1.0, times["t3"] + 1.0)

    def test_overview_camera_has_valid_attitude(self) -> None:
        ov = overview_camera_spec(self.spec)
        self.assertEqual(len(ov["quaternion_xyzw"]), 4)
        ground_z = self.spec["target"]["ground_z_ned_m"]
        self.assertGreater(ground_z - ov["position_world_ned_m"][2], 30.0)
        self.assertEqual(round(wrap_deg(185.0)), -175)


if __name__ == "__main__":
    unittest.main()
