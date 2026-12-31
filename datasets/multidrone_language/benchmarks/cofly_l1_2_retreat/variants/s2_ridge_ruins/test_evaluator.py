"""Positive, role-permuted, autonomous, and adversarial tests for L1-2 S2 (AncientRuins)."""
from __future__ import annotations

import copy
import math
from pathlib import Path
import sys
import unittest

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

from controller import (  # noqa: E402
    STEP,
    overview_camera_spec,
    render_demo_frame,
    simulate_reference_trajectory,
)
from evaluator import (  # noqa: E402
    body_slot_to_ned,
    evaluate,
    frame_geometry,
    load_task_spec,
    projection,
    radial_center_ned,
    yaw_quat,
)


def _make_frame(spec: dict, index: int, stamp_ns: int, center_or_pos, *, yaw_deg: float | None = None, speed: float = 0.0, collision: bool = False) -> dict:
    if yaw_deg is None:
        yaw_deg = float(spec["site"]["heading_deg"])
    cam_cfg = spec["camera_mount"]
    q_body = yaw_quat(yaw_deg, 0.0)
    q_cam = yaw_quat(yaw_deg, float(cam_cfg["pitch_deg"]))
    agents = {}
    for name in spec["names"]:
        pos = list(center_or_pos[name]) if isinstance(center_or_pos, dict) else body_slot_to_ned(center_or_pos, yaw_deg, spec["formation"]["slots_body_m"][name])
        agents[name] = {
            "position_world_ned_m": pos,
            "velocity_world_ned_mps": [speed, 0.0, 0.0],
            "quaternion_xyzw": q_body,
            "collision": collision,
            "camera": {
                "position_world_ned_m": pos,
                "quaternion_xyzw": q_cam,
                "hfov_deg": float(cam_cfg["hfov_deg"]),
                "size_px": list(cam_cfg["size_px"]),
                "simulation_timestamp_ns": stamp_ns,
            },
        }
    return {"frame": index, "simulation_timestamp_ns": stamp_ns, "t_s": index * STEP, "agents": agents}


class L12S2RidgeRuinsTests(unittest.TestCase):
    def setUp(self):
        self.spec = load_task_spec()
        self.frames = simulate_reference_trajectory(self.spec)

    def test_schema_and_prompt_contract(self):
        self.assertEqual(self.spec["parent_task_id"], "L1-2")
        self.assertEqual(self.spec["variant_id"], "s2_ridge_ruins")
        self.assertEqual(self.spec["scene_slot"], "S2")
        self.assertEqual(self.spec["task_id"], "L1-2__s2_ridge_ruins")
        self.assertEqual(self.spec["scene_id"], "ridge_ruins")
        self.assertEqual(self.spec["backend"], "unrealzoo")
        self.assertEqual(self.spec["map"], "AncientRuins")
        self.assertLessEqual(len(self.spec["prompt_zh"]), 55)
        self.assertEqual(len(self.spec["milestones_zh"]), 4)
        for m in self.spec["milestones_zh"]:
            self.assertNotIn("`", m)
            for n in self.spec["names"]:
                self.assertNotIn(n, m)

    def test_positive_nominal_reference_and_hud(self):
        ov = overview_camera_spec(self.spec)
        pr_t = projection(self.spec["target"]["look_at_world_ned_m"], ov["position_world_ned_m"], ov["quaternion_xyzw"], ov["hfov_deg"])
        self.assertTrue(pr_t["in_frame"], f"Arch outside overview: {pr_t}")
        for fr in self.frames[::10]:
            for n, ag in fr["agents"].items():
                pr = projection(ag["position_world_ned_m"], ov["position_world_ned_m"], ov["quaternion_xyzw"], ov["hfov_deg"])
                self.assertTrue(pr["in_frame"], f"{n} outside overview: {pr}")

        res = evaluate(self.spec, self.frames)
        self.assertTrue(res["success"], res)
        self.assertEqual(res["milestones_reached"], self.spec["milestone_order"])
        self.assertAlmostEqual(res["final_retreat_increment_m"], 15.0, places=3)
        self.assertGreaterEqual(res["joint_terminal_hold_s"], 2.0)

        geom = frame_geometry(self.spec, self.frames[-1]["agents"])
        dummy = {n: np.zeros((720, 1280, 3), dtype=np.uint8) for n in (*self.spec["names"], "overview")}
        hud = render_demo_frame(
            dummy, self.spec, self.frames[-1]["agents"], self.frames[-1]["t_s"],
            res["milestones"], geom=geom, hold_s=2.4, trails_xy={n: [] for n in self.spec["names"]},
        )
        self.assertEqual(hud.shape, (1080, 1920, 3))

    def test_positive_role_permuted_and_autonomous_variation(self):
        t2d = self.spec["target"]["target_2d_ned_m"]
        u_ret = self.spec["site"]["retreat_unit_xy"]
        gz = self.spec["site"]["ground_z_ned_m"]
        yaw = float(self.spec["site"]["heading_deg"])
        zero, step_ns = 1_000_000_000_000, round(STEP * 1e9)
        custom_slots = {"Drone3": [0.0, -3.0, 0.0], "Drone1": [0.0, 0.0, 0.0], "Drone2": [0.0, 3.0, 0.0]}
        dists = [11.0, 15.0, 19.0, 22.0] + [25.0] * 25  # +14.0m retreat
        frames = []
        for i, d in enumerate(dists):
            c = radial_center_ned(t2d, u_ret, gz, d, 10.2)
            if i == 2:
                c[0] += 0.65 * (-u_ret[1])
                c[1] += 0.65 * u_ret[0]
            pos = {n: body_slot_to_ned(c, yaw, custom_slots[n]) for n in self.spec["names"]}
            frames.append(_make_frame(self.spec, i, zero + i * step_ns, pos, speed=0.0))
        res = evaluate(self.spec, frames)
        self.assertTrue(res["success"], res)

    def test_negative_short_retreat_overshoot_and_cross_track_fail(self):
        t2d = self.spec["target"]["target_2d_ned_m"]
        u_ret = self.spec["site"]["retreat_unit_xy"]
        gz = self.spec["site"]["ground_z_ned_m"]
        agl = self.spec["parameters"]["cruise_agl_m"]
        zero, step_ns = 1_000_000_000_000, round(STEP * 1e9)

        short_f = [_make_frame(self.spec, i, zero + i * step_ns, radial_center_ned(t2d, u_ret, gz, d, agl)) for i, d in enumerate([10.0, 14.0, 18.0] + [20.0] * 25)]
        self.assertFalse(evaluate(self.spec, short_f)["checks"]["retreat_distance_increment"])

        long_f = [_make_frame(self.spec, i, zero + i * step_ns, radial_center_ned(t2d, u_ret, gz, d, agl)) for i, d in enumerate([10.0, 18.0, 25.0] + [28.0] * 25)]
        self.assertFalse(evaluate(self.spec, long_f)["checks"]["retreat_distance_increment"])

        bad_ct = copy.deepcopy(self.frames)
        for n in self.spec["names"]:
            bad_ct[20]["agents"][n]["position_world_ned_m"][1] += 1.5
        self.assertFalse(evaluate(self.spec, bad_ct)["checks"]["cross_track_axis_deviation"])

        bad_col = copy.deepcopy(self.frames)
        bad_col[30]["agents"]["Drone1"]["collision"] = True
        self.assertFalse(evaluate(self.spec, bad_col)["checks"]["airborne_collision_free"])


if __name__ == "__main__":
    unittest.main()
