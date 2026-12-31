"""Positive and negative unit tests for CoFly-S L1-3b S3 (CitySample) rigid formation orbit."""
from __future__ import annotations

import copy
from pathlib import Path
import sys
import unittest

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

from controller import STEP, TOTAL_MOTION_S, configure_fleet, overview_camera_spec, reference_pose, render_demo_frame
from evaluator import evaluate, expected_slot_positions, load_task_spec, projection, yaw_quat


def _build_synthetic_frames(
    spec: dict,
    az_sequence: list[float],
    *,
    dt_s: float = 0.1,
    yaw_fn=None,
    slot_perturb_fn=None,
    radius_fn=None,
    collision_idx: int | None = None,
    hold_frames: int = 12,
) -> list[dict]:
    names = spec["names"]
    cam_cfg = spec["camera_mount"]
    fixed_yaw = float(spec["formation"]["fixed_yaw_deg"])
    base_r = float(spec["orbit"]["radius_m"])
    zero_ns = 1_000_000_000
    step_ns = round(dt_s * 1e9)
    full_seq = list(az_sequence) + [az_sequence[-1]] * hold_frames

    frames = []
    for i, az in enumerate(full_seq):
        stamp = zero_ns + i * step_ns
        r = base_r if radius_fn is None else radius_fn(i, az)
        slots = expected_slot_positions(spec, az, radius_m=r)
        is_hold = i >= len(az_sequence) or i == 0
        spd = 0.0 if is_hold else 1.8
        agents = {}
        for n in names:
            pos = list(slots[n])
            if slot_perturb_fn is not None:
                pos = slot_perturb_fn(i, n, pos)
            yaw = fixed_yaw if yaw_fn is None else yaw_fn(i, n)
            agents[n] = {
                "position_world_ned_m": pos,
                "velocity_world_ned_mps": [spd, 0.0, 0.0],
                "quaternion_xyzw": yaw_quat(yaw, 0.0),
                "landed_state": 1,
                "collision": bool(collision_idx == i and n == "Drone2"),
                "camera": {
                    "position_world_ned_m": pos,
                    "quaternion_xyzw": yaw_quat(yaw, float(cam_cfg["pitch_deg"])),
                    "hfov_deg": float(cam_cfg["hfov_deg"]),
                    "size_px": list(cam_cfg["size_px"]),
                    "simulation_timestamp_ns": stamp,
                },
            }
        frames.append({"frame": i, "simulation_timestamp_ns": stamp, "t_s": i * dt_s, "agents": agents})
    return frames


class L13bCitySampleTests(unittest.TestCase):
    def setUp(self):
        self.spec = load_task_spec()

    def test_schema_and_prompt_clean(self):
        self.assertEqual(self.spec["parent_task_id"], "L1-3b")
        self.assertEqual(self.spec["scene_slot"], "S3")
        self.assertEqual(self.spec["variant_id"], "s3_citysample")
        self.assertEqual(self.spec["task_id"], "L1-3b__s3_citysample")
        prompt = self.spec["prompt_zh"]
        self.assertLessEqual(len(prompt), 55)
        self.assertIn("拱门旁的立钟", prompt)
        for m in self.spec["milestones_zh"]:
            self.assertNotIn("`", m)
            for forbidden in ("Drone1", "Drone2", "Drone3"):
                self.assertNotIn(forbidden, m)

    def test_positive_autonomous_radius_spacing_heading_altitude_pass(self):
        spec = configure_fleet(self.spec, 3, "surveyed")
        alt = copy.deepcopy(spec)
        alt["orbit"]["radius_m"] = 12.0
        alt["orbit"]["orbit_z_ned_m"] = -6.5
        alt["formation"]["fixed_yaw_deg"] = 75.0
        alt["formation"]["slot_offsets_ned_m"] = {
            "Drone1": [-2.5, 0.0, 0.0],
            "Drone2": [0.0, 0.0, 0.0],
            "Drone3": [2.5, 0.0, 0.0],
        }
        seq = [225.0 + 4.0 * k for k in range(23)]  # 88 deg CW
        res = evaluate(spec, _build_synthetic_frames(alt, seq))
        self.assertTrue(res["success"], res)
        self.assertEqual(res["phases_reached"], spec["phase_order"])

    def test_positive_nominal_cw_100deg_orbit_passes(self):
        seq = [220.0 + 4.0 * k for k in range(26)]
        res = evaluate(self.spec, _build_synthetic_frames(self.spec, seq))
        self.assertTrue(res["success"], res)
        self.assertAlmostEqual(res["net_orbit_angle_deg"], 100.0, places=4)

    def test_positive_permuted_drone_roles_pass(self):
        spec = configure_fleet(self.spec, 3, "surveyed")
        seq = [220.0 + 4.0 * k for k in range(26)]
        base = _build_synthetic_frames(spec, seq)
        perm_map = {"Drone1": "Drone2", "Drone2": "Drone3", "Drone3": "Drone1"}
        permuted = copy.deepcopy(base)
        for f in permuted:
            f["agents"] = {perm_map[k]: v for k, v in f["agents"].items()}
        res = evaluate(spec, permuted)
        self.assertTrue(res["success"], res)

    def controller_frames(self, spec):
        n_steps = int(round(TOTAL_MOTION_S / STEP)) + 1
        zero_ns = 1_000_000_000
        step_ns = round(STEP * 1e9)
        cam_cfg = spec["camera_mount"]
        ov = overview_camera_spec(spec)
        frames = []
        for i in range(n_steps):
            t = i * STEP
            stamp = zero_ns + i * step_ns
            agents = {}
            for n in spec["names"]:
                pos, yaw = reference_pose(spec, n, t)
                if i == 0 or t >= TOTAL_MOTION_S - 1.5:
                    spd = 0.0
                else:
                    nxt, _ = reference_pose(spec, n, t + STEP)
                    spd = float((nxt - pos).__abs__().sum()) / STEP
                p_list = pos.tolist()
                agents[n] = {
                    "position_world_ned_m": p_list,
                    "velocity_world_ned_mps": [spd, 0.0, 0.0],
                    "quaternion_xyzw": yaw_quat(yaw, 0.0),
                    "landed_state": 1,
                    "collision": False,
                    "camera": {
                        "position_world_ned_m": p_list,
                        "quaternion_xyzw": yaw_quat(yaw, float(cam_cfg["pitch_deg"])),
                        "hfov_deg": float(cam_cfg["hfov_deg"]),
                        "size_px": list(cam_cfg["size_px"]),
                        "simulation_timestamp_ns": stamp,
                    },
                }
                pr = projection(p_list, ov["position_world_ned_m"], ov["quaternion_xyzw"], ov["hfov_deg"], 16 / 9)
                self.assertTrue(pr["in_frame"], f"{n} left overview at t={t:.2f}s: {pr}")
            frames.append({"frame": i, "simulation_timestamp_ns": stamp, "t_s": t, "agents": agents})
        return frames

    def test_positive_controller_reference_trajectory_and_overview_bounds(self):
        self.assertEqual(configure_fleet(self.spec, None, None), self.spec)
        self.assertEqual(len(self.spec["names"]), 3)
        self.assertEqual(self.spec["formation"]["pattern"], "triangle")
        result = evaluate(self.spec, self.controller_frames(self.spec))
        self.assertTrue(result["success"], result)
        for count in (2, 3):
            for formation in ("surveyed", "staggered"):
                with self.subTest(count=count, formation=formation):
                    spec = configure_fleet(self.spec, count, formation)
                    frames = self.controller_frames(spec)
                    self.assertEqual(len(frames[0]["agents"]), count)
                    self.assertEqual(spec["formation"]["pattern"], "staggered" if formation == "staggered" else "line_abreast")
                    target = spec["target"]["look_at_world_ned_m"]
                    for agent in frames[0]["agents"].values():
                        cam = agent["camera"]
                        view = projection(target, cam["position_world_ned_m"], cam["quaternion_xyzw"], cam["hfov_deg"], 16 / 9)
                        self.assertTrue(view["in_frame"], view)
                    res = evaluate(spec, frames)
                    self.assertTrue(res["success"], res)
                    self.assertAlmostEqual(res["net_orbit_angle_deg"], spec["orbit"]["target_angle_deg"], places=2)
                    pixels = np.zeros((720, 1280, 3), dtype=np.uint8)
                    images = dict.fromkeys(("overview", *spec["names"]), pixels)
                    composite = render_demo_frame(
                        images, spec, frames[0]["agents"], 0.0, {},
                        cum_orbit_deg=0.0, cum_reverse_deg=0.0, hold_s=0.0, trails_xy={},
                    )
                    self.assertEqual(composite.shape, (1080, 1920, 3))
                    frames[len(frames) // 2]["agents"]["Drone2"]["position_world_ned_m"][0] += 4.0
                    self.assertFalse(evaluate(spec, frames)["checks"]["formation_slot_maintained"])

    def test_negative_wrong_direction_ccw_fails(self):
        seq = [220.0 - 4.0 * k for k in range(26)]
        res = evaluate(self.spec, _build_synthetic_frames(self.spec, seq))
        self.assertFalse(res["success"])
        self.assertFalse(res["checks"]["clockwise_direction_and_low_backtrack"])

    def test_negative_excess_reverse_backtrack_fails(self):
        seq = [220.0 + 5.0 * k for k in range(14)] + [281.0, 278.0, 285.0] + [290.0 + 5.0 * k for k in range(7)]
        res = evaluate(self.spec, _build_synthetic_frames(self.spec, seq))
        self.assertFalse(res["success"])
        self.assertFalse(res["checks"]["clockwise_direction_and_low_backtrack"])

    def test_negative_broken_formation_slot_drift_fails(self):
        spec = configure_fleet(self.spec, 3, "surveyed")
        seq = [220.0 + 4.0 * k for k in range(26)]
        frames = _build_synthetic_frames(
            spec, seq,
            slot_perturb_fn=lambda i, n, p: [p[0], p[1] - 1.8, p[2]] if (n == "Drone1" and i == 12) else p,
        )
        res = evaluate(spec, frames)
        self.assertFalse(res["success"])
        self.assertFalse(res["checks"]["formation_slot_maintained"])

    def test_negative_broken_heading_and_radial_drift_fail(self):
        seq = [220.0 + 4.0 * k for k in range(26)]
        res_h = evaluate(self.spec, _build_synthetic_frames(
            self.spec, seq, yaw_fn=lambda i, n: 120.0 if (n == "Drone2" and i == 10) else 90.0,
        ))
        self.assertFalse(res_h["checks"]["altitude_and_heading_maintained"])

        res_r = evaluate(self.spec, _build_synthetic_frames(
            self.spec, seq, radius_fn=lambda i, _az: 13.5 + (1.5 if 8 <= i <= 16 else 0.0),
        ))
        self.assertFalse(res_r["checks"]["radial_error_maintained"])

    def test_negative_short_angle_and_collision_fail(self):
        seq = [220.0 + 4.0 * k for k in range(16)]
        res = evaluate(self.spec, _build_synthetic_frames(self.spec, seq, hold_frames=4, collision_idx=5))
        self.assertFalse(res["success"])
        self.assertFalse(res["checks"]["orbit_angle_completed"])
        self.assertFalse(res["checks"]["terminal_hover_hold"])
        self.assertFalse(res["checks"]["collision_free"])


if __name__ == "__main__":
    unittest.main(verbosity=2)
