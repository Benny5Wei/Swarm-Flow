"""Positive and negative unit tests for CoFly-S L1-3b rigid formation orbit evaluator & planner."""
from __future__ import annotations

import copy
import math
from pathlib import Path
import sys
import unittest

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

from controller import STEP, TOTAL_MOTION_S, overview_camera_spec, reference_pose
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
    """Generate synthetic synchronized 3-drone frames along an azimuth sequence."""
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


class L13bEvaluatorTests(unittest.TestCase):
    def setUp(self):
        self.spec = load_task_spec()

    def test_prompt_length_and_milestones_clean(self):
        prompt = self.spec["prompt_zh"]
        self.assertLessEqual(len(prompt), 50)
        self.assertLessEqual(len(prompt), 45)
        for m in self.spec["milestones_zh"]:
            self.assertNotIn("`", m)
            for forbidden in ("Drone1", "Drone2", "Drone3"):
                self.assertNotIn(forbidden, m)

    def test_positive_autonomous_radius_spacing_heading_altitude_pass(self):
        """Autonomous t=0 geometry (R=13.5m, spacing=2.6m, yaw=40 deg, z=-12.5m, 88 deg CW) passes."""
        alt = copy.deepcopy(self.spec)
        alt["orbit"]["radius_m"] = 13.5
        alt["orbit"]["orbit_z_ned_m"] = -12.5
        alt["formation"]["fixed_yaw_deg"] = 40.0
        alt["formation"]["slot_offsets_ned_m"] = {
            "Drone1": [0.0, -2.6, 0.0],
            "Drone2": [0.0, 0.0, 0.0],
            "Drone3": [0.0, 2.6, 0.0],
        }
        seq = [100.0 + 4.0 * k for k in range(23)]  # 88 deg CW within [85, 135]
        frames = _build_synthetic_frames(alt, seq)
        res = evaluate(self.spec, frames)
        self.assertTrue(res["success"], res)
        self.assertEqual(res["phases_reached"], self.spec["phase_order"])

    def test_positive_nominal_cw_100deg_orbit_passes(self):
        seq = [130.0 + 4.0 * k for k in range(26)]  # 130 -> 230 deg CW (100 deg)
        frames = _build_synthetic_frames(self.spec, seq)
        res = evaluate(self.spec, frames)
        self.assertTrue(res["success"], res)
        self.assertEqual(res["phases_reached"], self.spec["phase_order"])
        self.assertAlmostEqual(res["net_orbit_angle_deg"], 100.0, places=4)
        self.assertLessEqual(res["cum_reverse_backtrack_deg"], 1e-6)
        self.assertLessEqual(res["max_radial_error_m"], 1e-6)
        self.assertLessEqual(res["max_slot_error_m"], 1e-6)
        self.assertGreaterEqual(res["joint_terminal_hold_s"], 1.0)

    def test_positive_permuted_drone_roles_pass(self):
        seq = [130.0 + 4.0 * k for k in range(26)]
        base = _build_synthetic_frames(self.spec, seq)
        perm_map = {"Drone1": "Drone2", "Drone2": "Drone3", "Drone3": "Drone1"}
        permuted = copy.deepcopy(base)
        for f in permuted:
            f["agents"] = {perm_map[k]: v for k, v in f["agents"].items()}
        res = evaluate(self.spec, permuted)
        self.assertTrue(res["success"], res)
        self.assertEqual(res["phases_reached"], self.spec["phase_order"])

    def test_positive_controller_reference_trajectory_and_overview_bounds(self):
        n_steps = int(round(TOTAL_MOTION_S / STEP)) + 1
        zero_ns = 1_000_000_000
        step_ns = round(STEP * 1e9)
        cam_cfg = self.spec["camera_mount"]
        ov = overview_camera_spec(self.spec)
        frames = []
        for i in range(n_steps):
            t = i * STEP
            stamp = zero_ns + i * step_ns
            agents = {}
            for n in self.spec["names"]:
                pos, yaw = reference_pose(self.spec, n, t)
                if i == 0 or t >= TOTAL_MOTION_S - 1.3:
                    spd = 0.0
                else:
                    nxt, _ = reference_pose(self.spec, n, t + STEP)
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
                self.assertTrue(pr["in_frame"], f"{n} left overview at t={t:.2f}s")
            frames.append({"frame": i, "simulation_timestamp_ns": stamp, "t_s": t, "agents": agents})
        res = evaluate(self.spec, frames)
        self.assertTrue(res["success"], res)
        self.assertAlmostEqual(res["net_orbit_angle_deg"], 100.0, places=2)
        self.assertEqual(res["cum_reverse_backtrack_deg"], 0.0)

    def test_negative_wrong_direction_ccw_fails(self):
        # 130 -> 30 deg is counterclockwise (-100 deg)
        seq = [130.0 - 4.0 * k for k in range(26)]
        frames = _build_synthetic_frames(self.spec, seq)
        res = evaluate(self.spec, frames)
        self.assertFalse(res["success"])
        self.assertFalse(res["checks"]["clockwise_direction_and_low_backtrack"])
        self.assertFalse(res["checks"]["orbit_angle_completed"])
        self.assertFalse(res["checks"]["ordered_milestones_reached"])

    def test_negative_excess_reverse_backtrack_fails(self):
        # Forward to 195 deg, then backtrack 7 deg to 188 deg (> 5.0 deg limit), then finish at 230 deg
        seq = [130.0 + 5.0 * k for k in range(14)] + [191.0, 188.0, 195.0] + [200.0 + 5.0 * k for k in range(7)]
        frames = _build_synthetic_frames(self.spec, seq)
        res = evaluate(self.spec, frames)
        self.assertFalse(res["success"])
        self.assertGreater(res["cum_reverse_backtrack_deg"], 5.0)
        self.assertFalse(res["checks"]["clockwise_direction_and_low_backtrack"])

    def test_negative_broken_formation_slot_drift_fails(self):
        seq = [130.0 + 4.0 * k for k in range(26)]

        def drift_drone1(idx, name, pos):
            if name == "Drone1" and idx == 12:
                return [pos[0], pos[1] - 1.8, pos[2]]  # 1.2 m centroid-relative slot error (> 1.0 m)
            return pos

        frames = _build_synthetic_frames(self.spec, seq, slot_perturb_fn=drift_drone1)
        res = evaluate(self.spec, frames)
        self.assertFalse(res["success"])
        self.assertGreater(res["max_slot_error_m"], 1.0)
        self.assertFalse(res["checks"]["formation_slot_maintained"])

    def test_negative_broken_heading_fails(self):
        seq = [130.0 + 4.0 * k for k in range(26)]

        def rotate_yaw(idx, name):
            return 25.0 if (name == "Drone2" and idx == 10) else 0.0

        frames = _build_synthetic_frames(self.spec, seq, yaw_fn=rotate_yaw)
        res = evaluate(self.spec, frames)
        self.assertFalse(res["success"])
        self.assertGreater(res["max_heading_error_deg"], 12.0)
        self.assertFalse(res["checks"]["altitude_and_heading_maintained"])

    def test_negative_radial_drift_fails(self):
        seq = [130.0 + 4.0 * k for k in range(26)]
        frames = _build_synthetic_frames(
            self.spec, seq,
            radius_fn=lambda i, _az: 16.0 + (1.5 if 8 <= i <= 16 else 0.0),
        )
        res = evaluate(self.spec, frames)
        self.assertFalse(res["success"])
        self.assertGreater(res["max_radial_error_m"], 1.0)
        self.assertFalse(res["checks"]["radial_error_maintained"])

    def test_negative_short_angle_and_short_hold_fail(self):
        seq = [130.0 + 4.0 * k for k in range(16)]  # only 60 deg (< 90 deg)
        frames = _build_synthetic_frames(self.spec, seq, hold_frames=4)
        res = evaluate(self.spec, frames)
        self.assertFalse(res["success"])
        self.assertFalse(res["checks"]["orbit_angle_completed"])
        self.assertFalse(res["checks"]["terminal_hover_hold"])


if __name__ == "__main__":
    unittest.main(verbosity=2)
