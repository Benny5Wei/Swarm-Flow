"""Discriminating unit tests for CoFly-S L1-4 S3 (Arctic floe left bypass)."""
from __future__ import annotations

import copy
import math
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parent))
from controller import HZ, STEP, TOTAL_MOTION_S, overview_camera_spec, reference_pose
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from ice_site import freeze_floe_site
from evaluator import load_task_spec, NAMES, PHASE_ORDER, body_slot_to_ned, evaluate, make_task, projection, yaw_quat


def make_frame_from_poses(task: dict, index: int, stamp: int, poses: dict, *, speed: float = 0.0, collision: bool = False) -> dict:
    cam_cfg = task["camera_mount"]
    agents = {}
    for name in NAMES:
        pos, yaw_deg = poses[name]
        agents[name] = {
            "position_world_ned_m": list(pos),
            "velocity_world_ned_mps": [speed, 0.0, 0.0],
            "quaternion_xyzw": yaw_quat(yaw_deg, 0.0),
            "landed_state": 1,
            "collision": collision,
            "camera": {
                "position_world_ned_m": list(pos),
                "quaternion_xyzw": yaw_quat(yaw_deg, cam_cfg["pitch_deg"]),
                "hfov_deg": cam_cfg["hfov_deg"],
                "size_px": list(cam_cfg["size_px"]),
                "simulation_timestamp_ns": stamp,
            },
        }
    return {"frame": index, "simulation_timestamp_ns": stamp, "t_s": index / HZ, "agents": agents}


def surveyed_task():
    measurement = {
        "actors": ["TestFloe"], "bounds_x_ned_m": [-6.0, 8.0],
        "bounds_y_ned_m": [2.0, 22.0], "top_z_ned_m": -21.0,
    }
    return make_task(spec=freeze_floe_site(load_task_spec(), measurement))


def compact_left_bypass_fixture():
    task = surveyed_task()
    zero, step_ns = 1_000_000_000, 100_000_000
    yaw = task["site"]["heading_deg"]
    cz = task["parameters"]["flight_z_ned_m"]
    xs = [-20.0, -14.0, -7.0, -2.0, 1.0, 6.0, 11.0, 14.0]
    waypoints = [(-20.0, 0.0)] + [(x, 2.5) for x in xs[1:]] + [(16.0, 0.0)] * 17
    frames = []
    for i, (cx, spd) in enumerate(waypoints):
        center = [cx, -8.0, cz]
        poses = {n: (body_slot_to_ned(center, yaw, task["formation"]["slots_body_m"][n]), yaw) for n in NAMES}
        frames.append(make_frame_from_poses(task, i, zero + i * step_ns, poses, speed=spd))
    return task, frames


class L14ArcticTests(unittest.TestCase):
    def test_schema_and_prompt_clean(self):
        task = surveyed_task()
        self.assertEqual(task["parent_task_id"], "L1-4")
        self.assertEqual(task["scene_slot"], "S3")
        self.assertEqual(task["variant_id"], "s3_arctic")
        self.assertEqual(task["task_id"], "L1-4__s3_arctic")
        self.assertLessEqual(len(task["prompt_zh"]), 55)
        self.assertIn("带缺口的浮冰", task["prompt_zh"])
        self.assertNotIn("最大", task["prompt_zh"])
        site = task["site"]
        self.assertAlmostEqual(site["start_center_ned_m"][1], site["landmark"]["center_ned_m"][1])
        for m in task["milestones_zh"]:
            self.assertNotIn("`", m)
            for forbidden in ("Drone1", "Drone2", "Drone3"):
                self.assertNotIn(forbidden, m)

    def test_autonomous_wider_v_formation_and_alt_pass(self):
        task = surveyed_task()
        zero, step_ns = 1_000_000_000, 100_000_000
        yaw = 0.0
        cz = -26.0
        custom_slots = {"Drone1": [3.0, 0.0, 0.0], "Drone2": [-1.5, -1.2, 0.0], "Drone3": [-1.5, 1.2, 0.0]}
        waypoints = [
            (-21.0, -9.0, 0.0), (-12.0, -9.0, 2.5), (-3.0, -8.5, 2.5), (3.0, -8.5, 2.5),
            (10.0, -8.0, 2.5), (14.0, -8.0, 2.5),
        ] + [(16.0, -8.0, 0.0)] * 17
        frames = []
        for i, (cx, cy, spd) in enumerate(waypoints):
            poses = {n: (body_slot_to_ned([cx, cy, cz], yaw, custom_slots[n]), yaw) for n in NAMES}
            frames.append(make_frame_from_poses(task, i, zero + i * step_ns, poses, speed=spd))
        res = evaluate(task, frames)
        self.assertTrue(res["success"], res)
        self.assertEqual(res["phases_reached"], list(PHASE_ORDER))

    def test_nominal_left_bypass_passes_all_checks(self):
        task, frames = compact_left_bypass_fixture()
        res = evaluate(task, frames)
        self.assertTrue(res["success"], res)
        self.assertGreaterEqual(res["min_lateral_clearance_m"], 6.0)
        self.assertGreaterEqual(res["joint_terminal_hold_s"], 1.5)

    def test_permuted_drone_roles_pass(self):
        task, base = compact_left_bypass_fixture()
        perm_map = {"Drone1": "Drone3", "Drone2": "Drone1", "Drone3": "Drone2"}
        permuted = copy.deepcopy(base)
        for f in permuted:
            f["agents"] = {perm_map[k]: v for k, v in f["agents"].items()}
        self.assertTrue(evaluate(task, permuted)["success"])

    def test_reference_trajectory_passes_and_stays_in_overview_frame(self):
        task = surveyed_task()
        cam = overview_camera_spec(task)
        steps = int((TOTAL_MOTION_S + 0.5) * HZ) + 1
        zero, step_ns = 1_000_000_000, round(1e9 / HZ)
        frames = []
        for i in range(steps):
            t = i * STEP
            poses = {n: (reference_pose(task, n, t)[0].tolist(), reference_pose(task, n, t)[1]) for n in NAMES}
            spd = 0.0 if (i == 0 or t >= TOTAL_MOTION_S - 1.8) else max(
                math.dist(poses[n][0], reference_pose(task, n, t + STEP)[0].tolist()) / STEP for n in NAMES
            )
            frames.append(make_frame_from_poses(task, i, zero + i * step_ns, poses, speed=spd))
            for n in NAMES:
                p = projection(poses[n][0], cam["position_world_ned_m"], cam["quaternion_xyzw"], cam["hfov_deg"], 16.0 / 9.0)
                self.assertTrue(p["in_frame"], f"{n} left overview at frame {i}: {p}")
        self.assertTrue(evaluate(task, frames)["success"])

    def test_wrong_side_right_bypass_rejected(self):
        task, frames = compact_left_bypass_fixture()
        for f in frames[3:7]:
            for n in NAMES:
                f["agents"][n]["position_world_ned_m"][1] += 36.0
        res = evaluate(task, frames)
        self.assertFalse(res["success"])
        self.assertFalse(res["checks"]["passed_on_left_side"])

    def test_insufficient_clearance_and_broken_formation_rejected(self):
        task, frames = compact_left_bypass_fixture()
        for n in NAMES:
            frames[4]["agents"][n]["position_world_ned_m"][1] += 8.0
        self.assertFalse(evaluate(task, frames)["checks"]["passed_on_left_side"])


if __name__ == "__main__":
    unittest.main()
