"""Discriminating unit tests for CoFly-S L1-4b S2 (farmhouse right bypass)."""
from __future__ import annotations

import copy
import math
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parent))
from controller import HZ, STEP, TOTAL_MOTION_S, overview_camera_spec, reference_pose
from evaluator import (
    PHASE_ORDER,
    body_slot_to_ned,
    evaluate,
    make_task,
    projection,
    yaw_quat,
)


def make_frame_from_poses(task: dict, index: int, stamp: int, poses: dict, *, speed: float = 0.0, collision: bool = False) -> dict:
    cam_cfg = task["camera_mount"]
    agents = {}
    for name in poses:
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


def compact_right_bypass_fixture():
    task = make_task()
    zero, step_ns = 1_000_000_000, 100_000_000
    yaw = task["site"]["heading_deg"]
    cz = task["parameters"]["flight_z_ned_m"]
    xs = [493.5, 506.0, 510.0, 514.0, 518.5, 523.0, 528.0, 533.0, 536.0]
    waypoints = [(xs[0], 0.0)] + [(x, 2.5) for x in xs[1:]] + [(539.0, 0.0)] * 17
    frames = []
    for i, (cx, spd) in enumerate(waypoints):
        center = [cx, 468.5, cz]
        poses = {n: (body_slot_to_ned(center, yaw, task["formation"]["slots_body_m"][n]), yaw) for n in task["formation"]["slots_body_m"]}
        frames.append(make_frame_from_poses(task, i, zero + i * step_ns, poses, speed=spd))
    return task, frames


class L14bFarmsteadTests(unittest.TestCase):
    def test_schema_and_prompt_clean(self):
        task = make_task()
        self.assertEqual(task["parent_task_id"], "L1-4b")
        self.assertEqual(task["scene_slot"], "S2")
        self.assertEqual(task["variant_id"], "s2_farmstead")
        self.assertEqual(task["task_id"], "L1-4b__s2_farmstead")
        self.assertLessEqual(len(task["prompt_zh"]), 55)
        self.assertIn("红顶农舍", task["prompt_zh"])
        for m in task["milestones_zh"]:
            self.assertNotIn("`", m)
            for forbidden in ("Drone1", "Drone2", "Drone3"):
                self.assertNotIn(forbidden, m)

    def test_autonomous_curved_right_bypass_and_alt_v_geometry_pass(self):
        task = make_task()
        zero, step_ns = 1_000_000_000, 100_000_000
        yaw = 0.0
        cz = -23.5
        custom_slots = {"Drone1": [3.0, 0.0, 0.0], "Drone2": [-1.5, -1.2, 0.0], "Drone3": [-1.5, 1.2, 0.0]}
        task["formation"]["slots_body_m"] = custom_slots
        task["formation"]["verify_initial_template"] = False
        waypoints = [
            (493.5, 461.0, 0.0), (506.0, 468.0, 2.5), (510.0, 468.5, 2.5),
            (516.0, 469.0, 2.5), (521.0, 469.5, 2.5), (528.0, 469.0, 2.5),
            (533.0, 469.0, 2.5),
        ] + [(539.0, 468.0, 0.0)] * 17
        frames = []
        for i, (cx, cy, spd) in enumerate(waypoints):
            poses = {n: (body_slot_to_ned([cx, cy, cz], yaw, custom_slots[n]), yaw) for n in task["formation"]["slots_body_m"]}
            frames.append(make_frame_from_poses(task, i, zero + i * step_ns, poses, speed=spd))
        res = evaluate(task, frames)
        self.assertTrue(res["success"], res)
        self.assertEqual(res["phases_reached"], list(PHASE_ORDER))

    def test_nominal_right_bypass_passes_all_checks(self):
        task, frames = compact_right_bypass_fixture()
        res = evaluate(task, frames)
        self.assertTrue(res["success"], res)
        self.assertEqual(res["phases_reached"], list(PHASE_ORDER))
        self.assertAlmostEqual(res["min_lateral_clearance_m"], 3.275)
        self.assertGreaterEqual(res["joint_terminal_hold_s"], 1.5)

    def test_permuted_drone_roles_pass(self):
        task, base = compact_right_bypass_fixture()
        names = tuple(base[0]["agents"])
        perm_map = dict(zip(names, names[1:] + names[:1], strict=True))
        permuted = copy.deepcopy(base)
        for f in permuted:
            f["agents"] = {perm_map[k]: v for k, v in f["agents"].items()}
        res = evaluate(task, permuted)
        self.assertTrue(res["success"], res)

    def test_reference_trajectory_passes_and_stays_in_overview_frame(self):
        task = make_task()
        cam = overview_camera_spec(task)
        steps = int((TOTAL_MOTION_S + 0.5) * HZ) + 1
        zero, step_ns = 1_000_000_000, round(1e9 / HZ)
        frames = []
        for i in range(steps):
            t = i * STEP
            poses = {n: (reference_pose(task, n, t)[0].tolist(), reference_pose(task, n, t)[1]) for n in task["formation"]["slots_body_m"]}
            spd = 0.0 if (i == 0 or t >= TOTAL_MOTION_S - 1.8) else max(
                math.dist(poses[n][0], reference_pose(task, n, t + STEP)[0].tolist()) / STEP for n in task["formation"]["slots_body_m"]
            )
            frames.append(make_frame_from_poses(task, i, zero + i * step_ns, poses, speed=spd))
            for n in task["formation"]["slots_body_m"]:
                p = projection(poses[n][0], cam["position_world_ned_m"], cam["quaternion_xyzw"], cam["hfov_deg"], 16.0 / 9.0)
                self.assertTrue(p["in_frame"], f"{n} left overview at frame {i}: {p}")
        res = evaluate(task, frames)
        self.assertTrue(res["success"], res)

    def test_original_template_and_complete_roster_are_required(self):
        task, frames = compact_right_bypass_fixture()
        names = tuple(task["formation"]["slots_body_m"])
        first = frames[0]["agents"]
        first[names[-1]]["position_world_ned_m"][0] -= 6.0
        self.assertFalse(evaluate(task, frames)["checks"]["initial_formation"])
        del frames[0]["agents"][names[-1]]
        with self.assertRaisesRegex(ValueError, "synchronized frame"):
            evaluate(task, frames)

    def test_wrong_side_left_bypass_rejected(self):
        task, frames = compact_right_bypass_fixture()
        for f in frames[3:7]:
            for n in task["formation"]["slots_body_m"]:
                f["agents"][n]["position_world_ned_m"][1] -= 28.0
        res = evaluate(task, frames)
        self.assertFalse(res["success"])
        self.assertFalse(res["checks"]["passed_on_right_side"])

    def test_insufficient_lateral_clearance_rejected(self):
        task, frames = compact_right_bypass_fixture()
        for n in task["formation"]["slots_body_m"]:
            frames[4]["agents"][n]["position_world_ned_m"][1] -= 3.0
        res = evaluate(task, frames)
        self.assertFalse(res["success"])
        self.assertFalse(res["checks"]["passed_on_right_side"])

    def test_broken_formation_heading_and_collision_rejected(self):
        task, frames = compact_right_bypass_fixture()
        broken = copy.deepcopy(frames)
        broken[4]["agents"]["Drone2"]["position_world_ned_m"][1] += 3.0
        self.assertFalse(evaluate(task, broken)["checks"]["formation_rigidity_maintained"])
        yaw_bad = copy.deepcopy(frames)
        yaw_bad[4]["agents"]["Drone1"]["quaternion_xyzw"] = yaw_quat(30.0, 0.0)
        self.assertFalse(evaluate(task, yaw_bad)["checks"]["formation_rigidity_maintained"])
        hit = copy.deepcopy(frames)
        hit[4]["agents"]["Drone3"]["collision"] = True
        self.assertFalse(evaluate(task, hit)["checks"]["collision_free"])


if __name__ == "__main__":
    unittest.main()
