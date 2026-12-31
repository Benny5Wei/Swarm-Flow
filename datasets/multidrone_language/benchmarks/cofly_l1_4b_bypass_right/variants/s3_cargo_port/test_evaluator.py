"""Discriminating unit tests for CoFly-S L1-4b S3 (container stack right bypass)."""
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
    channel_center_y,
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
    xs = [28.0, 22.0, 15.0, 10.0, 6.6, 2.0, -3.0, -8.0, -13.0]
    waypoints = [(28.0, 0.0)] + [(x, 2.5) for x in xs[1:]] + [(-25.0, 0.0)] * 17
    frames = []
    for i, (cx, spd) in enumerate(waypoints):
        center = [cx, channel_center_y(task["site"], cx), cz]
        facing = yaw + 10.0 if 2 <= i < 8 else yaw
        poses = {n: (body_slot_to_ned(center, facing, task["formation"]["slots_body_m"][n]), facing) for n in task["formation"]["slots_body_m"]}
        frames.append(make_frame_from_poses(task, i, zero + i * step_ns, poses, speed=spd))
    return task, frames


class L14bCargoPortTests(unittest.TestCase):
    def test_schema_and_prompt_clean(self):
        task = make_task()
        self.assertEqual(task["parent_task_id"], "L1-4b")
        self.assertEqual(task["scene_slot"], "S3")
        self.assertEqual(task["variant_id"], "s3_cargo_port")
        self.assertEqual(task["task_id"], "L1-4b__s3_cargo_port")
        self.assertLessEqual(len(task["prompt_zh"]), 55)
        self.assertIn("双白线尽头的蓝白五层箱垛", task["prompt_zh"])
        for m in task["milestones_zh"]:
            self.assertNotIn("`", m)
            for forbidden in ("Drone1", "Drone2", "Drone3"):
                self.assertNotIn(forbidden, m)

    def test_autonomous_curved_right_bypass_and_alt_v_geometry_pass(self):
        task = make_task()
        zero, step_ns = 1_000_000_000, 100_000_000
        yaw = 180.0
        cz = -9.5
        custom_slots = {"Drone1": [3.0, 0.0, 0.0], "Drone2": [-1.5, -1.2, 0.0], "Drone3": [-1.5, 1.2, 0.0]}
        task["formation"]["slots_body_m"] = custom_slots
        task["formation"]["verify_initial_template"] = False
        waypoints = [
            (29.0, -12.5, 0.0), (22.0, -12.0, 2.5), (14.0, -11.5, 2.5), (7.0, -11.0, 2.5),
            (0.0, -11.0, 2.5), (-6.0, -10.0, 2.5), (-12.0, -5.0, 2.5),
        ] + [(-14.0, -3.0, 0.0)] * 17
        frames = []
        for i, (cx, cy, spd) in enumerate(waypoints):
            facing = yaw + 10.0 if 1 <= i <= 5 else yaw
            poses = {n: (body_slot_to_ned([cx, cy, cz], facing, custom_slots[n]), facing) for n in task["formation"]["slots_body_m"]}
            frames.append(make_frame_from_poses(task, i, zero + i * step_ns, poses, speed=spd))
        res = evaluate(task, frames)
        self.assertTrue(res["success"], res)
        self.assertEqual(res["phases_reached"], list(PHASE_ORDER))

    def test_nominal_right_bypass_passes_all_checks(self):
        task, frames = compact_right_bypass_fixture()
        res = evaluate(task, frames)
        self.assertTrue(res["success"], res)
        self.assertEqual(res["phases_reached"], list(PHASE_ORDER))
        self.assertGreaterEqual(res["min_lateral_clearance_m"], 3.4)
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
                f["agents"][n]["position_world_ned_m"][1] += 22.0
        res = evaluate(task, frames)
        self.assertFalse(res["success"])
        self.assertFalse(res["checks"]["passed_on_right_side"])

    def test_insufficient_lateral_clearance_rejected(self):
        task, frames = compact_right_bypass_fixture()
        for n in task["formation"]["slots_body_m"]:
            frames[4]["agents"][n]["position_world_ned_m"][1] += 7.0  # puts left wing inside clearance margin
        res = evaluate(task, frames)
        self.assertFalse(res["success"])
        self.assertFalse(res["checks"]["passed_on_right_side"])

    def test_missing_or_early_heading_restoration_rejected(self):
        task, frames = compact_right_bypass_fixture()
        for frame in frames[8:]:
            for agent in frame["agents"].values():
                agent["quaternion_xyzw"] = yaw_quat(190.0)
        self.assertFalse(evaluate(task, frames)["checks"]["heading_restored_after_exit"])

        task, frames = compact_right_bypass_fixture()
        for agent in frames[5]["agents"].values():
            agent["quaternion_xyzw"] = yaw_quat(180.0)
        self.assertFalse(evaluate(task, frames)["checks"]["heading_restored_after_exit"])

    def test_broken_formation_heading_and_collision_rejected(self):
        task, frames = compact_right_bypass_fixture()
        broken = copy.deepcopy(frames)
        broken[4]["agents"]["Drone3"]["position_world_ned_m"][1] -= 1.8
        self.assertFalse(evaluate(task, broken)["checks"]["formation_rigidity_maintained"])

        yaw_drift = copy.deepcopy(frames)
        yaw_drift[4]["agents"]["Drone1"]["quaternion_xyzw"] = yaw_quat(140.0, 0.0)
        self.assertFalse(evaluate(task, yaw_drift)["checks"]["formation_rigidity_maintained"])

        col = copy.deepcopy(frames)
        col[4]["agents"]["Drone2"]["collision"] = True
        self.assertFalse(evaluate(task, col)["checks"]["collision_free"])


if __name__ == "__main__":
    unittest.main(verbosity=2)
