"""Unit tests for CoFly-S L1-7 S3 (Coast Lighthouse Dropout Triangle Switch)."""
import copy
from pathlib import Path
import sys
import tempfile
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from controller import HZ, STEP, demo_view, overview_camera_spec, reference_pose, total_motion_s
from evaluator import MILESTONE_ORDER, NAMES, evaluate, local_to_ned, make_task, projection, yaw_quat


def build_reference_trajectory(task, *, drop_override=None):
    dur = total_motion_s(task)
    steps = int(round(dur * HZ)) + 1
    zero = 1_000_000_000
    step_ns = round(1e9 / HZ)
    frames = []
    cam_cfg = task["camera_mount"]
    for i in range(steps):
        t = i * STEP
        stamp = zero + i * step_ns
        agents = {}
        for name in NAMES:
            pos, yaw = reference_pose(task, name, t)
            if i == 0:
                vel = [0.0, 0.0, 0.0]
            else:
                nxt, _ = reference_pose(task, name, t + STEP)
                vel = ((nxt - pos) / STEP).tolist()
            agents[name] = {
                "position_world_ned_m": pos.tolist(),
                "velocity_world_ned_mps": vel,
                "quaternion_xyzw": yaw_quat(yaw, 0.0),
                "collision": False,
                "camera": {
                    "position_world_ned_m": pos.tolist(),
                    "quaternion_xyzw": yaw_quat(yaw, cam_cfg["pitch_deg"]),
                    "hfov_deg": cam_cfg["hfov_deg"],
                    "size_px": list(cam_cfg["size_px"]),
                    "simulation_timestamp_ns": stamp,
                },
            }
        frames.append({"frame": i, "simulation_timestamp_ns": stamp, "t_s": t, "agents": agents})
    if drop_override is not None:
        orig_drop = task["dropout"]["agent"]
        for f in frames:
            f["agents"][orig_drop], f["agents"][drop_override] = f["agents"][drop_override], f["agents"][orig_drop]
    return frames


class L17S3CoastTests(unittest.TestCase):
    def test_schema_and_prompt_clean(self):
        task = make_task()
        self.assertEqual(task["parent_task_id"], "L1-7")
        self.assertEqual(task["variant_id"], "s3_coast")
        self.assertEqual(task["scene_slot"], "S3")
        self.assertEqual(task["task_id"], "L1-7__s3_coast")
        self.assertEqual(task["scene_id"], "coast")
        self.assertEqual(task["backend"], "airsim")
        self.assertEqual(task["map"], "/Game/SwarmFlow/Field/Coast")
        self.assertLessEqual(len(task["prompt_zh"]), 55)
        self.assertEqual(len(task["milestones_zh"]), len(MILESTONE_ORDER))
        for m in task["milestones_zh"]:
            self.assertNotIn("`", m)
            for forbidden in NAMES:
                self.assertNotIn(forbidden, m)

    def test_reference_trajectory_passes_and_overview_frames(self):
        task = make_task()
        frames = build_reference_trajectory(task)
        cam = overview_camera_spec(task)
        for f in frames:
            for n in NAMES:
                p = projection(
                    f["agents"][n]["position_world_ned_m"],
                    cam["position_world_ned_m"],
                    cam["quaternion_xyzw"],
                    cam["hfov_deg"],
                    16.0 / 9.0,
                )
                self.assertTrue(p["in_frame"], f"{n} out of overview at frame {f['frame']}: {p}")
        res = evaluate(task, frames)
        self.assertTrue(res["success"], res)
        self.assertEqual(res["milestones_reached"], list(MILESTONE_ORDER))

    def test_role_agnostic_different_dropout_agent_passes(self):
        task = make_task()
        frames = build_reference_trajectory(task, drop_override="Drone4")
        res = evaluate(task, frames)
        self.assertTrue(res["success"], res)
        self.assertEqual(res["inferred_dropout_agent"], "Drone4")

    def test_collinear_failure_rejected(self):
        task = make_task()
        frames = build_reference_trajectory(task)
        bad = copy.deepcopy(frames)
        for f in bad[-80:]:
            f["agents"]["Drone4"]["position_world_ned_m"] = local_to_ned(task["site"], [3.8, 0.0, 10.0])
        res = evaluate(task, bad)
        self.assertFalse(res["success"])
        self.assertFalse(res["checks"]["final_triangle_pass"])

    def test_no_vertical_exit_rejected(self):
        task = make_task()
        frames = build_reference_trajectory(task)
        bad = copy.deepcopy(frames)
        for f in bad:
            if f["t_s"] >= task["dropout"]["t_drop_s"]:
                f["agents"]["Drone2"]["position_world_ned_m"] = local_to_ned(task["site"], [10.0, 0.0, 10.0])
        res = evaluate(task, bad)
        self.assertFalse(res["success"])
        self.assertFalse(res["checks"]["dropout_exited_active_plane"])

    def test_demo_view_render_smoke(self):
        task = make_task()
        frames = build_reference_trajectory(task)
        dummy_imgs = {k: np.zeros((720, 1280, 3), dtype=np.uint8) for k in ("overview", *NAMES)}
        rgb = demo_view(dummy_imgs, task, frames[0]["agents"], 0.0, {"initial_diamond_formation": {"t_s": 0.0}})
        self.assertEqual(rgb.shape, (1080, 1920, 3))


if __name__ == "__main__":
    unittest.main()
