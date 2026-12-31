"""Unit tests for CoFly-S L1-7 S2 (AncientRuins Dropout Triangle Switch)."""
import copy
from pathlib import Path
import sys
import tempfile
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from controller import DEMO_H, DEMO_W, DemoVideoWriter, HZ, STEP, overview_camera_spec, reference_pose, render_demo_frame, total_motion_s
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


class L17S2RidgeRuinsTests(unittest.TestCase):
    def test_schema_and_prompt_clean(self):
        task = make_task()
        self.assertEqual(task["parent_task_id"], "L1-7")
        self.assertEqual(task["variant_id"], "s2_ridge_ruins")
        self.assertEqual(task["scene_slot"], "S2")
        self.assertEqual(task["task_id"], "L1-7__s2_ridge_ruins")
        self.assertEqual(task["scene_id"], "ridge_ruins")
        self.assertEqual(task["backend"], "unrealzoo")
        self.assertEqual(task["map"], "AncientRuins")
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
        # Move Drone4 onto the line between Drone1 and Drone3 at the end
        for f in bad[-45:]:
            f["agents"]["Drone4"]["position_world_ned_m"] = local_to_ned(task["site"], [1.8, 0.0, 13.5])
        res = evaluate(task, bad)
        self.assertFalse(res["success"])
        self.assertFalse(res["checks"]["final_triangle_pass"])

    def test_no_vertical_exit_rejected(self):
        task = make_task()
        frames = build_reference_trajectory(task)
        bad = copy.deepcopy(frames)
        for f in bad:
            if f["t_s"] >= task["dropout"]["t_drop_s"]:
                f["agents"]["Drone2"]["position_world_ned_m"] = local_to_ned(task["site"], [8.0, 0.0, 13.5])
        res = evaluate(task, bad)
        self.assertFalse(res["success"])
        self.assertFalse(res["checks"]["dropout_exited_active_plane"])

    def test_render_and_mp4_smoke(self):
        task = make_task()
        frames = build_reference_trajectory(task)
        dummy_imgs = {k: np.zeros((720, 1280, 3), dtype=np.uint8) for k in ("overview", *NAMES)}
        frame0 = render_demo_frame(dummy_imgs, task, frames[0]["agents"], 0.0, {"initial_diamond_formation": {"t_s": 0.0}})
        self.assertEqual(frame0.shape, (DEMO_H, DEMO_W, 3))
        with tempfile.TemporaryDirectory() as td:
            mp4 = Path(td) / "test.mp4"
            w = DemoVideoWriter(mp4, width=DEMO_W, height=DEMO_H, nominal_hz=HZ)
            w.add_bgr(frame0, 1_000_000_000, 1_000_000_000)
            w.close()
            self.assertGreater(mp4.stat().st_size, 1000)


if __name__ == "__main__":
    unittest.main()
