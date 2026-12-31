"""Unit tests for CoFly-S L1-5 S3 (Map_ChemicalPlant_1 Pipe Bridge Morph)."""
import copy
from pathlib import Path
import sys
import tempfile
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from controller import DEMO_H, DEMO_W, DemoVideoWriter, HZ, STEP, TOTAL_MOTION_S, overview_camera_spec, reference_pose, render_demo_frame
from evaluator import NAMES, PHASE_ORDER, evaluate, make_task, projection, yaw_quat


def make_frame(task, index, stamp, poses, velocities, *, collision=False):
    cam_cfg = task["camera_mount"]
    agents = {}
    for name in NAMES:
        pos, yaw_deg = poses[name]
        agents[name] = {
            "position_world_ned_m": list(pos),
            "velocity_world_ned_mps": list(velocities[name]),
            "quaternion_xyzw": yaw_quat(yaw_deg, 0.0),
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


def build_reference_trajectory(task):
    steps = int(round(TOTAL_MOTION_S * HZ)) + 1
    zero = 1_000_000_000
    step_ns = round(1e9 / HZ)
    frames = []
    for i in range(steps):
        t = i * STEP
        stamp = zero + i * step_ns
        poses = {n: (reference_pose(task, n, t)[0].tolist(), reference_pose(task, n, t)[1]) for n in NAMES}
        if i == 0:
            vels = {n: [0.0, 0.0, 0.0] for n in NAMES}
        else:
            nxt = {n: reference_pose(task, n, t + STEP)[0].tolist() for n in NAMES}
            vels = {n: [(nxt[n][k] - poses[n][0][k]) / STEP for k in range(3)] for n in NAMES}
        frames.append(make_frame(task, i, stamp, poses, vels))
    return frames


class L15S3IndustrialPlantTests(unittest.TestCase):
    def test_schema_and_prompt_clean(self):
        task = make_task()
        self.assertEqual(task["parent_task_id"], "L1-5")
        self.assertEqual(task["variant_id"], "s3_industrial_plant")
        self.assertEqual(task["scene_slot"], "S3")
        self.assertEqual(task["task_id"], "L1-5__s3_industrial_plant")
        self.assertEqual(task["scene_id"], "industrial_plant")
        self.assertEqual(task["backend"], "unrealzoo")
        self.assertEqual(task["map"], "Map_ChemicalPlant_1")
        self.assertLessEqual(len(task["prompt_zh"]), 55)
        self.assertEqual(len(task["milestones_zh"]), len(PHASE_ORDER))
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
        self.assertEqual(res["phases_reached"], list(PHASE_ORDER))

    def test_permuted_drone_order_passes(self):
        task = make_task()
        frames = build_reference_trajectory(task)
        perm = {"Drone1": "Drone4", "Drone2": "Drone1", "Drone3": "Drone2", "Drone4": "Drone3"}
        permuted = copy.deepcopy(frames)
        for f in permuted:
            f["agents"] = {perm[k]: copy.deepcopy(v) for k, v in f["agents"].items()}
        res = evaluate(task, permuted)
        self.assertTrue(res["success"], res)

    def test_stopping_during_morph_rejected(self):
        task = make_task()
        frames = build_reference_trajectory(task)
        stopped = copy.deepcopy(frames)
        freeze_idx = next(
            i for i, f in enumerate(stopped)
            if sum(f["agents"][n]["position_world_ned_m"][0] for n in NAMES) / 4.0 >= 80.0
        )
        frozen_agents = copy.deepcopy(stopped[freeze_idx]["agents"])
        for k in range(15):
            if freeze_idx + k < len(stopped):
                for n in NAMES:
                    stopped[freeze_idx + k]["agents"][n]["position_world_ned_m"] = list(
                        frozen_agents[n]["position_world_ned_m"]
                    )
                    stopped[freeze_idx + k]["agents"][n]["velocity_world_ned_mps"] = [0.0, 0.0, 0.0]
        res = evaluate(task, stopped)
        self.assertFalse(res["success"])
        self.assertFalse(res["checks"]["morph_forward_speed_maintained"])

    def test_pre_bridge_morph_rejected(self):
        task = make_task()
        frames = build_reference_trajectory(task)
        bad = copy.deepcopy(frames)
        idx = next(
            i for i, f in enumerate(bad)
            if sum(f["agents"][n]["position_world_ned_m"][0] for n in NAMES) / 4.0 >= 58.0
        )
        bad[idx]["agents"]["Drone1"]["position_world_ned_m"][1] -= 2.5
        res = evaluate(task, bad)
        self.assertFalse(res["success"])
        self.assertFalse(res["checks"]["column_maintained_through_arch"])

    def test_bridge_ceiling_violation_rejected(self):
        task = make_task()
        frames = build_reference_trajectory(task)
        bad = copy.deepcopy(frames)
        idx = next(
            i for i, f in enumerate(bad)
            if abs(f["agents"]["Drone1"]["position_world_ned_m"][0] - 64.5) <= 1.2
        )
        bad[idx]["agents"]["Drone1"]["position_world_ned_m"][2] = 122.1
        res = evaluate(task, bad)
        self.assertFalse(res["success"])
        self.assertFalse(res["checks"]["column_maintained_through_arch"])

    def test_render_and_mp4_smoke(self):
        task = make_task()
        frames = build_reference_trajectory(task)
        dummy_imgs = {k: np.zeros((720, 1280, 3), dtype=np.uint8) for k in ("overview", *NAMES)}
        frame0 = render_demo_frame(dummy_imgs, task, frames[0]["agents"], 0.0, {"initial_column_formation": {"t_s": 0.0}})
        self.assertEqual(frame0.shape, (DEMO_H, DEMO_W, 3))
        with tempfile.TemporaryDirectory() as td:
            mp4 = Path(td) / "test.mp4"
            w = DemoVideoWriter(mp4, width=DEMO_W, height=DEMO_H, nominal_hz=HZ)
            w.add_bgr(frame0, 1_000_000_000, 1_000_000_000)
            w.close()
            self.assertGreater(mp4.stat().st_size, 1000)


if __name__ == "__main__":
    unittest.main()
